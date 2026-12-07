import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.distributed import get_pp_group, get_tensor_model_parallel_world_size
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaAttention, LlamaDecoderLayer, LlamaForCausalLM, LlamaModel
from sglang.srt.models.qwen2 import Qwen2Model
from sglang.srt.models.qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3ForCausalLM
from sglang.srt.utils import add_prefix, make_layers

from lace.model.lattice import ParallelQwen3SDPARMSNorm
from lace.model.rope import _compute_split_3d_rope_parameters, apply_3d_rotary_pos_emb

_LATTICE_PARAM = re.compile(
    r"\.self_attn\.(pdown_proj|hdown_proj|pq_proj|pk_proj|pv_proj|po_proj|pq_norm|pk_norm|pgate)\."
)

ROPE_TYPES = {"qwen3": ("default",), "llama": ("default", "llama3")}


@dataclass
class LatticeLayout:
    num_threads: int
    rows: Optional[torch.Tensor]
    cos: torch.Tensor
    sin: torch.Tensor


def check_supported_config(config, host: str) -> None:
    if get_tensor_model_parallel_world_size() != 1:
        raise NotImplementedError("lattice sglang backend supports tp_size=1 only")
    qk_norm = host == "qwen3"
    if getattr(config, "use_qk_norm", True) != qk_norm:
        raise NotImplementedError(f"the {host} lattice port needs use_qk_norm={qk_norm}, "
                                  f"got {getattr(config, 'use_qk_norm', True)}")
    if host == "llama" and config.tie_word_embeddings:
        raise NotImplementedError("the Llama lattice port serves untied checkpoints only")
    if config.block_length != 1:
        raise ValueError(f"block_length must be 1, got {config.block_length}")
    if not isinstance(config.num_blocks, int) or config.num_blocks < 1:
        raise ValueError(f"num_blocks must be a positive int, got {config.num_blocks!r}")
    if "sliding_attention" in config.layer_types:
        raise NotImplementedError("sliding-window layers are not supported")
    check_rope_theta(config, ROPE_TYPES[host])


def check_rope_theta(config, rope_types=ROPE_TYPES["qwen3"]) -> None:
    rope = config.rope_parameters or {}
    if rope.get("rope_type", "default") not in rope_types:
        raise NotImplementedError(f"rope_type {rope.get('rope_type')!r} is not supported (host: {rope_types})")
    token_theta = getattr(config, "rope_theta", None)
    if rope.get("rope_theta") != token_theta:
        used = "their own default" if token_theta is None else token_theta
        raise ValueError(f"rope_parameters.rope_theta={rope.get('rope_theta')} but sglang's layers would use {used}")


class LatticeSidePath:
    def init_side_path(self, config) -> None:
        d = self.head_dim
        p_in = config.parallel_input_hidden_size
        n_pq = config.num_parallel_query_heads
        n_pkv = config.num_parallel_key_value_heads
        bias = config.attention_bias
        self.pdown_proj = nn.Linear(self.total_num_heads * d, p_in, bias=bias)
        self.hdown_proj = nn.Linear(config.hidden_size, p_in, bias=bias)
        self.pq_proj = nn.Linear(p_in, n_pq * d, bias=bias)
        self.pk_proj = nn.Linear(p_in, n_pkv * d, bias=bias)
        self.pv_proj = nn.Linear(p_in, n_pkv * d, bias=bias)
        self.po_proj = nn.Linear(n_pq * d, config.hidden_size, bias=bias)
        self.pq_norm = ParallelQwen3SDPARMSNorm(d, eps=config.rms_norm_eps)
        self.pk_norm = ParallelQwen3SDPARMSNorm(d, eps=config.rms_norm_eps)
        self.pgate = nn.Linear(p_in + n_pq * d, n_pq * d, bias=True)
        self.num_parallel_key_value_groups = n_pq // n_pkv

    def forward(self, positions, hidden_states, forward_batch: ForwardBatch, lattice: LatticeLayout):
        q, k, v = self.forward_prepare_native(positions=positions, hidden_states=hidden_states)
        sdpa = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(sdpa)
        return output + self._cross_thread(hidden_states, sdpa, lattice)

    def _cross_thread(self, hidden_states, sdpa, lattice: LatticeLayout):
        T = hidden_states.shape[0]
        N = lattice.num_threads
        d = self.head_dim

        parallel_input = self.pdown_proj(sdpa)
        pq = self.pq_norm(self.pq_proj(parallel_input).view(T, -1, d))
        pk = self.pk_norm(self.pk_proj(parallel_input).view(T, -1, d))
        pv = self.pv_proj(parallel_input).view(T, -1, d)
        pq, pk = apply_3d_rotary_pos_emb(pq, pk, lattice.cos, lattice.sin, unsqueeze_dim=1)
        pq, pk = pq.to(pv.dtype), pk.to(pv.dtype)
        if self.num_parallel_key_value_groups > 1:
            rep = self.num_parallel_key_value_groups
            pk = pk[:, :, None, :].expand(T, pk.shape[1], rep, d).reshape(T, -1, d)
            pv = pv[:, :, None, :].expand(T, pv.shape[1], rep, d).reshape(T, -1, d)

        def to_columns(x):
            x = x.view(-1, N, *x.shape[1:]) if lattice.rows is None else x[lattice.rows]
            return x.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            to_columns(pq), to_columns(pk), to_columns(pv), scale=self.scaling, is_causal=False
        )
        out = out.transpose(1, 2).reshape(-1, out.shape[1] * d)
        if lattice.rows is None:
            sdpa_parallel = out
        else:
            sdpa_parallel = torch.empty_like(out)
            sdpa_parallel[lattice.rows.reshape(-1)] = out

        hidden_down = self.hdown_proj(hidden_states)
        gate = torch.sigmoid(self.pgate(torch.cat([hidden_down, sdpa_parallel], dim=-1)))
        return self.po_proj(gate * sdpa_parallel)


class LatticeModel:
    def init_lattice(self, config) -> None:
        self.num_threads = config.num_blocks
        (inv_freq_token, inv_freq_block), self.rope_3d_scaling = _compute_split_3d_rope_parameters(config)
        self.register_buffer("rope_3d_inv_freq_token", inv_freq_token, persistent=False)
        self.register_buffer("rope_3d_inv_freq_block", inv_freq_block, persistent=False)

    def lattice_layout(self, positions: torch.Tensor, forward_batch: ForwardBatch, dtype) -> LatticeLayout:
        N = self.num_threads
        T = positions.shape[0]
        mode = forward_batch.forward_mode
        if mode.is_decode():
            if T % N:
                raise RuntimeError(f"decode batch of {T} rows is not whole groups of {N} threads")
            rows = None
            thread_ids = torch.arange(T, device=positions.device) % N
        elif mode == ForwardMode.EXTEND:
            lens = forward_batch.extend_seq_lens_cpu
            if any(forward_batch.extend_prefix_lens_cpu):
                raise RuntimeError("lattice extend needs prefix length 0 (radix cache / chunked prefill)")
            if len(lens) % N:
                raise RuntimeError(f"extend batch of {len(lens)} requests is not whole groups of {N}")
            cols, threads, start = [], [], 0
            for g in range(0, len(lens), N):
                L = lens[g]
                if any(lens[g + i] != L for i in range(N)):
                    raise RuntimeError(f"thread prompts of one group differ in length: {lens[g:g + N]}")
                cols.append(start + torch.arange(N) * L + torch.arange(L)[:, None])
                threads.append(torch.arange(N).repeat_interleave(L))
                start += N * L
            rows = torch.cat(cols).to(positions.device, non_blocking=True)
            thread_ids = torch.cat(threads).to(positions.device, non_blocking=True)
        else:
            raise NotImplementedError(f"lattice forward does not support {mode}")

        freqs = torch.cat(
            (positions.float()[:, None] * self.rope_3d_inv_freq_token[None, :],
             thread_ids.float()[:, None] * self.rope_3d_inv_freq_block[None, :]),
            dim=-1,
        ).repeat_interleave(2, dim=-1)
        cos = (freqs.cos() * self.rope_3d_scaling).to(dtype)
        sin = (freqs.sin() * self.rope_3d_scaling).to(dtype)
        return LatticeLayout(num_threads=N, rows=rows, cos=cos, sin=sin)

    def forward(self, input_ids, positions, forward_batch: ForwardBatch, input_embeds=None,
                pp_proxy_tensors=None):
        hidden_states = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        lattice = self.lattice_layout(positions, forward_batch, hidden_states.dtype)
        residual = None
        for i in range(self.start_layer, self.end_layer):
            hidden_states, residual = self.layers[i](positions, hidden_states, forward_batch, residual, lattice)
        if hidden_states.shape[0] != 0:
            hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class LatticeWeights:
    def __init__(self, model: nn.Module):
        self.params = dict(model.named_parameters())
        self.expected = {name for name in self.params if _LATTICE_PARAM.search(name)}
        self.loaded = set()

    def take(self, name: str, tensor: torch.Tensor) -> bool:
        if not _LATTICE_PARAM.search(name):
            return False
        if name not in self.params:
            raise KeyError(f"checkpoint lattice weight {name} has no parameter in the sglang model")
        param = self.params[name]
        getattr(param, "weight_loader", default_weight_loader)(param, tensor)
        self.loaded.add(name)
        return True

    def check_complete(self) -> None:
        if self.expected - self.loaded:
            raise KeyError(f"lattice weights missing from checkpoint: {sorted(self.expected - self.loaded)[:8]}")


class LatticeQwen3Attention(LatticeSidePath, Qwen3Attention):
    def __init__(self, config, **kwargs):
        super().__init__(**kwargs)
        self.init_side_path(config)


class LatticeQwen3DecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config, layer_id: int = 0, quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = "", alt_stream: Optional[torch.cuda.Stream] = None) -> None:
        super().__init__(config, layer_id=layer_id, quant_config=quant_config, prefix=prefix,
                         alt_stream=alt_stream)
        self.is_lattice = config.layer_types[layer_id] == "block_attention"
        if self.is_lattice:
            self.self_attn = LatticeQwen3Attention(
                config,
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                layer_id=layer_id,
                rope_theta=getattr(config, "rope_theta", 1000000),
                rope_scaling=getattr(config, "rope_scaling", None),
                head_dim=getattr(config, "head_dim", None),
                max_position_embeddings=getattr(config, "max_position_embeddings", 32768),
                quant_config=quant_config,
                rms_norm_eps=config.rms_norm_eps,
                attention_bias=config.attention_bias,
                prefix=add_prefix("self_attn", prefix),
                alt_stream=alt_stream,
            )

    def forward(self, positions, hidden_states, forward_batch: ForwardBatch, residual,
                lattice: LatticeLayout):
        hidden_states, residual = self.layer_communicator.prepare_attn(hidden_states, residual, forward_batch)
        if hidden_states.shape[0] != 0:
            if self.is_lattice:
                hidden_states = self.self_attn(positions, hidden_states, forward_batch, lattice)
            else:
                hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states,
                                               forward_batch=forward_batch)
        hidden_states, residual = self.layer_communicator.prepare_mlp(hidden_states, residual, forward_batch)
        hidden_states = self.mlp(hidden_states)
        return self.layer_communicator.postprocess_layer(hidden_states, residual, forward_batch)


class LatticeQwen3Model(LatticeModel, Qwen2Model):
    def __init__(self, config, quant_config: Optional[QuantizationConfig] = None, prefix: str = "") -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix,
                         decoder_layer_type=LatticeQwen3DecoderLayer, alt_stream=torch.cuda.Stream())
        self.init_lattice(config)


class ParallelQwen3SDPAForCausalLM(Qwen3ForCausalLM):
    def __init__(self, config, quant_config: Optional[QuantizationConfig] = None, prefix: str = "") -> None:
        check_supported_config(config, "qwen3")
        nn.Module.__init__(self)
        self.pp_group = get_pp_group()
        if self.pp_group.world_size != 1:
            raise NotImplementedError("lattice sglang backend supports pp_size=1 only")
        self.config = config
        self.quant_config = quant_config
        self.model = LatticeQwen3Model(config, quant_config=quant_config, prefix=add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=quant_config,
                                      prefix=add_prefix("lm_head", prefix))
        self.logits_processor = LogitsProcessor(config)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)
        self.capture_aux_hidden_states = False

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        lattice = LatticeWeights(self)
        lm_head, saw_lm_head = None, False

        def backbone_weights():
            nonlocal lm_head, saw_lm_head
            for name, tensor in weights:
                saw_lm_head |= name == "lm_head.weight"
                if lattice.take(name, tensor):
                    continue
                if name == "lm_head.weight" and self.config.tie_word_embeddings:
                    lm_head = tensor
                else:
                    yield name, tensor

        super().load_weights(backbone_weights())
        lattice.check_complete()
        if lm_head is not None:
            param = self.lm_head.weight
            getattr(param, "weight_loader", default_weight_loader)(param, lm_head)
        elif not saw_lm_head and not self.config.tie_word_embeddings:
            raise KeyError("checkpoint has no lm_head.weight and tie_word_embeddings is false")


class ParallelQwen3SDPAForCasualLM(ParallelQwen3SDPAForCausalLM):
    pass


class LatticeLlamaAttention(LatticeSidePath, LlamaAttention):
    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        self.init_side_path(config)


class LatticeLlamaDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_id: int = 0, quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = "") -> None:
        super().__init__(config, layer_id=layer_id, quant_config=quant_config, prefix=prefix)
        self.is_lattice = config.layer_types[layer_id] == "block_attention"
        if self.is_lattice:
            self.self_attn = LatticeLlamaAttention(
                config,
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                layer_id=layer_id,
                rope_theta=getattr(config, "rope_theta", 10000),
                rope_scaling=getattr(config, "rope_scaling", None),
                rope_is_neox_style=getattr(config, "rope_is_neox_style", True),
                max_position_embeddings=getattr(config, "max_position_embeddings", 8192),
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
                bias=getattr(config, "attention_bias", False) or getattr(config, "bias", False),
            )

    def forward(self, positions, hidden_states, forward_batch: ForwardBatch, residual,
                lattice: LatticeLayout):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.is_lattice:
            hidden_states = self.self_attn(positions, hidden_states, forward_batch, lattice)
        else:
            hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states,
                                           forward_batch=forward_batch)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class LatticeLlamaModel(LatticeModel, LlamaModel):
    def __init__(self, config, quant_config: Optional[QuantizationConfig] = None, prefix: str = "") -> None:
        nn.Module.__init__(self)
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.pp_group = get_pp_group()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size, quant_config=quant_config,
                                                   prefix=add_prefix("embed_tokens", prefix))
        self.layers, self.start_layer, self.end_layer = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: LatticeLlamaDecoderLayer(config=config, quant_config=quant_config,
                                                         layer_id=idx, prefix=prefix),
            pp_rank=0,
            pp_size=1,
            prefix="model.layers",
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers_to_capture = []
        self.init_lattice(config)


class ParallelLlamaSDPAForCausalLM(LlamaForCausalLM):
    def __init__(self, config, quant_config: Optional[QuantizationConfig] = None, prefix: str = "") -> None:
        check_supported_config(config, "llama")
        if get_pp_group().world_size != 1:
            raise NotImplementedError("lattice sglang backend supports pp_size=1 only")
        super().__init__(config, quant_config=quant_config, prefix=prefix)

    def _init_model(self, config, quant_config: Optional[QuantizationConfig] = None, prefix: str = ""):
        return LatticeLlamaModel(config, quant_config=quant_config, prefix=prefix)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        lattice = LatticeWeights(self)
        super().load_weights((name, tensor) for name, tensor in weights if not lattice.take(name, tensor))
        lattice.check_complete()


EntryClass = [ParallelQwen3SDPAForCausalLM, ParallelQwen3SDPAForCasualLM, ParallelLlamaSDPAForCausalLM]
