# coding=utf-8
# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional

from transformers.configuration_utils import PretrainedConfig, layer_type_validation
from transformers.modeling_rope_utils import RopeParameters

import transformers.configuration_utils
if hasattr(transformers.configuration_utils, "ALLOWED_LAYER_TYPES"):
    transformers.configuration_utils.ALLOWED_LAYER_TYPES += ("block_attention",)
elif hasattr(transformers.configuration_utils, "ALLOWED_ATTENTION_LAYER_TYPES"):
    transformers.configuration_utils.ALLOWED_ATTENTION_LAYER_TYPES += ("block_attention",)

from lace.utils.logger import init_log
logger = init_log(__name__, level=20)


class ParallelQwen3SDPAConfig(PretrainedConfig):
    model_type = "parallel-qwen3-sdpa"
    keys_to_ignore_at_inference = ["past_key_values"]
    architectures = ["ParallelQwen3SDPAForCausalLM"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size: Optional[int] = 151936,
        hidden_size: Optional[int] = 4096,
        intermediate_size: Optional[int] = 22016,
        num_hidden_layers: Optional[int] = 32,
        num_attention_heads: Optional[int] = 32,
        num_key_value_heads: Optional[int] = 32,
        head_dim: Optional[int] = 128,
        hidden_act: Optional[str] = "silu",
        max_position_embeddings: Optional[int] = 32768,
        initializer_range: Optional[float] = 0.02,
        rms_norm_eps: Optional[int] = 1e-6,
        use_cache: Optional[bool] = True,
        tie_word_embeddings: Optional[bool] = False,
        rope_parameters: Optional[RopeParameters | dict[str, RopeParameters]] = None,
        attention_bias: Optional[bool] = False,
        use_qk_norm: Optional[bool] = True,
        use_sliding_window: Optional[bool] = False,
        sliding_window: Optional[int] = 4096,
        max_window_layers: Optional[int] = 28,
        layer_types: Optional[list[str]] = None,
        attention_dropout: Optional[float] = 0.0,
        pad_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        num_blocks=None,
        num_parallel_layers=None,
        rope_3d_split_factor=0.5,
        max_block_size=128,
        block_length=1,
        parallel_input_hidden_size=None,
        num_parallel_key_value_heads= None,
        num_parallel_query_heads= None,
        parallel_layer_indices: Optional[list[int]] = None,
        identity_init_parallel: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if self.use_sliding_window else None
        self.max_window_layers = max_window_layers

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.use_qk_norm = use_qk_norm
        self.attention_dropout = attention_dropout

        self.num_blocks = num_blocks
        self.num_parallel_layers = num_parallel_layers
        self.rope_3d_split_factor = rope_3d_split_factor
        self.max_block_size = max_block_size
        self.block_length = block_length
        self.parallel_input_hidden_size = parallel_input_hidden_size if parallel_input_hidden_size is not None else hidden_size
        self.num_parallel_key_value_heads = num_parallel_key_value_heads if num_parallel_key_value_heads is not None else num_key_value_heads
        self.num_parallel_query_heads = num_parallel_query_heads if num_parallel_query_heads is not None else num_attention_heads
        self.parallel_layer_indices = parallel_layer_indices
        self.identity_init_parallel = identity_init_parallel

        sdpa_hidden_size = self.num_attention_heads * self.head_dim
        if self.num_parallel_query_heads % self.num_parallel_key_value_heads != 0:
            logger.error(f"`num_parallel_query_heads` ({self.num_parallel_query_heads}) must be divisible by `num_parallel_key_value_heads` ({self.num_parallel_key_value_heads})"
                         f"to perform GQA properly.")
            raise ValueError()

        logger.info(f"Parallel Dimensions:"
                    f" sdpa_hidden_size={sdpa_hidden_size} --down-proj--> parallel_input_hidden_size={self.parallel_input_hidden_size},"
                    f" num_parallel_query_heads={self.num_parallel_query_heads},"
                    f" num_parallel_key_value_heads={self.num_parallel_key_value_heads},"
                    f" parallel_sdpa_hidden_size (num_parallel_query_heads x head_dim: {self.num_parallel_query_heads * self.head_dim}) --up-proj--> sdpa_hidden_size={sdpa_hidden_size}"
                   )
        if parallel_layer_indices is not None:
            if self.num_parallel_layers is not None:
                logger.warning('Both `parallel_layer_indices` and `num_parallel_layers` are provided. Priorize layer index list.')
            self.layer_types = [
                "block_attention" if i in parallel_layer_indices else "full_attention"
                for i in range(self.num_hidden_layers)
            ]

        elif num_parallel_layers is not None:
                self.layer_types = [
                    "block_attention"
                    if (i + 1) % (self.num_hidden_layers // self.num_parallel_layers) == 0
                    else "full_attention"
                    for i in range(self.num_hidden_layers)
                ]

        else:
            self.layer_types = ["block_attention"] * self.num_hidden_layers
        layer_type_validation(self.layer_types, self.num_hidden_layers)

        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.rope_parameters = rope_parameters

        super().__init__(**kwargs)


__all__ = ["ParallelQwen3SDPAConfig"]
