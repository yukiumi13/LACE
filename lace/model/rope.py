from typing import Optional, Tuple
import torch
from transformers import PretrainedConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

def _compute_split_3d_rope_parameters(
    config: PretrainedConfig,
    device: Optional[torch.device] = None,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], float]:
    if hasattr(config, "rope_parameters") and config.rope_parameters is not None:
        if isinstance(config.rope_parameters, dict):
            base = config.rope_parameters.get("rope_theta", 10000.0)
        else:
            base = getattr(config.rope_parameters, "rope_theta", 10000.0)
    else:
        base = getattr(config, "rope_theta", 10000.0)

    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    split_factor = getattr(config, "rope_3d_split_factor", 0.5)


    dim_token = int(head_dim * split_factor)
    assert dim_token % 2 == 0, "Token dimension must be even for rope sin cos."

    dim_block = head_dim - dim_token
    assert dim_block % 2 == 0, "Block dimension must be even for rope sin cos."

    assert dim_token + dim_block == head_dim, "Dimension split sanity check failed."
    assert dim_token > 0 and dim_block > 0, "Both dimensions must be greater than 0."

    attention_factor = 1.0


    inv_freq_token = 1.0 / (base ** (
        torch.arange(0, dim_token, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim_token
    ))

    inv_freq_block = 1.0 / (base ** (
        torch.arange(0, dim_block, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim_block
    ))

    return (inv_freq_token, inv_freq_block), attention_factor

ROPE_INIT_FUNCTIONS["3d"] = _compute_split_3d_rope_parameters

class ParallelQwen3PositionIDProcessor:
    def __init__(self, config: PretrainedConfig):
        self.config = config
        self.num_blocks = config.num_blocks
        self.max_block_size = config.max_block_size

    def __call__(self, position_ids: torch.Tensor) -> torch.Tensor:
        Bw, seq_length = position_ids.shape
        assert Bw % self.num_blocks == 0, f"Batch size must be divisible by number of blocks. {position_ids.shape=}, {self.num_blocks=}"
        B = Bw // self.num_blocks
        position_ids_token = position_ids.view(B, self.num_blocks, seq_length).unsqueeze(-1)
        position_ids_block = torch.broadcast_to(torch.arange(self.num_blocks, dtype=torch.long, device=position_ids.device)[None,:,None,None], position_ids_token.shape)
        position_ids = torch.cat((position_ids_token, position_ids_block), dim=-1)

        position_ids = position_ids.view(Bw, seq_length, 2)

        return position_ids

def rotate_half_rope_3d(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack((-x2, x1), dim=-1).reshape(x.shape)

def apply_3d_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half_rope_3d(q) * sin)
    k_embed = (k * cos) + (rotate_half_rope_3d(k) * sin)
    return q_embed, k_embed
