from .config import ParallelQwen3SDPAConfig
from .lattice import ParallelQwen3SDPAForCausalLM, ParallelQwen3SDPAModel


class ParallelLlamaSDPAConfig(ParallelQwen3SDPAConfig):
    model_type = "parallel-llama-sdpa"

    def __init__(
        self,
        vocab_size=128256,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        use_qk_norm=False,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=rms_norm_eps,
            use_qk_norm=use_qk_norm,
            **kwargs,
        )


class ParallelLlamaSDPAModel(ParallelQwen3SDPAModel):
    config_class = ParallelLlamaSDPAConfig


class ParallelLlamaSDPAForCausalLM(ParallelQwen3SDPAForCausalLM):
    config_class = ParallelLlamaSDPAConfig
