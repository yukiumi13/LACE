import torch


def shuffle_tensor_dict_by_blocks(tensor_dict: dict, block_size: int) -> dict:
    first = next(
        v for v in tensor_dict.values()
        if v is not None and not (isinstance(v, torch.Tensor) and v.ndim == 0)
    )
    n_rows = len(first)
    if n_rows % block_size != 0:
        raise ValueError(f"cannot block-shuffle {n_rows} rows with block_size={block_size}")
    n_blocks = n_rows // block_size
    block_perm = torch.randperm(n_blocks)
    row_index = (block_perm[:, None] * block_size + torch.arange(block_size)).flatten()

    out = {}
    for key, value in tensor_dict.items():
        if value is None:
            out[key] = None
        elif isinstance(value, torch.Tensor) and value.ndim == 0:
            out[key] = value
        elif isinstance(value, torch.Tensor):
            out[key] = value[row_index]
        else:
            out[key] = [value[i] for i in row_index.tolist()]
    return out


def concat_single_turn_outputs(parts: list) -> tuple:
    all_completion_ids: list = []
    all_logprobs: list | None = None
    for completion_ids, logprobs in parts:
        all_completion_ids.extend(completion_ids)
        if logprobs is not None:
            all_logprobs = (all_logprobs or []) + list(logprobs)
    return all_completion_ids, all_logprobs


def trim_trailing_pads(completion_ids: list, pad_token_id: int) -> None:
    for ids in completion_ids:
        if not isinstance(ids, list) or not ids or ids[-1] != pad_token_id:
            continue
        k = len(ids)
        while k > 0 and ids[k - 1] == pad_token_id:
            k -= 1
        del ids[k + 1 :]


def resolve_response_schema(tokenizer, configured: str | None = None):
    import trl.chat_template_utils as ctu

    if getattr(tokenizer, "response_schema", None) or getattr(tokenizer, "response_template", None):
        return "preset"

    try:
        ctu.add_response_schema(tokenizer)
        return "trl-dispatch"
    except ValueError:
        pass

    available = sorted(n[: -len("_schema")] for n in dir(ctu) if n.endswith("_schema"))
    if not configured:
        raise ValueError(
            "This model's chat template is not in TRL's registry, so TRL cannot pick a "
            "response schema for it, and guessing one silently corrupts rewards. Set "
            "`train.response_schema` to the family this template derives from "
            f"(one of: {', '.join(available)}), after checking that the reward still "
            "sees the answer under that schema's parse."
        )
    if configured not in available:
        raise ValueError(
            f"train.response_schema={configured!r} is not a TRL schema. Available: {', '.join(available)}."
        )
    tokenizer.response_schema = getattr(ctu, f"{configured}_schema")
    return configured
