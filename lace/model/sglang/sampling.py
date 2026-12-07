from sglang.srt.layers import sampler


def _top_k_first(sample):
    def top_k_top_p_sampling_from_probs(probs, top_k, top_p, *args, filter_apply_order=None, **kwargs):
        return sample(probs, top_k, top_p, *args, filter_apply_order="top_k_first", **kwargs)

    top_k_top_p_sampling_from_probs.lace_hf_order = True
    return top_k_top_p_sampling_from_probs


def install() -> None:
    sample = sampler.top_k_top_p_sampling_from_probs
    if not getattr(sample, "lace_hf_order", False):
        sampler.top_k_top_p_sampling_from_probs = _top_k_first(sample)


def check_server_args(args) -> None:
    if args.sampling_backend != "flashinfer":
        raise ValueError(f"sampling_backend={args.sampling_backend!r}: only the flashinfer path "
                         "is patched to HF's top-k-then-top-p order")
