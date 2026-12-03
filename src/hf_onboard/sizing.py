"""Pick a Model Serving compute config from a model's parameter count.

Weights are assumed fp16/bf16 (2 bytes/param) and must fit in ~2/3 of the GPU memory,
leaving headroom for activations / KV cache. GPU types are the AWS Model Serving ones.
"""

# (max params, workload_type) -- first row whose limit is >= the model size wins.
GPU_TIERS = [
    (500e6, "CPU"),  # tiny models (BERT, small GPT-2...) run fine on CPU
    (4e9, "GPU_SMALL"),  # 1xT4, 16 GB
    (8e9, "GPU_MEDIUM"),  # 1xA10G, 24 GB
    (30e9, "MULTIGPU_MEDIUM"),  # 4xA10G, 96 GB
    (70e9, "GPU_MEDIUM_8"),  # 8xA10G, 192 GB
]


def serving_config(num_params, pt_chunk_size=None, overrides=None):
    """Return the served-entity compute fields for a model.

    num_params:    parameter count (int).
    pt_chunk_size: tokens/sec chunk from get-model-optimization-info when the model is
                   eligible for provisioned throughput; None otherwise.
    overrides:     per-model settings from the `models` variable
                   (workload_type, workload_size, scale_to_zero, provisioned_throughput).
    """
    o = overrides or {}
    scale_to_zero = o.get("scale_to_zero", True)
    use_pt = o.get("provisioned_throughput", pt_chunk_size is not None)

    if use_pt and pt_chunk_size and "workload_type" not in o:
        return {
            "min_provisioned_throughput": 0 if scale_to_zero else pt_chunk_size,
            "max_provisioned_throughput": pt_chunk_size,
            "scale_to_zero_enabled": scale_to_zero,
        }

    workload_type = o.get("workload_type") or next((wt for limit, wt in GPU_TIERS if num_params <= limit), None)
    if workload_type is None:
        raise ValueError(
            f"{num_params / 1e9:.0f}B params is too large for GPU serving; "
            "use a provisioned-throughput supported model or set workload_type explicitly."
        )
    return {
        "workload_type": workload_type,
        "workload_size": o.get("workload_size", "Small"),
        "scale_to_zero_enabled": scale_to_zero,
    }
