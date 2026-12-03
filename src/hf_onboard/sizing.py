"""Pick a Model Serving compute config from a model's size.

Auto-selection only uses single-GPU (or CPU) tiers: MLflow serving loads the model on one device,
so multi-GPU types must be requested explicitly via `workload_type`; those endpoints get the MLflow
env vars that shard the model across GPUs (device_map="auto").
Weights must fit in ~2/3 of memory, leaving room for activations.
"""

GB = 1024**3

# (max weight bytes, workload_type) -- first row whose limit fits the model wins.
TIERS = [
    (1 * GB, "CPU"),  # tiny models (BERT, small GPT-2, ...)
    (10 * GB, "GPU_SMALL"),  # 1x T4, 16 GB
    (16 * GB, "GPU_MEDIUM"),  # 1x A10G, 24 GB
]
MULTI_GPU = {"MULTIGPU_MEDIUM", "GPU_XLARGE_8"}
SHARDING_ENV = {"MLFLOW_HUGGINGFACE_USE_DEVICE_MAP": "true", "MLFLOW_HUGGINGFACE_DEVICE_MAP_STRATEGY": "auto"}


def wants_pt(overrides):
    """False when the spec opts out of provisioned throughput or forces a workload."""
    o = overrides or {}
    return o.get("provisioned_throughput", True) and not ("workload_type" in o or "workload_size" in o)


def serving_config(weight_bytes, pt=None, overrides=None):
    """Return the served-entity compute fields for a model.

    weight_bytes: bytes of the loaded model's parameters (numel * dtype size).
    pt:           get-model-optimization-info response if the model is optimizable, else None.
    overrides:    per-model settings (workload_type, workload_size, scale_to_zero, provisioned_throughput).
                  Setting workload_type or workload_size forces ordinary (non-PT) serving.
    """
    o = overrides or {}
    scale_to_zero = o.get("scale_to_zero", True)

    if pt and wants_pt(o):
        if pt.get("model_unit_chunk_size"):
            return {"provisioned_model_units": pt["model_unit_chunk_size"]}
        if pt.get("throughput_chunk_size"):
            chunk = pt["throughput_chunk_size"]
            return {
                "min_provisioned_throughput": 0 if scale_to_zero else chunk,
                "max_provisioned_throughput": chunk,
                "scale_to_zero_enabled": scale_to_zero,
            }

    workload_type = o.get("workload_type")
    if not workload_type:
        if not weight_bytes:
            raise ValueError("unknown model size; set workload_type explicitly")
        workload_type = next((wt for limit, wt in TIERS if weight_bytes <= limit), None)
        if workload_type is None:
            raise ValueError(
                f"{weight_bytes / GB:.1f} GB of weights does not fit a single serving GPU; "
                "set workload_type (e.g. MULTIGPU_MEDIUM) explicitly"
            )
    cfg = {
        "workload_type": workload_type,
        "workload_size": o.get("workload_size", "Small"),
        "scale_to_zero_enabled": scale_to_zero,
    }
    if workload_type in MULTI_GPU:
        cfg["environment_vars"] = SHARDING_ENV
    return cfg
