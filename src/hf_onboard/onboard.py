"""Download a Hugging Face model, register it in Unity Catalog and serve it."""

import re

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")


def model_name(spec):
    """UC model name: explicit `name`, else the repo id sanitised (org/My-Model -> org_my_model)."""
    return spec.get("name") or re.sub(r"[^a-z0-9_]", "_", spec["hf_repo_id"].lower())


def endpoint_name(spec):
    return spec.get("endpoint_name") or model_name(spec).replace("_", "-")[:63]


def count_params(info):
    """Parameter count from HF model info (safetensors metadata, else weight bytes / 2)."""
    if getattr(info, "safetensors", None) and info.safetensors.total:
        return info.safetensors.total
    weight_bytes = sum(s.size or 0 for s in info.siblings or [] if s.rfilename.endswith(WEIGHT_SUFFIXES))
    return weight_bytes // 2


def register(spec, uc_model, hf_token=None):
    """Log the HF model with the MLflow transformers flavor and register it in UC."""
    import mlflow
    import transformers

    task = spec.get("task")
    # MLflow LLM tasks (llm/v1/chat, llm/v1/completions) wrap a text-generation pipeline.
    hf_task = "text-generation" if task and task.startswith("llm/v1/") else task
    pipe = transformers.pipeline(
        task=hf_task, model=spec["hf_repo_id"], torch_dtype="auto", device_map="auto", token=hf_token
    )
    mlflow.set_registry_uri("databricks-uc")
    with mlflow.start_run(run_name=f"onboard-{uc_model.split('.')[-1]}"):
        mlflow.log_param("hf_repo_id", spec["hf_repo_id"])
        info = mlflow.transformers.log_model(
            transformers_model=pipe,
            name="model",
            task=task if task and task.startswith("llm/v1/") else None,
            registered_model_name=uc_model,
        )
    return str(info.registered_model_version)


def pt_chunk_size(w, uc_model, version):
    """Provisioned-throughput chunk size if Databricks can optimize this model, else None."""
    try:
        r = w.api_client.do("GET", f"/api/2.0/serving-endpoints/get-model-optimization-info/{uc_model}/{version}")
    except Exception as e:  # not an LLM / not supported in this workspace
        print(f"  provisioned throughput check failed, using GPU/CPU serving: {e}")
        return None
    return r.get("throughput_chunk_size") if r.get("optimizable") else None


def deploy(w, endpoint, uc_model, version, compute):
    """Create the serving endpoint, or point an existing one at the new version."""
    entity = {"entity_name": uc_model, "entity_version": version, **compute}
    config = {"served_entities": [entity]}
    try:
        w.api_client.do("GET", f"/api/2.0/serving-endpoints/{endpoint}")
        exists = True
    except Exception:
        exists = False
    if exists:
        w.api_client.do("PUT", f"/api/2.0/serving-endpoints/{endpoint}/config", body=config)
    else:
        w.api_client.do("POST", "/api/2.0/serving-endpoints", body={"name": endpoint, "config": config})
    return "updated" if exists else "created"
