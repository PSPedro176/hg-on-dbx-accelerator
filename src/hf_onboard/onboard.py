"""Download a Hugging Face model, register it in Unity Catalog and serve it."""

import re
from datetime import timedelta
from functools import partial

from databricks.sdk.errors import BadRequest, NotFound, OperationFailed
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    EndpointStateReady,
    PtEndpointCoreConfig,
    PtServedModel,
    ServedEntityInput,
    ServingModelWorkloadType,
)

from hf_onboard.sizing import MULTI_GPU

TIMEOUT = timedelta(hours=1)

# Supported tasks -> input example (lets MLflow infer the signature UC requires).
INPUT_EXAMPLES = {
    "text-generation": "Hello, my name is",
    "text2text-generation": "translate English to German: Hello",
    "summarization": "Databricks is a data and AI company founded by the creators of Apache Spark.",
    "text-classification": "I love this product!",
    "feature-extraction": "Hello world",
    "llm/v1/chat": {"messages": [{"role": "user", "content": "Hello!"}]},
    "llm/v1/completions": {"prompt": "Hello, my name is"},
}


def model_name(spec):
    """UC model name: explicit `name`, else the repo id sanitised (org/My-Model -> org_my_model)."""
    return spec.get("name") or re.sub(r"[^a-z0-9_]", "_", spec["hf_repo_id"].lower())


def endpoint_name(spec):
    return spec.get("endpoint_name") or model_name(spec).replace("_", "-")[:63]


def resolve_task(spec, hf_token=None):
    """`task` from the spec, else the repo's pipeline_tag; reject tasks we can't sign."""
    task = spec.get("task")
    if not task:
        from huggingface_hub import HfApi

        task = HfApi().model_info(spec["hf_repo_id"], token=hf_token).pipeline_tag
    if task not in INPUT_EXAMPLES:
        raise ValueError(f"unsupported task {task!r}; set `task` to one of {sorted(INPUT_EXAMPLES)}")
    return task


def weight_bytes(model):
    """Bytes held by the loaded model's parameters, using their actual dtypes."""
    return sum(p.numel() * p.element_size() for p in model.parameters())


def register(spec, task, uc_model, hf_token=None):
    """Log the model with the MLflow transformers flavor, register it in UC.

    Returns (version, weight_bytes)."""
    import mlflow
    import transformers

    llm_task = task.startswith("llm/v1/")
    pipe = transformers.pipeline(
        task="text-generation" if llm_task else task, model=spec["hf_repo_id"], torch_dtype="auto", token=hf_token
    )
    mlflow.set_registry_uri("databricks-uc")
    with mlflow.start_run(run_name=f"onboard-{uc_model.split('.')[-1]}"):
        mlflow.log_param("hf_repo_id", spec["hf_repo_id"])
        info = mlflow.transformers.log_model(
            transformers_model=pipe,
            name="model",
            task=task if llm_task else None,
            input_example=INPUT_EXAMPLES[task],
            # Shard across GPUs only when a multi-GPU serving type was requested explicitly.
            model_config={"device_map": "auto"} if spec.get("workload_type") in MULTI_GPU else None,
            registered_model_name=uc_model,
        )
    if info.signature is None:
        raise RuntimeError(f"MLflow could not infer a signature for {uc_model}")
    return str(info.registered_model_version), weight_bytes(pipe.model)


def pt_info(w, uc_model, version):
    """Optimization info if the version is eligible for provisioned throughput, else None.

    Only "not found / bad request" means ineligible; auth and transient errors propagate."""
    try:
        r = w.api_client.do("GET", f"/api/2.0/serving-endpoints/get-model-optimization-info/{uc_model}/{version}")
    except (NotFound, BadRequest):
        return None
    return r if r.get("optimizable") else None


def deploy(w, endpoint, uc_model, version, compute):
    """Create the endpoint or update it to `version`; block until that version is READY."""
    api = w.serving_endpoints
    if "provisioned_model_units" in compute:  # model-unit PT has its own create/update API
        cfg = PtEndpointCoreConfig(served_entities=[PtServedModel(uc_model, entity_version=version, **compute)])
        create = partial(api.create_provisioned_throughput_endpoint_and_wait, endpoint, cfg, timeout=TIMEOUT)
        update = partial(api.update_provisioned_throughput_endpoint_config_and_wait, endpoint, cfg, timeout=TIMEOUT)
    else:
        fields = dict(compute)
        if "workload_type" in fields:
            fields["workload_type"] = ServingModelWorkloadType(fields["workload_type"])
        entity = ServedEntityInput(entity_name=uc_model, entity_version=version, **fields)
        create = partial(
            api.create_and_wait,
            endpoint,
            config=EndpointCoreConfigInput(name=endpoint, served_entities=[entity]),
            timeout=TIMEOUT,
        )
        update = partial(api.update_config_and_wait, endpoint, served_entities=[entity], timeout=TIMEOUT)

    try:
        api.get(endpoint)
    except NotFound:
        action, apply = "created", create
    else:
        action, apply = "updated", update
        try:  # a config update can't start while another is in progress
            api.wait_get_serving_endpoint_not_updating(endpoint, timeout=TIMEOUT)
        except OperationFailed:
            pass  # the previous update failed or was cancelled; ours replaces it
    try:
        ep = apply()  # SDK waiter: raises OperationFailed on UPDATE_FAILED, TimeoutError on timeout
    except OperationFailed as e:
        cur = api.get(endpoint)
        cfg = cur.pending_config or cur.config
        states = [(se.name, se.state) for se in (cfg.served_entities if cfg else None) or []]
        raise RuntimeError(f"endpoint {endpoint} deployment failed: {e}; served entities: {states}") from e

    versions = [se.entity_version for se in (ep.config.served_entities if ep.config else [])]
    if ep.state.ready != EndpointStateReady.READY or version not in versions:
        raise RuntimeError(
            f"endpoint {endpoint} not serving version {version}: ready={ep.state.ready}, versions={versions}"
        )
    return action
