"""Onboard each model: HF -> MLflow/UC -> Model Serving. Called by the notebook wrapper."""

import json
import os

from databricks.sdk import WorkspaceClient

from hf_onboard.onboard import deploy, endpoint_name, model_name, pt_info, register, resolve_task
from hf_onboard.sizing import GB, serving_config, wants_pt


def run(models, catalog, schema, hf_token_secret=""):
    w = WorkspaceClient()
    token = None
    if hf_token_secret:
        scope, key = hf_token_secret.split("/", 1)
        token = os.environ["HF_TOKEN"] = w.dbutils.secrets.get(scope=scope, key=key)

    failures = []
    for spec in json.loads(models):
        uc_model, endpoint = f"{catalog}.{schema}.{model_name(spec)}", endpoint_name(spec)
        print(f"== {spec['hf_repo_id']} -> {uc_model}")
        try:
            task = resolve_task(spec, token)
            version, size = register(spec, task, uc_model, token)
            pt = pt_info(w, uc_model, version) if wants_pt(spec) else None
            compute = serving_config(size, pt, spec)
            print(f"  task {task}, {size / GB:.2f} GB weights, version {version}, deploying {endpoint}: {compute}")
            print(f"  endpoint {endpoint} {deploy(w, endpoint, uc_model, version, compute)} and READY")
        except Exception as e:
            print(f"  FAILED: {e!r}")
            failures.append(spec["hf_repo_id"])
    if failures:
        raise RuntimeError(f"Failed to onboard: {failures}")
