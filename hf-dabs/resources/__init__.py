"""Generate UC models, serving endpoints and the import job from the `models` variable."""
import json
from dataclasses import asdict, dataclass

from databricks.bundles.core import Bundle, Resources, Variable, variables
from databricks.bundles.jobs import Job
from databricks.bundles.model_serving_endpoints import ModelServingEndpoint
from databricks.bundles.registered_models import RegisteredModel


@dataclass
class HFModel:
    repo: str                       # Hugging Face repo id
    name: str                       # short name -> UC model + endpoint name
    task: str = "text-generation"   # transformers pipeline task
    mlflow_task: str = ""           # e.g. llm/v1/chat (optional MLflow task)
    revision: str = ""              # optional HF revision
    workload_type: str = "GPU_SMALL"
    workload_size: str = "Small"
    scale_to_zero: bool = True
    version: str = ""               # UC model version to serve; empty = no endpoint yet


@variables
class Vars:
    catalog: Variable[str]
    schema: Variable[str]
    hf_secret_scope: Variable[str]
    hf_secret_key: Variable[str]
    models: Variable[list[HFModel]]


def load_resources(bundle: Bundle) -> Resources:
    catalog = bundle.resolve_variable(Vars.catalog)
    schema = bundle.resolve_variable(Vars.schema)
    models = bundle.resolve_variable(Vars.models)
    res = Resources()

    for m in models:
        res.add_resource(f"model_{m.name}", RegisteredModel(
            name=m.name, catalog_name=catalog, schema_name=schema,
            comment=f"{m.repo} imported from Hugging Face"))
        if m.version:  # endpoint needs an existing model version (chicken-and-egg)
            res.add_resource(f"endpoint_{m.name}", ModelServingEndpoint.from_dict({
                "name": f"hf-{m.name}",
                "config": {"served_entities": [{
                    "name": m.name,
                    "entity_name": f"{catalog}.{schema}.{m.name}",
                    "entity_version": m.version,
                    "workload_type": m.workload_type,
                    "workload_size": m.workload_size,
                    "scale_to_zero_enabled": m.scale_to_zero,
                }]},
            }))

    res.add_resource("import_hf_models", Job.from_dict({
        "name": "[${bundle.target}] import_hf_models",
        "tasks": [{
            "task_key": "import",
            "environment_key": "ai_runtime",
            "notebook_task": {
                "notebook_path": "src/import_models.py",
                "base_parameters": {
                    "catalog": catalog,
                    "schema": schema,
                    "hf_secret_scope": bundle.resolve_variable(Vars.hf_secret_scope),
                    "hf_secret_key": bundle.resolve_variable(Vars.hf_secret_key),
                    "models": json.dumps([asdict(m) for m in models]),
                },
            },
            # AI Runtime (serverless GPU): A10 GPU. See README "Compute" for why.
            "compute": {"hardware_accelerator": "GPU_1xA10"},
        }],
        "environments": [{
            "environment_key": "ai_runtime",
            "spec": {"base_environment": "databricks_ai_v6"},
        }],
    }))
    return res
