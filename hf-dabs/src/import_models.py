# Databricks notebook source
# Downloads each Hugging Face model in the job parameter `models` (JSON list of {repo, name, mlflow_task})
# and logs a new version to its Unity Catalog model <catalog>.<schema>.<name>.
# Nothing else lives here: the UC model and the serving endpoint are declared in resources/*.yml.

# COMMAND ----------
dbutils.widgets.text("models", "")          # noqa: F821  (all five are job parameters)
dbutils.widgets.text("catalog", "")         # noqa: F821
dbutils.widgets.text("schema", "")          # noqa: F821
dbutils.widgets.text("hf_secret_scope", "")  # noqa: F821
dbutils.widgets.text("hf_secret_key", "")   # noqa: F821

# COMMAND ----------
import json, os

import accelerate
import mlflow
import torch
import transformers

get = dbutils.widgets.get  # noqa: F821

if get("hf_secret_scope"):  # only for gated/private models
    os.environ["HF_TOKEN"] = dbutils.secrets.get(get("hf_secret_scope"), get("hf_secret_key"))  # noqa: F821

mlflow.set_registry_uri("databricks-uc")

print("Accelerator:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")

# Pin a minimal serving environment. Letting MLflow infer requirements from the AI Runtime env pulls in
# flash-attn & friends, and the serving container build then fails.
pip_requirements = [
    f"mlflow=={mlflow.__version__}",
    f"transformers=={transformers.__version__}",
    f"accelerate=={accelerate.__version__}",
    f"torch=={torch.__version__.split('+')[0]}",
]

# COMMAND ----------
versions = {}
for model in json.loads(get("models")):
    full_name = f"{get('catalog')}.{get('schema')}.{model['name']}"
    pipe = transformers.pipeline("text-generation", model=model["repo"], torch_dtype="auto", device_map="auto")

    with mlflow.start_run(run_name=model["name"]):
        info = mlflow.transformers.log_model(
            transformers_model=pipe,
            artifact_path="model",
            task=model.get("mlflow_task") or None,
            registered_model_name=full_name,
            pip_requirements=pip_requirements,
            metadata={"hf_repo": model["repo"]},
        )
    versions[full_name] = info.registered_model_version
    print(f"{model['repo']} -> {full_name} version {info.registered_model_version}")
    del pipe

print("Set these versions in the `version_<name>` variables, then deploy -t serve:")
print(json.dumps(versions, indent=2))
dbutils.notebook.exit(json.dumps(versions))  # noqa: F821
