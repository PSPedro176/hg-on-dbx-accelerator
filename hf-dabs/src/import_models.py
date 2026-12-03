# Databricks notebook source
# Imports each Hugging Face model and logs a version into the UC model declared by the bundle.
# (Registration + serving endpoints are declared in the bundle; this only logs model VERSIONS.)

# COMMAND ----------
# MAGIC %pip install -q mlflow==3.12.0 transformers==4.57.6 accelerate==1.13.0  # versions of serverless env v6; adjust if databricks_ai_v6 differs

# COMMAND ----------
dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------
import json, os
import mlflow, transformers

mlflow.set_registry_uri("databricks-uc")
get = dbutils.widgets.get  # noqa: F821
for p in ["catalog", "schema", "hf_secret_scope", "hf_secret_key", "models"]:
    dbutils.widgets.text(p, "")  # noqa: F821

if get("hf_secret_scope"):  # gated/private models
    os.environ["HF_TOKEN"] = dbutils.secrets.get(get("hf_secret_scope"), get("hf_secret_key"))  # noqa: F821

versions = {}
for m in json.loads(get("models")):
    full_name = f"{get('catalog')}.{get('schema')}.{m['name']}"
    pipe = transformers.pipeline(m["task"], model=m["repo"], revision=m["revision"] or None,
                                 torch_dtype="auto", device_map="auto")
    with mlflow.start_run(run_name=m["name"]):
        info = mlflow.transformers.log_model(
            transformers_model=pipe,
            artifact_path="model",
            task=m["mlflow_task"] or None,
            registered_model_name=full_name,
            metadata={"hf_repo": m["repo"], "hf_revision": m["revision"] or "default"},
        )
    versions[m["name"]] = info.registered_model_version
    print(f"{m['repo']} -> {full_name} version {info.registered_model_version}")
    del pipe

print("Set these in the `models` variable (field `version`), then re-run `bundle deploy`:")
print(json.dumps(versions, indent=2))
dbutils.notebook.exit(json.dumps(versions))  # noqa: F821
