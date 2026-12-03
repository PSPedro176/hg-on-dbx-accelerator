# Databricks notebook source
# MAGIC %md
# MAGIC Thin job wrapper. AI Runtime jobs install dependencies in the notebook (not the job environment).

# COMMAND ----------

# MAGIC %pip install -q "mlflow>=3.1" "databricks-sdk>=0.172" huggingface_hub

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys

PARAMS = ("models", "catalog", "schema", "hf_token_secret")
for p in (*PARAMS, "src_path"):
    dbutils.widgets.text(p, "")
sys.path.insert(0, dbutils.widgets.get("src_path"))  # bundle's synced src/, absolute

from hf_onboard.job import run

run(**{p: dbutils.widgets.get(p) for p in PARAMS})
