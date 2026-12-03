# Databricks notebook source
# MAGIC %md
# MAGIC Thin job wrapper. AI Runtime jobs install dependencies in the notebook (not the job environment).

# COMMAND ----------

# MAGIC %pip install -q "mlflow>=3.1" "databricks-sdk>=0.172" huggingface_hub

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys

# Import hf_onboard from this notebook's own (bundle-deployed) folder, taken from the trusted
# notebook context rather than a caller-supplied parameter.
nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
sys.path.insert(0, os.path.dirname(nb_path if nb_path.startswith("/Workspace") else "/Workspace" + nb_path))

PARAMS = ("models", "catalog", "schema", "hf_token_secret")
for p in PARAMS:
    dbutils.widgets.text(p, "")

from hf_onboard.job import run

run(**{p: dbutils.widgets.get(p) for p in PARAMS})
