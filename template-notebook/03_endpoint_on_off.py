# Databricks notebook source
# MAGIC %md
# MAGIC # Turn the endpoint on and off
# MAGIC
# MAGIC **Approach: stop/start** (`POST /api/2.0/serving-endpoints/{name}/config:stop` and `.../config:start`).
# MAGIC The current docs ([Manage serving endpoints → Stop a model serving endpoint](https://docs.databricks.com/aws/en/machine-learning/model-serving/manage-serving-endpoints))
# MAGIC say a *custom-model* endpoint with no in-progress update can be stopped. While stopped, its compute is shut down
# MAGIC and you pay no GPU cost, queries return HTTP 400, and it doesn't count against quota. Start creates a new config
# MAGIC version with the same properties, and the endpoint keeps its name, URL, permissions and config.
# MAGIC
# MAGIC The Python SDK has no typed `stop()`/`start()` method that we could find, so this notebook calls the REST routes through `WorkspaceClient().api_client`.
# MAGIC
# MAGIC Alternatives we didn't choose:
# MAGIC - **`scale_to_zero_enabled=True`** (`update_config_and_wait`) is not an off switch. The endpoint stops replicas only after
# MAGIC   it has been idle, any request wakes it and starts billing again, and `GPU_XLARGE` (H100) doesn't support it.
# MAGIC   It works well alongside stop/start, and `01` defaults to it.
# MAGIC - **Delete and recreate** costs nothing while deleted, but you lose the endpoint's permissions, tags, AI Gateway settings and
# MAGIC   history. Use it only if `config:stop` isn't available in your workspace.
# MAGIC
# MAGIC Starting a GPU endpoint takes minutes, and capacity isn't guaranteed.

# COMMAND ----------

dbutils.widgets.text("endpoint_name", "nemotron-3-5-parse", "Endpoint name")
dbutils.widgets.dropdown("action", "status", ["status", "turn_off", "turn_on"], "Action")
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name").strip()
ACTION = dbutils.widgets.get("action")

# COMMAND ----------

import time
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
API = f"/api/2.0/serving-endpoints/{ENDPOINT_NAME}"


from databricks.sdk.errors import NotFound


def status() -> dict:
    """Raw endpoint state, e.g. {'ready': 'READY', 'config_update': 'NOT_UPDATING'}. Raw JSON avoids SDK enum gaps for 'stopped'."""
    return w.api_client.do("GET", API).get("state", {})


def _wait(predicate, timeout_min=45):
    deadline = time.time() + timeout_min * 60
    while True:
        s = status()
        if s.get("config_update") == "UPDATE_FAILED":  # check failure before success
            raise RuntimeError(f"Update failed: {s}")
        if predicate(s):
            return s
        if time.time() > deadline:
            raise TimeoutError(f"Timed out; last state: {s}")
        time.sleep(20)


def turn_off(wait=True):
    """Stop the endpoint: shuts down its GPU compute (no GPU spend); queries return 400 until turn_on().
    Safe to call when the endpoint is missing (nothing to stop), already stopped, or mid-update (waits for the update first)."""
    try:
        s = status()
    except NotFound:
        print(f"Endpoint {ENDPOINT_NAME} does not exist; nothing to stop.")
        return {}
    if s.get("config_update") == "IN_PROGRESS":  # a stop is rejected during an update: let it finish first
        s = _wait(lambda s: s.get("config_update") != "IN_PROGRESS")
    if s.get("ready") != "READY":
        print(f"Endpoint already not serving: {s}")
        return s
    w.api_client.do("POST", f"{API}/config:stop")
    # Done = not READY and no update in flight. _wait raises on UPDATE_FAILED first.
    return _wait(lambda s: s.get("ready") != "READY" and s.get("config_update") == "NOT_UPDATING") if wait else status()


def turn_on(wait=True):
    """Start a stopped endpoint with its previous config and wait until it's READY."""
    w.api_client.do("POST", f"{API}/config:start")
    return _wait(lambda s: s.get("ready") == "READY" and s.get("config_update") == "NOT_UPDATING") if wait else status()


if ACTION == "turn_off":
    final_state = turn_off()
elif ACTION == "turn_on":
    final_state = turn_on()
else:
    final_state = status()

print(final_state)
