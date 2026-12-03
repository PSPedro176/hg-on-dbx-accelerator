# Databricks notebook source
# MAGIC %md
# MAGIC # Deploy NVIDIA Nemotron 3.5 Parse on Model Serving (vLLM, GPU)
# MAGIC
# MAGIC Serves [`nvidia/Nemotron-3.5-Parse`](https://huggingface.co/nvidia/Nemotron-3.5-Parse) as a Model Serving endpoint
# MAGIC that runs vLLM and answers OpenAI-compatible **chat** requests (`image_url` + task prompt).
# MAGIC Adapted from the Databricks *Custom LLM Serving* starter notebook **"Qwen3.5-4B (Standard v6)"**
# MAGIC ([docs](https://docs.databricks.com/aws/en/machine-learning/model-serving/serve-custom-llms#starter-notebooks)).
# MAGIC
# MAGIC **Steps:** check env → install pinned vLLM stack → download weights → run vLLM locally and parse a test page →
# MAGIC log + register to Unity Catalog → create/update the endpoint → query it.
# MAGIC
# MAGIC **Compute:** Serverless GPU (AI Runtime) with an **A10**, environment **Standard v6**.
# MAGIC
# MAGIC ### Design choices
# MAGIC | Choice | Why |
# MAGIC |---|---|
# MAGIC | **vLLM entrypoint + placeholder `ChatModel`** (custom LLM serving, `task=llm/v1/chat`) instead of the `transformers` flavor or a custom pyfunc `predict()` | The model is a **document-parsing VLM** (C-RADIOv4 vision encoder + 10-layer mBART decoder, `image-text-to-text`, `trust_remote_code`). It is not a `pipeline()`-compatible text LLM, so the `transformers` flavor doesn't fit. vLLM is a supported runtime on the model card, batches requests and exposes an OpenAI API, and `llm/v1/chat` covers vision-language models. |
# MAGIC | **Standard v6** (not AI v6) | The model needs `transformers>=5.14.1,<5.20` and vLLM `0.26` (from the model's own Dockerfile). Standard v6 lets us pin those versions. |
# MAGIC | **Install the model repo as a package** (`pip install --no-deps ./parse35`) | This registers the repo's `vllm_tied_patch` vLLM plugin (entry point `vllm.general_plugins`), which the model ships for vLLM 0.26. `env_pack` then packages it with the model. |
# MAGIC | **`GPU_MEDIUM` (1x A10G, 24 GB)** on AWS / `GPU_LARGE` (A100) on Azure. ⚠️ *Unverified sizing assumption, not yet run on Databricks.* | At 0.631B params the weights are ≈1.3 GB in BF16, and vLLM KV cache plus vision activations should fit in 24 GB. T4 (`GPU_SMALL`) lacks BF16, so A10G is the *expected* smallest suitable GPU. Confirm with `stage=verify` on an A10 before deploying. H100 is more than it needs and can't scale to zero. |
# MAGIC | No `--attention-config '{"flash_attn_version":3}'`, no DFlash2 speculator | FA3 only runs on Hopper GPUs, and we serve on A10G. DFlash2 is documented for vLLM builds with *native* Parse support, not for the plugin environment, so it's left out for simplicity. |
# MAGIC | Default prompt `</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>`, `temperature=0`, `top_k=1`, `repetition_penalty=1.1`, `skip_special_tokens=false` | These come from the model card. `skip_special_tokens=false` keeps the class/bbox tokens that postprocessing needs. Inputs are **RGB page images**, so render PDFs to PNG first. Sampling defaults are baked into the server with `--override-generation-config` because SQL `ai_query` can't pass `modelParameters` to custom endpoints. `skip_special_tokens` can only be sent per request. |
# MAGIC
# MAGIC > ⚠️ **Cost warning:** this notebook creates a **GPU** endpoint. You pay per GPU-instance hour whenever it has replicas running.
# MAGIC > The `scale_to_zero` widget defaults to `true`: an idle endpoint stops its replicas, the next request waits minutes
# MAGIC > for a cold start, and GPU capacity isn't guaranteed. With `false`, the GPU bills 24/7 until you stop or delete
# MAGIC > the endpoint (see `03_endpoint_on_off.py`). The Serverless GPU notebook compute also bills while attached.

# COMMAND ----------

dbutils.widgets.text("uc_catalog", "perdomo_demos_catalog", "1. Catalog")
dbutils.widgets.text("uc_schema", "oss_models", "2. Schema")
dbutils.widgets.text("uc_model", "nemotron_3_5_parse", "3. Model name")
dbutils.widgets.text("endpoint_name", "nemotron-3-5-parse", "4. Endpoint name")
dbutils.widgets.dropdown("scale_to_zero", "true", ["true", "false"], "5. Scale to zero")
dbutils.widgets.dropdown("stage", "deploy", ["deploy", "verify"], "6. Stage")

# COMMAND ----------

import ctypes, importlib.util, os

# Standard v6 reports a client.6.x runtime and has no torch preinstalled (the AI environment does).
runtime = os.environ.get("DATABRICKS_RUNTIME_VERSION", "")
if not runtime.startswith("client.6.") or importlib.util.find_spec("torch"):
    raise RuntimeError("Open the Environment panel and select Standard, version 6 (found %s)." % (runtime or "none"))
try:
    ctypes.CDLL("libcuda.so.1")
except OSError:
    raise RuntimeError("No GPU found. Attach Serverless GPU compute with an A10.") from None

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import AlreadyExists, DatabricksError, ResourceAlreadyExists

# Fail fast on UC permissions before the long install/download.
if dbutils.widgets.get("stage") == "deploy":
    catalog, schema, model = (dbutils.widgets.get(k).strip() for k in ("uc_catalog", "uc_schema", "uc_model"))
    try:
        WorkspaceClient().registered_models.create(catalog_name=catalog, schema_name=schema, name=model)
    except (AlreadyExists, ResourceAlreadyExists):
        pass
    except DatabricksError as error:
        raise RuntimeError(f"Cannot create model {catalog}.{schema}.{model}: {error}") from None

# COMMAND ----------

# MAGIC %md
# MAGIC Versions follow the model's `pyproject.toml` / `Dockerfile` (vLLM 0.26, transformers 5.14–5.19, huggingface-hub ≥1.24).
# MAGIC Custom LLM serving requires MLflow ≥3.12 and databricks-sdk ≥0.102.

# COMMAND ----------

# MAGIC %pip install -q vllm==0.26.0 "transformers>=5.14.1,<5.20" "huggingface-hub>=1.24.0,<2" timm==1.0.22 einops==0.8.1 accelerate==1.12.0 mlflow==3.13.0 "databricks-sdk>=0.102.0" beautifulsoup4==4.13.3 pymupdf
# MAGIC %pip install -q --force-reinstall --no-deps opencv-python-headless==4.12.0.88
# MAGIC %restart_python

# COMMAND ----------

from databricks.sdk.service.serving import ServingModelWorkloadType

MODEL_REPO_ID = "nvidia/Nemotron-3.5-Parse"
WORK_DIR = "/tmp/nemotron_parse"   # local disk: /Workspace rejects multi-GB files
MODEL_DIR = "parse35"              # weights folder; also the --model path inside the endpoint's artifacts folder
SERVED_MODEL_NAME = "nemotron-parse"
TASK_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"


def vllm_command(port):
    """Same command for the in-notebook test and the endpoint (flags adapted from the model's Dockerfile)."""
    return " ".join([
        "VLLM_USE_FLASHINFER_SAMPLER=0",  # FlashInfer's sampler fails on Serverless GPU (from the starter notebook)
        "python -u -m vllm.entrypoints.openai.api_server",
        f"--model {MODEL_DIR}",
        f"--served-model-name {SERVED_MODEL_NAME}",
        "--trust-remote-code",
        "--host 0.0.0.0",
        f"--port {port}",
        "--dtype bfloat16",
        "--gpu-memory-utilization 0.85",
        "--max-model-len 16384",
        "--max-num-seqs 64",
        "--no-enable-prefix-caching",
        "--limit-mm-per-prompt '{\"image\":1}'",
        f"--chat-template {MODEL_DIR}/chat_template.jinja",
        # Server-side sampling defaults (model card), used when a request (e.g. SQL ai_query) doesn't set them.
        "--override-generation-config '{\"temperature\":0,\"top_k\":1,\"repetition_penalty\":1.1,\"max_new_tokens\":8744}'",
    ])


SERVING_GPU = {"aws": ServingModelWorkloadType.GPU_MEDIUM, "azure": ServingModelWorkloadType.GPU_LARGE}
WORKLOAD_TYPE = SERVING_GPU[spark.conf.get("spark.databricks.cloudProvider").lower()]
UC_MODEL_NAME = ".".join(dbutils.widgets.get(k).strip() for k in ("uc_catalog", "uc_schema", "uc_model"))
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name").strip()
SCALE_TO_ZERO = dbutils.widgets.get("scale_to_zero") == "true"
STAGE = dbutils.widgets.get("stage")

# COMMAND ----------

import os, subprocess, sys
from huggingface_hub import snapshot_download

os.makedirs(WORK_DIR, exist_ok=True)
os.chdir(WORK_DIR)
# The model is public (not gated). Skip benchmark/reference data and images to keep the logged artifact small.
snapshot_download(MODEL_REPO_ID, local_dir=MODEL_DIR,
                  ignore_patterns=["reference/*", "assets/*", "tests/*", "dflash2/performance/*"])
# Install the repo itself (no deps: versions are pinned above) to register its vLLM plugin + postprocessing helpers.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"./{MODEL_DIR}"], check=True)

# COMMAND ----------

import base64
import pymupdf


def sample_page_png() -> bytes:
    """Render a one-page PDF (heading, paragraph, table) to an RGB PNG at 150 dpi, as the model card advises."""
    html = """<h1>Q3 Operations Report</h1>
    <p>Shipments grew 12% quarter over quarter, driven by the new Rotterdam hub. Returns fell to 1.8%.</p>
    <table border="1" cellpadding="4"><tr><th>Region</th><th>Orders</th><th>Revenue (EUR)</th></tr>
    <tr><td>North</td><td>1,240</td><td>310,500</td></tr><tr><td>South</td><td>980</td><td>244,100</td></tr>
    <tr><td>Total</td><td>2,220</td><td>554,600</td></tr></table>"""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_htmlbox(pymupdf.Rect(50, 50, page.rect.width - 50, page.rect.height - 50), html)
    return page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False).tobytes("png")


def parse_request(png: bytes, max_tokens: int = 8744) -> dict:
    """OpenAI chat request per the model card: text = task prompt only, plus one image."""
    return {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": TASK_PROMPT},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
        ]}],
        "temperature": 0, "max_tokens": max_tokens,
        "top_k": 1, "repetition_penalty": 1.1, "skip_special_tokens": False,  # vLLM extras from the model card
    }


PAGE_PNG = sample_page_png()

# COMMAND ----------

import signal, time
import requests

URL = "http://localhost:3080"  # notebooks allow ports 3000-3999; the endpoint itself uses 8080


def log_tail():
    return open("vllm.log").read()[-5000:]


def is_ready():
    try:
        return requests.get(URL + "/health", timeout=2).ok
    except requests.ConnectionError:
        return False


with open("vllm.log", "w") as log:
    server = subprocess.Popen(vllm_command(3080), shell=True, stdout=log, stderr=log, start_new_session=True)
try:
    deadline = time.time() + 30 * 60
    while not is_ready():
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}. Log tail:\n{log_tail()}")
        if time.time() > deadline:
            raise RuntimeError(f"vLLM did not start within 30 minutes. Log tail:\n{log_tail()}")
        time.sleep(5)
    # /invocations is the route Model Serving calls.
    reply = requests.post(URL + "/invocations", json=parse_request(PAGE_PNG), timeout=600)
    reply.raise_for_status()
    raw_output = reply.json()["choices"][0]["message"]["content"]
    print(raw_output[:2000])
finally:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)

# COMMAND ----------

# Optional: turn the raw class/bbox token stream into Markdown + blocks with the model's own helpers.
import io
from PIL import Image
from nemotron_parse import postprocess_document

document = postprocess_document(raw_output, image_size=Image.open(io.BytesIO(PAGE_PNG)).size)
print(document["markdown"])

if STAGE == "verify":
    dbutils.notebook.exit("verify passed")

# COMMAND ----------

import mlflow
from mlflow.pyfunc.model import ChatCompletionResponse, ChatModel


class Placeholder(ChatModel):
    """The endpoint runs the vLLM entrypoint and never calls predict; MLflow still needs a model class."""
    def predict(self, context, messages, params):
        return ChatCompletionResponse.from_dict({"choices": []})


mlflow.set_registry_uri("databricks-uc")
model_info = mlflow.pyfunc.log_model(
    name=SERVED_MODEL_NAME,
    python_model=Placeholder(),
    artifacts={"model_dir": MODEL_DIR},
    metadata={"task": "llm/v1/chat", "entrypoint": vllm_command(8080)},
)
# env_pack ships this notebook's environment (incl. the vLLM plugin) so the endpoint doesn't rebuild it.
version = mlflow.register_model(model_info.model_uri, UC_MODEL_NAME, env_pack="databricks_model_serving").version
print(UC_MODEL_NAME, "version", version)

# COMMAND ----------

from datetime import timedelta
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

w = WorkspaceClient()
served_entities = [ServedEntityInput(
    entity_name=UC_MODEL_NAME,
    entity_version=str(version),
    workload_type=WORKLOAD_TYPE,
    workload_size="Small",
    scale_to_zero_enabled=SCALE_TO_ZERO,
)]
print(f"Follow progress at {w.config.host}/ml/endpoints/{ENDPOINT_NAME}")
if ENDPOINT_NAME in [e.name for e in w.serving_endpoints.list()]:
    w.serving_endpoints.update_config_and_wait(name=ENDPOINT_NAME, served_entities=served_entities,
                                               timeout=timedelta(minutes=45))
else:
    w.serving_endpoints.create_and_wait(name=ENDPOINT_NAME,
                                        config=EndpointCoreConfigInput(name=ENDPOINT_NAME, served_entities=served_entities),
                                        timeout=timedelta(minutes=45))

# COMMAND ----------

# A new endpoint can need a few minutes after READY before it accepts requests.
deadline = time.time() + 10 * 60
while True:
    try:
        reply = w.api_client.do("POST", f"/serving-endpoints/{ENDPOINT_NAME}/invocations",
                                body=parse_request(PAGE_PNG))
        break
    except DatabricksError:
        if time.time() > deadline:
            raise
        time.sleep(15)
print(reply["choices"][0]["message"]["content"][:2000])

# COMMAND ----------

# MAGIC %md
# MAGIC Next: `02_query_endpoint.py` (SQL `ai_query`, REST, MLflow deployments) and `03_endpoint_on_off.py` (stop/start to avoid spend).
