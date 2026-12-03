# Databricks notebook source
# MAGIC %md
# MAGIC # Query the Nemotron 3.5 Parse endpoint
# MAGIC
# MAGIC The endpoint from `01_deploy_nemotron_parse.py` exposes an OpenAI-compatible **chat** API (`llm/v1/chat`).
# MAGIC Nemotron Parse takes **one RGB page image** and a **control-token task prompt**, and returns text with
# MAGIC class/bbox tokens. PDFs have to be rendered to page images first. This notebook:
# MAGIC 1. Renders a sample PDF page to PNG and stores both in a UC Volume.
# MAGIC 2. Queries the endpoint from **SQL** with `ai_query`: a `%sql` cell and `spark.sql`.
# MAGIC 3. Queries it from **Python**: REST with `requests`, and the MLflow deployments client.
# MAGIC
# MAGIC **Compute:** any cluster or serverless notebook, CPU is enough. `ai_query` needs DBR 15.4+ or serverless.
# MAGIC If the endpoint uses scale-to-zero, the first request after an idle period can take minutes.

# COMMAND ----------

# MAGIC %md
# MAGIC `pymupdf` renders the sample page. `mlflow` provides the deployments client. `huggingface-hub`, `Pillow`, `numpy`,
# MAGIC `beautifulsoup4` and `httpx` are only needed for the optional postprocessing cell at the end; the model card lists them as
# MAGIC the helpers' dependencies.

# COMMAND ----------

# MAGIC %pip install -q pymupdf "mlflow>=3.12,<4" "huggingface-hub>=1.24.0,<2" "Pillow>=12.2.0,<13" numpy beautifulsoup4==4.13.3 httpx
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("uc_catalog", "perdomo_demos_catalog", "1. Catalog")
dbutils.widgets.text("uc_schema", "oss_models", "2. Schema")
dbutils.widgets.text("volume", "sample_docs", "3. Volume")
dbutils.widgets.text("endpoint_name", "nemotron-3-5-parse", "4. Endpoint name")

CATALOG, SCHEMA, VOLUME, ENDPOINT_NAME = (dbutils.widgets.get(k).strip() for k in ("uc_catalog", "uc_schema", "volume", "endpoint_name"))
VOLUME_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
TASK_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
dbutils.widgets.text("page_path", f"{VOLUME_DIR}/sample_page.png", "5. Page image path")

# COMMAND ----------

import pymupdf

# Build a small realistic PDF, then render page 1 to RGB PNG at 150 dpi (the model card's PDF recipe).
html = """<h1>Q3 Operations Report</h1>
<p>Shipments grew 12% quarter over quarter, driven by the new Rotterdam hub. Returns fell to 1.8%.</p>
<table border="1" cellpadding="4"><tr><th>Region</th><th>Orders</th><th>Revenue (EUR)</th></tr>
<tr><td>North</td><td>1,240</td><td>310,500</td></tr><tr><td>South</td><td>980</td><td>244,100</td></tr>
<tr><td>Total</td><td>2,220</td><td>554,600</td></tr></table>"""
pdf = pymupdf.open()
page = pdf.new_page()
page.insert_htmlbox(pymupdf.Rect(50, 50, page.rect.width - 50, page.rect.height - 50), html)
PAGE_PNG = page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False).tobytes("png")

spark.sql(f"CREATE VOLUME IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`.`{VOLUME}`")
pdf.save(f"{VOLUME_DIR}/sample_report.pdf")
with open(f"{VOLUME_DIR}/sample_page.png", "wb") as f:
    f.write(PAGE_PNG)

# COMMAND ----------

# MAGIC %md
# MAGIC ## (a) SQL `ai_query`
# MAGIC **Option 1: `files => content`.** This is the documented multimodal form: the PNG bytes come from `read_files(... binaryFile)`
# MAGIC and the request string is the task prompt. Databricks currently rejects this form for a custom endpoint unless the endpoint
# MAGIC advertises the `image_input` capability. The custom LLM endpoint created by `01` does not advertise that capability, so the
# MAGIC query raises an analysis error before `failOnError => false` can apply. The cell catches and prints that expected limitation
# MAGIC so the remaining working paths still run.
# MAGIC `modelParameters` is not passed here because it only applies to Foundation Model and external endpoints, not custom ones.
# MAGIC Sampling defaults (`temperature=0`, `top_k=1`, `repetition_penalty=1.1`, `max_tokens=8744`) are baked into the server
# MAGIC with `--override-generation-config` in `01`. `skip_special_tokens` can't be set server-side. The tested model keeps its
# MAGIC class/bbox markers with either boolean value, but option 2 and REST demonstrate that the request field reaches vLLM.

# COMMAND ----------

from pyspark.errors import AnalysisException

files_query = """
SELECT path,
       ai_query(:endpoint,
                :prompt,
                files => content,
                failOnError => false) AS out
FROM read_files(:path, format => 'binaryFile')
"""
try:
    display(spark.sql(files_query, args={
        "endpoint": ENDPOINT_NAME,
        "prompt": TASK_PROMPT,
        "path": dbutils.widgets.get("page_path"),
    }))
except AnalysisException as error:
    if "image_input" not in str(error):
        raise
    print("Option 1 unsupported for this custom endpoint: endpoint does not advertise image_input capability.")

# COMMAND ----------

# MAGIC %md
# MAGIC **Option 2: explicit OpenAI request struct, via `spark.sql`.** This builds the same JSON body as the REST call,
# MAGIC with a base64 data URL and the vLLM extras such as `skip_special_tokens`, and it works for a whole table of pages.
# MAGIC Both content parts share one struct type because Spark arrays must be homogeneous, so the unused field is `NULL`.
# MAGIC With `failOnError => false`, the current runtime returns `STRUCT<result: STRING, errorMessage: STRING>`; parse the successful
# MAGIC JSON string with `from_json` instead of trying to dereference `out.result` directly.

# COMMAND ----------

query = """
SELECT path,
  ai_query(
    :endpoint,
    named_struct(
      'messages', array(named_struct('role', 'user', 'content', array(
        named_struct('type', 'text', 'text', :prompt, 'image_url', CAST(NULL AS STRUCT<url: STRING>)),
        named_struct('type', 'image_url', 'text', CAST(NULL AS STRING),
                     'image_url', named_struct('url', concat('data:image/png;base64,', base64(content))))))),
      'temperature', 0.0, 'max_tokens', 8744, 'top_k', 1, 'repetition_penalty', 1.1, 'skip_special_tokens', false),
    returnType => 'STRUCT<choices: ARRAY<STRUCT<message: STRUCT<content: STRING>>>>',
    failOnError => false
  ) AS out
FROM read_files(:path, format => 'binaryFile')
"""
df = spark.sql(query, args={"endpoint": ENDPOINT_NAME, "prompt": TASK_PROMPT, "path": dbutils.widgets.get("page_path")})
response_type = "STRUCT<choices: ARRAY<STRUCT<message: STRUCT<content: STRING>>>>"
display(df.selectExpr(
    "path",
    f"from_json(out.result, '{response_type}').choices[0].message.content AS parsed",
    "out.errorMessage",
))

# COMMAND ----------

# MAGIC %md
# MAGIC ## (b) Python: REST API
# MAGIC The workspace host and token come from the notebook context. Outside a notebook, use `WorkspaceClient()` or a service principal instead.

# COMMAND ----------

import base64, requests

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
HOST, TOKEN = ctx.apiUrl().get(), ctx.apiToken().get()

payload = {
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": TASK_PROMPT},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(PAGE_PNG).decode()}},
    ]}],
    "temperature": 0, "max_tokens": 8744,
    "top_k": 1, "repetition_penalty": 1.1, "skip_special_tokens": False,  # vLLM extras from the model card
}
resp = requests.post(f"{HOST}/serving-endpoints/{ENDPOINT_NAME}/invocations",
                     headers={"Authorization": f"Bearer {TOKEN}"}, json=payload, timeout=600)
resp.raise_for_status()
raw_output = resp.json()["choices"][0]["message"]["content"]
print(raw_output[:3000])

# COMMAND ----------

# MAGIC %md
# MAGIC ### (b2) MLflow deployments client (same payload)

# COMMAND ----------

from mlflow.deployments import get_deploy_client

out = get_deploy_client("databricks").predict(endpoint=ENDPOINT_NAME, inputs=payload)
print(out["choices"][0]["message"]["content"][:1000])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Optional: postprocess the raw output into Markdown and blocks
# MAGIC This uses the helpers shipped in the model repo (`nemotron_parse.postprocess_document`) and downloads only the helper source.
# MAGIC It needs the packages from the `%pip` cell at the top and outbound access to `huggingface.co`.

# COMMAND ----------

import io, sys
from PIL import Image
from huggingface_hub import snapshot_download

helpers = snapshot_download("nvidia/Nemotron-3.5-Parse", local_dir="/tmp/parse35_helpers",
                            allow_patterns=["postprocessing.py", "latex2html.py", "nemotron_parse/**"])
sys.path.insert(0, helpers)
from nemotron_parse import postprocess_document

document = postprocess_document(raw_output, image_size=Image.open(io.BytesIO(PAGE_PNG)).size)
print(document["markdown"])
