# template-notebook: Nemotron 3.5 Parse on Databricks Model Serving

These notebooks deploy [`nvidia/Nemotron-3.5-Parse`](https://huggingface.co/nvidia/Nemotron-3.5-Parse) to a GPU endpoint, query it, and stop or start it. Nemotron 3.5 Parse is a public (not gated) document-parsing VLM with 0.631B params and an OpenMDW-1.1 license. The notebooks are Databricks **source-format** `.py` files, so import them into a workspace as notebooks. They're adapted from the
[Custom LLM Serving starter notebooks](https://docs.databricks.com/aws/en/machine-learning/model-serving/serve-custom-llms#starter-notebooks), mostly from *Qwen3.5-4B (Standard v6)*.

| Notebook | What it does | Compute |
|---|---|---|
| `01_deploy_nemotron_parse.py` | Installs a pinned vLLM 0.26 stack and the model's vLLM plugin, downloads the weights, runs vLLM locally on a rendered PDF page, logs the model to UC (`<catalog>.<schema>.nemotron_3_5_parse`) as a custom LLM (`task=llm/v1/chat`, vLLM entrypoint, `env_pack`), then creates or updates the endpoint. Use the `stage=verify` widget to stop before registering. | **Serverless GPU (AI Runtime), A10, environment Standard v6** |
| `02_query_endpoint.py` | Stores a sample PDF and PNG in a UC Volume and queries the endpoint with SQL `ai_query` (`%sql` with `files => content`, and `spark.sql` with an explicit request struct plus `returnType`), REST (`requests`), and the MLflow deployments client. Optionally postprocesses the output to Markdown. | Any notebook compute (CPU OK; DBR 15.4+ or serverless for `ai_query`) |
| `03_endpoint_on_off.py` | `status()`, `turn_off()` and `turn_on()` through the endpoint `config:stop` and `config:start` REST routes. | Any |

## Prerequisites
- The workspace has **AI Runtime / Serverless GPU** and the **Custom LLM Serving** preview turned on (AWS/Azure US regions; GCP isn't supported).
- You can create models in `perdomo_demos_catalog.oss_models` (default widgets) and create a Volume there for `02`.
- The notebook can reach `huggingface.co` to download weights. No HF token is needed because the model is not gated.
- MLflow ≥ 3.12 and databricks-sdk ≥ 0.102 (`01` installs both). You have to log the model from a GPU AI Runtime notebook, because a CPU log packs CPU wheels.

## Cost caveats
- The endpoint runs on a **GPU** (`GPU_MEDIUM`, 1x A10G on AWS; `GPU_LARGE`, A100 on Azure) and bills per instance-hour while replicas run. A10G is an unverified sizing assumption until the notebook has run on Databricks.
- `01` defaults to `scale_to_zero=true`. Idle replicas stop, but any request wakes them and billing resumes. Cold starts take minutes and capacity isn't guaranteed. H100 (`GPU_XLARGE`) can't scale to zero.
- For a real off switch, run `turn_off()` in `03`. A stopped endpoint costs no GPU spend and keeps its config, permissions and URL. Delete the endpoint when you no longer need it.
- The Serverless GPU notebook in `01` also bills while attached, so detach it when you're done.

## Model notes
- **Input:** one RGB page image (≤ 1664×2048 recommended) plus a control-token prompt, by default
  `</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>`. Render PDFs to PNG first (150 dpi).
- **Output:** text with class and bbox tokens. Send `skip_special_tokens=false` to keep them, and convert with `nemotron_parse.postprocess_document`.
- The model needs `trust_remote_code`. Its versions come from the model's `pyproject.toml`/`Dockerfile`: `transformers>=5.14.1,<5.20` and vLLM 0.26, which is why `01` uses Standard v6 instead of AI v6.
