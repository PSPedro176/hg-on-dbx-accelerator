# template-notebook: Nemotron 3.5 Parse on Databricks Model Serving

These notebooks deploy [`nvidia/Nemotron-3.5-Parse`](https://huggingface.co/nvidia/Nemotron-3.5-Parse) to a GPU endpoint, query it, and stop or start it. Nemotron 3.5 Parse is a public (not gated) document-parsing VLM with 0.631B params and an OpenMDW-1.1 license. The notebooks are Databricks **source-format** `.py` files, so import them into a workspace as notebooks. They're adapted from the
[Custom LLM Serving starter notebooks](https://docs.databricks.com/aws/en/machine-learning/model-serving/serve-custom-llms#starter-notebooks), mostly from *Qwen3.5-4B (Standard v6)*.

| Notebook | What it does | Compute |
|---|---|---|
| `01_deploy_nemotron_parse.py` | Installs a pinned vLLM 0.26 stack and the model's vLLM plugin, downloads the weights, runs vLLM locally on a rendered PDF page, logs the model to UC (`<catalog>.<schema>.nemotron_3_5_parse`) as a custom LLM (`task=llm/v1/chat`, vLLM entrypoint, `env_pack`), then creates or updates the endpoint. Use the `stage=verify` widget to stop before registering. | **Serverless GPU (AI Runtime), A10, environment Standard v6** |
| `02_query_endpoint.py` | Stores a sample PDF and PNG in a UC Volume and queries the endpoint with SQL `ai_query` (`files => content`, which reports the custom-endpoint capability limitation without aborting, and a text-only `spark.sql` smoke test that asserts `ai_query` reaches the endpoint), REST (`requests`), the Databricks SDK (`w.api_client.do`), and the MLflow deployments client. Optionally postprocesses the output to Markdown. | Any notebook compute (CPU OK; DBR 15.4+ or serverless for `ai_query`) |
| `03_endpoint_on_off.py` | Runs `status()`, `turn_off()` or `turn_on()` from the `action` widget through the endpoint `config:stop` and `config:start` REST routes. | Any |

## Getting started

`catalog` and `schema` are **required** variables (no defaults): you must supply them at deploy time. Use e.g.
`my_catalog` / `my_schema` as placeholders for your own; the schema must already exist.

**1. Authenticate (selecting the workspace)**
```bash
databricks auth login --host <workspace-url> --profile <profile>
databricks current-user me --profile <profile>        # check: prints your user
```

**2. Deploy, filling the variables**
```bash
cd template-notebook
databricks bundle validate --strict -t dev --profile <profile> --var catalog=<catalog> --var schema=<schema>
databricks bundle deploy -t dev --profile <profile> --var catalog=<catalog> --var schema=<schema> --var endpoint_name=<endpoint-name>
```
`endpoint_name` (default `nemotron-3-5-parse`) is optional; other variables (`model_name`, `volume`, ...) also have defaults and can be
overridden with `--var`. Alternatives to `--var`: export `BUNDLE_VAR_catalog=<catalog>` and `BUNDLE_VAR_schema=<schema>`, or add a
`variables:` block (`catalog: ...`, `schema: ...`) under the `dev` target in `databricks.yml`. Without them, validate/deploy fail with
"no value assigned to required variable".

**3. Start the job**
```bash
databricks bundle run nemotron_parse_workflow -t dev --profile <profile> --var catalog=<catalog> --var schema=<schema>
```
Override a job parameter for one run with `--params`, e.g. `--params action=turn_on`. The final action defaults to `turn_off`.

**What to expect.** The bundle creates one Lakeflow Job with three sequential tasks: deploy/update the model and endpoint on a
`GPU_1xA10` AI Runtime notebook, query it on serverless CPU, then stop it on serverless CPU. A successful run leaves the endpoint
paused and not consuming GPU compute. **The first attempt of task `02` is expected to fail** (endpoint not ready yet) and is retried
automatically; see below.

Notebook `01` only *requests* the endpoint and ends, so the GPU task is not billed while the endpoint provisions. The endpoint
often needs more than 10 minutes, so **the first attempt of task `02` is expected to fail fast** ("endpoint is not ready") and is
retried automatically (`max_retries: 2`, 15 minutes apart). Task `03` then stops the endpoint.

`stage=verify` (local vLLM check only, no registration) is meant for interactive notebook runs; don't set it on the job
(it still runs the following tasks against the existing endpoint). Re-running `01` while the endpoint is mid-update can be
rejected by Model Serving; wait until `config_update` is `NOT_UPDATING`. Task `03` runs even if `02` fails after all retries
(`run_if: ALL_DONE`), so the endpoint is stopped either way; it also tolerates a missing, stopped or mid-update endpoint.

Use `action=turn_off` again after testing. Do not run `bundle destroy` if you want to retain the endpoint and
registered model.

## Cost
See [COST.md](COST.md) for GPU endpoint cost, scale-to-zero vs stop, and AI Runtime billing. Official pricing:
[Model Serving](https://www.databricks.com/product/pricing/model-serving) and
[AI Runtime / serverless GPU](https://www.databricks.com/product/pricing/ai-runtime). A running GPU endpoint bills until it is
stopped (`03`) or, with scale-to-zero, idle for 30 minutes; AI Runtime bills only while the `01` notebook runs.

## Prerequisites
- The workspace has **AI Runtime / Serverless GPU** and the **Custom LLM Serving** preview turned on (AWS/Azure US regions; GCP isn't supported).
- You can create models in the bundle variables `catalog`/`schema` (required; pass `--var catalog=... --var schema=...`) and create a Volume there for `02`.
- The notebook can reach `huggingface.co` to download weights. No HF token is needed because the model is not gated.
- MLflow ≥ 3.12 and databricks-sdk ≥ 0.102 (`01` installs both). You have to log the model from a GPU AI Runtime notebook, because a CPU log packs CPU wheels.

## Cost caveats
- The endpoint runs on a **GPU** (`GPU_MEDIUM`, 1x A10G on AWS; `GPU_LARGE`, A100 on Azure) and bills per instance-hour while replicas run. The A10G / `GPU_MEDIUM` path was verified end to end on AWS with the sample page.
- `01` defaults to `scale_to_zero=true`. Idle replicas stop, but any request wakes them and billing resumes. Cold starts take minutes and capacity isn't guaranteed. H100 (`GPU_XLARGE`) can't scale to zero.
- For a real off switch, run `turn_off()` in `03`. A stopped endpoint costs no GPU spend and keeps its config, permissions and URL. Delete the endpoint when you no longer need it.
- The Serverless GPU notebook in `01` also bills while attached, so detach it when you're done.

## Model notes
- **Input:** one RGB page image (≤ 1664×2048 recommended) plus a control-token prompt, by default
  `</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>`. Render PDFs to PNG first (150 dpi).
- **Output:** text with class and bbox tokens, convertible with `nemotron_parse.postprocess_document`. The tested endpoint retained these markers with either `skip_special_tokens` value.
- The model needs `trust_remote_code`. Its versions come from the model's `pyproject.toml`/`Dockerfile`: `transformers>=5.14.1,<5.20` and vLLM 0.26, which is why `01` uses Standard v6 instead of AI v6.
- SQL `ai_query(files => content)` requires an endpoint that advertises the `image_input` capability. This custom LLM endpoint does not, and SQL cannot send an image otherwise: a custom endpoint accepts only a STRING request (sent as message text, so a base64 JSON body overflows the 16K context; struct requests are rejected). Use REST or MLflow for image parsing; option 2 is a text-only smoke test.
- With `ai_query(..., failOnError => false)`, the tested runtime returns `STRUCT<result: STRING, errorMessage: STRING>` for this custom endpoint. Option 2 asserts `errorMessage IS NULL` and a non-empty `result`.
- The OpenAI-compatible request limit is `max_tokens`. Request-level `max_new_tokens` is ignored by vLLM's chat schema; the `max_new_tokens` value in `--override-generation-config` remains the server-side default when `max_tokens` is omitted.
- `top_k`, `repetition_penalty` and `skip_special_tokens` reach vLLM (invalid types/values are rejected by the server). For this model, the bbox/class markers remain in the output with either `skip_special_tokens=true` or `false`, so they are not removed as tokenizer special tokens.
