# hg-on-dbx-accelerator

Databricks Asset Bundle that takes a list of Hugging Face models, registers each in Unity Catalog
(`<catalog>.<schema>.<model_name>`, MLflow `transformers` flavor) and serves each on a Model
Serving endpoint sized for the model.

```
databricks.yml              bundle, variables, dev target
resources/onboard_job.yml   the onboarding job (AI Runtime notebook job)
src/onboard_models.py       thin notebook wrapper: %pip install + widgets -> hf_onboard.job.run
src/hf_onboard/job.py       per-model loop
src/hf_onboard/onboard.py   task check, HF download -> MLflow/UC register, PT check, endpoint create/update + wait
src/hf_onboard/sizing.py    model size -> serving compute (pure function)
tests/                      unit tests
```

## Usage

```bash
databricks bundle validate -t dev
databricks bundle deploy -t dev
databricks bundle run onboard_models -t dev
```

The `dev` target uses CLI profile `perdomo-demos`
(`https://fevm-perdomo-demos-workspace.cloud.databricks.com`). To create it:
`databricks auth login --host https://fevm-perdomo-demos-workspace.cloud.databricks.com --profile perdomo-demos`.

### Choosing models

`models` is a JSON list. Each item needs `hf_repo_id`; everything else is optional:

| key | meaning |
|---|---|
| `name` | UC model name (default: sanitised repo id, `org/My-Model` -> `org_my_model`) |
| `endpoint_name` | serving endpoint name (default: `name` with `_` -> `-`) |
| `task` | one of `text-generation`, `text-classification`, `feature-extraction`, `llm/v1/chat`, `llm/v1/completions` (default: the repo's `pipeline_tag`; anything else is rejected before download, because UC needs a signature and each task has an input example; Transformers 5.x in `databricks_ai_v6` has no `text2text-generation`/`summarization` pipelines) |
| `workload_type`, `workload_size` | setting either one forces ordinary (non-PT) serving; `workload_type` is required for multi-GPU |
| `provisioned_throughput` | `false` to skip provisioned throughput even if the model is eligible |
| `scale_to_zero` | default `true` |

Set the list at deploy time (env var; `--var` CSV-parses its value and breaks on JSON) or per run:

```bash
BUNDLE_VAR_models='[{"hf_repo_id":"sshleifer/tiny-gpt2"},{"hf_repo_id":"meta-llama/Llama-3.1-8B-Instruct","task":"llm/v1/chat"}]' \
  databricks bundle deploy -t dev
# per run: `bundle run --params` also splits on commas, so it only works for comma-free JSON
databricks bundle run onboard_models -t dev \
  --params 'models=[{"hf_repo_id":"distilbert/distilbert-base-uncased-finetuned-sst-2-english"}]'
# any JSON, per run:
JOB_ID=$(databricks bundle summary -t dev -o json | jq -r .resources.jobs.onboard_models.id)
databricks jobs run-now --json "$(jq -n --argjson id "$JOB_ID" \
  --arg models '[{"hf_repo_id":"sshleifer/tiny-gpt2","name":"tiny_gpt2"}]' '{job_id: $id, job_parameters: {models: $models}}')"
```

`models` is a JSON string, not a complex variable: DAB can't interpolate complex values into job
parameters ("cannot interpolate non-primitive value of type sequence into string").

Other variables: `catalog` (default `perdomo_demos_workspace_catalog`), `schema` (default `sandbox`),
`accelerator` (default `GPU_1xH100`), `hf_token_secret` (`<scope>/<key>` of a secret holding an HF token, for gated models).

## Compute

The job is an **AI Runtime** (serverless GPU) notebook job, as documented in
[Schedule notebook jobs on AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/notebook-jobs):
`notebook_task` + `compute.hardware_accelerator` (default `GPU_1xH100`, the middle tier between
`GPU_1xA10` and `GPU_8xH100`) + `environment_key` pointing to `base_environment: databricks_ai_v6`
(the Databricks AI environment, with PyTorch and Transformers). Extra libraries are `%pip`-installed in the notebook,
because scheduled AI Runtime jobs don't take dependencies from the job environment.

**Preview required:** a workspace admin must enable **Serverless workspace base environment support
in Jobs**. Running jobs on the Databricks AI base environment is in Beta.

## Serving sizing

`hf_onboard.sizing.serving_config` sizes from the loaded model's weight bytes (parameter count x actual dtype size).
Weights must fit in about 2/3 of the device memory. Auto-selection only picks single-device tiers,
because MLflow serving loads the model on one device:

| weight bytes | workload_type | hardware (AWS) |
|---|---|---|
| <= 1 GB | `CPU` | CPU |
| <= 10 GB | `GPU_SMALL` | 1x T4, 16 GB |
| <= 16 GB | `GPU_MEDIUM` | 1x A10G, 24 GB |
| larger | error: set `workload_type` (`MULTIGPU_MEDIUM` or `GPU_XLARGE_8`); the endpoint then gets `MLFLOW_HUGGINGFACE_USE_DEVICE_MAP=true` and `MLFLOW_HUGGINGFACE_DEVICE_MAP_STRATEGY=auto` so the model shards across GPUs | |

`workload_type` must be a value the Databricks SDK knows (`GPU_MEDIUM_8` is rejected).

If `get-model-optimization-info` reports the registered version as optimizable (supported LLM families),
the endpoint uses **provisioned throughput** instead:
- `model_unit_chunk_size` -> `provisioned_model_units`, via the provisioned-throughput create/update API.
- `throughput_chunk_size` only -> 0 to 1 chunk of `min/max_provisioned_throughput`, with scale to zero.

Only "not found / bad request" counts as "not eligible". Auth and transient errors fail the model.

Deployment uses the SDK waiters:
1. Wait for any in-progress config update.
2. Create or update the endpoint.
3. Wait until the requested version is READY.

Permission errors, failed updates and timeouts are reported per model, and the job fails at the end if any model failed.

## Tests

```bash
uv run --no-project --with pytest --with databricks-sdk -- python -m pytest
```
