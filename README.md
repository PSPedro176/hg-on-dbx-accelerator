# hg-on-dbx-accelerator

Databricks Asset Bundle that takes a list of Hugging Face models, registers each in Unity Catalog
(`<catalog>.<schema>.<model_name>`, MLflow `transformers` flavor) and serves each on a Model
Serving endpoint sized for the model.

```
databricks.yml              bundle, variables, dev target
resources/onboard_job.yml   the onboarding job (AI Runtime / serverless GPU)
src/onboard_models.py       job entry point
src/hf_onboard/onboard.py   HF download -> MLflow/UC register -> endpoint create/update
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
| `task` | HF pipeline task (default: the repo's `pipeline_tag`), or `llm/v1/chat` / `llm/v1/completions` for LLMs |
| `workload_type`, `workload_size` | force serving compute instead of auto-sizing |
| `provisioned_throughput` | `false` to skip provisioned throughput even if the model is eligible |
| `scale_to_zero` | default `true` |

Set the list at deploy time or per run:

```bash
databricks bundle deploy -t dev --var='models=[{"hf_repo_id":"sshleifer/tiny-gpt2"},{"hf_repo_id":"meta-llama/Llama-3.1-8B-Instruct","task":"llm/v1/chat"}]'
databricks bundle run onboard_models -t dev --params 'models=[{"hf_repo_id":"distilbert/distilbert-base-uncased-finetuned-sst-2-english"}]'
```

`models` is a JSON string, not a complex variable: DAB can't interpolate complex values into job
parameters ("cannot interpolate non-primitive value of type sequence into string").

Other variables: `catalog` (default `perdomo_demos_workspace_catalog`), `schema` (default `sandbox`),
`accelerator` (default `GPU_1xH100`), `hf_token_secret` (`<scope>/<key>` of a secret holding an HF token, for gated models).

## Compute

The job runs on **AI Runtime** (serverless GPU). The task sets `compute.hardware_accelerator`
(default `GPU_1xH100`, the middle tier between `GPU_1xA10` and `GPU_8xH100`) and uses the
Databricks AI base environment (`base_environment: databricks_ai_v6`, which ships PyTorch and
Transformers), as documented in
[Set up your AI Runtime environment](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/develop-workloads/environment).

## Serving sizing

`hf_onboard.sizing.serving_config` uses the parameter count (from safetensors metadata, else
weight bytes / 2). It assumes fp16 weights, which should fit in about 2/3 of GPU memory:

| params | workload_type | hardware (AWS) |
|---|---|---|
| ≤ 0.5B | `CPU` | CPU |
| ≤ 4B | `GPU_SMALL` | 1x T4, 16 GB |
| ≤ 8B | `GPU_MEDIUM` | 1x A10G, 24 GB |
| ≤ 30B | `MULTIGPU_MEDIUM` | 4x A10G, 96 GB |
| ≤ 70B | `GPU_MEDIUM_8` | 8x A10G, 192 GB |
| larger | error unless provisioned throughput / override | |

If Databricks reports the registered version as optimizable
(`get-model-optimization-info`, for supported LLM families), the endpoint uses **provisioned
throughput**: 0 to 1 throughput chunk, scale to zero. Endpoints default to `workload_size: Small`
and scale to zero.

## Tests

```bash
uv run --no-project --with pytest -- python -m pytest
```
