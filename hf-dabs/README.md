# Hugging Face → Unity Catalog → Model Serving (DABs)

Give the bundle a **list of Hugging Face model ids**; it imports each into Unity Catalog and serves it on a
Databricks Model Serving endpoint. Everything is declarative except logging a model *version* from the job.

| Piece | How |
|---|---|
| UC model (`<catalog>.<schema>.<name>`) | `registered_models` resource (generated per list item) |
| Endpoint `hf-<name>` | `model_serving_endpoints` resource (generated per list item) |
| Model version | Lakeflow job `import_hf_models` on AI Runtime (GPU) → `mlflow.transformers.log_model(registered_model_name=...)` |

## Layout
```
databricks.yml        variables (models list, catalog, schema, HF secret) + target dev
resources/__init__.py Python resources (pydabs): loops over the list -> models, endpoints, job
src/import_models.py  the job notebook (download HF model, log version to UC)
requirements-bundle.txt  databricks-bundles (pydabs), needs CLI >= 0.275
COST.md               24/7 cost of each endpoint size
```

## Configure the list
Edit `variables.models.default` in `databricks.yml` (or override with a target / `--var`). Per item:

| Field | Meaning |
|---|---|
| `repo` | HF repo id, e.g. `Qwen/Qwen2.5-0.5B-Instruct` |
| `name` | short name → UC model name and endpoint `hf-<name>` (letters, digits, `_`) |
| `task` | transformers pipeline task (`text-generation`, `feature-extraction`, ...) |
| `mlflow_task` | optional MLflow task, e.g. `llm/v1/chat` (gives a chat-compatible endpoint + signature) |
| `revision` | optional HF commit/tag to pin |
| `workload_type`, `workload_size`, `scale_to_zero` | endpoint sizing (guide below) |
| `version` | UC model version to serve. **Empty = no endpoint yet** (see deploy order) |

### Sizing guide (AWS; weights in fp16 ≈ 2 GB per 1B params, + ~30% headroom for KV cache)
| Model size | `workload_type` | GPU | GPU mem |
|---|---|---|---|
| ≤ ~3B params (or embeddings) | `GPU_SMALL` | 1×T4 | 16 GB |
| ~3–8B | `GPU_MEDIUM` | 1×A10G | 24 GB |
| ~8–30B (fp16, tensor-parallel) | `MULTIGPU_MEDIUM` | 4×A10G | 96 GB |
| ~30–70B | `GPU_MEDIUM_8` | 8×A10G | 192 GB |

`workload_size`: `Small` = 4 concurrent requests per replica (GPU replicas = concurrency / 4); use `Medium`/`Large` for more.
`scale_to_zero: true` stops billing after 30 min idle (first request then has a cold start, minutes for big models).
`GPU_LARGE` (1×L40 48 GB) is also valid but Beta and limited to some AWS regions (see docs); `GPU_XLARGE*` are not in the AWS docs table — not used here.
Table source: docs.databricks.com/aws/en/machine-learning/model-serving/create-manage-serving-endpoints.

## Why the deploy has two passes (chicken-and-egg)
An endpoint needs an existing model *version*, DABs cannot loop, and the version only exists after the job ran. So:
Python resources generate one model (+ one endpoint **once `version` is set**) per list item, and the job output tells you the versions.

## Deploy order
Prereqs: Databricks CLI ≥ 0.275, `uv`/`python3`, a catalog+schema you can create models in
(this bundle does not create the schema). Always pass your chosen profile.
```bash
cd hf-dabs
python3 -m venv .venv && .venv/bin/pip install -r requirements-bundle.txt     # pydabs
databricks bundle validate -t dev --profile <PROFILE>
databricks bundle deploy   -t dev --profile <PROFILE>   # 1) creates UC models + the job (no endpoints: versions empty)
databricks bundle run import_hf_models -t dev --profile <PROFILE>   # 2) downloads HF models, logs versions; prints {"name": "version"}
# 3) put the printed versions in `version:` for each item of the models list, then:
databricks bundle deploy   -t dev --profile <PROFILE>   # 4) creates/updates the serving endpoints
```
To roll a new model version: re-run step 2, update `version`, re-run step 4 (zero-downtime update).
Adding a model = add an item, repeat steps 1-4.

## Compute: "AI Runtime Medium"
Current docs (docs.databricks.com/aws/en/machine-learning/ai-runtime/…) have **no "Medium" size**; AI Runtime (serverless GPU)
is selected per task with `compute.hardware_accelerator` (valid: `GPU_1xA10`, `GPU_1xH100`, `GPU_1xRTX6000`, `GPU_8xH100`, `GPU_8xB300`)
plus an environment with `base_environment: databricks_ai_v6`. I assumed "Medium" means the single-A10 tier (unconfirmed naming) and used
`GPU_1xA10` (24 GB, enough to load ≤~8B models in fp16). Change to `GPU_1xH100` in `resources/__init__.py` for larger models.

## Gated / private models
Create a secret scope + key and set the variables (`--var hf_secret_scope=hf --var hf_secret_key=hf_token`):
```bash
databricks secrets create-scope hf --profile <PROFILE>
databricks secrets put-secret hf hf_token --string-value <HF_TOKEN> --profile <PROFILE>
```
The job user needs READ on the scope. The token is only used at import; endpoints serve the weights stored in UC.

## Test an endpoint
```bash
databricks serving-endpoints get hf-<name> --profile <PROFILE>     # wait for ready=READY, config_update=NOT_UPDATING
databricks serving-endpoints query hf-<name> --profile <PROFILE> \
  --json '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```
(`messages` requires `mlflow_task: llm/v1/chat`.)

## Destroy
```bash
databricks bundle destroy -t dev --profile <PROFILE>   # deletes endpoints, job and the registered models (and their versions)
```
