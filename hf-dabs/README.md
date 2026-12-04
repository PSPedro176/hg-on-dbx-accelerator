# Hugging Face → Unity Catalog → Model Serving (DABs)

Import Hugging Face models into Unity Catalog and serve them on Model Serving. **Plain YAML** (no Python resource
generation): you can read each resource in its own file. Default example: `HuggingFaceTB/SmolLM2-360M-Instruct` (ungated).

```
databricks.yml          bundle, variables (catalog, schema, models list, endpoint versions), targets import|serve
resources/models.yml    UC registered models            (one block per model)
resources/job.yml       Lakeflow job on AI Runtime GPU  (loops over the models list)
resources/endpoints.yml serving endpoints, `serve` only (one block per model)
src/import_models.py    the only imperative code: download HF model -> mlflow.log_model -> new UC model version
COST.md                 what endpoints cost
```

## How it works

```
 1. deploy -t import  ->  UC model (empty) + job              (DABs, declarative)
 2. run import_hf_models -> HF download -> new UC model VERSION   (job on A10 GPU, prints {"<model>": "<version>"})
 3. put that version in the `version_<name>` variable            (databricks.yml, or --var)
 4. deploy -t serve   ->  everything above + serving endpoint     (DABs, declarative)
 5. query / `config:stop` the endpoint when done                  (pay only while running)
```

**Why two steps?** An endpoint needs an existing model *version*, and a version only exists after the job ran. DABs
cannot loop and cannot create a version, so:
- the `import` target contains models + job; the `serve` target adds the endpoints (they live under `targets.serve` in
  `resources/endpoints.yml`). Both targets share one `workspace.root_path`, i.e. one deployment: `serve` is `import` + endpoints.
- the job loops over the `models` variable *inside the notebook* (`for_each_task` is not supported on serverless GPU).
- the endpoint's `entity_version` is a variable, so rolling a new version = set variable + `deploy -t serve`.

### Run it
Prereqs: Databricks CLI ≥ 0.275, an existing catalog + schema you can create models in (set `catalog`/`schema` in
`databricks.yml`). Always pass your profile.
```bash
cd hf-dabs
databricks bundle validate -t import -p <PROFILE>
databricks bundle deploy   -t import -p <PROFILE>            # 1
databricks bundle run import_hf_models -t import -p <PROFILE> # 2  -> notebook output: {"<catalog>.<schema>.<name>": "<version>"}
#   3: edit version_<name> in databricks.yml (or pass --var version_<name>=<N>)
databricks bundle deploy   -t serve  -p <PROFILE>            # 4  (waits for the endpoint to be ready)
databricks serving-endpoints query hf-<name> -p <PROFILE> \
  --json '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'      # (messages needs mlflow_task: llm/v1/chat)
databricks api post /api/2.0/serving-endpoints/hf-<name>/config:stop -p <PROFILE>  # 5 pause (STOPPED, no cost)
```
Resuming a stopped endpoint was not tested here (check the Serving UI / `databricks serving-endpoints get`). Do not `bundle destroy`
unless you want to delete the models and all their versions.

### How to add a model
1. `databricks.yml` → add an entry to the `models` JSON list (`repo`, `name`, `mlflow_task`) and a variable
   `version_<name>` (copy `version_smollm2_360m_instruct`).
2. `resources/models.yml` → copy the one block, change key (`model_<name>`), `name`, `comment`.
3. `resources/endpoints.yml` → copy the one block, change key, `name`, `entity_name`, `entity_version` variable,
   `served_entities[0].name`, `served_model_name`, and the size.
4. Run steps 1–4 above (step 2 imports *all* models in the list).

## Compute for the job ("AI Runtime")
`resources/job.yml` sets `compute.hardware_accelerator` on the task plus `environments[].spec.base_environment: databricks_ai_v6`.
Valid values (bundle schema, CLI 1.27): `GPU_1xA10`, `GPU_1xH100`, `GPU_8xH100`, `GPU_8xB300` — **there is no "medium" size**.
`GPU_1xA10` provisions an **NVIDIA A10G (24 GB)** (verified in an e2e run); use `GPU_1xH100` for models > ~8B params.

## Sizing the endpoint
`resources/endpoints.yml` uses CPU (`workload_type: CPU`, `Small`) — enough for a 360M model. Pick by model:

| Model | `workload_type` | Notes |
|---|---|---|
| ≲ 1B params / embeddings | `CPU` | cheapest |
| ≤ ~3B | `GPU_SMALL` (1×T4 16 GB) | custom GPU serving |
| ~3–8B | `GPU_MEDIUM` (1×A10G 24 GB) | |
| ~8–30B / ~30–70B | `MULTIGPU_MEDIUM` (4×A10G) / `GPU_MEDIUM_8` (8×A10G) | |

⚠️ **Provisioned-throughput trap.** For Llama/Mistral/Qwen-style architectures the platform *rejects* GPU custom serving
("this model is eligible for provisioned throughput, so it must be served with provisioned throughput"). Then you must set
`min/max_provisioned_throughput` (a multiple of the chunk size from
`databricks api get /api/2.0/serving-endpoints/get-model-optimization-info/<catalog.schema.model>/<version>`; SmolLM2: 35000 tokens/s,
85 DBU/h). In our test, PT for SmolLM2 was then rejected at deploy time ("Model is not eligible to deploy with advanced hardware
and optimized throughput bands"), so we serve it on **CPU**, which the GPU check does not apply to.
`scale_to_zero_enabled: true` makes an idle endpoint free (cold start of a few minutes).

## Gated / private models
```bash
databricks secrets create-scope hf -p <PROFILE>
databricks secrets put-secret hf hf_token --string-value <HF_TOKEN> -p <PROFILE>
# then deploy with: --var hf_secret_scope=hf --var hf_secret_key=hf_token
```
The token is only used by the job; endpoints serve the weights stored in UC.
