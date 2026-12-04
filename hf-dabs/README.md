# Hugging Face → Unity Catalog → Model Serving (DABs)

Import Hugging Face models into Unity Catalog and serve them on Model Serving. **Plain YAML** (no Python resource
generation): you can read each resource in its own file. Default example: `HuggingFaceTB/SmolLM2-360M-Instruct` (ungated).

```
databricks.yml          bundle, variables (catalog, schema, models list, endpoint versions), target dev
resources/models.yml    UC registered models            (one block per model)
resources/job.yml       Lakeflow job on AI Runtime GPU  (loops over the models list)
resources/endpoints.yml serving endpoints (one block per model, added once its version exists)
src/import_models.py    the only imperative code: download HF model -> mlflow.log_model -> new UC model version
COST.md                 what endpoints cost
```

## How it works

```
 1. deploy                 ->  UC model (empty) + import job                     (declarative)
 2. run import_hf_models   ->  HF download -> new UC model VERSION                (A10 GPU job; prints {"<model>": "<version>"})
 3. uncomment the model's endpoint block + set its version_<name> variable        (resources/endpoints.yml, databricks.yml)
 4. deploy                 ->  adds the serving endpoint; existing ones untouched (declarative)
 5. query, then `config:stop` when done                                          (pay only while running)
```

One target (`dev`), one deployment: **every `bundle deploy` applies everything declared**, so a deploy only ever adds/changes
what you edited. An endpoint needs an existing model *version*, which only exists after the job ran — so a model's endpoint
block ships **commented out** in `resources/endpoints.yml` so the first deploy succeeds on a clean workspace; you uncomment it *after* step 2 (DABs cannot loop or create versions). Endpoint `entity_version`
is a variable: rolling a new version = set the variable + deploy. The job loops over the `models` variable inside the
notebook (the first attempt with `for_each_task` failed on serverless GPU: "ForEach Tasks is not supported in Serverless GPU").

### Getting started
Prereqs: a recent Databricks CLI (tested with 1.27), an existing catalog + schema you can create models in, and the
workspace preview **"Serverless workspace base environment support in Jobs"** enabled (needed for `databricks_ai_v6` in jobs).
`catalog` and `schema` are **required** variables (no defaults), so you must supply them at deploy time.

**1. Authenticate (selecting the workspace)**
```bash
databricks auth login --host <workspace-url> --profile <profile>
databricks current-user me --profile <profile>        # check: prints your user
```

**2. Deploy, filling the variables**
```bash
cd hf-dabs
databricks bundle validate --profile <profile> --var catalog=<catalog> --var schema=<schema>
databricks bundle deploy   --profile <profile> --var catalog=<catalog> --var schema=<schema>
# optional: --var 'models=[{"repo":"<org>/<model>","name":"<name>","mlflow_task":"llm/v1/chat"}]'
#           --var version_<name>=<N>   (endpoint version, see step 3 below)
```
Alternatives to `--var`: export `BUNDLE_VAR_catalog=<catalog>` and `BUNDLE_VAR_schema=<schema>`, or add a `variables:` block
(`catalog: ...`, `schema: ...`) under the `dev` target in `databricks.yml`. Use the same values on every later `bundle` command
(use e.g. `my_catalog` / `my_schema` as placeholders). Without them, validate/deploy fail with "no value assigned to required variable".

**3. Run the import job, then add the endpoint**
```bash
databricks bundle run import_hf_models --profile <profile> --var catalog=<catalog> --var schema=<schema>
# notebook output: {"<catalog>.<schema>.<name>": "<version>"}
```
Then: uncomment the endpoint block in `resources/endpoints.yml` (both `resources:` lines), set `version_<name>` to the printed
version (in `databricks.yml`, or `--var` / `BUNDLE_VAR_version_<name>=<N>`), and deploy again (creates the endpoint; deploy
returned once it was READY in our run). Query it, and stop it when done:
```bash
databricks bundle deploy --profile <profile> --var catalog=<catalog> --var schema=<schema> --var version_<name>=<N>
databricks serving-endpoints query hf-<name> --profile <profile> \
  --json '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'      # needs mlflow_task: llm/v1/chat
databricks api post /api/2.0/serving-endpoints/hf-<name>/config:stop --profile <profile>   # pause (suspend: STOPPED)
```
Step 2 re-imports every model in the list (a new version each time). Keep the `version_<name>` of live endpoints unchanged
(pin them with `--var`/`BUNDLE_VAR_…`) unless you want to roll them. Tested: after `config:stop`, a `bundle deploy` with no
config change leaves the endpoint STOPPED (plan shows no drift); a deploy that *changes* a stopped endpoint's config was not tested.
Do not `bundle destroy` unless you want to delete the models and all their versions.

### How to add a model
1. `databricks.yml`: add an entry to the `models` JSON list (`repo`, `name`, `mlflow_task`) and a variable `version_<name>`.
2. `resources/models.yml`: copy the one block, change key (`model_<name>`), `name`, `comment`.
3. `bundle deploy`, then `bundle run import_hf_models` (steps 2–3). Existing endpoints are not touched.
4. `resources/endpoints.yml`: uncomment the example block (or, for further models, copy an active one) and change key, `name`, `entity_name`, version variable, `served_entities[0].name`,
   `served_model_name`, size. Set `version_<name>` to the printed version.
5. `bundle deploy` again (step 3, endpoint). *Verified:* adding `SmolLM2-135M-Instruct` this way left the running/stopped
   `hf-smollm2_360m_instruct` endpoint unchanged (plan: 1 add, 0 delete; state stayed STOPPED).

## Compute for the job ("AI Runtime")
`resources/job.yml` sets `compute.hardware_accelerator` on the task plus `environments[].spec.base_environment: databricks_ai_v6`.
Valid values (bundle schema, CLI 1.27): `GPU_1xA10`, `GPU_1xH100`, `GPU_8xH100`, `GPU_8xB300` — **there is no "medium" size**.
`GPU_1xA10` provisions an **NVIDIA A10G (24 GB)** (verified in an e2e run); use `GPU_1xH100` for models > ~8B params.

## Sizing the endpoint
`resources/endpoints.yml` uses CPU (`workload_type: CPU`, `Small`) — enough for a 360M model. Pick by model:

| Model | `workload_type` | Notes |
|---|---|---|
| ≲ 1B params (text generation) | `CPU` | cheapest |
| ≤ ~3B | `GPU_SMALL` (1×T4 16 GB) | custom GPU serving |
| ~3–8B | `GPU_MEDIUM` (1×A10G 24 GB) | |
| ~8–30B | `MULTIGPU_MEDIUM` (4×A10G) | larger: `GPU_XLARGE` / `GPU_XLARGE_8` exist in CLI 1.27 but are not priced in COST.md |

⚠️ **Provisioned-throughput trap.** For Llama/Mistral/Qwen-style architectures the platform *rejects* GPU custom serving
("this model is eligible for provisioned throughput, so it must be served with provisioned throughput"). Then you must set
`min/max_provisioned_throughput` (a multiple of the chunk size from
`databricks api get /api/2.0/serving-endpoints/get-model-optimization-info/<catalog.schema.model>/<version>`; SmolLM2: 35000 tokens/s,
85 DBU/h). In our test, PT for SmolLM2 was then rejected at deploy time ("Model is not eligible to deploy with advanced hardware
and optimized throughput bands"), so we serve it on **CPU**, which the GPU check does not apply to.
`scale_to_zero_enabled: true` makes an idle endpoint free (cold start of a few minutes).

`src/import_models.py` only supports `text-generation` models (the pipeline task is hard-coded); embeddings etc. need a code change.

## Gated / private models
```bash
databricks secrets create-scope hf -p <PROFILE>
databricks secrets put-secret hf hf_token --string-value <HF_TOKEN> -p <PROFILE>
# then deploy with: --var hf_secret_scope=hf --var hf_secret_key=hf_token
```
The token is only used by the job; endpoints serve the weights stored in UC.
