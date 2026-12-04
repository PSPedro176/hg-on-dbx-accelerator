# Cost of leaving endpoints ON 24/7 (AWS)

Date of estimate: **2026-12-03**. Formula: `$/h = DBU/h × $/DBU`; month = 730 h. Excludes discounts, committed use, data transfer.

## Assumed rate
**$0.07 per DBU** (Serverless Real-time Inference SKU, AWS, list price), as published on
https://www.databricks.com/product/pricing/model-serving ($0.070/DBU; confirmed in code review — the page renders $ rates with
JavaScript so I could not read it programmatically myself). Rates differ by tier/region/contract; all $ below are linear in this rate.

## Endpoint table (DBU/h from the official page)
DBU/h are from https://www.databricks.com/product/pricing/model-serving ("GPU Serving DBU Rates", read 2026-12-03).
The page lists rates by GPU config; the `workload_type` mapping comes from the GPU table in the
[serving docs](https://docs.databricks.com/aws/en/machine-learning/model-serving/custom-models).

| `workload_type` | GPU | DBU/h | $/h @ $0.07 | $/month (730 h) |
|---|---|---|---|---|
| `CPU` (default for the SmolLM2 example; per page FAQ: "standard workloads" 4 DBU/h) | – | 4 | 0.28 | 204 |
| `GPU_SMALL` | 1×T4 | 10.48 | 0.73 | 536 |
| `GPU_MEDIUM` | 1×A10G | 20.00 | 1.40 | 1,022 |
| `GPU_LARGE` (Beta, limited regions) | 1×L40(S) 48 GB | 44.86 | 3.14 | 2,292 |
| `MULTIGPU_MEDIUM` | 4×A10G | 112.00 | 7.84 | 5,723 |
| `GPU_MEDIUM_8` | 8×A10G | 290.80 | 20.36 | 14,860 |

Notes
- Per endpoint **replica**; GPU replicas = concurrency / 4, so `workload_size` above `Small` or autoscaling multiplies the cost.
- CPU `Small/Medium/Large` concurrency tiers: I only confirmed the 4 DBU/h "standard" rate; larger CPU sizes were not verified.
- `GPU_LARGE` is documented as Beta (1×L40 48 GB) and only in some AWS regions (ap-northeast-1/2, us-east-1/2, us-west-2, eu-central-1); the pricing page lists it as "L40S or equivalent" at 44.86 DBU/h. Other GPUs on the page (A100 8GPU 538.40/628.00, H100 100.00, RTX PRO 6000 80.00 DBU/h) are not mapped to a `workload_type` in the AWS docs, so they are not offered here.
- **Mitigation: `scale_to_zero_enabled: true`** — after 30 min without requests the endpoint is fully idle and **not billed** (per the page FAQ); the next request cold-starts. Use it for dev/demo endpoints.

## One-off import job (AI Runtime, A10)
Billed as DBUs on the *Model Training* SKU per GPU-hour (per the AI Runtime pricing page FAQ). The $/GPU-hour for A10 was **not retrievable**
from the page; a web search summary quoted ≈ $2.50/GPU-h (A10) — **unverified secondary source, confirm before relying on it**. The job needs
roughly the download + log time (minutes for ≤8B models), so expect cents to a few dollars per run; it is not a 24/7 cost.

## Provisioned throughput (Llama/Mistral/Qwen-style models)
`get-model-optimization-info` reports 85 DBU/h (~$5.95/h @ $0.07, ~$4,3k/month 24/7) per 35,000 tokens/s chunk for SmolLM2-360M. Not used in
the default example (the deploy was rejected, see README) — it is listed so nobody is surprised if they enable it.
