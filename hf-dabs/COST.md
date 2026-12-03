# Cost of leaving endpoints ON 24/7 (AWS)

Date of estimate: **2026-12-03**. Formula: `$/h = DBU/h × $/DBU`; month = 730 h. Excludes discounts, committed use, data transfer.

## Assumed rate
**$0.07 per DBU** (Serverless Real-time Inference SKU, AWS, list price). ⚠️ **Not verified from the source page**: the pricing page
renders $ rates with JavaScript and I could not read them programmatically. $0.07 is my recollection of the list price; confirm in the
pricing calculator and rescale (all $ below are linear in this rate).

## Endpoint table (DBU/h from the official page)
DBU/h are from https://www.databricks.com/product/pricing/model-serving ("GPU Serving DBU Rates", read 2026-12-03).
The page lists rates by GPU config; the `workload_type` mapping comes from the GPU table in the
[serving docs](https://docs.databricks.com/aws/en/machine-learning/model-serving/create-manage-serving-endpoints).

| `workload_type` | GPU | DBU/h | $/h @ $0.07 | $/month (730 h) |
|---|---|---|---|---|
| CPU (per page FAQ: "standard workloads" 4 DBU/h) | – | 4 | 0.28 | 204 |
| `GPU_SMALL` | 1×T4 | 10.48 | 0.73 | 536 |
| `GPU_MEDIUM` | 1×A10G | 20.00 | 1.40 | 1,022 |
| `MULTIGPU_MEDIUM` | 4×A10G | 112.00 | 7.84 | 5,723 |
| `GPU_MEDIUM_8` | 8×A10G | 290.80 | 20.36 | 14,860 |

Notes
- Per endpoint **replica**; GPU replicas = concurrency / 4, so `workload_size` above `Small` or autoscaling multiplies the cost.
- CPU `Small/Medium/Large` concurrency tiers: I only confirmed the 4 DBU/h "standard" rate; larger CPU sizes were not verified.
- Larger GPUs on the page (L40S 44.86, A100 8GPU 538.40/628.00, H100 100.00, RTX PRO 6000 80.00 DBU/h) are not mapped to a `workload_type` in the AWS docs table, so they are not offered by this accelerator.
- **Mitigation: `scale_to_zero_enabled: true`** — after 30 min without requests the endpoint is fully idle and **not billed** (per the page FAQ); the next request cold-starts. Use it for dev/demo endpoints.

## One-off import job (AI Runtime, A10)
Billed as DBUs on the *Model Training* SKU per GPU-hour (per the AI Runtime pricing page FAQ). The $/GPU-hour for A10 was **not retrievable**
from the page; a web search summary quoted ≈ $2.50/GPU-h (A10) — **unverified secondary source, confirm before relying on it**. The job needs
roughly the download + log time (minutes for ≤8B models), so expect cents to a few dollars per run; it is not a 24/7 cost.
