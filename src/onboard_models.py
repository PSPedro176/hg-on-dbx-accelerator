"""Job entry point: register each Hugging Face model in UC and serve it."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from databricks.sdk import WorkspaceClient  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

from hf_onboard.onboard import count_params, deploy, endpoint_name, model_name, pt_chunk_size, register  # noqa: E402
from hf_onboard.sizing import serving_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help="JSON list of model specs")
    p.add_argument("--catalog", required=True)
    p.add_argument("--schema", required=True)
    p.add_argument("--hf-token-secret", default="", help="optional <scope>/<key>")
    args = p.parse_args()

    w = WorkspaceClient()
    token = None
    if args.hf_token_secret:
        scope, key = args.hf_token_secret.split("/", 1)
        token = w.dbutils.secrets.get(scope=scope, key=key)
        os.environ["HF_TOKEN"] = token

    failures = []
    for spec in json.loads(args.models):
        uc_model = f"{args.catalog}.{args.schema}.{model_name(spec)}"
        try:
            print(f"== {spec['hf_repo_id']} -> {uc_model}")
            params = count_params(HfApi().model_info(spec["hf_repo_id"], files_metadata=True, token=token))
            version = register(spec, uc_model, token)
            compute = serving_config(params, pt_chunk_size(w, uc_model, version), spec)
            action = deploy(w, endpoint_name(spec), uc_model, version, compute)
            print(f"  {params:,} params, version {version}, endpoint {endpoint_name(spec)} {action}: {compute}")
        except Exception as e:
            print(f"  FAILED: {e!r}")
            failures.append(spec["hf_repo_id"])
    if failures:
        raise SystemExit(f"Failed to onboard: {failures}")


if __name__ == "__main__":
    main()
