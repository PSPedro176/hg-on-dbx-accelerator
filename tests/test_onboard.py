from types import SimpleNamespace as NS

from hf_onboard.onboard import count_params, endpoint_name, model_name


def test_model_name_defaults_to_sanitised_repo_id():
    assert model_name({"hf_repo_id": "sshleifer/tiny-gpt2"}) == "sshleifer_tiny_gpt2"
    assert model_name({"hf_repo_id": "Org/Llama-3.1-8B"}) == "org_llama_3_1_8b"


def test_explicit_names():
    spec = {"hf_repo_id": "a/b", "name": "my_model"}
    assert model_name(spec) == "my_model"
    assert endpoint_name(spec) == "my-model"
    assert endpoint_name({**spec, "endpoint_name": "custom"}) == "custom"


def test_count_params_prefers_safetensors_metadata():
    assert count_params(NS(safetensors=NS(total=123), siblings=[])) == 123


def test_count_params_falls_back_to_weight_bytes():
    files = [NS(rfilename="pytorch_model.bin", size=2000), NS(rfilename="README.md", size=999)]
    assert count_params(NS(safetensors=None, siblings=files)) == 1000
