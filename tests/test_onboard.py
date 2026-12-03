from types import SimpleNamespace as NS

import pytest

from hf_onboard.onboard import endpoint_name, model_name, resolve_task, weight_bytes


def test_model_name_defaults_to_sanitised_repo_id():
    assert model_name({"hf_repo_id": "sshleifer/tiny-gpt2"}) == "sshleifer_tiny_gpt2"
    assert model_name({"hf_repo_id": "Org/Llama-3.1-8B"}) == "org_llama_3_1_8b"


def test_explicit_names():
    spec = {"hf_repo_id": "a/b", "name": "my_model"}
    assert model_name(spec) == "my_model"
    assert endpoint_name(spec) == "my-model"
    assert endpoint_name({**spec, "endpoint_name": "custom"}) == "custom"


def test_weight_bytes_uses_dtype_size():
    params = [NS(numel=lambda: 1000, element_size=lambda: 2), NS(numel=lambda: 10, element_size=lambda: 4)]
    assert weight_bytes(NS(parameters=lambda: params)) == 2040


def test_resolve_task_accepts_supported():
    assert resolve_task({"hf_repo_id": "a/b", "task": "llm/v1/chat"}) == "llm/v1/chat"


@pytest.mark.parametrize("task", ["image-classification", "summarization", "text2text-generation"])
def test_resolve_task_rejects_unsupported_up_front(task):
    with pytest.raises(ValueError, match=f"unsupported task '{task}'"):
        resolve_task({"hf_repo_id": "a/b", "task": task})
