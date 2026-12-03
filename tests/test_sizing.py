import pytest

from hf_onboard.sizing import GB, serving_config, wants_pt

MU = {"optimizable": True, "model_unit_chunk_size": 2, "throughput_chunk_size": 980}
TOKENS = {"optimizable": True, "throughput_chunk_size": 980}


@pytest.mark.parametrize(
    "size, expected",
    [
        (4 * 10**6, "CPU"),  # sshleifer/tiny-gpt2 (fp32)
        (0.9 * GB, "CPU"),
        (3 * GB, "GPU_SMALL"),  # 1.5B fp16
        (10 * GB, "GPU_SMALL"),
        (15 * GB, "GPU_MEDIUM"),  # 7B bf16
    ],
)
def test_single_gpu_tiers(size, expected):
    assert serving_config(size) == {"workload_type": expected, "workload_size": "Small", "scale_to_zero_enabled": True}


def test_multi_gpu_needs_explicit_workload_type():
    with pytest.raises(ValueError, match="does not fit a single serving GPU"):
        serving_config(26 * GB)
    cfg = serving_config(26 * GB, overrides={"workload_type": "MULTIGPU_MEDIUM"})
    assert cfg["workload_type"] == "MULTIGPU_MEDIUM"
    assert cfg["environment_vars"] == {
        "MLFLOW_HUGGINGFACE_USE_DEVICE_MAP": "true",
        "MLFLOW_HUGGINGFACE_DEVICE_MAP_STRATEGY": "auto",
    }


def test_single_gpu_override_gets_no_sharding_env():
    assert "environment_vars" not in serving_config(1 * GB, overrides={"workload_type": "GPU_MEDIUM"})


def test_unknown_size_fails_clearly():
    with pytest.raises(ValueError, match="unknown model size"):
        serving_config(0)


def test_model_units_preferred():
    assert serving_config(16 * GB, pt=MU) == {"provisioned_model_units": 2}


def test_token_throughput_pt():
    assert serving_config(16 * GB, pt=TOKENS) == {
        "min_provisioned_throughput": 0,
        "max_provisioned_throughput": 980,
        "scale_to_zero_enabled": True,
    }
    no_stz = serving_config(16 * GB, pt=TOKENS, overrides={"scale_to_zero": False})
    assert no_stz["min_provisioned_throughput"] == 980


def test_pt_can_be_disabled():
    cfg = serving_config(15 * GB, pt=MU, overrides={"provisioned_throughput": False})
    assert cfg["workload_type"] == "GPU_MEDIUM"


@pytest.mark.parametrize(
    "overrides, expected_type, expected_size",
    [
        ({"workload_size": "Medium"}, "GPU_MEDIUM", "Medium"),
        ({"workload_type": "GPU_SMALL"}, "GPU_SMALL", "Small"),
    ],
)
def test_either_override_forces_ordinary_serving(overrides, expected_type, expected_size):
    cfg = serving_config(15 * GB, pt=MU, overrides=overrides)
    assert cfg == {"workload_type": expected_type, "workload_size": expected_size, "scale_to_zero_enabled": True}


@pytest.mark.parametrize(
    "spec, expected",
    [
        ({}, True),
        ({"provisioned_throughput": False}, False),
        ({"workload_type": "GPU_SMALL"}, False),
        ({"workload_size": "Medium"}, False),
    ],
)
def test_wants_pt(spec, expected):
    assert wants_pt(spec) is expected
