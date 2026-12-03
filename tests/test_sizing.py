import pytest

from hf_onboard.sizing import serving_config


@pytest.mark.parametrize(
    "params, expected",
    [
        (2_000_000, "CPU"),  # sshleifer/tiny-gpt2
        (110e6, "CPU"),  # bert-base
        (1.5e9, "GPU_SMALL"),
        (4e9, "GPU_SMALL"),
        (7e9, "GPU_MEDIUM"),  # mistral-7b
        (13e9, "MULTIGPU_MEDIUM"),
        (70e9, "GPU_MEDIUM_8"),
    ],
)
def test_tier_by_param_count(params, expected):
    cfg = serving_config(params)
    assert cfg == {"workload_type": expected, "workload_size": "Small", "scale_to_zero_enabled": True}


def test_too_large_without_pt_raises():
    with pytest.raises(ValueError, match="too large"):
        serving_config(400e9)


def test_provisioned_throughput_when_optimizable():
    assert serving_config(8e9, pt_chunk_size=980) == {
        "min_provisioned_throughput": 0,
        "max_provisioned_throughput": 980,
        "scale_to_zero_enabled": True,
    }


def test_pt_without_scale_to_zero_keeps_one_chunk():
    cfg = serving_config(8e9, pt_chunk_size=980, overrides={"scale_to_zero": False})
    assert cfg["min_provisioned_throughput"] == 980


def test_pt_can_be_disabled():
    cfg = serving_config(8e9, pt_chunk_size=980, overrides={"provisioned_throughput": False})
    assert cfg["workload_type"] == "GPU_MEDIUM"


def test_overrides_win():
    cfg = serving_config(2e6, pt_chunk_size=980, overrides={"workload_type": "GPU_SMALL", "workload_size": "Medium"})
    assert cfg == {"workload_type": "GPU_SMALL", "workload_size": "Medium", "scale_to_zero_enabled": True}
