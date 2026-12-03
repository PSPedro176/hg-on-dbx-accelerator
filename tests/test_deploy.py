from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from databricks.sdk.errors import NotFound, PermissionDenied
from databricks.sdk.service.serving import EndpointStateReady

from hf_onboard.onboard import deploy

CPU = {"workload_type": "CPU", "workload_size": "Small", "scale_to_zero_enabled": True}


def endpoint(version, ready=EndpointStateReady.READY):
    return NS(state=NS(ready=ready), config=NS(served_entities=[NS(entity_version=version)]))


def client(get_side_effect=None):
    w = MagicMock()
    w.serving_endpoints.get.side_effect = get_side_effect
    w.serving_endpoints.create_and_wait.return_value = endpoint("1")
    w.serving_endpoints.update_config_and_wait.return_value = endpoint("2")
    w.serving_endpoints.create_provisioned_throughput_endpoint_and_wait.return_value = endpoint("1")
    return w


def test_creates_when_missing():
    w = client(NotFound("nope"))
    assert deploy(w, "ep", "c.s.m", "1", CPU) == "created"
    w.serving_endpoints.create_and_wait.assert_called_once()


def test_updates_after_waiting_for_in_progress_update():
    w = client()
    assert deploy(w, "ep", "c.s.m", "2", CPU) == "updated"
    w.serving_endpoints.wait_get_serving_endpoint_not_updating.assert_called_once()
    w.serving_endpoints.update_config_and_wait.assert_called_once()


def test_model_units_use_pt_api():
    w = client(NotFound("nope"))
    deploy(w, "ep", "c.s.m", "1", {"provisioned_model_units": 2})
    w.serving_endpoints.create_provisioned_throughput_endpoint_and_wait.assert_called_once()


def test_permission_errors_surface():
    with pytest.raises(PermissionDenied):
        deploy(client(PermissionDenied("no")), "ep", "c.s.m", "1", CPU)


def test_wrong_version_or_not_ready_fails():
    w = client(NotFound("nope"))
    w.serving_endpoints.create_and_wait.return_value = endpoint("1", EndpointStateReady.NOT_READY)
    with pytest.raises(RuntimeError, match="not serving version 1"):
        deploy(w, "ep", "c.s.m", "1", CPU)


def test_multi_gpu_env_vars_reach_served_entity():
    w = client(NotFound("nope"))
    env = {"MLFLOW_HUGGINGFACE_USE_DEVICE_MAP": "true", "MLFLOW_HUGGINGFACE_DEVICE_MAP_STRATEGY": "auto"}
    deploy(
        w, "ep", "c.s.m", "1", {"workload_type": "MULTIGPU_MEDIUM", "workload_size": "Small", "environment_vars": env}
    )
    entity = w.serving_endpoints.create_and_wait.call_args.kwargs["config"].served_entities[0]
    assert entity.as_dict()["environment_vars"] == env


def test_workload_type_unknown_to_sdk_is_rejected():
    with pytest.raises(ValueError, match="unsupported workload_type 'GPU_MEDIUM_8'"):
        deploy(client(NotFound("nope")), "ep", "c.s.m", "1", {"workload_type": "GPU_MEDIUM_8"})
