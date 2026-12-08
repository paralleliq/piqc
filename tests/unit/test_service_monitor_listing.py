"""list_service_monitors() against the real CustomObjectsApi surface (#95).

The coverage tests mock list_service_monitors() itself, so a call to a method
the pinned kubernetes client doesn't have was swallowed and reported as
"0 ServiceMonitors". These tests mock CustomObjectsApi with spec_set, so
calling a method it doesn't have fails here.
"""
from unittest.mock import MagicMock, create_autospec

from kubernetes.client import CustomObjectsApi
from kubernetes.client.exceptions import ApiException

from piqc.core.k8s_client import K8sClient


def _client(api: MagicMock) -> K8sClient:
    client = K8sClient.__new__(K8sClient)
    client.timeout = 10
    client.custom_objects_api = api
    return client


def test_lists_service_monitors_across_all_namespaces():
    api = create_autospec(CustomObjectsApi, instance=True, spec_set=True)
    items = [{"metadata": {"name": "vllm-serving", "namespace": "dctrl-serving"}}]
    api.list_cluster_custom_object.return_value = {"items": items}

    assert _client(api).list_service_monitors() == items
    api.list_cluster_custom_object.assert_called_once_with(
        group="monitoring.coreos.com",
        version="v1",
        plural="servicemonitors",
        _request_timeout=10,
    )


def test_no_prometheus_operator_is_an_empty_list():
    api = create_autospec(CustomObjectsApi, instance=True, spec_set=True)
    api.list_cluster_custom_object.side_effect = ApiException(status=404)

    assert _client(api).list_service_monitors() == []


def test_forbidden_is_none_not_an_empty_list():
    api = create_autospec(CustomObjectsApi, instance=True, spec_set=True)
    api.list_cluster_custom_object.side_effect = ApiException(status=403)

    assert _client(api).list_service_monitors() is None


def test_other_errors_are_none():
    api = create_autospec(CustomObjectsApi, instance=True, spec_set=True)
    api.list_cluster_custom_object.side_effect = TimeoutError("timed out")

    assert _client(api).list_service_monitors() is None
