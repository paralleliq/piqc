"""Spot vs on-demand capacity from node labels (#80): the
hardware.capacityType fact, and spot GPUs labelled as priced at the
on-demand list rate in the table and cost summary."""

import io
import json
import tempfile
from datetime import datetime
from unittest.mock import MagicMock

import pytest
from kubernetes.client import V1Node, V1NodeStatus, V1ObjectMeta, V1Pod, V1PodSpec, V1PodStatus
from rich.console import Console

from piqc.core.orchestrator import (
    ScanOrchestrator,
    UnallocatedNodeInfo,
    WorkloadPlacement,
    capacity_type_from_labels,
)
from piqc.generators.piqc_generator import PIQCGenerator
from piqc.generators.table_generator import TableGenerator
from piqc.models.modelspec import InferenceDeployment
from tests.unit.test_piqc_generator import create_test_modelspec


@pytest.mark.parametrize(
    "labels",
    [
        {"cloud.google.com/gke-spot": "true"},
        {"cloud.google.com/gke-preemptible": "true"},
        {"eks.amazonaws.com/capacityType": "SPOT"},
        {"karpenter.sh/capacity-type": "spot"},
        {"kubernetes.azure.com/scalesetpriority": "spot"},
        {"node.kubernetes.io/lifecycle": "spot"},
        {"spotinst.io/node-lifecycle": "spot"},
        # Spot label wins over the managed-pool label.
        {"cloud.google.com/gke-nodepool": "l4", "cloud.google.com/gke-spot": "true"},
    ],
)
def test_spot_labels(labels):
    assert capacity_type_from_labels(labels) == "spot"


@pytest.mark.parametrize(
    "labels",
    [
        {"eks.amazonaws.com/capacityType": "ON_DEMAND"},
        {"karpenter.sh/capacity-type": "on-demand"},
        {"node.kubernetes.io/lifecycle": "normal"},
        {"node.kubernetes.io/lifecycle": "on-demand"},
        {"spotinst.io/node-lifecycle": "od"},
        {"cloud.google.com/gke-nodepool": "l4"},
        {"kubernetes.azure.com/agentpool": "gpu", "kubernetes.azure.com/scalesetpriority": "regular"},
    ],
)
def test_on_demand_labels(labels):
    assert capacity_type_from_labels(labels) == "on-demand"


@pytest.mark.parametrize(
    "labels",
    [
        None,
        {},
        {"nvidia.com/gpu.product": "NVIDIA-L4"},
        # gke-spot=false without the node-pool label isn't evidence either way.
        {"cloud.google.com/gke-spot": "false"},
        {"node.kubernetes.io/lifecycle": "something-else"},
    ],
)
def test_unknown_labels_are_unset(labels):
    assert capacity_type_from_labels(labels) is None


def _node(name, labels=None, gpus=1):
    return V1Node(
        metadata=V1ObjectMeta(name=name, labels=labels or {}),
        status=V1NodeStatus(allocatable={"nvidia.com/gpu": str(gpus)}),
    )


def _pod(name, node, namespace="inference"):
    return V1Pod(
        metadata=V1ObjectMeta(name=name, namespace=namespace),
        spec=V1PodSpec(containers=[], node_name=node),
        status=V1PodStatus(phase="Running"),
    )


def _deployment(pod_names):
    return InferenceDeployment(
        name="vllm",
        namespace="inference",
        framework="vllm",
        confidence=0.9,
        deployment_type="Deployment",
        pod_names=pod_names,
        detected_at=datetime.utcnow(),
    )


SPOT = {"cloud.google.com/gke-spot": "true"}
ON_DEMAND = {"cloud.google.com/gke-nodepool": "default-pool"}


def _placement(pods, nodes, pod_names):
    orch = ScanOrchestrator(k8s_client=MagicMock())
    orch.k8s_client.list_all_pods.return_value = pods
    orch.k8s_client.list_nodes.return_value = nodes
    return orch._analyze_workload_placement([_deployment(pod_names)])["inference/vllm"]


class TestPlacementCapacityType:
    def test_spot_node(self):
        p = _placement([_pod("vllm-0", "a")], [_node("a", SPOT)], ["vllm-0"])
        assert p.capacity_type == "spot"

    def test_on_demand_node(self):
        p = _placement([_pod("vllm-0", "a")], [_node("a", ON_DEMAND)], ["vllm-0"])
        assert p.capacity_type == "on-demand"

    def test_node_with_unknown_labels_leaves_it_unset(self):
        p = _placement([_pod("vllm-0", "a")], [_node("a")], ["vllm-0"])
        assert p.capacity_type is None

    def test_on_demand_and_unknown_nodes_leave_it_unset(self):
        p = _placement(
            [_pod("vllm-0", "a"), _pod("vllm-1", "b")],
            [_node("a", ON_DEMAND), _node("b")],
            ["vllm-0", "vllm-1"],
        )
        assert p.capacity_type is None

    def test_mixed_nodes_count_as_spot(self):
        p = _placement(
            [_pod("vllm-0", "a"), _pod("vllm-1", "b"), _pod("vllm-2", "b")],
            [_node("a", SPOT), _node("b", ON_DEMAND)],
            ["vllm-0", "vllm-1", "vllm-2"],
        )
        assert p.capacity_type == "spot"

    def test_unknown_node_leaves_it_unset(self):
        p = _placement([_pod("vllm-0", "a")], [], ["vllm-0"])
        assert p.capacity_type is None


def test_unallocated_node_capacity_type():
    orch = ScanOrchestrator(k8s_client=MagicMock())
    orch.k8s_client.list_nodes.return_value = [
        _node("spot-l4", SPOT), _node("od-l4", ON_DEMAND), _node("bare-l4"),
    ]
    orch.k8s_client.list_all_pods.return_value = []
    by_name = {n.node_name: n.capacity_type for n in orch._analyze_node_capacity()}
    assert by_name == {"spot-l4": "spot", "od-l4": "on-demand", "bare-l4": None}


def _bundle(**kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        path = PIQCGenerator().generate(output_path=tmp, **kwargs)
        with open(path) as f:
            return json.load(f)


def test_capacity_type_fact_on_inference_workload():
    spec = create_test_modelspec(name="vllm", namespace="inference")
    bundle = _bundle(
        modelspecs=[spec],
        workload_placements={
            "inference/vllm": WorkloadPlacement(node_count=1, node_gpu_count=1, capacity_type="spot")
        },
    )
    facts = bundle["objects"][0]["facts"]
    assert facts["hardware.capacityType"]["value"] == "spot"


def test_capacity_type_fact_absent_without_placement():
    spec = create_test_modelspec(name="vllm", namespace="inference")
    facts = _bundle(modelspecs=[spec])["objects"][0]["facts"]
    assert "hardware.capacityType" not in facts


def test_capacity_type_fact_on_node_workload():
    node = UnallocatedNodeInfo(
        node_name="spot-l4", gpu_type="nvidia-l4", total_gpus=1,
        allocated_gpus=0, unallocated_gpus=1, capacity_type="spot",
    )
    obj = _bundle(modelspecs=[], unallocated_nodes=[node])["objects"][0]
    assert obj["workloadId"] == "ns/gpu-pool/node/spot-l4"
    assert obj["facts"]["hardware.capacityType"]["value"] == "spot"


def test_capacity_type_fact_absent_on_unknown_node_workload():
    node = UnallocatedNodeInfo(
        node_name="bare-l4", gpu_type="nvidia-l4", total_gpus=1,
        allocated_gpus=0, unallocated_gpus=1,
    )
    obj = _bundle(modelspecs=[], unallocated_nodes=[node])["objects"][0]
    assert "hardware.capacityType" not in obj["facts"]


def _render(fn, *args, **kwargs) -> str:
    buf = io.StringIO()
    gen = TableGenerator(console=Console(file=buf, width=200, color_system=None))
    getattr(gen, fn)(*args, **kwargs)
    return buf.getvalue()


def _spot_l4_spec():
    return create_test_modelspec(
        name="vllm", namespace="inference", model_name="Qwen2.5-0.5B", gpu_type="L4", gpu_utilization=0
    )


SPOT_PLACEMENT = {"inference/vllm": WorkloadPlacement(node_count=1, node_gpu_count=1, capacity_type="spot")}


def test_table_marks_spot_deployment_as_list_price():
    out = _render("generate_summary_table", [_spot_l4_spec()], workload_placements=SPOT_PLACEMENT)
    assert "$0.80 spot*" in out
    assert "on-demand list rate (an upper bound)" in out
    assert "Spot capacity: 1 deployment(s) on spot. Priced at the on-demand list rate" in out


def test_on_demand_deployment_has_no_spot_note():
    placements = {"inference/vllm": WorkloadPlacement(node_count=1, node_gpu_count=1, capacity_type="on-demand")}
    out = _render("generate_summary_table", [_spot_l4_spec()], workload_placements=placements)
    assert "spot" not in out.lower()


def test_unknown_capacity_has_no_spot_note():
    placements = {"inference/vllm": WorkloadPlacement(node_count=1, node_gpu_count=1, capacity_type=None)}
    out = _render("generate_summary_table", [_spot_l4_spec()], workload_placements=placements)
    assert "spot" not in out.lower()


def test_gpu_cost_override_drops_spot_note():
    # The user gave their own rate, so it is no longer a list price.
    out = _render(
        "generate_summary_table", [_spot_l4_spec()], gpu_cost_override=0.25,
        workload_placements=SPOT_PLACEMENT,
    )
    assert "spot*" not in out
    assert "Spot capacity" not in out


def test_idle_spot_node_noted_in_cost_summary():
    node = UnallocatedNodeInfo(
        node_name="spot-l4", gpu_type="L4", total_gpus=1,
        allocated_gpus=0, unallocated_gpus=1, capacity_type="spot",
    )
    out = _render("print_waste_summary", [], unallocated_nodes=[node])
    assert "$19.20/day" in out
    assert "Spot capacity: 1 idle node(s) on spot. Priced at the on-demand list rate" in out
