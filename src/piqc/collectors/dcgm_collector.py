"""
NVIDIA DCGM Exporter metrics collection.

DCGM (Data Center GPU Manager) profiling counters are the only way to get a
genuine compute-bound vs. memory-bandwidth-bound utilization split --
nvidia-smi's own utilization.gpu number (see gpu_collector.py) can't
distinguish them; it's a single undifferentiated "some kernel was running"
percentage. This is a real, previously-missing capability, not a rename of
an existing one -- see the platform repo's docs/ROADMAP.md entry
"obs.gpu.computeUtilAvgPct Doesn't Exist in piqc" for the gap this closes.

DCGM Exporter is not guaranteed to be running on every cluster -- it's an
extra piece of infrastructure some clusters have (GPU cloud providers, the
NVIDIA GPU Operator) and self-managed ones often don't, unlike nvidia-smi
which ships with every driver install. "If it is available" is the design
constraint throughout this module: discovery failure, an unreachable
endpoint, or an exporter that doesn't expose the profiling fields (older
DCGM versions, or profiling disabled in config) all degrade to "no facts,"
never a guess and never a scan-blocking error.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Optional

import requests

from piqc.collectors.vllm_api_client import PrometheusMetricsParser
from piqc.utils.logger import get_logger

logger = get_logger(__name__)

# Service name conventions for the NVIDIA GPU Operator's dcgm-exporter and
# common hand-rolled equivalents -- same by-name-hint approach
# core/coverage.py's _detect_otel_collector already uses for the OTel
# Collector, applied here to actually scrape the endpoint, not just report
# whether it exists.
_DCGM_SERVICE_NAME_HINTS = ("dcgm-exporter", "nvidia-dcgm-exporter", "dcgm")
_DCGM_DEFAULT_PORT = 9400

# Pod IPs aren't routable from outside the cluster (e.g. a laptop scan), so
# fail fast on connect instead of waiting the full read timeout per node.
_SCRAPE_CONNECT_TIMEOUT_SECONDS = 3

# DCGM profiling field names -- ratios in [0, 1] in the exporter's own
# output, converted to percentages here to match this codebase's other
# *Pct fact conventions (obs.gpu.utilAvgPct, etc.).
_TENSOR_ACTIVE_METRIC = "DCGM_FI_PROF_TENSOR_UTIL_RATIO"
_DRAM_ACTIVE_METRIC = "DCGM_FI_PROF_DRAM_UTIL_RATIO"
_SM_ACTIVE_METRIC = "DCGM_FI_PROF_SM_UTIL_RATIO"

# Names before dcgm-exporter 4.9.0 -> the ones above. Same fields and units.
_RENAMED_METRICS = {
    "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": _TENSOR_ACTIVE_METRIC,
    "DCGM_FI_PROF_DRAM_ACTIVE": _DRAM_ACTIVE_METRIC,
    "DCGM_FI_PROF_SM_ACTIVE": _SM_ACTIVE_METRIC,
}


# Labels DCGM Exporter adds to each GPU's samples in Kubernetes mode,
# naming the pod the GPU is assigned to. The pod_name/pod_namespace pair is
# what older exporters (and --use-old-namespace) emit.
_POD_LABELS = ("pod", "pod_name")
_NAMESPACE_LABELS = ("namespace", "pod_namespace")


@dataclass
class DCGMProfilingMetrics:
    """Average of DCGM's profiling counters over the GPUs assigned to one
    workload's pods, matched by the pod/namespace labels DCGM Exporter adds
    in Kubernetes mode. None for any field DCGM Exporter isn't running,
    isn't reachable, doesn't expose, or has no samples for this workload's
    pods -- never a default guess and never another workload's GPUs.
    """

    available: bool = False
    tensor_active_pct: Optional[float] = None
    dram_active_pct: Optional[float] = None
    sm_active_pct: Optional[float] = None


# Exporter pods with no Service in front: GKE's managed DCGM runs a
# DaemonSet "dcgm-exporter" in gke-managed-system, labeled
# app.kubernetes.io/name=gke-managed-dcgm-exporter, and creates no Service.
_DCGM_POD_NAME_PREFIXES = ("dcgm-exporter", "nvidia-dcgm-exporter")
_DCGM_POD_LABEL_KEYS = ("app.kubernetes.io/name", "app")


def _exporter_urls(pods: Any) -> dict[str, str]:
    """Scrape base URL of each exporter pod, keyed by its node."""
    urls: dict[str, str] = {}
    for pod in pods:
        pod_ip = pod.status.pod_ip if pod.status else None
        node_name = pod.spec.node_name if pod.spec else None
        if not pod_ip or not node_name:
            continue
        port = _DCGM_DEFAULT_PORT
        for container in (pod.spec.containers or []) if pod.spec else []:
            for p in container.ports or []:
                if p.name and "metrics" in p.name.lower():
                    port = p.container_port
        urls[node_name] = f"http://{pod_ip}:{port}"
    return urls


def _is_exporter_pod(pod: Any) -> bool:
    meta = pod.metadata
    # a terminating pod keeps phase Running; during a DaemonSet rollout it
    # would overwrite the new pod's URL on the same node
    if not meta or meta.deletion_timestamp:
        return False
    name = (meta.name or "").lower()
    if name.startswith(_DCGM_POD_NAME_PREFIXES):
        return True
    labels = meta.labels or {}
    return any("dcgm-exporter" in str(labels.get(k, "")).lower() for k in _DCGM_POD_LABEL_KEYS)


def discover_dcgm_exporter(k8s_client: Any) -> dict[str, str]:
    """Find DCGM Exporter pods and return the scrape base URL of each one,
    keyed by the node it runs on (e.g. {"gpu-node-1": "http://10.0.1.5:9400"}).
    First by a Service whose name looks like dcgm, then, if there is none
    (GKE's managed DCGM has no Service), by running pods whose name or app
    label looks like a dcgm-exporter. Not a Service's ClusterIP: kube-proxy
    would send each scrape to one random node's exporter. Empty if none is
    found. Never raises -- a failed listing is treated the same as "not found."
    """
    try:
        services = k8s_client.list_all_services()
    except Exception as e:
        logger.debug(f"Failed to list services for DCGM discovery: {e}")
        services = []

    for svc in services:
        name = (svc.metadata.name or "").lower() if svc.metadata else ""
        if not any(hint in name for hint in _DCGM_SERVICE_NAME_HINTS):
            continue

        selector = svc.spec.selector if svc.spec else None
        if not selector:
            continue
        label_selector = ",".join(f"{k}={v}" for k, v in sorted(selector.items()))
        try:
            pods = k8s_client.list_pods(svc.metadata.namespace, label_selector=label_selector)
        except Exception as e:
            logger.debug(f"Failed to list DCGM Exporter pods: {e}")
            continue

        urls = _exporter_urls(pods)
        if urls:
            return urls

    try:
        pods = k8s_client.list_all_pods(field_selector="status.phase=Running")
        return _exporter_urls(p for p in pods if _is_exporter_pod(p))
    except Exception as e:
        logger.debug(f"Failed to list pods for DCGM discovery: {e}")
        return {}


class DCGMCollector:
    """Scrapes a discovered DCGM Exporter's /metrics endpoint for the
    profiling counters nvidia-smi can't provide."""

    def __init__(self, timeout: int = 5) -> None:
        self.timeout = timeout
        self._parser = PrometheusMetricsParser()

    def scrape(self, base_url: str) -> Optional[str]:
        """Fetch one exporter pod's raw /metrics text, or None if it is
        unreachable or returns an error."""
        try:
            response = requests.get(
                f"{base_url}/metrics",
                timeout=(_SCRAPE_CONNECT_TIMEOUT_SECONDS, self.timeout),
            )
            response.raise_for_status()
        except Exception as e:
            logger.debug(f"DCGM Exporter unreachable at {base_url}: {e}")
            return None
        return response.text

    def collect(
        self, metrics_texts: list[str], namespace: str, pod_names: list[str]
    ) -> DCGMProfilingMetrics:
        """Average DCGM's profiling metrics over the GPUs whose pod/namespace
        labels match this workload's pods, across every exporter scraped.
        No matching samples -- exporter missing, not in Kubernetes mode, or
        the fields not exposed -- returns available=False with every value
        None, not another workload's or a node-wide number."""
        pods = set(pod_names)
        samples: dict[str, list[float]] = {}
        for text in metrics_texts:
            for name, labels, value in self._samples(text):
                pod = next((labels[k] for k in _POD_LABELS if labels.get(k)), None)
                pod_namespace = next((labels[k] for k in _NAMESPACE_LABELS if labels.get(k)), None)
                if pod not in pods or pod_namespace != namespace:
                    continue
                samples.setdefault(name, []).append(value)

        return self._to_metrics(samples)

    def collect_shared_gpu(self, metrics_texts: list[str]) -> DCGMProfilingMetrics:
        """Whole-GPU figures for a workload that shares a GPU without
        requesting it, so no sample carries its pod's label. Takes one scrape
        per node the workload runs on. Only nodes with a single GPU count: on
        the others nothing says which GPU the workload is on. Unavailable if
        any node can't be used (several GPUs, or split into MIG instances), and
        a metric is left out unless every node has it."""
        samples: dict[str, list[float]] = {}
        names_per_node: list[set[str]] = []
        for text in metrics_texts:
            gpus = set()
            names = set()
            for name, labels, value in self._samples(text):
                if "gpu" not in labels:
                    continue
                if labels.get("GPU_I_ID"):
                    return DCGMProfilingMetrics(available=False)
                gpus.add(labels["gpu"])
                names.add(name)
                samples.setdefault(name, []).append(value)
            if len(gpus) != 1:
                return DCGMProfilingMetrics(available=False)
            names_per_node.append(names)
        return self._to_metrics({
            name: values for name, values in samples.items()
            if all(name in names for names in names_per_node)
        })

    def _samples(self, text: str) -> Iterator[tuple[str, dict[str, str], float]]:
        """(name, labels, value) of every sample in a /metrics text, under the
        metrics' current names."""
        # Old names this exporter also sends under the new one: skip them
        duplicated = {
            old for old, new in _RENAMED_METRICS.items()
            if re.search(rf"^{new}\{{", text, re.MULTILINE)
        }
        for line in text.splitlines():
            match = self._parser.METRIC_LINE_PATTERN.match(line.strip())
            if not match or match.group("name") in duplicated:
                continue
            try:
                value = float(match.group("value"))
            except ValueError:
                continue
            labels = dict(self._parser.LABEL_PATTERN.findall(match.group("labels") or ""))
            name = match.group("name")
            yield _RENAMED_METRICS.get(name, name), labels, value

    def _to_metrics(self, samples: dict[str, list[float]]) -> DCGMProfilingMetrics:
        tensor_active = self._average(samples.get(_TENSOR_ACTIVE_METRIC))
        dram_active = self._average(samples.get(_DRAM_ACTIVE_METRIC))
        sm_active = self._average(samples.get(_SM_ACTIVE_METRIC))

        if tensor_active is None and dram_active is None and sm_active is None:
            return DCGMProfilingMetrics(available=False)

        return DCGMProfilingMetrics(
            available=True,
            tensor_active_pct=tensor_active,
            dram_active_pct=dram_active,
            sm_active_pct=sm_active,
        )

    def _average(self, samples: Optional[list[float]]) -> Optional[float]:
        """Average one metric's per-GPU samples, converting DCGM's [0, 1]
        ratio convention to a percentage."""
        if not samples:
            return None
        return round(100.0 * (sum(samples) / len(samples)), 1)
