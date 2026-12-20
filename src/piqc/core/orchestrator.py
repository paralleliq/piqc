"""
Scan orchestrator.

Coordinates the scanning process across namespaces, collecting
data from all sources and generating ModelSpec output.
"""

import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from kubernetes.client import V1Node

from piqc import __version__
from piqc.collectors.config_collector import ConfigCollector
from piqc.collectors.cpu_collector import CPUCollector
from piqc.collectors.dcgm_collector import DCGMCollector, discover_dcgm_exporter
from piqc.collectors.gpu_collector import GPUCollector, GPUMetrics
from piqc.collectors.vllm_api_client import (
    SCRAPE_INTERVAL_SECONDS,
    KubectlExecVLLMClient,
    VLLMAPIClient,
    VLLMRuntimeMetrics,
    discover_vllm_service,
)
from piqc.collectors.vllm_collector import VLLMCollector, derive_parallelism_strategy
from piqc.core.coverage import CoverageAnalyzer
from piqc.core.discovery import DeploymentDiscovery, classify_infra_pod
from piqc.core.k8s_client import K8sClient
from piqc.models.coverage import CoverageReport
from piqc.models.modelspec import (
    CollectionMetadata,
    CPUInfo,
    DataCompleteness,
    Endpoint,
    EngineInfo,
    GPUInfo,
    InferenceConfig,
    InferenceDeployment,
    KubernetesMetadata,
    MetadataInfo,
    ModelInfo,
    DCGMRuntimeState,
    ModelSpec,
    ResourceInfo,
    RuntimeState,
    VLLMRuntimeState,
)
from piqc.parsers.vllm_parser import VLLMParser
from piqc.utils.exceptions import CPUMetricsUnavailableError, GPUMetricsUnavailableError
from piqc.pricing import LivePrices
from piqc.utils.logger import get_logger
from piqc.utils.redaction import redact_pod_spec, redact_text


logger = get_logger(__name__)


@dataclass
class UnallocatedNodeInfo:
    """A node with GPU capacity that has no pods scheduled on it (or partially unallocated)."""

    node_name: str
    gpu_type: str        # e.g. "A100-SXM4-80GB"
    total_gpus: int      # total GPU capacity on the node
    allocated_gpus: int  # GPUs claimed by running pods
    unallocated_gpus: int
    # "spot" | "on-demand" from node labels; None when the labels don't say.
    capacity_type: Optional[str] = None
    # Live $/GPU/hr (--live-prices); None means use the built-in table.
    gpu_price: Optional[float] = None


@dataclass
class PendingGPUPod:
    """A pod that is Pending due to insufficient GPU resources.

    Represents active demand that cannot be satisfied given the current
    cluster GPU layout. When paired with fragmented nodes, this signals
    that rebalancing would unblock real workloads.
    """

    pod_name: str
    namespace: str
    gpus_needed: int
    pending_minutes: float   # how long the pod has been waiting
    parallelism_strategy: Optional[str] = None  # "tensor" | "pipeline" | None
    # The pod's own name. pod_name above is the owner (Deployment) name for
    # display, which replicas share, so it can't identify the pod.
    raw_pod_name: Optional[str] = None


@dataclass
class FragmentedNodeInfo:
    """A node with leftover GPU slots too small to fit any running model.

    Unlike a fully unallocated node, a fragmented node has pods scheduled
    but the remaining free GPUs cannot accommodate any model in the cluster
    (GPUs cannot be combined across nodes). The stranded slots are paid for
    but permanently unusable without rebalancing.
    """

    node_name: str
    gpu_type: str
    total_gpus: int
    allocated_gpus: int
    stranded_gpus: int        # free GPUs that cannot fit any known model
    min_model_gpus_needed: int  # smallest GPU footprint seen in the cluster
    # "spot" | "on-demand" from node labels; None when the labels don't say.
    capacity_type: Optional[str] = None
    # Live $/GPU/hr (--live-prices); None means use the built-in table.
    gpu_price: Optional[float] = None


@dataclass
class WorkloadPlacement:
    """Per-deployment node spread and node-pool GPU capacity -- the raw
    ingredient tensor_parallel_cross_node_v1 needs (placement.nodeCount,
    node.gpuCount) and no rule can see today, from a join between a
    deployment's own pod_names (InferenceDeployment already aggregates
    every pod across all replicas, not just one) and each pod's actual
    node assignment.
    """

    node_count: int
    node_gpu_count: Optional[int]  # None if no pod's node could be resolved
    # "spot" if any of the deployment's pods runs on a spot node,
    # "on-demand" if all of them run on nodes known to be on-demand, else
    # None (a node couldn't be looked up or its labels don't say).
    capacity_type: Optional[str] = None
    # Live $/GPU/hr averaged over the pods' nodes (--live-prices). None if any
    # of them has no live price: use the built-in table.
    gpu_price: Optional[float] = None


# Capacity labels and the values that mean spot / on-demand. Values are
# compared case-insensitively (EKS uses "SPOT" / "ON_DEMAND").
_CAPACITY_LABELS: dict[str, tuple[set[str], set[str]]] = {
    # label: (spot values, on-demand values)
    "cloud.google.com/gke-spot": ({"true"}, set()),
    "cloud.google.com/gke-preemptible": ({"true"}, set()),
    "eks.amazonaws.com/capacityType": ({"spot"}, {"on_demand"}),
    "karpenter.sh/capacity-type": ({"spot"}, {"on-demand"}),
    "kubernetes.azure.com/scalesetpriority": ({"spot"}, set()),
    "node.kubernetes.io/lifecycle": ({"spot"}, {"normal", "on-demand"}),  # kops / eksctl
    "spotinst.io/node-lifecycle": ({"spot"}, {"od"}),  # Spot Ocean
}

# Labels every node of a managed node pool carries. Those providers always
# add their spot label to spot nodes, so a pool node without one is on-demand.
_MANAGED_POOL_LABELS = (
    "cloud.google.com/gke-nodepool",  # GKE
    "kubernetes.azure.com/agentpool",  # AKS
)


def capacity_type_from_labels(labels: Optional[dict[str, str]]) -> Optional[str]:
    """"spot" or "on-demand" from the node's labels, or None when they don't
    say. "on-demand" needs positive evidence: a capacity label with an
    on-demand value, or a GKE/AKS pool node with no spot label. An unknown
    node is left unset rather than reported as on-demand."""
    labels = labels or {}
    on_demand = False
    for key, (spot_values, on_demand_values) in _CAPACITY_LABELS.items():
        value = str(labels.get(key, "")).lower()
        if value in spot_values:
            return "spot"
        if value in on_demand_values:
            on_demand = True
    if on_demand or any(key in labels for key in _MANAGED_POOL_LABELS):
        return "on-demand"
    return None


def _requests_nvidia_gpu(pod) -> bool:
    """True if any container asks for a whole GPU, a shared one
    (nvidia.com/gpu.shared) or a MIG instance (nvidia.com/mig-*)."""
    for container in (pod.spec.containers or []) + (pod.spec.init_containers or []):
        resources = container.resources
        if not resources:
            continue
        for key in {**(resources.limits or {}), **(resources.requests or {})}:
            if key.startswith(("nvidia.com/gpu", "nvidia.com/mig-")):
                return True
    return False


def _uses_gpu_without_request(pod) -> bool:
    """True if a pod uses the GPU through the NVIDIA runtime without an
    nvidia.com/gpu request: runtimeClassName nvidia, or NVIDIA_VISIBLE_DEVICES
    set in the pod spec. GPU infrastructure daemons (device plugin,
    dcgm-exporter, ...) are not counted.
    """
    spec = pod.spec
    if not spec or classify_infra_pod(pod):
        return False
    if "nvidia" in (spec.runtime_class_name or "").lower():
        return True
    for container in spec.containers or []:
        for env in container.env or []:
            if env.name == "NVIDIA_VISIBLE_DEVICES" and (env.value or "").lower() not in ("", "void", "none"):
                return True
    return False


class ScanResult:
    """Results from a scan operation."""

    def __init__(self) -> None:
        self.modelspecs: list[ModelSpec] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.duration_seconds: float = 0.0
        self.namespaces_scanned: int = 0
        self.pods_analyzed: int = 0
        self.deployments_found: int = 0
        self.unallocated_nodes: list[UnallocatedNodeInfo] = []
        self.fragmented_nodes: list[FragmentedNodeInfo] = []
        self.pending_gpu_pods: list[PendingGPUPod] = []
        # Keyed by "namespace/name" -- InferenceDeployment objects (which
        # carry pod_names) don't survive past ModelSpec conversion, so this
        # is computed before that conversion and looked back up by identity
        # once PIQCGenerator needs it per ModelSpec.
        self.workload_placements: dict[str, WorkloadPlacement] = {}
        # category -> names of the nodes its pods run on (distinct nodes,
        # not pods: two device plugin pods on one node is still one node).
        self.infra_pod_nodes: dict[str, set[str]] = {}
        self.coverage: Optional[CoverageReport] = None
        self.cloud_provider: Optional[str] = None
    
    def add_warning(self, message: str) -> None:
        """Add a warning message."""
        self.warnings.append(message)
        logger.warning(message)
    
    def add_error(self, message: str) -> None:
        """Add an error message."""
        self.errors.append(message)
        logger.error(message)


def detect_cloud_provider(nodes: list) -> Optional[str]:
    """Infer the cloud provider from node spec.providerID, the standard
    Kubernetes field cloud controller managers stamp on every node
    (aws:///..., gce://..., azure:///...). Absent or unrecognized means
    on-prem/bare-metal or a provider that doesn't set it (e.g. some
    self-managed GPU clouds) — reported as "on-prem / other" rather than
    guessed at, since a wrong guess is worse than an honest unknown."""
    for node in nodes:
        provider_id = getattr(node.spec, "provider_id", None) if node.spec else None
        if not provider_id:
            continue
        prefix = provider_id.split(":", 1)[0].lower()
        if prefix == "aws":
            return "aws"
        if prefix in ("gce", "gcp"):
            return "gcp"
        if prefix == "azure":
            return "azure"
        return prefix  # some other cloud controller — report its own prefix as-is
    return "on-prem / other"


class ScanOrchestrator:
    """
    Orchestrates the complete scanning process.
    
    Coordinates discovery, data collection, parsing, and ModelSpec
    generation across all namespaces.
    """
    
    def __init__(
        self,
        k8s_client: K8sClient,
        enable_exec: bool = True,
        enable_logs: bool = True,
        enable_runtime_collection: bool = False,
        enable_coverage: bool = False,
        workers: int = 5,
        timeout: int = 30,
        prices: Optional[LivePrices] = None,
        metrics_window: float = SCRAPE_INTERVAL_SECONDS,
    ) -> None:
        """
        Initialize the orchestrator.

        Args:
            k8s_client: Kubernetes client instance.
            enable_exec: Whether piqc may exec into pods at all: nvidia-smi,
                CPU stats, and the vLLM API when its pod IP isn't reachable.
            enable_logs: Whether to enable log reading.
            enable_runtime_collection: Whether to collect runtime metrics via vLLM API.
            enable_coverage: Whether to also produce a coverage report — what
                GPU infra, serving framework, and observability tooling piqc
                could see during this scan. A few extra read-only cluster
                checks beyond the normal scan; off by default.
            workers: Number of parallel workers for scanning.
            timeout: Timeout for individual operations.
            prices: Live GPU prices. None uses the built-in table.
            metrics_window: Seconds between the two /metrics scrapes.
        """
        self.k8s_client = k8s_client
        self.enable_exec = enable_exec
        self.enable_logs = enable_logs
        self.enable_runtime_collection = enable_runtime_collection
        self.enable_coverage = enable_coverage
        self.workers = workers
        self.timeout = timeout
        self.prices = prices
        self.metrics_window = metrics_window

        # Initialize components
        self.discovery = DeploymentDiscovery()
        self.coverage_analyzer = CoverageAnalyzer(k8s_client)
        self.config_collector = ConfigCollector()
        self.vllm_collector = VLLMCollector()
        self.gpu_collector = GPUCollector(k8s_client, exec_timeout=timeout)
        self.cpu_collector = CPUCollector(k8s_client, exec_timeout=timeout)
        self.dcgm_collector = DCGMCollector(timeout=timeout)

        self.vllm_parser = VLLMParser()

        # DCGM Exporter runs one pod per GPU node, not per deployment --
        # discover the exporters once per scan() call, scrape only the ones
        # on nodes hosting a deployment's pods (each at most once), then pick
        # that deployment's own GPUs out of the text by pod label. Deployments
        # may be processed in parallel threads, so the caches sit behind
        # locks. _reset_dcgm_cache() starts each scan fresh.
        self._dcgm_lock = threading.Lock()
        self._reset_dcgm_cache()

    def _reset_dcgm_cache(self) -> None:
        self._dcgm_exporters: Optional[dict[str, str]] = None  # node -> URL
        self._dcgm_pod_nodes: dict[str, str] = {}  # "namespace/pod" -> node
        self._dcgm_scrapes: dict[str, Optional[str]] = {}  # node -> text
        self._dcgm_scrape_locks: dict[str, threading.Lock] = {}

    def _get_dcgm_exporters(self) -> dict[str, str]:
        """Discover DCGM Exporter pods (node -> URL) and where every running
        pod is placed, once per scan() call. An empty result is cached too,
        so a missing exporter doesn't trigger a fresh service listing for
        every single deployment."""
        with self._dcgm_lock:
            if self._dcgm_exporters is None:
                exporters = discover_dcgm_exporter(self.k8s_client)
                if exporters:
                    try:
                        pods = self.k8s_client.list_all_pods(field_selector="status.phase=Running")
                    except Exception as e:
                        logger.debug(f"Could not list pods for DCGM node matching: {e}")
                        pods = []
                    for pod in pods:
                        if pod.metadata and pod.spec and pod.spec.node_name:
                            key = f"{pod.metadata.namespace}/{pod.metadata.name}"
                            self._dcgm_pod_nodes[key] = pod.spec.node_name
                self._dcgm_exporters = exporters
            return self._dcgm_exporters

    def _scrape_dcgm_node(self, node_name: str, url: str) -> Optional[str]:
        """Scrape one node's exporter at most once per scan, even when
        several threads ask for it at the same time."""
        with self._dcgm_lock:
            lock = self._dcgm_scrape_locks.setdefault(node_name, threading.Lock())
        with lock:
            if node_name not in self._dcgm_scrapes:
                self._dcgm_scrapes[node_name] = self.dcgm_collector.scrape(url)
            return self._dcgm_scrapes[node_name]

    def _get_dcgm_nodes(self, deployment: InferenceDeployment) -> set[Optional[str]]:
        """Nodes running this deployment's pods; None stands for a pod whose
        node isn't known."""
        return {
            self._dcgm_pod_nodes.get(f"{deployment.namespace}/{pod_name}")
            for pod_name in deployment.pod_names
        }

    def _get_dcgm_scrapes(self, deployment: InferenceDeployment) -> list[str]:
        """/metrics texts from the exporters on the nodes running this
        deployment's pods."""
        exporters = self._get_dcgm_exporters()
        nodes = self._get_dcgm_nodes(deployment)
        texts = [self._scrape_dcgm_node(node, exporters[node]) for node in sorted(n for n in nodes if n in exporters)]
        return [text for text in texts if text]

    def scan(
        self,
        namespaces: Optional[list[str]] = None,
    ) -> ScanResult:
        """
        Execute a full cluster scan.
        
        Args:
            namespaces: Specific namespaces to scan. If None, scans all.
            
        Returns:
            ScanResult with all collected data.
        """
        start_time = time.time()
        result = ScanResult()
        self._reset_dcgm_cache()  # re-discover fresh for this scan() call

        # Get namespaces to scan
        if namespaces:
            target_namespaces = namespaces
        else:
            try:
                target_namespaces = self.k8s_client.list_namespaces()
            except Exception as e:
                result.add_error(f"Failed to list namespaces: {e}")
                return result
        
        result.namespaces_scanned = len(target_namespaces)
        logger.info(f"Scanning {len(target_namespaces)} namespace(s)")
        
        # Discover all pods
        all_deployments: list[InferenceDeployment] = []
        
        for namespace in target_namespaces:
            try:
                deployments = self._scan_namespace(namespace, result)
                all_deployments.extend(deployments)
            except Exception as e:
                result.add_warning(f"Failed to scan namespace '{namespace}': {e}")
        
        # Group deployments
        grouped = self.discovery.group_deployments(all_deployments)
        result.deployments_found = len(grouped)

        logger.info(f"Found {len(grouped)} inference deployment(s)")

        # Node spread per deployment (tensor_parallel_cross_node_v1's
        # placement.nodeCount/node.gpuCount) -- must run on `grouped`
        # (InferenceDeployment, carries full pod_names) before ModelSpec
        # conversion below discards that.
        try:
            result.workload_placements = self._analyze_workload_placement(grouped)
        except Exception as e:
            result.add_warning(f"Workload placement analysis failed: {e}")
        
        # Generate ModelSpecs
        if self.workers > 1 and len(grouped) > 1:
            result.modelspecs = self._process_parallel(grouped, result)
        else:
            result.modelspecs = self._process_sequential(grouped, result)

        # Analyze node-level GPU allocation (unallocated = dark capacity)
        try:
            result.unallocated_nodes = self._analyze_node_capacity()
        except Exception as e:
            result.add_warning(f"Node capacity analysis failed: {e}")

        # Analyze fragmented GPU slots (free slots too small to fit any model)
        try:
            result.fragmented_nodes = self._analyze_fragmentation(
                result.unallocated_nodes, result.modelspecs
            )
        except Exception as e:
            result.add_warning(f"Fragmentation analysis failed: {e}")

        # Detect pending pods waiting for GPU resources
        try:
            result.pending_gpu_pods = self._analyze_pending_gpu_pods()
        except Exception as e:
            result.add_warning(f"Pending GPU pod analysis failed: {e}")

        # Coverage report — what GPU infra, serving framework, and
        # observability tooling piqc could see. Opt-in: a few extra
        # read-only cluster checks (API group discovery, ServiceMonitor
        # list, service list) beyond what a normal scan needs.
        if self.enable_coverage:
            try:
                total_nodes = len(self.k8s_client.list_nodes())
                result.coverage = self.coverage_analyzer.analyze(
                    infra_pod_nodes=result.infra_pod_nodes,
                    modelspecs=result.modelspecs,
                    total_nodes=total_nodes,
                )
            except Exception as e:
                result.add_warning(f"Coverage analysis failed: {e}")

        # Cloud provider, inferred from node.spec.providerID
        try:
            result.cloud_provider = detect_cloud_provider(self.k8s_client.list_nodes())
        except Exception as e:
            result.add_warning(f"Cloud provider detection failed: {e}")

        result.duration_seconds = time.time() - start_time

        return result
    
    def _scan_namespace(
        self,
        namespace: str,
        result: ScanResult,
    ) -> list[InferenceDeployment]:
        """Scan a single namespace for inference deployments."""
        logger.debug(f"Scanning namespace: {namespace}")
        
        # Get running pods
        pods = self.k8s_client.list_pods(
            namespace=namespace,
            field_selector="status.phase=Running",
        )
        
        running_pods = self.discovery.filter_running_pods(pods)
        result.pods_analyzed += len(running_pods)

        # Analyze each pod
        deployments: list[InferenceDeployment] = []

        for pod in running_pods:
            if self.enable_coverage:
                # GPU infra pods (dcgm-exporter, device plugins, ...) never
                # produce a deployment below — analyze_pod excludes them the
                # same as any other non-inference pod. This is the only place
                # that information exists at all, so it has to be captured
                # here or it's gone.
                category = classify_infra_pod(pod)
                if category:
                    node = (pod.spec.node_name if pod.spec else None) or (
                        pod.metadata.name if pod.metadata else None
                    )
                    result.infra_pod_nodes.setdefault(category, set()).add(node or "")

            deployment = self.discovery.analyze_pod(pod)
            if deployment:
                deployment.gpu_without_request = (
                    deployment.gpu_count == 0
                    and not _requests_nvidia_gpu(pod)
                    and _uses_gpu_without_request(pod)
                )
                deployments.append(deployment)

        return deployments
    
    def _process_sequential(
        self,
        deployments: list[InferenceDeployment],
        result: ScanResult,
    ) -> list[ModelSpec]:
        """Process deployments sequentially."""
        modelspecs: list[ModelSpec] = []
        
        for deployment in deployments:
            try:
                modelspec = self._generate_modelspec(deployment, result)
                modelspecs.append(modelspec)
            except Exception as e:
                result.add_warning(
                    f"Failed to process {deployment.namespace}/{deployment.name}: {e}"
                )
        
        return modelspecs
    
    def _process_parallel(
        self,
        deployments: list[InferenceDeployment],
        result: ScanResult,
    ) -> list[ModelSpec]:
        """Process deployments in parallel."""
        modelspecs: list[ModelSpec] = []
        
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            future_to_deployment = {
                executor.submit(self._generate_modelspec, dep, result): dep
                for dep in deployments
            }
            
            for future in as_completed(future_to_deployment):
                deployment = future_to_deployment[future]
                try:
                    modelspec = future.result()
                    modelspecs.append(modelspec)
                except Exception as e:
                    result.add_warning(
                        f"Failed to process {deployment.namespace}/{deployment.name}: {e}"
                    )
        
        return modelspecs
    
    def _generate_modelspec(
        self,
        deployment: InferenceDeployment,
        result: ScanResult,
    ) -> ModelSpec:
        """Generate a ModelSpec for a single deployment."""
        import time as _time
        start_time = _time.time()
        
        logger.debug(f"Generating ModelSpec for {deployment.namespace}/{deployment.name}")
        
        # Initialize tracking flags
        has_gpu_metrics = False
        gpu_infos: list[GPUInfo] = []
        warnings: list[str] = []
        errors: list[str] = []
        
        # If no GPU resource request but FAKE_GPU env vars are present (test workloads),
        # use the env vars to synthesize GPU info directly without exec.
        if deployment.gpu_count == 0 and deployment.env_vars.get("FAKE_GPU_MODEL"):
            fake_count = int(deployment.env_vars.get("FAKE_GPU_COUNT", "1"))
            fake_model = deployment.env_vars["FAKE_GPU_MODEL"]
            fake_util = deployment.env_vars.get("FAKE_GPU_UTILIZATION")
            fake_mem_total = deployment.env_vars.get("FAKE_GPU_MEMORY_TOTAL")
            fake_mem_used = deployment.env_vars.get("FAKE_GPU_MEMORY_USED")
            for i in range(fake_count):
                gpu_infos.append(GPUInfo(
                    index=i,
                    type=fake_model,
                    memory_total=fake_mem_total if fake_mem_total else None,
                    memory_used=fake_mem_used if fake_mem_used else None,
                    utilization=int(fake_util) if fake_util else None,
                ))
            has_gpu_metrics = bool(gpu_infos)

        # Collect GPU metrics if enabled
        if self.enable_exec and deployment.gpu_count > 0:
            for pod_name in deployment.pod_names[:1]:  # Just first pod for now
                try:
                    gpu_metrics = self.gpu_collector.collect(
                        pod_name=pod_name,
                        namespace=deployment.namespace,
                        container=deployment.container_name,
                    )
                    if gpu_metrics:
                        has_gpu_metrics = True
                        gpu_infos.extend(
                            self._convert_gpu_metrics(gpu_metrics, pod_name)
                        )
                except GPUMetricsUnavailableError as e:
                    warnings.append(f"{deployment.name}: {e.reason or 'GPU metrics unavailable'}")
                except Exception as e:
                    warnings.append(f"{deployment.name}: GPU collection failed - {e}")

        # Fallback: if no GPU info from nvidia-smi, infer GPU type from node labels
        if not gpu_infos and deployment.gpu_count > 0:
            try:
                node = self._get_pod_node(deployment)
                if node:
                    node_labels = node.metadata.labels or {}
                    gpu_type = (
                        node_labels.get("nvidia.com/gpu.product")
                        or node_labels.get("cloud.google.com/gke-accelerator")
                        or node_labels.get("node.kubernetes.io/instance-type")
                        or "unknown"
                    )
                    for i in range(deployment.gpu_count):
                        gpu_infos.append(GPUInfo(
                            index=i,
                            type=gpu_type,
                            memory_total=None,
                            node=node.metadata.name,
                        ))
                    has_gpu_metrics = bool(gpu_infos)
                    logger.debug(f"Inferred GPU type from node labels: {gpu_type}")
            except Exception as e:
                logger.debug(f"Failed to infer GPU type from node: {e}")

        # Shared GPU with no request: the node says which GPU model it is, but
        # not how much of it this deployment uses, so gpu_infos stays empty.
        node_gpu_type: Optional[str] = None
        if deployment.gpu_without_request:
            try:
                node = self._get_pod_node(deployment)
                if node:
                    node_gpu_type = (node.metadata.labels or {}).get("nvidia.com/gpu.product")
            except Exception as e:
                logger.debug(f"Failed to read the shared GPU type from node: {e}")

        # Collect CPU metrics if enabled
        cpu_info: Optional[CPUInfo] = None
        has_cpu_metrics = False
        if self.enable_exec and deployment.pod_names:
            pod_name = deployment.pod_names[0]
            try:
                cpu_metrics = self.cpu_collector.collect(
                    pod_name=pod_name,
                    namespace=deployment.namespace,
                    container=deployment.container_name,
                )
                if cpu_metrics:
                    has_cpu_metrics = True
                    cpu_info = CPUInfo(
                        utilization_percent=cpu_metrics.utilization_percent,
                        iowait_percent=cpu_metrics.iowait_percent,
                        cpu_count=cpu_metrics.cpu_count,
                        pod_name=pod_name,
                    )
            except CPUMetricsUnavailableError as e:
                warnings.append(f"{deployment.name}: {e.reason or 'CPU metrics unavailable'}")
            except Exception as e:
                warnings.append(f"{deployment.name}: CPU collection failed - {e}")

        # Parse framework-specific configuration
        model_info, inference_config = self._parse_config(deployment)
        
        # Build endpoints
        container_config = None
        endpoints: list[Endpoint] = []
        
        if deployment.pod_names:
            pods = self.k8s_client.list_pods(
                namespace=deployment.namespace,
                field_selector=f"metadata.name={deployment.pod_names[0]}",
            )
            if pods:
                container_config = self.config_collector.collect_container_config(
                    pods[0], deployment.container_name
                )
                if container_config:
                    endpoint_infos = self.config_collector.detect_endpoints(container_config)
                    endpoints = [
                        Endpoint(
                            type=e.type,
                            port=e.port,
                            path=e.path,
                            url=e.url,
                        )
                        for e in endpoint_infos
                    ]
        
        # Build resource info
        resource_info = ResourceInfo(
            replicas=deployment.replicas,
            gpus=gpu_infos,
            gpu_without_request=deployment.gpu_without_request or None,
            node_gpu_type=node_gpu_type,
            cpu=cpu_info,
            gpu_memory_utilization=None,
            cpu_request=deployment.cpu_request,
            cpu_limit=container_config.cpu_limit if container_config else None,
            memory_request=deployment.memory_request,
            memory_limit=container_config.memory_limit if container_config else None,
        )
        
        # Parse image tag
        image = deployment.container_image or ""
        image_parts = image.rsplit(":", 1)
        image_tag = image_parts[1] if len(image_parts) > 1 else None
        
        # Collect runtime metrics via vLLM API
        runtime_state: Optional[RuntimeState] = None
        has_runtime_metrics = False
        engine_version: Optional[str] = None  # from the engine's own /version
        
        if self.enable_runtime_collection and deployment.framework == "vllm":
            for pod_name in deployment.pod_names[:1]:
                try:
                    service_info = discover_vllm_service(
                        self.k8s_client,
                        deployment.namespace,
                        pod_name,
                        container_args=deployment.container_args,
                        container=deployment.container_name,
                        allow_exec=self.enable_exec,
                    )
                    if service_info:
                        access_method, port = service_info
                        
                        # Choose appropriate API client based on access method
                        if access_method == "kubectl-exec":
                            api_client = KubectlExecVLLMClient(
                                k8s_client=self.k8s_client,
                                namespace=deployment.namespace,
                                pod_name=pod_name,
                                port=port,
                                timeout=self.timeout,
                                scrape_interval=self.metrics_window,
                                container=deployment.container_name,
                            )
                            collection_method = "vllm-api-kubectl-exec"
                        else:
                            # Direct HTTP access
                            api_client = VLLMAPIClient(
                                access_method,
                                timeout=self.timeout,
                                scrape_interval=self.metrics_window,
                            )
                            collection_method = "vllm-api"
                        
                        vllm_metrics = api_client.get_runtime_metrics()
                        logger.debug(f"Runtime metrics api_available={vllm_metrics.api_available} health={vllm_metrics.health_status} model={vllm_metrics.loaded_model}")

                        if vllm_metrics.api_available:
                            has_runtime_metrics = True
                            engine_version = vllm_metrics.engine_version
                            runtime_state = RuntimeState(
                                collection_method=collection_method,
                                vllm=VLLMRuntimeState(
                                    loaded_model=redact_text(vllm_metrics.loaded_model or "") or None,
                                    requests_running=vllm_metrics.requests.running,
                                    requests_waiting=vllm_metrics.requests.waiting,
                                    requests_swapped=vllm_metrics.requests.swapped,
                                    ttft_p50=vllm_metrics.latency.ttft_p50,
                                    ttft_p95=vllm_metrics.latency.ttft_p95,
                                    ttft_p99=vllm_metrics.latency.ttft_p99,
                                    tpot_p50=vllm_metrics.latency.tpot_p50,
                                    tpot_p95=vllm_metrics.latency.tpot_p95,
                                    e2e_p50=vllm_metrics.latency.e2e_p50,
                                    e2e_p95=vllm_metrics.latency.e2e_p95,
                                    e2e_p99=vllm_metrics.latency.e2e_p99,
                                    prompt_tokens_per_sec=vllm_metrics.throughput.prompt_tokens_per_second,
                                    generation_tokens_per_sec=vllm_metrics.throughput.generation_tokens_per_second,
                                    requests_per_sec=vllm_metrics.requests.requests_per_second,
                                    requests_finished_in_window=vllm_metrics.requests.requests_finished_in_window,
                                    prompt_tokens_total=vllm_metrics.throughput.prompt_tokens_total,
                                    prompt_tokens_p95=vllm_metrics.throughput.prompt_tokens_p95,
                                    prompt_tokens_p50=vllm_metrics.throughput.prompt_tokens_p50,
                                    generation_tokens_total=vllm_metrics.throughput.generation_tokens_total,
                                    generation_tokens_p50=vllm_metrics.throughput.generation_tokens_p50,
                                    generation_tokens_p95=vllm_metrics.throughput.generation_tokens_p95,
                                    gpu_cache_usage_percent=vllm_metrics.cache.gpu_cache_usage_percent,
                                    cpu_cache_usage_percent=vllm_metrics.cache.cpu_cache_usage_percent,
                                    prefix_cache_hit_rate=vllm_metrics.cache.prefix_cache_hit_rate,
                                    api_available=True,
                                    health_status=vllm_metrics.health_status,
                                    collection_timestamp=vllm_metrics.collection_timestamp.isoformat() + "Z",
                                ),
                            )
                        else:
                            warnings.append(f"{deployment.name}: vLLM API not available")
                    elif not self.enable_exec:
                        warnings.append(
                            f"{deployment.name}: no vLLM runtime metrics, vLLM couldn't be reached "
                            "over the pod IP and pod exec is off (--no-exec)"
                        )
                    else:
                        warnings.append(f"{deployment.name}: Could not discover vLLM service endpoint")
                except Exception as e:
                    warnings.append(f"{deployment.name}: Runtime metrics collection failed - {e}")

        # DCGM profiling metrics -- framework-agnostic (unlike the vLLM
        # block above), attempted for any GPU workload when runtime
        # collection is enabled. Only the exporters on this deployment's
        # nodes are scraped (cached per node per scan); here we keep only the
        # samples for this deployment's own pods.
        if self.enable_runtime_collection:
            dcgm_scrapes = self._get_dcgm_scrapes(deployment)
            dcgm_metrics = self.dcgm_collector.collect(
                dcgm_scrapes, deployment.namespace, deployment.pod_names
            )
            # A shared GPU isn't labelled with this deployment's pods; report
            # the whole GPU's figures, kept apart from the per-workload ones.
            # Only if every node was scraped: one must not stand in for another.
            node_level = (
                not dcgm_metrics.available
                and deployment.gpu_without_request
                and len(dcgm_scrapes) == len(self._get_dcgm_nodes(deployment))
            )
            if node_level:
                dcgm_metrics = self.dcgm_collector.collect_shared_gpu(dcgm_scrapes)
            if dcgm_metrics.available:
                dcgm_state = DCGMRuntimeState(
                    available=True,
                    tensor_active_pct=dcgm_metrics.tensor_active_pct,
                    dram_active_pct=dcgm_metrics.dram_active_pct,
                    sm_active_pct=dcgm_metrics.sm_active_pct,
                )
                if runtime_state is None:
                    runtime_state = RuntimeState(collection_method="dcgm-exporter")
                if node_level:
                    runtime_state.node_dcgm = dcgm_state
                else:
                    runtime_state.dcgm = dcgm_state

        # Calculate duration
        duration_seconds = _time.time() - start_time
        if duration_seconds < 1:
            duration_str = f"{duration_seconds * 1000:.0f}ms"
        else:
            duration_str = f"{duration_seconds:.2f}s"
        
        # Build ModelSpec
        modelspec = ModelSpec(
            metadata=MetadataInfo(
                name=deployment.name,
                namespace=deployment.namespace,
                labels=redact_pod_spec(deployment.labels),
                annotations={},
                collection_timestamp=datetime.utcnow().isoformat() + "Z",
                collector_version=__version__,
            ),
            model=model_info,
            engine=EngineInfo(
                name=deployment.framework,
                version=engine_version,
                framework=None,
                detection_confidence=deployment.confidence,
            ),
            inference=inference_config,
            resources=resource_info,
            endpoints=endpoints,
            kubernetes=KubernetesMetadata(
                deployment_type=deployment.deployment_type,
                cluster_name=self.k8s_client.cluster_name,
                creation_timestamp=deployment.created_at.isoformat() if deployment.created_at else None,
                image=image,
                image_tag=image_tag,
                pod_spec_snapshot=deployment.pod_spec_snapshot,
            ),
            runtime_state=runtime_state,
            collection=CollectionMetadata(
                mode="incluster" if self.k8s_client.context == "in-cluster" else "remote",
                duration=duration_str,
                warnings=warnings,
                errors=errors,
                data_completeness=DataCompleteness(
                    static_config=True,
                    gpu_metrics=has_gpu_metrics,
                    cpu_metrics=has_cpu_metrics,
                    runtime_metrics=has_runtime_metrics,
                ),
            ),
        )
        
        return modelspec
    
    def _get_pod_node(self, deployment: InferenceDeployment) -> Optional[V1Node]:
        """The node running the deployment's first pod, or None."""
        pods = self.k8s_client.list_pods(
            namespace=deployment.namespace,
            field_selector=f"metadata.name={deployment.pod_names[0]}",
        )
        if not pods or not pods[0].spec or not pods[0].spec.node_name:
            return None
        node_name = pods[0].spec.node_name
        return next(
            (n for n in self.k8s_client.list_nodes() if n.metadata.name == node_name), None
        )

    def _parse_config(
        self,
        deployment: InferenceDeployment,
    ) -> tuple[ModelInfo, InferenceConfig]:
        """Parse configuration based on detected framework."""
        if deployment.framework == "vllm":
            vllm_config = self.vllm_collector.collect(
                env_vars=deployment.env_vars,
                container_args=deployment.container_args,
                has_command=deployment.container_has_command,
            )
            model_info = self.vllm_parser.parse_model_info(vllm_config)
            inference_config = self.vllm_parser.parse_inference_config(vllm_config)
            return model_info, inference_config
        
        # Unknown framework - return minimal info
        return (
            ModelInfo(
                name=None,
                source=None,
                confidence=0.0,
                identification_method="none",
            ),
            InferenceConfig(),
        )
    
    def _convert_gpu_metrics(
        self,
        metrics: list[GPUMetrics],
        pod_name: str,
    ) -> list[GPUInfo]:
        """Convert GPU metrics to GPUInfo models."""
        return [
            GPUInfo(
                index=m.gpu_index,
                type=m.gpu_model,
                memory_total=m.to_memory_str(m.memory_total_mb),
                memory_used=m.to_memory_str(m.memory_used_mb),
                utilization=m.utilization_percent,
                temperature=m.temperature_celsius,
                power_draw=m.power_draw_watts,
                memory_bandwidth_util_pct=m.memory_utilization_percent,
                pod_name=pod_name,
            )
            for m in metrics
        ]

    def _node_gpu_price(self, node: V1Node) -> Optional[float]:
        """Live $/GPU/hr of a node, or None if it isn't known."""
        if self.prices is None:
            return None
        labels = node.metadata.labels or {}
        return self.prices.price(
            detect_cloud_provider([node]), labels, capacity_type_from_labels(labels)
        )

    def _analyze_workload_placement(
        self, deployments: list[InferenceDeployment]
    ) -> dict[str, WorkloadPlacement]:
        """For each deployment, count the distinct nodes its pods actually
        landed on and the GPU capacity of the node hosting most of them.

        Must run on InferenceDeployment objects (which carry the full
        pod_names list, aggregated across every replica by
        DeploymentDiscovery.group_deployments), not ModelSpecs -- GPU
        metrics collection only ever inspects a deployment's first pod
        ("Just first pod for now"), so a ModelSpec's own GPUInfo list can't
        be used to reconstruct which nodes the *other* replicas are on.

        Uses one list_all_pods() call to build a single pod -> node map,
        the same field_selector and iteration shape _analyze_node_capacity()
        and _analyze_pending_gpu_pods() already use -- kept as its own
        independent call rather than sharing a cache, matching how those
        two also each fetch pods separately today.
        """
        try:
            all_pods = self.k8s_client.list_all_pods(
                field_selector="status.phase=Running",
            )
        except Exception as e:
            logger.debug(f"Could not list pods for placement analysis: {e}")
            return {}

        pod_node: dict[str, str] = {}
        for pod in all_pods:
            if not pod.metadata or not pod.spec or not pod.spec.node_name:
                continue
            pod_node[f"{pod.metadata.namespace}/{pod.metadata.name}"] = pod.spec.node_name

        try:
            nodes = self.k8s_client.list_nodes()
        except Exception as e:
            logger.debug(f"Could not list nodes for placement analysis: {e}")
            nodes = []

        node_gpu_totals: dict[str, int] = {}
        node_capacity_types: dict[str, Optional[str]] = {}
        node_prices: dict[str, Optional[float]] = {}
        for node in nodes:
            if node.metadata and node.metadata.name:
                node_capacity_types[node.metadata.name] = capacity_type_from_labels(
                    node.metadata.labels
                )
                node_prices[node.metadata.name] = self._node_gpu_price(node)
            if not node.status or not node.status.allocatable:
                continue
            total_gpus = int(node.status.allocatable.get("nvidia.com/gpu", "0"))
            if total_gpus > 0:
                node_gpu_totals[node.metadata.name] = total_gpus

        placements: dict[str, WorkloadPlacement] = {}
        for deployment in deployments:
            node_names = [
                pod_node[key]
                for pod_name in deployment.pod_names
                if (key := f"{deployment.namespace}/{pod_name}") in pod_node
            ]
            if not node_names:
                continue

            # Node hosting the most of this deployment's pods -- the
            # representative node pool for node.gpuCount when pods span
            # more than one node (heterogeneous pools are rare, and this
            # picks the node type most of the deployment actually landed
            # on rather than an arbitrary one).
            most_common_node = Counter(node_names).most_common(1)[0][0]

            # Any replica on spot makes the workload preemptible, and its
            # on-demand price only an upper bound, so one spot node is enough.
            # On-demand only if every node is known to be on-demand.
            capacity_types = {node_capacity_types.get(n) for n in node_names}
            capacity_type = None
            if "spot" in capacity_types:
                capacity_type = "spot"
            elif capacity_types == {"on-demand"}:
                capacity_type = "on-demand"

            pod_prices = [node_prices.get(n) for n in node_names]
            known_prices = [p for p in pod_prices if p is not None]

            placements[f"{deployment.namespace}/{deployment.name}"] = WorkloadPlacement(
                node_count=len(set(node_names)),
                node_gpu_count=node_gpu_totals.get(most_common_node),
                capacity_type=capacity_type,
                gpu_price=(
                    sum(known_prices) / len(known_prices)
                    if len(known_prices) == len(pod_prices)
                    else None
                ),
            )

        return placements

    def _analyze_node_capacity(self) -> list[UnallocatedNodeInfo]:
        """
        Compare node GPU capacity against allocated GPU requests.

        Returns nodes where GPU capacity exceeds what running pods have claimed,
        representing dark/unallocated capacity that is still being paid for.
        """
        nodes = self.k8s_client.list_nodes()
        if not nodes:
            return []

        # Sum GPU requests per node across all pods bound to a node that
        # haven't finished (all namespaces). Not just Running: a Pending pod
        # that is already scheduled (init container downloading weights,
        # big image pull) holds its GPUs too. If the pod list fails, let it
        # raise: scan() turns that into a warning and skips this analysis,
        # instead of treating every GPU node as having zero allocations.
        allocated_per_node: dict[str, int] = {}
        all_pods = self.k8s_client.list_all_pods(
            field_selector="status.phase!=Succeeded,status.phase!=Failed",
        )

        # Nodes running a pod that reaches the GPU through the NVIDIA runtime
        # without requesting nvidia.com/gpu (e.g. vLLM pods sharing one GPU
        # via --gpu-memory-utilization). The GPU is in use, so never report
        # these nodes as unallocated.
        shared_gpu_nodes: set[str] = set()

        for pod in all_pods:
            node_name = pod.spec.node_name if pod.spec else None
            if not node_name:
                continue
            if _uses_gpu_without_request(pod):
                shared_gpu_nodes.add(node_name)
            for container in (pod.spec.containers or []):
                if not container.resources or not container.resources.requests:
                    continue
                gpu_req = container.resources.requests.get("nvidia.com/gpu", "0")
                try:
                    allocated_per_node[node_name] = (
                        allocated_per_node.get(node_name, 0) + int(gpu_req)
                    )
                except ValueError:
                    pass

        unallocated: list[UnallocatedNodeInfo] = []

        for node in nodes:
            if not node.status or not node.status.allocatable:
                continue

            total_gpus = int(node.status.allocatable.get("nvidia.com/gpu", "0"))
            if total_gpus == 0:
                continue

            node_name = node.metadata.name
            if node_name in shared_gpu_nodes:
                continue
            allocated = allocated_per_node.get(node_name, 0)
            free = total_gpus - allocated

            if free > 0:
                # Detect GPU type from node labels (best-effort)
                labels = node.metadata.labels or {}
                gpu_type = (
                    labels.get("nvidia.com/gpu.product")
                    or labels.get("cloud.google.com/gke-accelerator")
                    or labels.get("node.kubernetes.io/instance-type")
                    or "unknown"
                )
                unallocated.append(
                    UnallocatedNodeInfo(
                        node_name=node_name,
                        gpu_type=gpu_type,
                        total_gpus=total_gpus,
                        allocated_gpus=allocated,
                        unallocated_gpus=free,
                        capacity_type=capacity_type_from_labels(labels),
                        gpu_price=self._node_gpu_price(node),
                    )
                )

        return unallocated

    def _analyze_fragmentation(
        self,
        unallocated_nodes: list[UnallocatedNodeInfo],
        modelspecs: list[ModelSpec],
    ) -> list[FragmentedNodeInfo]:
        """Identify nodes with stranded GPU slots that cannot fit any running model.

        A fragmented node has free GPU slots, but the count is smaller than
        the minimum GPU footprint of any GPU workload in the cluster. Because
        GPUs cannot be shared across nodes, those slots are permanently unusable
        until the node is rebalanced.

        Args:
            unallocated_nodes: Nodes with at least one free GPU slot (from
                _analyze_node_capacity).
            modelspecs: Discovered vLLM model deployments (used as one source
                of GPU footprints; all running GPU pods are also consulted).

        Returns:
            List of FragmentedNodeInfo for nodes with stranded slots.
        """
        if not unallocated_nodes:
            return []

        # Derive minimum GPU count from ALL running pods requesting GPUs —
        # not just discovered vLLM modelspecs. This catches any GPU workload
        # in the cluster, including non-vLLM frameworks.
        gpu_footprints: list[int] = []

        try:
            all_pods = self.k8s_client.list_all_pods(
                field_selector="status.phase=Running",
            )
            for pod in all_pods:
                pod_gpus = 0
                for container in (pod.spec.containers if pod.spec else []) or []:
                    if not container.resources or not container.resources.requests:
                        continue
                    gpu_req = container.resources.requests.get("nvidia.com/gpu", "0")
                    try:
                        pod_gpus += int(gpu_req)
                    except ValueError:
                        pass
                if pod_gpus > 0:
                    gpu_footprints.append(pod_gpus)
        except Exception as e:
            logger.debug(f"Could not list pods for fragmentation analysis: {e}")

        # Also include modelspec GPU counts as a fallback / supplement.
        for spec in modelspecs:
            if spec.resources and spec.resources.gpus:
                count = len(spec.resources.gpus)
                if count > 0:
                    gpu_footprints.append(count)

        if not gpu_footprints:
            # No GPU workloads found — cannot determine fragmentation threshold.
            logger.debug("Fragmentation analysis skipped: no GPU workloads found in cluster")
            return []

        min_model_gpus = min(gpu_footprints)
        logger.debug(f"Fragmentation threshold: min model GPU footprint = {min_model_gpus}")

        fragmented: list[FragmentedNodeInfo] = []
        for node in unallocated_nodes:
            if node.unallocated_gpus < min_model_gpus:
                # Free slots exist but cannot accommodate even the smallest model.
                fragmented.append(
                    FragmentedNodeInfo(
                        node_name=node.node_name,
                        gpu_type=node.gpu_type,
                        total_gpus=node.total_gpus,
                        allocated_gpus=node.allocated_gpus,
                        stranded_gpus=node.unallocated_gpus,
                        min_model_gpus_needed=min_model_gpus,
                        capacity_type=node.capacity_type,
                        gpu_price=node.gpu_price,
                    )
                )
                logger.debug(
                    f"Fragmented node {node.node_name}: "
                    f"{node.unallocated_gpus} free GPU(s) < {min_model_gpus} needed"
                )

        return fragmented

    def _analyze_pending_gpu_pods(self) -> list[PendingGPUPod]:
        """Find pods that are Pending due to insufficient GPU resources.

        Reads all Pending pods and checks whether they are requesting GPUs.
        These represent active demand that the cluster cannot currently satisfy —
        the strongest signal that fragmentation or capacity is blocking real work.

        Returns:
            List of PendingGPUPod for pods waiting for GPU resources.
        """
        from datetime import timezone

        try:
            all_pods = self.k8s_client.list_all_pods(
                field_selector="status.phase=Pending",
            )
        except Exception as e:
            logger.debug(f"Could not list pending pods: {e}")
            return []

        pending: list[PendingGPUPod] = []
        now = datetime.now(timezone.utc)

        for pod in all_pods:
            if not pod.spec:
                continue

            # Already bound to a node: it holds its GPUs (still starting up,
            # e.g. pulling an image), so it isn't blocked demand.
            if pod.spec.node_name:
                continue

            # Sum GPU requests across all containers in this pod
            gpus_needed = 0
            for container in (pod.spec.containers or []):
                if not container.resources or not container.resources.requests:
                    continue
                gpu_req = container.resources.requests.get("nvidia.com/gpu", "0")
                try:
                    gpus_needed += int(gpu_req)
                except ValueError:
                    pass

            if gpus_needed == 0:
                continue

            # Calculate how long the pod has been pending
            pending_minutes = 0.0
            if pod.metadata and pod.metadata.creation_timestamp:
                created_at = pod.metadata.creation_timestamp
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=timezone.utc)
                pending_minutes = (now - created_at).total_seconds() / 60.0

            # Use owner reference (deployment/replicaset name) if available,
            # otherwise strip the two hash suffixes from the pod name.
            raw_name = pod.metadata.name if pod.metadata else "unknown"
            owner_name = None
            if pod.metadata and pod.metadata.owner_references:
                for ref in pod.metadata.owner_references:
                    if ref.kind == "ReplicaSet" and ref.name:
                        # ReplicaSet name is deployment-name + one hash — strip it
                        parts = ref.name.rsplit("-", 1)
                        owner_name = parts[0] if len(parts) > 1 else ref.name
                        break
            pod_name = owner_name or raw_name
            namespace = pod.metadata.namespace if pod.metadata else "unknown"

            # fragmentation_v1 is gated on deployment.parallelismStrategy ==
            # "tensor" specifically -- a Pending pod was never scheduled, so
            # there's no running container to introspect, but the pod SPEC
            # (env vars, command/args) exists in the API regardless of
            # scheduling state, the same source a running pod's parallelism
            # facts already come from (see PIQCGenerator._extract_runtime_facts).
            container = self.discovery._get_main_container(pod)
            container_args = (
                list((container.command or []) + (container.args or [])) if container else []
            )
            env_vars = self.discovery._extract_env_vars(pod)
            vllm_config = self.vllm_collector.collect(
                env_vars=env_vars,
                container_args=container_args,
                has_command=bool(container.command) if container else True,
            )
            parallelism_strategy = derive_parallelism_strategy(
                vllm_config.tensor_parallel_size, vllm_config.pipeline_parallel_size
            )

            pending.append(
                PendingGPUPod(
                    pod_name=pod_name,
                    namespace=namespace,
                    gpus_needed=gpus_needed,
                    pending_minutes=pending_minutes,
                    parallelism_strategy=parallelism_strategy,
                    raw_pod_name=raw_name,
                )
            )
            logger.debug(
                f"Pending GPU pod {namespace}/{pod_name}: "
                f"needs {gpus_needed} GPU(s), waiting {pending_minutes:.1f} min"
            )

        return pending
