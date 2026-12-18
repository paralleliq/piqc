"""
vLLM API client for runtime metrics collection.

Collects dynamic runtime data from vLLM inference servers via their
OpenAI-compatible API and Prometheus metrics endpoints.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import requests

from piqc.utils.logger import get_logger


logger = get_logger(__name__)

# Optional vLLM API key (vLLM --api-key). Only /v1/* routes need it; /health
# and /metrics stay open, so the model name can also come from /metrics labels.
API_KEY_ENV = "PIQC_VLLM_API_KEY"

_MODEL_NAME_LABEL = re.compile(r'^vllm[:_][^{\s]*\{[^}]*\bmodel_name="([^"]+)"', re.MULTILINE)


def model_name_from_metrics(metrics_text: str) -> Optional[str]:
    """Return the first model_name label on a vllm metric, or None."""
    match = _MODEL_NAME_LABEL.search(metrics_text or "")
    return match.group(1) if match else None


# /version is only a nice-to-have, so it gets a short timeout of its own.
VERSION_TIMEOUT_SECONDS = 3


def version_from_response(text: Optional[str]) -> Optional[str]:
    """Return the "version" field of a vLLM /version body, or None."""
    try:
        version = json.loads(text or "").get("version")
    except (ValueError, TypeError, AttributeError):
        return None
    if isinstance(version, str) and version.strip():
        return version.strip()
    return None


def _redact(text: str, secret: Optional[str]) -> str:
    """Strip a secret out of text before it is logged."""
    return text.replace(secret, "***") if secret else text


# =============================================================================
# Data Structures for vLLM Runtime Metrics
# =============================================================================


@dataclass
class VLLMRequestMetrics:
    """Metrics about request queue and processing."""

    running: int = 0
    waiting: int = 0
    swapped: int = 0
    success_total: int = 0
    # Finished requests per second between the two /metrics scrapes. None
    # when it can't be measured (only one scrape, counter missing or reset).
    requests_per_second: Optional[float] = None
    # How many requests finished in that window; the rate is only as good
    # as this count (a short window sees whole completions only).
    requests_finished_in_window: Optional[int] = None


@dataclass
class VLLMLatencyMetrics:
    """Latency metrics with percentiles (in seconds)."""

    ttft_p50: Optional[float] = None  # Time to First Token
    ttft_p95: Optional[float] = None
    ttft_p99: Optional[float] = None
    tpot_p50: Optional[float] = None  # Time Per Output Token
    tpot_p95: Optional[float] = None
    e2e_p50: Optional[float] = None  # End-to-End
    e2e_p95: Optional[float] = None
    e2e_p99: Optional[float] = None


@dataclass
class VLLMThroughputMetrics:
    """Throughput and token processing metrics."""

    prompt_tokens_total: int = 0
    generation_tokens_total: int = 0
    # None when it can't be measured (only one /metrics scrape succeeded)
    prompt_tokens_per_second: Optional[float] = None
    generation_tokens_per_second: Optional[float] = None
    prompt_tokens_p95: Optional[float] = None
    prompt_tokens_p50: Optional[float] = None
    generation_tokens_p50: Optional[float] = None
    generation_tokens_p95: Optional[float] = None


@dataclass
class VLLMCacheMetrics:
    """KV cache and prefix cache metrics."""

    gpu_cache_usage_percent: float = 0.0
    cpu_cache_usage_percent: float = 0.0
    prefix_cache_hit_rate: float = 0.0
    prefix_cache_queries: int = 0
    prefix_cache_hits: int = 0


@dataclass
class VLLMRuntimeMetrics:
    """Complete vLLM runtime metrics from API endpoints."""

    loaded_model: Optional[str] = None
    engine_version: Optional[str] = None  # from GET /version
    model_max_len: Optional[int] = None
    requests: VLLMRequestMetrics = field(default_factory=VLLMRequestMetrics)
    latency: VLLMLatencyMetrics = field(default_factory=VLLMLatencyMetrics)
    throughput: VLLMThroughputMetrics = field(default_factory=VLLMThroughputMetrics)
    cache: VLLMCacheMetrics = field(default_factory=VLLMCacheMetrics)
    api_available: bool = False
    health_status: str = "unknown"
    collection_timestamp: datetime = field(default_factory=datetime.utcnow)


# =============================================================================
# Prometheus Metrics Parser
# =============================================================================


class PrometheusMetricsParser:
    """
    Parser for Prometheus text format metrics.

    Parses the text exposition format from vLLM's /metrics endpoint
    into structured data including histogram percentiles.
    """

    # Regex patterns for parsing Prometheus format
    METRIC_LINE_PATTERN = re.compile(
        r'^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)'
        r'(?:\{(?P<labels>[^}]*)\})?'
        r'\s+(?P<value>[^\s]+)'
        r'(?:\s+(?P<timestamp>\d+))?$'
    )

    LABEL_PATTERN = re.compile(r'(\w+)="([^"]*)"')

    def parse(self, metrics_text: str) -> dict[str, Any]:
        """
        Parse Prometheus text format into a dictionary.

        Args:
            metrics_text: Raw Prometheus metrics text.

        Returns:
            Dictionary with metric names as keys, values can be:
            - float for gauges/counters
            - dict with labels for labeled metrics
            - dict with 'buckets' for histograms
        """
        metrics: dict[str, Any] = {}
        histograms: dict[str, dict[str, list[tuple[float, float]]]] = {}

        for line in metrics_text.strip().split('\n'):
            line = line.strip()

            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue

            match = self.METRIC_LINE_PATTERN.match(line)
            if not match:
                continue

            name = match.group('name')
            labels_str = match.group('labels') or ''
            value_str = match.group('value')

            # Parse value
            try:
                if value_str.lower() in ('nan', '+inf', '-inf'):
                    value = float(value_str)
                else:
                    value = float(value_str)
            except ValueError:
                continue

            # Parse labels
            labels = dict(self.LABEL_PATTERN.findall(labels_str))

            # Handle histogram buckets
            if name.endswith('_bucket'):
                base_name = name[:-7]  # Remove '_bucket'
                le = labels.get('le', '')
                if base_name not in histograms:
                    histograms[base_name] = {'buckets': []}
                try:
                    le_val = float(le) if le != '+Inf' else float('inf')
                    histograms[base_name]['buckets'].append((le_val, value))
                except ValueError:
                    pass
            elif name.endswith('_sum') or name.endswith('_count'):
                # Store histogram sum/count separately
                metrics[name] = value
            else:
                # Regular gauge or counter
                if labels:
                    if name not in metrics:
                        metrics[name] = {}
                    label_key = ','.join(f'{k}={v}' for k, v in sorted(labels.items()))
                    metrics[name][label_key] = value
                else:
                    metrics[name] = value

        # Calculate histogram percentiles
        for hist_name, hist_data in histograms.items():
            buckets = sorted(hist_data['buckets'], key=lambda x: x[0])
            if buckets:
                # Raw cumulative counts per bucket edge (summed across label
                # sets), so two scrapes can be diffed into a recent window.
                summed: dict[float, float] = {}
                for le, count in buckets:
                    summed[le] = summed.get(le, 0.0) + count
                metrics[f'{hist_name}_buckets'] = summed
                # Percentiles from the summed counts: with several series
                # (data-parallel engines) the raw list repeats each edge.
                metrics[f'{hist_name}_percentiles'] = self._calculate_percentiles(
                    sorted(summed.items())
                )

        return metrics

    def _calculate_percentiles(
        self,
        buckets: list[tuple[float, float]],
    ) -> dict[str, float]:
        """
        Calculate percentiles from histogram buckets.

        Uses linear interpolation between bucket boundaries.
        """
        if not buckets:
            return {}

        total = buckets[-1][1]  # Total count is the last bucket (le=+Inf)
        if total == 0:
            return {}

        percentiles = {}
        target_percentiles = {'p50': 0.50, 'p95': 0.95, 'p99': 0.99}

        for name, target in target_percentiles.items():
            target_count = total * target

            # Find the bucket containing this percentile
            prev_bound = 0.0
            prev_count = 0.0

            for bound, count in buckets:
                if count >= target_count:
                    # Linear interpolation
                    if count == prev_count:
                        percentiles[name] = bound
                    else:
                        fraction = (target_count - prev_count) / (count - prev_count)
                        percentiles[name] = prev_bound + fraction * (bound - prev_bound)
                    break
                prev_bound = bound
                prev_count = count

        return percentiles




# Default seconds between the two /metrics scrapes (--metrics-window). Throughput and latency
# percentiles are computed from the change between them, so they describe
# the last few seconds instead of everything since the pod started.
SCRAPE_INTERVAL_SECONDS = 5.0


def _scrape_twice(
    client: Any,
    interval: float,
) -> tuple[Optional[dict[str, Any]], dict[str, Any], Optional[float], str]:
    """Scrape /metrics, wait `interval` seconds, scrape again.

    Returns (previous, current, elapsed_seconds, raw text of current). If the second scrape
    fails, returns (None, first, None) so callers still get the gauges
    but leave rates and windowed percentiles unset.
    """
    first_raw = client.get_metrics_raw()
    first = client._parser.parse(first_raw)
    t0 = time.monotonic()
    time.sleep(interval)
    try:
        second_raw = client.get_metrics_raw()
        second = client._parser.parse(second_raw)
    except Exception as e:
        logger.warning(f"Second /metrics scrape failed, rates left unset: {e}")
        return None, first, None, first_raw
    return first, second, time.monotonic() - t0, second_raw


def port_from_args(args: list[str]) -> Optional[int]:
    """Return the vLLM server's --port from container args, or None.

    Only flags after `serve` / `...api_server` count, up to the next shell
    separator, so `sh -c "ray start --port=6379 && vllm serve m"` isn't
    read as 6379. Plain args with neither marker (image entrypoint is
    `vllm serve`) are scanned from the start.
    """
    # Split on whitespace too, so `sh -c "vllm serve ... --port 9000"` works
    tokens = [tok for arg in args for tok in arg.split()]
    start = next(
        (i + 1 for i, tok in enumerate(tokens) if tok == "serve" or tok.endswith("api_server")),
        None,
    )
    if start is None:
        if any(len(arg.split()) > 1 for arg in args):
            return None
        start = 0
    tokens = tokens[start:]
    for i, tok in enumerate(tokens):
        if tok in ("&&", "||", ";", "|") or tok.endswith(";"):
            break
        if tok.startswith("--port="):
            value = tok.split("=", 1)[1]
        elif tok == "--port" and i + 1 < len(tokens):
            value = tokens[i + 1]
        else:
            continue
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _exec_health_ok(
    k8s_client: Any,
    namespace: str,
    pod_name: str,
    port: int,
    timeout: int,
    container: Optional[str] = None,
) -> bool:
    """GET /health inside the pod via kubectl exec, True only on HTTP 200.

    exec_in_pod doesn't return the exit code, so a refused connection or a
    503 just looks like empty stdout. Print the status code and check it.
    """
    url = f"http://localhost:{port}/health"
    python_cmd = (
        "import urllib.request; "
        f'print(urllib.request.urlopen("{url}", timeout={timeout}).status)'
    )
    commands = [
        ["python3", "-c", python_cmd],
        ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-m", str(timeout), url],
    ]
    for command in commands:
        try:
            stdout, _ = k8s_client.exec_in_pod(
                pod_name=pod_name,
                namespace=namespace,
                command=command,
                container=container,
            )
        except Exception as e:
            logger.debug(f"kubectl exec {command[0]} health check failed on port {port}: {e}")
            continue
        if (stdout or "").strip() == "200":
            return True
    return False


class KubectlExecVLLMClient:
    """
    vLLM API client that uses kubectl exec for remote access.
    
    This client is used when direct pod IP access is not available,
    typically when running PIQC remotely via kubectl.
    """
    
    DEFAULT_TIMEOUT = 10
    
    def __init__(
        self,
        k8s_client: Any,
        namespace: str,
        pod_name: str,
        port: int = 8000,
        timeout: int = DEFAULT_TIMEOUT,
        scrape_interval: float = SCRAPE_INTERVAL_SECONDS,
        container: Optional[str] = None,
    ) -> None:
        """
        Initialize kubectl exec-based vLLM client.
        
        Args:
            k8s_client: Kubernetes client instance.
            namespace: Pod namespace.
            pod_name: Pod name.
            port: vLLM API port.
            timeout: Request timeout.
            container: Container to exec into (needed on multi-container pods).
        """
        self.k8s_client = k8s_client
        self.namespace = namespace
        self.pod_name = pod_name
        self.container = container
        self.port = port
        self.timeout = timeout
        self.scrape_interval = scrape_interval
        self._parser = PrometheusMetricsParser()
    
    def _exec_curl(self, endpoint: str, timeout: Optional[int] = None) -> Optional[str]:
        """Execute HTTP request inside pod via kubectl exec.

        Uses python3 urllib — always available in vLLM containers since
        vLLM is Python-based. Falls back to curl if python3 is not found.
        """
        url = f"http://localhost:{self.port}{endpoint}"
        timeout = timeout or self.timeout

        # Try python3 first — guaranteed in any vLLM container
        try:
            python_cmd = (
                "import urllib.request; "
                "print(urllib.request.urlopen("
                f'"{url}", timeout={timeout}'
                ").read().decode())"
            )
            stdout, stderr = self.k8s_client.exec_in_pod(
                pod_name=self.pod_name,
                namespace=self.namespace,
                command=["python3", "-c", python_cmd],
                container=self.container,
            )
            if stdout is not None and "executable file not found" not in (stderr or ""):
                return stdout
        except Exception as e:
            logger.debug(f"kubectl exec python3 failed for {endpoint}: {e}")

        # Fall back to curl
        try:
            stdout, stderr = self.k8s_client.exec_in_pod(
                pod_name=self.pod_name,
                namespace=self.namespace,
                command=["curl", "-s", "-m", str(timeout), url],
                container=self.container,
            )
            if stdout is not None and "executable file not found" not in (stderr or ""):
                return stdout
        except Exception as e:
            logger.debug(f"kubectl exec curl fallback failed for {endpoint}: {e}")

        return None
    
    def get_health(self) -> bool:
        """Check vLLM server health via kubectl exec."""
        return _exec_health_ok(
            self.k8s_client, self.namespace, self.pod_name, self.port, self.timeout,
            container=self.container,
        )
    
    def get_models(self) -> list[dict[str, Any]]:
        """Get list of loaded models via kubectl exec."""
        import json
        
        result = self._exec_curl("/v1/models")
        if not result:
            return []
        
        try:
            data = json.loads(result)
            return data.get('data', [])
        except json.JSONDecodeError:
            # Typically a 401 when vLLM runs with --api-key; the model name
            # then comes from the /metrics labels instead.
            logger.debug("/v1/models did not return JSON, will use /metrics labels")
            return []
    
    def get_version(self) -> Optional[str]:
        """Get the vLLM version from /version via kubectl exec, or None.

        _exec_curl already turns exec failures into None; a body that isn't
        a JSON object gives None in version_from_response.
        """
        try:
            return version_from_response(
                self._exec_curl("/version", timeout=min(self.timeout, VERSION_TIMEOUT_SECONDS))
            )
        except (ValueError, TypeError) as e:
            logger.debug(f"/version via kubectl exec failed: {e}")
            return None

    def get_metrics_raw(self) -> str:
        """Get raw Prometheus metrics via kubectl exec."""
        result = self._exec_curl("/metrics")
        if not result:
            raise Exception("Failed to get metrics via kubectl exec")
        return result
    
    def get_runtime_metrics(self) -> VLLMRuntimeMetrics:
        """Collect comprehensive runtime metrics via kubectl exec."""
        metrics = VLLMRuntimeMetrics(collection_timestamp=datetime.utcnow())
        
        # Check health first
        metrics.api_available = self.get_health()
        if not metrics.api_available:
            metrics.health_status = "unavailable"
            return metrics
        
        metrics.health_status = "healthy"
        metrics.engine_version = self.get_version()
        
        # Get model info
        models = self.get_models()
        if models:
            metrics.loaded_model = models[0].get('id')
        
        # Parse Prometheus metrics
        try:
            previous, parsed, elapsed, raw = _scrape_twice(self, self.scrape_interval)
            if not metrics.loaded_model:
                metrics.loaded_model = model_name_from_metrics(raw)
            self._populate_metrics(metrics, parsed, previous, elapsed)
        except Exception as e:
            logger.warning(f"Failed to get Prometheus metrics via kubectl exec: {e}")
        
        return metrics
    
    def _populate_metrics(
        self,
        metrics: VLLMRuntimeMetrics,
        parsed: dict[str, Any],
        previous: Optional[dict[str, Any]] = None,
        elapsed: Optional[float] = None,
    ) -> None:
        """Populate VLLMRuntimeMetrics from parsed Prometheus data."""
        # Use same logic as VLLMAPIClient
        client = VLLMAPIClient("http://dummy", timeout=self.timeout)
        client._populate_metrics(metrics, parsed, previous, elapsed)


class VLLMAPIClient:
    """
    Client for vLLM OpenAI-compatible API.

    Collects runtime metrics from vLLM servers including:
    - Model information via /v1/models
    - Health status via /health
    - Engine version via /version
    - Prometheus metrics via /metrics
    """

    DEFAULT_TIMEOUT = 10
    METRICS_ENDPOINT = "/metrics"
    MODELS_ENDPOINT = "/v1/models"
    HEALTH_ENDPOINT = "/health"
    VERSION_ENDPOINT = "/version"

    def __init__(
        self,
        base_url: str,
        timeout: int = DEFAULT_TIMEOUT,
        scrape_interval: float = SCRAPE_INTERVAL_SECONDS,
        api_key: Optional[str] = None,
    ) -> None:
        """
        Initialize the vLLM API client.

        Args:
            base_url: Base URL of the vLLM server (e.g., "http://localhost:8000")
            timeout: Request timeout in seconds.
            scrape_interval: Seconds between the two /metrics scrapes.
            api_key: vLLM API key for /v1/* routes. Defaults to the
                PIQC_VLLM_API_KEY env var. Never logged.
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.scrape_interval = scrape_interval
        self._api_key = api_key or os.environ.get(API_KEY_ENV) or None
        self._parser = PrometheusMetricsParser()

    def get_health(self) -> bool:
        """
        Check vLLM server health.

        Returns:
            True if server is healthy, False otherwise.
        """
        try:
            response = requests.get(
                f"{self.base_url}{self.HEALTH_ENDPOINT}",
                timeout=self.timeout,
            )
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def get_models(self) -> list[dict[str, Any]]:
        """
        Get list of loaded models.

        Returns:
            List of model objects from /v1/models endpoint.
        """
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        try:
            response = requests.get(
                f"{self.base_url}{self.MODELS_ENDPOINT}",
                timeout=self.timeout,
                headers=headers,
            )
            if response.status_code == 401:
                logger.debug(
                    "/v1/models returned 401 (vLLM --api-key); using /metrics labels for the model name"
                )
                return []
            response.raise_for_status()
            data = response.json()
            return data.get('data', [])
        except (requests.exceptions.RequestException, ValueError) as e:
            logger.warning(f"Failed to get models: {_redact(str(e), self._api_key)}")
            return []

    def get_version(self) -> Optional[str]:
        """
        Get the vLLM version from /version.

        Returns:
            The version string (e.g. "0.34.0"), or None if it can't be read.
        """
        try:
            response = requests.get(
                f"{self.base_url}{self.VERSION_ENDPOINT}",
                timeout=min(self.timeout, VERSION_TIMEOUT_SECONDS),
            )
            if response.status_code != 200:
                return None
            return version_from_response(response.text)
        except (requests.exceptions.RequestException, ValueError, TypeError) as e:
            # ValueError also covers bad URLs and undecodable bodies
            logger.debug(f"/version failed: {e}")
            return None

    def get_metrics_raw(self) -> str:
        """
        Get raw Prometheus metrics text.

        Returns:
            Raw metrics text from /metrics endpoint.

        Raises:
            requests.exceptions.RequestException: If request fails.
        """
        response = requests.get(
            f"{self.base_url}{self.METRICS_ENDPOINT}",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.text

    def get_runtime_metrics(self) -> VLLMRuntimeMetrics:
        """
        Collect comprehensive runtime metrics from vLLM server.

        Returns:
            VLLMRuntimeMetrics with all available metrics.
        """
        metrics = VLLMRuntimeMetrics(collection_timestamp=datetime.utcnow())

        # Check health first
        metrics.api_available = self.get_health()
        if not metrics.api_available:
            metrics.health_status = "unavailable"
            return metrics

        metrics.health_status = "healthy"
        metrics.engine_version = self.get_version()

        # Get model info
        models = self.get_models()
        if models:
            metrics.loaded_model = models[0].get('id')

        # Parse Prometheus metrics
        try:
            previous, parsed, elapsed, raw = _scrape_twice(self, self.scrape_interval)
            if not metrics.loaded_model:
                metrics.loaded_model = model_name_from_metrics(raw)
            self._populate_metrics(metrics, parsed, previous, elapsed)
        except Exception as e:
            logger.warning(f"Failed to get Prometheus metrics: {_redact(str(e), self._api_key)}")

        return metrics

    @staticmethod
    def _scalar(value: Any, default: float = 0.0) -> float:
        """Extract a scalar float from a metric value that may be a labeled dict."""
        if value is None:
            return default
        if isinstance(value, dict):
            return sum(value.values()) if value else default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @classmethod
    def _mean(cls, value: Any, default: float = 0.0) -> float:
        """Like _scalar, but averages a labeled dict instead of summing it.

        For gauges that are a fraction per series (KV cache usage, hit
        rate): with data-parallel engines (engine="0", "1", ...) summing
        them gives values over 100%.
        """
        if isinstance(value, dict):
            return sum(value.values()) / len(value) if value else default
        return cls._scalar(value, default)

    def _get(self, parsed: dict[str, Any], *keys: str) -> Any:
        """Return first non-None value from parsed dict for given keys."""
        for key in keys:
            v = parsed.get(key)
            if v is not None:
                return v
        return None

    def _rate(
        self,
        parsed: dict[str, Any],
        previous: Optional[dict[str, Any]],
        elapsed: Optional[float],
        *keys: str,
    ) -> Optional[float]:
        """Per-second rate of a counter between two scrapes.

        None with a single scrape, a zero/negative interval, or a counter
        that went down (pod restarted between scrapes).
        """
        if previous is None or not elapsed or elapsed <= 0:
            return None
        curr = self._get(parsed, *keys)
        prev = self._get(previous, *keys)
        if curr is None or prev is None:
            return None
        delta = self._scalar(curr) - self._scalar(prev)
        if delta < 0:
            return None
        return delta / elapsed

    def _window_percentiles(
        self,
        parsed: dict[str, Any],
        previous: Optional[dict[str, Any]],
        *names: str,
    ) -> dict[str, float]:
        """Percentiles over the observations made between two scrapes.

        Diffs each bucket's cumulative count. Returns {} (no data) with a
        single scrape, when nothing was observed in the window (idle, low
        request rate), when the first scrape lacks the histogram (cut
        short), or when counts went down (pod restarted between scrapes).
        Never the percentiles since pod start: at idle those are old values
        that look current.
        """
        if previous is None:
            return {}
        for name in names:
            curr = parsed.get(f'{name}_buckets')
            if curr is None:
                continue
            prev = previous.get(f'{name}_buckets', {})
            delta = []
            for le in sorted(curr):
                # A missing edge is unknown, not 0: that would count every
                # request since pod start as new
                if le not in prev or curr[le] < prev[le]:
                    return {}
                delta.append((le, curr[le] - prev[le]))
            return self._parser._calculate_percentiles(delta)
        return {}

    def _populate_metrics(
        self,
        metrics: VLLMRuntimeMetrics,
        parsed: dict[str, Any],
        previous: Optional[dict[str, Any]] = None,
        elapsed: Optional[float] = None,
    ) -> None:
        """Populate VLLMRuntimeMetrics from parsed Prometheus data.

        `parsed` is the latest scrape. With `previous` (an earlier scrape) and
        `elapsed` (seconds between them), token rates and latency percentiles
        cover just that window. Without them those fields stay None, and so do
        the latency percentiles when no request was observed in the window.
        """

        s = self._scalar

        # Request metrics
        metrics.requests.running = int(s(self._get(parsed,
            'vllm:num_requests_running', 'vllm_num_requests_running')))
        metrics.requests.waiting = int(s(self._get(parsed,
            'vllm:num_requests_waiting', 'vllm_num_requests_waiting')))
        metrics.requests.swapped = int(s(self._get(parsed,
            'vllm:num_requests_swapped', 'vllm_num_requests_swapped')))
        metrics.requests.success_total = int(s(self._get(parsed,
            'vllm:request_success_total', 'vllm_request_success_total')))
        # Request rate: change in the finished-request counter (summed over
        # finished_reason) between the two scrapes, same as the token rates.
        metrics.requests.requests_per_second = self._rate(parsed, previous, elapsed,
            'vllm:request_success_total', 'vllm_request_success_total')
        if metrics.requests.requests_per_second is not None:
            metrics.requests.requests_finished_in_window = round(
                metrics.requests.requests_per_second * elapsed)

        # Cache metrics
        # vLLM renamed gpu_cache_usage_perc to kv_cache_usage_perc; read the new name first.
        # vLLM reports 0-1 fractions; store 0-100 percents, which is what we emit.
        metrics.cache.gpu_cache_usage_percent = self._mean(self._get(parsed,
            'vllm:kv_cache_usage_perc', 'vllm_kv_cache_usage_perc',
            'vllm:gpu_cache_usage_perc', 'vllm_gpu_cache_usage_perc')) * 100
        metrics.cache.cpu_cache_usage_percent = self._mean(self._get(parsed,
            'vllm:cpu_cache_usage_perc', 'vllm_cpu_cache_usage_perc')) * 100
        metrics.cache.prefix_cache_hit_rate = self._mean(self._get(parsed,
            'vllm:cpu_prefix_cache_hit_rate', 'vllm_cpu_prefix_cache_hit_rate'))
        # Counters are exposed with a _total suffix; the parser keeps names as-is
        metrics.cache.prefix_cache_queries = int(s(self._get(parsed,
            'vllm:prefix_cache_queries_total', 'vllm_prefix_cache_queries_total',
            'vllm:prefix_cache_queries', 'vllm_prefix_cache_queries')))
        metrics.cache.prefix_cache_hits = int(s(self._get(parsed,
            'vllm:prefix_cache_hits_total', 'vllm_prefix_cache_hits_total',
            'vllm:prefix_cache_hits', 'vllm_prefix_cache_hits')))
        # Newer vLLM has no hit rate gauge, so derive it from the counters
        if metrics.cache.prefix_cache_hit_rate == 0.0 and metrics.cache.prefix_cache_queries > 0:
            metrics.cache.prefix_cache_hit_rate = (
                metrics.cache.prefix_cache_hits / metrics.cache.prefix_cache_queries
            )

        # Throughput metrics
        metrics.throughput.prompt_tokens_total = int(s(self._get(parsed,
            'vllm:prompt_tokens_total', 'vllm_prompt_tokens_total')))
        metrics.throughput.generation_tokens_total = int(s(self._get(parsed,
            'vllm:generation_tokens_total', 'vllm_generation_tokens_total')))
        # Token throughput: change in the token counters between the two
        # scrapes divided by the time between them. Older vLLM versions also
        # export an averaged gauge; it's not used, the counters work on all
        # versions and give one consistent definition.
        metrics.throughput.prompt_tokens_per_second = self._rate(parsed, previous, elapsed,
            'vllm:prompt_tokens_total', 'vllm_prompt_tokens_total')
        metrics.throughput.generation_tokens_per_second = self._rate(parsed, previous, elapsed,
            'vllm:generation_tokens_total', 'vllm_generation_tokens_total')

        # Latency percentiles over the scrape window, not since pod start
        ttft = self._window_percentiles(parsed, previous,
            'vllm:time_to_first_token_seconds', 'vllm_time_to_first_token_seconds')
        metrics.latency.ttft_p50 = ttft.get('p50')
        metrics.latency.ttft_p95 = ttft.get('p95')
        metrics.latency.ttft_p99 = ttft.get('p99')

        tpot = self._window_percentiles(parsed, previous,
            'vllm:time_per_output_token_seconds', 'vllm_time_per_output_token_seconds',
            # renamed in newer vLLM
            'vllm:inter_token_latency_seconds', 'vllm_inter_token_latency_seconds')
        metrics.latency.tpot_p50 = tpot.get('p50')
        metrics.latency.tpot_p95 = tpot.get('p95')

        e2e = self._window_percentiles(parsed, previous,
            'vllm:e2e_request_latency_seconds', 'vllm_e2e_request_latency_seconds')
        metrics.latency.e2e_p50 = e2e.get('p50')
        metrics.latency.e2e_p95 = e2e.get('p95')
        metrics.latency.e2e_p99 = e2e.get('p99')

        # Prompt LENGTH distribution (tokens per request), not a throughput
        # rate like prompt_tokens_per_second above -- same histogram-bucket
        # percentile machinery, applied to vLLM's own per-request prompt-size
        # histogram instead of a latency one.
        prompt_tokens_percentiles = parsed.get('vllm:request_prompt_tokens_percentiles', {})
        if not prompt_tokens_percentiles:
            prompt_tokens_percentiles = parsed.get('vllm_request_prompt_tokens_percentiles', {})

        metrics.throughput.prompt_tokens_p95 = prompt_tokens_percentiles.get('p95')
        metrics.throughput.prompt_tokens_p50 = prompt_tokens_percentiles.get('p50')

        # Generation LENGTH distribution (output tokens per request) -- same
        # histogram-bucket percentile machinery as prompt length above,
        # applied to vLLM's own per-request generation/output-size
        # histogram instead. Previously never parsed at all (only the
        # generation_tokens_total counter and derived per-second rate
        # above existed) -- this is the model's outcome-prediction
        # output_len_p50/output_len_p95 features' first real source.
        generation_tokens_percentiles = parsed.get('vllm:request_generation_tokens_percentiles', {})
        if not generation_tokens_percentiles:
            generation_tokens_percentiles = parsed.get('vllm_request_generation_tokens_percentiles', {})

        metrics.throughput.generation_tokens_p50 = generation_tokens_percentiles.get('p50')
        metrics.throughput.generation_tokens_p95 = generation_tokens_percentiles.get('p95')


# =============================================================================
# Service Discovery
# =============================================================================


def discover_vllm_service(
    k8s_client: Any,
    namespace: str,
    pod_name: str,
    container_args: Optional[list[str]] = None,
    container: Optional[str] = None,
    allow_exec: bool = True,
) -> Optional[tuple[str, Optional[int]]]:
    """
    Discover vLLM service endpoint for a pod.

    Attempts to find an accessible vLLM API endpoint by:
    1. Trying pod IP directly (works for in-cluster access)
    2. Using kubectl exec as fallback (for remote kubectl access)

    Args:
        k8s_client: Kubernetes client instance.
        namespace: Pod namespace.
        pod_name: Pod name to find service for.
        container_args: vLLM container command/args. A --port there is
            tried before the common ports.
        container: Container to exec into (needed on multi-container pods).
        allow_exec: False (--no-exec) skips the kubectl exec fallback, so
            only a pod IP reachable over HTTP is found.

    Returns:
        Tuple of (access_method, port) where:
        - access_method: "http" with pod IP URL, or "kubectl-exec" for remote access
        - port: Port number if using kubectl-exec, None for direct HTTP
        Returns None if no accessible endpoint found.
    """
    # The --port from the container args first, then common vLLM ports
    arg_port = port_from_args(container_args or [])
    common_ports = [arg_port] if arg_port else []
    common_ports += [p for p in (8000, 8080) if p != arg_port]

    # Try pod IP directly with common ports (works for in-cluster)
    try:
        pods = k8s_client.list_pods(
            namespace=namespace,
            field_selector=f"metadata.name={pod_name}",
        )
        if pods and pods[0].status and pods[0].status.pod_ip:
            pod_ip = pods[0].status.pod_ip

            for port in common_ports:
                url = f"http://{pod_ip}:{port}"
                try:
                    client = VLLMAPIClient(url, timeout=5)
                    if client.get_health():
                        logger.debug(f"Found vLLM API at {url} (direct access)")
                        return (url, None)
                except Exception:
                    # Direct access failed, try kubectl exec
                    pass

    except Exception as e:
        logger.debug(f"Direct service discovery failed: {e}")

    if not allow_exec:
        return None

    # Fallback: Use kubectl exec for remote access
    try:
        for port in common_ports:
            if _exec_health_ok(k8s_client, namespace, pod_name, port, timeout=3, container=container):
                logger.debug(f"Found vLLM API via kubectl exec on port {port}")
                return ("kubectl-exec", port)

    except Exception as e:
        logger.debug(f"kubectl exec service discovery failed: {e}")

    return None
