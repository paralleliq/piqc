"""
Unit tests for vLLM API client.

Tests API client, Prometheus metrics parsing, and service discovery.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from piqc.collectors.vllm_api_client import (
    VLLMAPIClient,
    PrometheusMetricsParser,
    VLLMRuntimeMetrics,
    VLLMRequestMetrics,
    VLLMLatencyMetrics,
    VLLMThroughputMetrics,
    VLLMCacheMetrics,
    KubectlExecVLLMClient,
    discover_vllm_service,
    port_from_args,
)


@pytest.fixture(autouse=True)
def _no_real_version_call(request: pytest.FixtureRequest):
    """Keep get_runtime_metrics tests off the network: /version is only
    exercised for real in TestEngineVersion."""
    if request.cls is not None and request.cls.__name__ == "TestEngineVersion":
        yield
        return
    with patch.object(VLLMAPIClient, "get_version", return_value=None):
        yield


class TestVLLMRuntimeMetricsDataclass:
    """Tests for VLLMRuntimeMetrics dataclass."""

    def test_default_values(self) -> None:
        """Test default values are set correctly."""
        metrics = VLLMRuntimeMetrics()
        assert metrics.loaded_model is None
        assert metrics.api_available is False
        assert metrics.health_status == "unknown"

    def test_nested_metrics_defaults(self) -> None:
        """Test nested metrics have correct defaults."""
        metrics = VLLMRuntimeMetrics()
        assert metrics.requests.running == 0
        assert metrics.requests.waiting == 0
        assert metrics.latency.ttft_p50 is None
        assert metrics.throughput.prompt_tokens_total == 0
        assert metrics.cache.gpu_cache_usage_percent == 0.0


class TestPrometheusMetricsParser:
    """Tests for PrometheusMetricsParser."""

    def test_parse_simple_gauge(self) -> None:
        """Test parsing simple gauge metric."""
        parser = PrometheusMetricsParser()
        text = "vllm_num_requests_running 5\n"
        result = parser.parse(text)
        assert result["vllm_num_requests_running"] == 5.0

    def test_parse_labeled_metric(self) -> None:
        """Test parsing metric with labels."""
        parser = PrometheusMetricsParser()
        text = 'vllm_request_success{model_name="llama-7b"} 100\n'
        result = parser.parse(text)
        assert "vllm_request_success" in result
        assert result["vllm_request_success"]["model_name=llama-7b"] == 100.0

    def test_parse_histogram_buckets(self) -> None:
        """Test parsing histogram buckets and calculating percentiles."""
        parser = PrometheusMetricsParser()
        text = """
# HELP vllm_time_to_first_token_seconds Time to first token
# TYPE vllm_time_to_first_token_seconds histogram
vllm_time_to_first_token_seconds_bucket{le="0.001"} 0
vllm_time_to_first_token_seconds_bucket{le="0.005"} 10
vllm_time_to_first_token_seconds_bucket{le="0.01"} 50
vllm_time_to_first_token_seconds_bucket{le="0.025"} 80
vllm_time_to_first_token_seconds_bucket{le="0.05"} 95
vllm_time_to_first_token_seconds_bucket{le="0.1"} 100
vllm_time_to_first_token_seconds_bucket{le="+Inf"} 100
vllm_time_to_first_token_seconds_count 100
vllm_time_to_first_token_seconds_sum 1.5
"""
        result = parser.parse(text)
        assert "vllm_time_to_first_token_seconds_percentiles" in result
        percentiles = result["vllm_time_to_first_token_seconds_percentiles"]
        assert "p50" in percentiles
        assert "p95" in percentiles

    def test_parse_skips_comments(self) -> None:
        """Test parser skips comment lines."""
        parser = PrometheusMetricsParser()
        text = """
# HELP vllm_num_requests Number of requests
# TYPE vllm_num_requests gauge
vllm_num_requests 42
"""
        result = parser.parse(text)
        assert result["vllm_num_requests"] == 42.0

    def test_parse_handles_nan(self) -> None:
        """Test parser handles NaN values."""
        parser = PrometheusMetricsParser()
        text = "some_metric NaN\n"
        result = parser.parse(text)
        import math
        assert math.isnan(result["some_metric"])

    def test_parse_empty_input(self) -> None:
        """Test parsing empty input."""
        parser = PrometheusMetricsParser()
        result = parser.parse("")
        assert result == {}


class TestVLLMAPIClient:
    """Tests for VLLMAPIClient."""

    def test_client_initialization(self) -> None:
        """Test client initialization."""
        client = VLLMAPIClient("http://localhost:8000")
        assert client.base_url == "http://localhost:8000"
        assert client.timeout == 10

    def test_client_strips_trailing_slash(self) -> None:
        """Test trailing slash is removed from base URL."""
        client = VLLMAPIClient("http://localhost:8000/")
        assert client.base_url == "http://localhost:8000"

    def test_custom_timeout(self) -> None:
        """Test custom timeout is set."""
        client = VLLMAPIClient("http://localhost:8000", timeout=30)
        assert client.timeout == 30

    @patch("requests.get")
    def test_get_health_success(self, mock_get: Mock) -> None:
        """Test health check success."""
        mock_get.return_value.status_code = 200
        client = VLLMAPIClient("http://localhost:8000")
        assert client.get_health() is True
        mock_get.assert_called_once_with(
            "http://localhost:8000/health",
            timeout=10,
        )

    @patch("requests.get")
    def test_get_health_failure(self, mock_get: Mock) -> None:
        """Test health check failure."""
        mock_get.return_value.status_code = 503
        client = VLLMAPIClient("http://localhost:8000")
        assert client.get_health() is False

    @patch("requests.get")
    def test_get_health_exception(self, mock_get: Mock) -> None:
        """Test health check with network error."""
        import requests
        mock_get.side_effect = requests.exceptions.ConnectionError()
        client = VLLMAPIClient("http://localhost:8000")
        assert client.get_health() is False

    @patch("requests.get")
    def test_get_models_success(self, mock_get: Mock) -> None:
        """Test get models success."""
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "data": [
                {"id": "meta-llama/Llama-2-7b-hf", "object": "model"}
            ]
        }
        client = VLLMAPIClient("http://localhost:8000")
        models = client.get_models()
        assert len(models) == 1
        assert models[0]["id"] == "meta-llama/Llama-2-7b-hf"

    @patch("requests.get")
    def test_get_models_empty(self, mock_get: Mock) -> None:
        """Test get models with empty response."""
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"data": []}
        client = VLLMAPIClient("http://localhost:8000")
        models = client.get_models()
        assert models == []

    @patch("requests.get")
    def test_get_metrics_raw(self, mock_get: Mock) -> None:
        """Test getting raw metrics."""
        mock_get.return_value.status_code = 200
        mock_get.return_value.text = "vllm_num_requests_running 5\n"
        mock_get.return_value.raise_for_status = Mock()

        client = VLLMAPIClient("http://localhost:8000")
        raw = client.get_metrics_raw()
        assert raw == "vllm_num_requests_running 5\n"

    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_success(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
    ) -> None:
        """Test complete runtime metrics collection."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        mock_metrics.return_value = """
vllm_num_requests_running 5
vllm_num_requests_waiting 2
vllm_gpu_cache_usage_perc 0.45
"""
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0)
        metrics = client.get_runtime_metrics()

        assert metrics.api_available is True
        assert metrics.health_status == "healthy"
        assert metrics.loaded_model == "llama-7b"
        assert metrics.requests.running == 5
        assert metrics.requests.waiting == 2

    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_prompt_tokens_p95(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
    ) -> None:
        """prompt_tokens_p95 is a prompt LENGTH distribution (tokens per
        request), read from the same generic histogram-bucket percentile
        machinery already used for ttft/tpot/e2e latency -- not a
        throughput rate like prompt_tokens_per_second."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        mock_metrics.return_value = """
vllm_request_prompt_tokens_bucket{le="128"} 10
vllm_request_prompt_tokens_bucket{le="256"} 50
vllm_request_prompt_tokens_bucket{le="512"} 95
vllm_request_prompt_tokens_bucket{le="1024"} 100
vllm_request_prompt_tokens_bucket{le="+Inf"} 100
vllm_request_prompt_tokens_count 100
"""
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0)
        metrics = client.get_runtime_metrics()

        assert metrics.throughput.prompt_tokens_p95 is not None
        # p95 of 100 samples falls between the 256 and 512 buckets
        # (50 <= target_count=95 <= 95 boundary) -- interpolated, not exact.
        assert 256 <= metrics.throughput.prompt_tokens_p95 <= 512
        # p50 of 100 samples (target_count=50) falls right at the 256
        # bucket boundary -- same histogram, same percentile machinery,
        # different target.
        assert metrics.throughput.prompt_tokens_p50 is not None
        assert 128 <= metrics.throughput.prompt_tokens_p50 <= 256

    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_generation_tokens_percentiles(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
    ) -> None:
        """generation_tokens_p50/p95 are an output LENGTH distribution
        (tokens per request), read from vLLM's own request_generation_tokens
        histogram -- previously never parsed at all (only the cumulative
        generation_tokens_total counter and a derived per-second rate
        existed)."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        mock_metrics.return_value = """
vllm_request_generation_tokens_bucket{le="64"} 10
vllm_request_generation_tokens_bucket{le="128"} 50
vllm_request_generation_tokens_bucket{le="256"} 95
vllm_request_generation_tokens_bucket{le="512"} 100
vllm_request_generation_tokens_bucket{le="+Inf"} 100
vllm_request_generation_tokens_count 100
"""
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0)
        metrics = client.get_runtime_metrics()

        assert metrics.throughput.generation_tokens_p50 is not None
        assert 64 <= metrics.throughput.generation_tokens_p50 <= 128
        assert metrics.throughput.generation_tokens_p95 is not None
        assert 128 <= metrics.throughput.generation_tokens_p95 <= 256

    @patch("piqc.collectors.vllm_api_client.time.monotonic")
    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_rates_from_two_scrapes(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
        mock_monotonic: Mock,
    ) -> None:
        """Token rates and latency percentiles come from the change between
        two scrapes, not from totals since the pod started."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        mock_monotonic.side_effect = [100.0, 105.0]
        # Since pod start: 1000 requests, all fast (<= 0.1s)
        first = """
vllm:prompt_tokens_total 10000
vllm:generation_tokens_total 50000
vllm:time_to_first_token_seconds_bucket{le="0.1"} 1000
vllm:time_to_first_token_seconds_bucket{le="1.0"} 1000
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 1000
"""
        # In the window: 100 new requests, all between 0.1s and 1.0s
        second = """
vllm:prompt_tokens_total 12500
vllm:generation_tokens_total 51000
vllm:time_to_first_token_seconds_bucket{le="0.1"} 1000
vllm:time_to_first_token_seconds_bucket{le="1.0"} 1100
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 1100
"""
        mock_metrics.side_effect = [first, second]
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0)
        metrics = client.get_runtime_metrics()

        assert metrics.throughput.prompt_tokens_per_second == pytest.approx(500.0)
        assert metrics.throughput.generation_tokens_per_second == pytest.approx(200.0)
        # Lifetime p95 would be <= 0.1s; the window only has slow requests
        assert metrics.latency.ttft_p95 is not None
        assert 0.1 < metrics.latency.ttft_p95 <= 1.0

    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_single_scrape_leaves_rates_unset(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
    ) -> None:
        """If the second scrape fails, rates and latency percentiles stay
        None instead of a lifetime average; gauges are still filled."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        mock_metrics.side_effect = [
            """
vllm_num_requests_running 3
vllm:generation_tokens_total 50000
vllm:time_to_first_token_seconds_bucket{le="0.1"} 1000
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 1000
""",
            Exception("connection reset"),
        ]
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0)
        metrics = client.get_runtime_metrics()

        assert metrics.requests.running == 3
        assert metrics.throughput.generation_tokens_total == 50000
        assert metrics.throughput.generation_tokens_per_second is None
        assert metrics.throughput.prompt_tokens_per_second is None
        assert metrics.latency.ttft_p95 is None

    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_idle_window(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
    ) -> None:
        """No traffic between scrapes: rate is 0.0, latency stays None."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        same = """
vllm:generation_tokens_total 50000
vllm:time_to_first_token_seconds_bucket{le="0.1"} 1000
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 1000
"""
        mock_metrics.side_effect = [same, same]
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0.01)
        metrics = client.get_runtime_metrics()

        assert metrics.throughput.generation_tokens_per_second == 0.0
        assert metrics.latency.ttft_p95 is None

    def _populate_window(self, first: str, second: str) -> VLLMRuntimeMetrics:
        client = VLLMAPIClient("http://localhost:8000")
        parser = PrometheusMetricsParser()
        metrics = VLLMRuntimeMetrics()
        client._populate_metrics(metrics, parser.parse(second), parser.parse(first), 5.0)
        return metrics

    # 40 requests since pod start, all between 120 s and 240 s: lifetime e2e
    # p95 is 234 s.
    LONG_REQUESTS = """
vllm:num_requests_running 0
vllm:request_success_total{finished_reason="stop"} 40
vllm:time_to_first_token_seconds_bucket{le="0.5"} 40
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 40
vllm:inter_token_latency_seconds_bucket{le="0.2"} 40
vllm:inter_token_latency_seconds_bucket{le="+Inf"} 40
vllm:e2e_request_latency_seconds_bucket{le="120.0"} 0
vllm:e2e_request_latency_seconds_bucket{le="240.0"} 40
vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 40
"""

    def test_idle_server_reports_no_latency_at_all(self) -> None:
        """Nothing finished in the window: no percentile since pod start is
        shown as if it were current (#98)."""
        lifetime = PrometheusMetricsParser().parse(self.LONG_REQUESTS)
        assert lifetime["vllm:e2e_request_latency_seconds_percentiles"]["p95"] == pytest.approx(234.0)

        metrics = self._populate_window(self.LONG_REQUESTS, self.LONG_REQUESTS)

        assert metrics.requests.requests_finished_in_window == 0
        assert vars(metrics.latency) == dict.fromkeys(vars(metrics.latency))

    @pytest.mark.parametrize("keep_lines", [0, 9])
    def test_first_scrape_cut_short(self, keep_lines: int) -> None:
        """The e2e histogram is missing, or missing edges, in the first
        scrape: that isn't a window, every request would count as new."""
        first = "\n".join(self.LONG_REQUESTS.splitlines()[:keep_lines])
        metrics = self._populate_window(first, self.LONG_REQUESTS)

        assert metrics.latency.e2e_p50 is None
        assert metrics.latency.e2e_p95 is None
        assert metrics.latency.e2e_p99 is None

    def test_first_tokens_without_a_finished_request(self) -> None:
        """Long requests: one started in the window, none finished. TTFT has
        data, e2e doesn't."""
        second = self.LONG_REQUESTS.replace(
            'first_token_seconds_bucket{le="0.5"} 40', 'first_token_seconds_bucket{le="0.5"} 41'
        ).replace(
            'first_token_seconds_bucket{le="+Inf"} 40', 'first_token_seconds_bucket{le="+Inf"} 41'
        )
        metrics = self._populate_window(self.LONG_REQUESTS, second)

        assert metrics.latency.ttft_p95 == pytest.approx(0.475)
        assert metrics.latency.e2e_p50 is None
        assert metrics.latency.e2e_p95 is None
        assert metrics.latency.e2e_p99 is None

    @pytest.mark.parametrize("prefix", ["vllm:", "vllm_"])
    @patch("piqc.collectors.vllm_api_client.time.monotonic")
    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_request_rate_from_two_scrapes(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
        mock_monotonic: Mock,
        prefix: str,
    ) -> None:
        """Request rate is the change in request_success_total, summed over
        finished_reason, between the two scrapes; not running + waiting (#81)."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        mock_monotonic.side_effect = [100.0, 105.0]
        first = f"""
{prefix}num_requests_running 24
{prefix}request_success_total{{finished_reason="stop"}} 100
{prefix}request_success_total{{finished_reason="length"}} 20
"""
        # 8 requests finished in 5 s, across two finished_reason series
        second = f"""
{prefix}num_requests_running 24
{prefix}request_success_total{{finished_reason="stop"}} 102
{prefix}request_success_total{{finished_reason="length"}} 26
"""
        mock_metrics.side_effect = [first, second]
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0)
        metrics = client.get_runtime_metrics()

        assert metrics.requests.running == 24
        assert metrics.requests.requests_per_second == pytest.approx(1.6)
        assert metrics.requests.requests_finished_in_window == 8

    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_get_runtime_metrics_request_rate_unset_with_single_scrape(
        self,
        mock_metrics: Mock,
        mock_models: Mock,
        mock_health: Mock,
    ) -> None:
        """With one scrape there is no request rate (no concurrency fallback)."""
        mock_health.return_value = True
        mock_models.return_value = [{"id": "llama-7b"}]
        mock_metrics.side_effect = [
            'vllm:num_requests_running 24\nvllm:request_success_total{finished_reason="stop"} 100\n',
            Exception("connection reset"),
        ]
        client = VLLMAPIClient("http://localhost:8000", scrape_interval=0)
        metrics = client.get_runtime_metrics()

        assert metrics.requests.running == 24
        assert metrics.requests.requests_per_second is None
        assert metrics.requests.requests_finished_in_window is None

    def _populate(self, text: str) -> VLLMRuntimeMetrics:
        client = VLLMAPIClient("http://localhost:8000")
        metrics = VLLMRuntimeMetrics()
        client._populate_metrics(metrics, PrometheusMetricsParser().parse(text))
        return metrics

    def test_kv_cache_usage_new_name(self) -> None:
        """Newer vLLM exposes kv_cache_usage_perc instead of gpu_cache_usage_perc (#26)."""
        metrics = self._populate("""
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.26
""")
        assert metrics.cache.gpu_cache_usage_percent == pytest.approx(26.0)

    def test_kv_cache_usage_old_name(self) -> None:
        metrics = self._populate("""
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{model_name="m"} 0.45
""")
        assert metrics.cache.gpu_cache_usage_percent == pytest.approx(45.0)

    def test_cpu_cache_usage_is_percent(self) -> None:
        metrics = self._populate("vllm:cpu_cache_usage_perc{model_name=\"m\"} 0.12\n")
        assert metrics.cache.cpu_cache_usage_percent == pytest.approx(12.0)

    def test_prefix_cache_counters_total_suffix(self) -> None:
        """Counters are published with a _total suffix; hit rate is derived from them (#27)."""
        metrics = self._populate("""
# HELP vllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens.
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 29431.0
# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens.
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 26336.0
""")
        assert metrics.cache.prefix_cache_queries == 29431
        assert metrics.cache.prefix_cache_hits == 26336
        assert metrics.cache.prefix_cache_hit_rate == pytest.approx(26336 / 29431)

    def test_prefix_cache_counters_old_names(self) -> None:
        metrics = self._populate("""
vllm:prefix_cache_queries{model_name="m"} 200
vllm:prefix_cache_hits{model_name="m"} 50
""")
        assert metrics.cache.prefix_cache_queries == 200
        assert metrics.cache.prefix_cache_hits == 50
        assert metrics.cache.prefix_cache_hit_rate == pytest.approx(0.25)

    def test_prefix_cache_hit_rate_gauge_preferred(self) -> None:
        metrics = self._populate("""
vllm:cpu_prefix_cache_hit_rate 0.7
vllm:prefix_cache_queries_total 100
vllm:prefix_cache_hits_total 10
""")
        assert metrics.cache.prefix_cache_hit_rate == pytest.approx(0.7)

    def test_prefix_cache_no_queries(self) -> None:
        metrics = self._populate("vllm:prefix_cache_queries_total 0\n")
        assert metrics.cache.prefix_cache_hit_rate == 0.0

    @patch.object(VLLMAPIClient, "get_health")
    def test_get_runtime_metrics_unavailable(self, mock_health: Mock) -> None:
        """Test runtime metrics when API unavailable."""
        mock_health.return_value = False
        client = VLLMAPIClient("http://localhost:8000")
        metrics = client.get_runtime_metrics()

        assert metrics.api_available is False
        assert metrics.health_status == "unavailable"


class TestDiscoverVLLMService:
    """Tests for vLLM service discovery."""

    def test_discover_service_no_pods(self) -> None:
        """Test discovery with no pods found."""
        mock_client = Mock()
        mock_client.list_pods.return_value = []

        result = discover_vllm_service(mock_client, "default", "vllm-pod")
        assert result is None

    @patch.object(VLLMAPIClient, "get_health")
    def test_discover_service_success(self, mock_health: Mock) -> None:
        """Test successful service discovery."""
        mock_health.return_value = True

        mock_pod = Mock()
        mock_pod.status = Mock()
        mock_pod.status.pod_ip = "10.0.0.1"

        mock_client = Mock()
        mock_client.list_pods.return_value = [mock_pod]

        result = discover_vllm_service(mock_client, "default", "vllm-pod")
        assert result[0] == "http://10.0.0.1:8000"

    @patch.object(VLLMAPIClient, "get_health")
    def test_discover_service_try_multiple_ports(self, mock_health: Mock) -> None:
        """Test discovery tries multiple ports."""
        # First port fails, second succeeds
        mock_health.side_effect = [False, True]

        mock_pod = Mock()
        mock_pod.status = Mock()
        mock_pod.status.pod_ip = "10.0.0.1"

        mock_client = Mock()
        mock_client.list_pods.return_value = [mock_pod]

        result = discover_vllm_service(mock_client, "default", "vllm-pod")
        assert result[0] == "http://10.0.0.1:8080"


class TestVLLMAPIKey:
    """vLLM servers started with --api-key (issue #32)."""

    METRICS = (
        '# HELP vllm:num_requests_running Number of running requests\n'
        'vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3-8B"} 3.0\n'
    )

    def test_model_name_from_metrics(self) -> None:
        from piqc.collectors.vllm_api_client import model_name_from_metrics

        assert model_name_from_metrics(self.METRICS) == "Qwen/Qwen3-8B"
        assert model_name_from_metrics("vllm_num_requests_running 5\n") is None
        assert model_name_from_metrics("") is None

    @patch("requests.get")
    def test_api_key_sent_as_bearer(self, mock_get: Mock) -> None:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"data": [{"id": "m"}]}
        client = VLLMAPIClient("http://localhost:8000", api_key="secret-key")
        assert client.get_models() == [{"id": "m"}]
        assert mock_get.call_args.kwargs["headers"] == {"Authorization": "Bearer secret-key"}

    @patch("requests.get")
    def test_api_key_from_env(self, mock_get: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PIQC_VLLM_API_KEY", "env-key")
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"data": []}
        VLLMAPIClient("http://localhost:8000").get_models()
        assert mock_get.call_args.kwargs["headers"] == {"Authorization": "Bearer env-key"}

    @patch("requests.get")
    def test_no_api_key_no_header(self, mock_get: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PIQC_VLLM_API_KEY", raising=False)
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"data": []}
        VLLMAPIClient("http://localhost:8000").get_models()
        assert mock_get.call_args.kwargs["headers"] is None

    @patch("requests.get")
    def test_401_returns_empty_without_warning(self, mock_get: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PIQC_VLLM_API_KEY", raising=False)
        mock_get.return_value.status_code = 401
        with patch("piqc.collectors.vllm_api_client.logger") as mock_logger:
            assert VLLMAPIClient("http://localhost:8000").get_models() == []
        mock_logger.warning.assert_not_called()
        mock_get.return_value.raise_for_status.assert_not_called()

    @patch("requests.get")
    def test_api_key_never_logged(self, mock_get: Mock) -> None:
        mock_get.side_effect = requests_exc("boom Bearer secret-key")
        with patch("piqc.collectors.vllm_api_client.logger") as mock_logger:
            assert VLLMAPIClient("http://x", api_key="secret-key").get_models() == []
        logged = " ".join(
            str(c) for m in (mock_logger.debug, mock_logger.warning) for c in m.call_args_list
        )
        assert "secret-key" not in logged

    @patch.object(VLLMAPIClient, "get_health", return_value=True)
    @patch.object(VLLMAPIClient, "get_models", return_value=[])
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_runtime_metrics_model_from_metrics_labels(
        self, mock_metrics: Mock, _models: Mock, _health: Mock
    ) -> None:
        mock_metrics.return_value = self.METRICS
        metrics = VLLMAPIClient("http://localhost:8000", scrape_interval=0).get_runtime_metrics()
        assert metrics.loaded_model == "Qwen/Qwen3-8B"

    @patch.object(VLLMAPIClient, "get_health", return_value=True)
    @patch.object(VLLMAPIClient, "get_models", return_value=[{"id": "from-api"}])
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_runtime_metrics_prefers_v1_models(
        self, mock_metrics: Mock, _models: Mock, _health: Mock
    ) -> None:
        mock_metrics.return_value = self.METRICS
        metrics = VLLMAPIClient("http://localhost:8000", scrape_interval=0).get_runtime_metrics()
        assert metrics.loaded_model == "from-api"


def requests_exc(msg: str) -> Exception:
    import requests

    return requests.exceptions.ConnectionError(msg)


class TestKubectlExecHealth:
    """kubectl exec health checks must see the HTTP status (issue #46)."""

    @staticmethod
    def _exec_client(responses: dict[str, tuple[str, str]]) -> Mock:
        """exec_in_pod mock answering by port and tool, e.g. {"8000:python3": ("200\\n", "")}."""
        def exec_in_pod(pod_name, namespace, command, **kwargs):
            tool = command[0]
            port = next(
                (p for p in ("8000", "8080", "9000") if f"localhost:{p}" in " ".join(command)),
                None,
            )
            return responses.get(f"{port}:{tool}", ("", "Traceback ... ConnectionRefusedError"))

        client = Mock()
        client.list_pods.return_value = []
        client.exec_in_pod.side_effect = exec_in_pod
        return client

    def test_failed_exec_is_not_healthy(self) -> None:
        # Nothing listening: python3 prints nothing, curl reports 000
        client = self._exec_client({"8000:curl": ("000", ""), "8080:curl": ("000", "")})
        assert discover_vllm_service(client, "default", "vllm-pod") is None

    def test_503_is_not_healthy(self) -> None:
        client = self._exec_client({"8000:curl": ("503", "")})
        api = KubectlExecVLLMClient(client, "default", "vllm-pod", port=8000)
        assert api.get_health() is False
        metrics = api.get_runtime_metrics()
        assert metrics.api_available is False
        assert metrics.health_status == "unavailable"

    def test_200_is_healthy(self) -> None:
        client = self._exec_client({"8000:python3": ("200\n", "")})
        assert KubectlExecVLLMClient(client, "default", "vllm-pod", port=8000).get_health()
        assert discover_vllm_service(client, "default", "vllm-pod") == ("kubectl-exec", 8000)

    def test_curl_fallback_200(self) -> None:
        client = self._exec_client({"8080:curl": ("200", "")})
        assert discover_vllm_service(client, "default", "vllm-pod") == ("kubectl-exec", 8080)

    def test_port_from_container_args(self) -> None:
        client = self._exec_client({"9000:python3": ("200\n", "")})
        args = ["vllm", "serve", "m", "--port", "9000"]
        assert discover_vllm_service(client, "default", "vllm-pod", container_args=args) == (
            "kubectl-exec", 9000,
        )

    def test_port_from_args_forms(self) -> None:
        assert port_from_args(["--port", "9000"]) == 9000
        assert port_from_args(["--port=9001"]) == 9001
        assert port_from_args(["sh", "-c", "vllm serve m --port 9002"]) == 9002
        assert port_from_args(["vllm", "serve", "m"]) is None
        assert port_from_args(["--port", "$(PORT)"]) is None

    def test_port_ignores_other_commands_in_sh_c(self) -> None:
        script = "ray start --head --port=6379 && vllm serve m"
        assert port_from_args(["sh", "-c", script]) is None
        assert port_from_args(["sh", "-c", "vllm serve m --port 9000 && sleep 1"]) == 9000
        assert port_from_args(["sh", "-c", "vllm serve m; ray start --port 6379"]) is None
        assert port_from_args(["python3", "-m", "vllm.entrypoints.openai.api_server", "--port", "9001"]) == 9001

    def test_ray_port_falls_back_to_common_ports(self) -> None:
        client = self._exec_client({"8000:python3": ("200\n", "")})
        args = ["sh", "-c", "ray start --head --port=6379 && vllm serve m"]
        assert discover_vllm_service(client, "default", "vllm-pod", container_args=args) == (
            "kubectl-exec", 8000,
        )

    def test_arg_port_tried_before_common_ports(self) -> None:
        # --port says 9000 but nothing answers there; 8000 is still tried
        client = self._exec_client({"8000:python3": ("200\n", "")})
        args = ["vllm", "serve", "m", "--port", "9000"]
        assert discover_vllm_service(client, "default", "vllm-pod", container_args=args) == (
            "kubectl-exec", 8000,
        )


class TestExecContainerName:
    """kubectl exec must name the container on multi-container pods (issue #48)."""

    def test_kubectl_exec_client_passes_container(self) -> None:
        from piqc.collectors.vllm_api_client import KubectlExecVLLMClient

        k8s = Mock()
        k8s.exec_in_pod.return_value = ("ok", "")
        client = KubectlExecVLLMClient(k8s, "default", "vllm-pod", container="vllm")

        client._exec_curl("/metrics")

        assert k8s.exec_in_pod.call_args.kwargs["container"] == "vllm"

    def test_discover_service_passes_container(self) -> None:
        k8s = Mock()
        k8s.list_pods.return_value = []
        k8s.exec_in_pod.return_value = ("200", "")

        result = discover_vllm_service(k8s, "default", "vllm-pod", container="vllm")

        assert result == ("kubectl-exec", 8000)
        assert k8s.exec_in_pod.call_args.kwargs["container"] == "vllm"

    def test_exec_health_check_passes_container(self) -> None:
        from piqc.collectors.vllm_api_client import KubectlExecVLLMClient

        k8s = Mock()
        k8s.exec_in_pod.return_value = ("200", "")
        client = KubectlExecVLLMClient(k8s, "default", "vllm-pod", container="vllm")

        assert client.get_health() is True
        assert k8s.exec_in_pod.call_args.kwargs["container"] == "vllm"


class TestEngineVersion:
    """The vLLM version comes from GET /version (issue #79)."""

    @patch("requests.get")
    def test_get_version(self, mock_get: Mock) -> None:
        mock_get.return_value = Mock(status_code=200, text='{"version": "0.34.0"}')
        client = VLLMAPIClient("http://localhost:8000")
        assert client.get_version() == "0.34.0"
        assert mock_get.call_args.args[0] == "http://localhost:8000/version"
        # Short timeout: /version must not slow the scan down
        assert mock_get.call_args.kwargs["timeout"] <= 3

    @patch("requests.get")
    def test_get_version_failures_return_none(self, mock_get: Mock) -> None:
        client = VLLMAPIClient("http://localhost:8000")
        mock_get.return_value = Mock(status_code=404, text="Not Found")
        assert client.get_version() is None
        mock_get.return_value = Mock(status_code=200, text="not json")
        assert client.get_version() is None
        mock_get.return_value = Mock(status_code=200, text='{"version": ""}')
        assert client.get_version() is None
        mock_get.side_effect = requests_exc("timed out")
        assert client.get_version() is None

    @patch.object(VLLMAPIClient, "get_version")
    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_runtime_metrics_carry_version(
        self, mock_metrics: Mock, mock_models: Mock, mock_health: Mock, mock_version: Mock
    ) -> None:
        mock_health.return_value = True
        mock_models.return_value = []
        mock_metrics.return_value = "vllm:num_requests_running 1\n"
        mock_version.return_value = "0.34.0"
        metrics = VLLMAPIClient("http://localhost:8000", scrape_interval=0).get_runtime_metrics()
        assert metrics.engine_version == "0.34.0"
        assert metrics.requests.running == 1

    @patch.object(VLLMAPIClient, "get_version")
    @patch.object(VLLMAPIClient, "get_health")
    @patch.object(VLLMAPIClient, "get_models")
    @patch.object(VLLMAPIClient, "get_metrics_raw")
    def test_version_failure_is_not_fatal(
        self, mock_metrics: Mock, mock_models: Mock, mock_health: Mock, mock_version: Mock
    ) -> None:
        mock_health.return_value = True
        mock_models.return_value = []
        mock_metrics.return_value = "vllm:num_requests_running 1\n"
        mock_version.return_value = None
        metrics = VLLMAPIClient("http://localhost:8000", scrape_interval=0).get_runtime_metrics()
        assert metrics.api_available is True
        assert metrics.engine_version is None
        assert metrics.requests.running == 1

    def test_kubectl_exec_get_version(self) -> None:
        k8s = Mock()
        k8s.exec_in_pod.return_value = ('{"version": "0.34.0"}\n', "")
        client = KubectlExecVLLMClient(k8s, "default", "vllm-pod", port=8000)
        assert client.get_version() == "0.34.0"
        command = k8s.exec_in_pod.call_args.kwargs["command"]
        assert "http://localhost:8000/version" in command[-1]
        assert "timeout=3" in command[-1]

    def test_kubectl_exec_version_unreadable(self) -> None:
        k8s = Mock()
        k8s.exec_in_pod.return_value = ("", "Traceback ... HTTPError 404")
        client = KubectlExecVLLMClient(k8s, "default", "vllm-pod", port=8000)
        assert client.get_version() is None

    def test_kubectl_exec_runtime_metrics_carry_version(self) -> None:
        k8s = Mock()

        def exec_in_pod(pod_name, namespace, command, **kwargs):
            script = command[-1]
            if "/health" in script:
                return ("200\n", "")
            if "/version" in script:
                return ('{"version": "0.34.0"}', "")
            if "/metrics" in script:
                return ("vllm:num_requests_running 2\n", "")
            return ("", "")

        k8s.exec_in_pod.side_effect = exec_in_pod
        client = KubectlExecVLLMClient(k8s, "default", "vllm-pod", port=8000, scrape_interval=0)
        metrics = client.get_runtime_metrics()
        assert metrics.engine_version == "0.34.0"
        assert metrics.requests.running == 2

    def test_scan_reports_version_endpoint_not_latest_tag(self, tmp_path) -> None:
        """End to end: a :latest image gets the version vLLM serves at /version."""
        import json

        from piqc.core.orchestrator import ScanOrchestrator, ScanResult
        from piqc.generators.piqc_generator import PIQCGenerator
        from piqc.models.modelspec import InferenceDeployment

        k8s = MagicMock()
        k8s.list_pods.return_value = []
        k8s.cluster_name = "test"
        k8s.context = "test"
        orch = ScanOrchestrator(k8s_client=k8s, enable_exec=False, enable_runtime_collection=True)
        orch.dcgm_collector = MagicMock()
        orch.dcgm_collector.collect.return_value = MagicMock(available=False)
        deployment = InferenceDeployment(
            name="vllm", namespace="inference", framework="vllm", confidence=0.9,
            deployment_type="Deployment", replicas=1, pod_names=["vllm-abc"],
            container_image="vllm/vllm-openai:latest",
        )
        api = MagicMock()
        api.get_runtime_metrics.return_value = VLLMRuntimeMetrics(
            api_available=True, health_status="healthy", engine_version="0.34.0"
        )
        with patch("piqc.core.orchestrator.discover_vllm_service", return_value=("http://10.0.0.1:8000", None)), \
                patch("piqc.core.orchestrator.VLLMAPIClient", return_value=api):
            spec = orch._generate_modelspec(deployment, ScanResult())

        with open(PIQCGenerator().generate([spec], str(tmp_path))) as f:
            fact = json.load(f)["objects"][0]["facts"]["runtime.engineVersion"]
        assert fact["value"] == "0.34.0"
        assert fact["source"]["method"] == "GET /version"

    @staticmethod
    def _http_get(version_effect):
        """requests.get stand-in: healthy server whose /version misbehaves."""
        def get(url, **kwargs):
            if url.endswith("/version"):
                if isinstance(version_effect, Exception):
                    raise version_effect
                return Mock(status_code=200, text=version_effect)
            if url.endswith("/health"):
                return Mock(status_code=200)
            if url.endswith("/metrics"):
                return Mock(status_code=200, text="vllm:num_requests_running 3\n")
            return Mock(status_code=404, raise_for_status=Mock(side_effect=requests_exc("404")))
        return get

    @pytest.mark.parametrize(
        "version_effect",
        [ValueError("Invalid URL"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), "[1, 2]", '"0.34.0"', "{"],
    )
    def test_version_errors_do_not_break_http_collection(self, version_effect) -> None:
        with patch("requests.get", side_effect=self._http_get(version_effect)):
            metrics = VLLMAPIClient("http://localhost:8000", scrape_interval=0).get_runtime_metrics()
        assert metrics.api_available is True
        assert metrics.engine_version is None
        assert metrics.requests.running == 3

    def test_unexpected_error_is_not_swallowed(self) -> None:
        # Only known non-fatal errors are caught; a real bug still surfaces
        with patch("requests.get", side_effect=self._http_get(RuntimeError("bug"))):
            with pytest.raises(RuntimeError):
                VLLMAPIClient("http://localhost:8000").get_version()

    def test_exec_error_on_version_does_not_break_kubectl_collection(self) -> None:
        k8s = Mock()

        def exec_in_pod(pod_name, namespace, command, **kwargs):
            script = command[-1]
            if "/version" in script:
                raise RuntimeError("exec stream closed")
            if "/health" in script:
                return ("200\n", "")
            if "/metrics" in script:
                return ("vllm:num_requests_running 2\n", "")
            return ("", "")

        k8s.exec_in_pod.side_effect = exec_in_pod
        client = KubectlExecVLLMClient(k8s, "default", "vllm-pod", port=8000, scrape_interval=0)
        metrics = client.get_runtime_metrics()
        assert metrics.api_available is True
        assert metrics.engine_version is None
        assert metrics.requests.running == 2
