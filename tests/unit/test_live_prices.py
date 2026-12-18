"""Live GPU prices from the United Compute tracker (--live-prices, #94)."""

from datetime import datetime, timedelta, timezone
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
import requests
from click.testing import CliRunner
from kubernetes.client import V1Node, V1NodeSpec, V1NodeStatus, V1ObjectMeta
from rich.console import Console

from piqc.cli import commands
from piqc.core.orchestrator import (
    ScanOrchestrator,
    ScanResult,
    UnallocatedNodeInfo,
    WorkloadPlacement,
)
from piqc.generators.table_generator import TableGenerator
from piqc.pricing import PRICES_URL, LivePrices, fetch_live_prices
from tests.unit.test_capacity_type import _deployment, _pod
from tests.unit.test_piqc_generator import create_test_modelspec

HEADER = (
    "offer_id,gpu_id,provider_id,reseller,cloud_type,pricing,"
    "currency,price_per_hour,list_price_per_hour,checked_at,fresh"
)


def _offer(
    offer_id, gpu_id, pricing, list_price, price="", reseller="false", fresh="true", age_days=0,
    cloud_type="datacenter", currency="USD",
):
    checked = datetime.now(timezone.utc) - timedelta(days=age_days)
    cloud = offer_id.split("|")[0]
    return (
        f"{offer_id},{gpu_id},{cloud},{reseller},{cloud_type},{pricing},"
        f"{currency},{price},{list_price},{checked:%Y-%m-%dT%H:%M:%SZ},{fresh}"
    )


OFFERS = [
    _offer("gcp|g2-standard-4@us-central1|default|on_demand", "l4-24gb", "on_demand", "0.71"),
    _offer("gcp|g2-standard-4@us-central1|default|spot", "l4-24gb", "spot", "0.42"),
    _offer("gcp|g2-standard-4@europe-west1|default|on_demand", "l4-24gb", "on_demand", "0.80"),
    _offer("gcp|g2-standard-8@us-central1|default|on_demand", "l4-24gb", "on_demand", "0.85"),
    _offer("gcp|a3-highgpu-8g@us-central1|default|on_demand|8x", "h100-sxm-80gb", "on_demand", "10.98", fresh="false"),
    _offer("azure|Standard_NV36adms_A10_v5@eastus|default|spot", "a10-24gb", "spot", "0.60"),
    _offer("lambda|h100|default|on_demand", "h100-sxm-80gb", "on_demand", "3.00"),
    _offer("nebius|h100|default|on_demand", "h100-sxm-80gb", "on_demand", "2.50"),
    _offer("nebius|h100-big|default|on_demand", "h100-sxm-80gb", "on_demand", "9.00"),
    _offer("vast|h100|default|on_demand", "h100-sxm-80gb", "on_demand", "", price="2.00"),
    _offer("resold|h100|default|on_demand", "h100-sxm-80gb", "on_demand", "0.10", reseller="true"),
    _offer("hosts|h100|community|on_demand", "h100-sxm-80gb", "on_demand", "0.20", cloud_type="community"),
    _offer("lambda|b200|default|on_demand", "b200-sxm-180gb", "on_demand", "8.00"),
]


def _prices(*offers):
    return LivePrices("\n".join([HEADER, *(offers or OFFERS)]))


def _labels(instance=None, region=None, product=None):
    labels = {
        "node.kubernetes.io/instance-type": instance,
        "topology.kubernetes.io/region": region,
        "nvidia.com/gpu.product": product,
    }
    return {k: v for k, v in labels.items() if v}


class TestLookup:
    def test_cloud_node_gets_its_instance_and_region_price(self):
        prices = _prices()
        assert prices.price("gcp", _labels("g2-standard-4", "us-central1"), "on-demand") == 0.71
        assert prices.price("gcp", _labels("g2-standard-4", "europe-west1"), "on-demand") == 0.80
        assert prices.price("gcp", _labels("g2-standard-8", "us-central1"), None) == 0.85

    def test_spot_and_on_demand_never_stand_in_for_each_other(self):
        prices = _prices()
        assert prices.price("gcp", _labels("g2-standard-4", "us-central1"), "spot") == 0.42
        assert prices.price("gcp", _labels("g2-standard-4", "europe-west1"), "spot") is None
        assert prices.price("azure", _labels("Standard_NV36adms_A10_v5", "eastus"), "on-demand") is None

    def test_instance_type_label_case_does_not_matter(self):
        labels = _labels("Standard_NV36adms_A10_v5", "eastus")
        assert _prices().price("azure", labels, "spot") == 0.60

    @pytest.mark.parametrize("price", ["nan", "inf", "-inf", "0", "-1"])
    def test_impossible_price_is_ignored(self, price):
        offer = _offer("gcp|g2-standard-4@us-central1|default|on_demand", "l4-24gb", "on_demand", price)
        assert _prices(offer).price("gcp", _labels("g2-standard-4", "us-central1"), None) is None

    def test_other_currency_is_ignored(self):
        offer = _offer(
            "gcp|g2-standard-4@us-central1|default|on_demand", "l4-24gb", "on_demand", "0.7", currency="EUR"
        )
        assert _prices(offer).price("gcp", _labels("g2-standard-4", "us-central1"), None) is None

    def test_unknown_instance_is_unknown_not_the_market_median(self):
        labels = _labels("p5.48xlarge", "us-east-1", "NVIDIA-H100-80GB-HBM3")
        assert _prices().price("aws", labels, "on-demand") is None

    def test_offer_the_tracker_no_longer_sees_is_ignored(self):
        assert _prices().price("gcp", _labels("a3-highgpu-8g", "us-central1"), None) is None

    @pytest.mark.parametrize(
        "product", ["NVIDIA-H100-80GB-HBM3", "NVIDIA H100 80GB HBM3", "NVIDIA-H100-80GB-HBM3-SHARED"]
    )
    def test_on_prem_gets_the_median_of_each_clouds_cheapest(self, product):
        # lambda 3, nebius 2.50 (not 9), vast 2 (no list price); the reseller and community hosts don't count
        assert _prices().price("on-prem / other", _labels(product=product), None) == 2.50

    @pytest.mark.parametrize(
        "product",
        ["NVIDIA-B200", "NVIDIA-GB10", "NVIDIA-H100-PCIe", "NVIDIA-H100-80GB-HBM3-MIG-1g.10gb", None],
    )
    def test_on_prem_without_a_market_price(self, product):
        assert _prices().price("on-prem / other", _labels(product=product), None) is None


class TestPriceList:
    def test_out_of_date_list_is_refused(self):
        with pytest.raises(ValueError, match="out of date"):
            _prices(_offer("lambda|h100|default|on_demand", "h100-sxm-80gb", "on_demand", "3", age_days=5))

    @pytest.mark.parametrize("text", ["", "<html>not found</html>", "a,b\n1,2", HEADER])
    def test_unexpected_content_is_refused(self, text):
        with pytest.raises(ValueError):
            LivePrices(text)

    @pytest.mark.parametrize(
        "row",
        [
            _offer("gcp", "l4-24gb", "on_demand", "0.7"),
            _offer("lambda|x", "l4-24gb", "on_demand", "0.7").replace("Z,", ","),
            _offer("lambda|" + "x" * 200_000, "l4-24gb", "on_demand", "0.7"),
            _offer("lambda|x", "l4-24gb", "on_demand", "cheap"),
        ],
        ids=["offer_id without parts", "date without timezone", "oversized field", "price not a number"],
    )
    def test_malformed_row_is_refused(self, row):
        with pytest.raises(ValueError, match="unexpected price list format"):
            _prices(row)



class TestDownload:
    def _fetch(self, chunks, clock=None, status=None, timeout=7):
        with patch("piqc.pricing.requests.get") as get, \
                patch("piqc.pricing.time.monotonic", side_effect=clock or (lambda: 0.0)):
            response = get.return_value.__enter__.return_value
            response.iter_content.return_value = iter(chunks)
            response.raise_for_status.side_effect = status
            return fetch_live_prices(timeout=timeout), get

    def test_request_says_nothing_about_the_cluster(self):
        text = "\n".join([HEADER, *OFFERS]).encode()
        prices, get = self._fetch([text[:100], text[100:]])
        assert prices.price("gcp", _labels("g2-standard-4", "us-central1"), None) == 0.71
        get.assert_called_once_with(PRICES_URL, timeout=7, stream=True)

    def test_http_error_is_raised(self):
        text = "\n".join([HEADER, *OFFERS]).encode()
        with pytest.raises(requests.HTTPError):
            self._fetch([text], status=requests.HTTPError("503"))

    def test_too_big_is_refused(self):
        with pytest.raises(ValueError, match="too big"):
            self._fetch(b"x" * 1_000_000 for _ in range(100))

    def test_slow_download_is_stopped(self):
        seconds = iter(range(0, 1000, 5))
        with pytest.raises(requests.Timeout):
            self._fetch((b"x" for _ in range(100)), clock=lambda: next(seconds))


def _node(name, spot=False, region="us-central1"):
    labels = _labels("g2-standard-4", region, "Tesla-L4")
    labels["cloud.google.com/gke-nodepool"] = "l4"
    if spot:
        labels["cloud.google.com/gke-spot"] = "true"
    return V1Node(
        metadata=V1ObjectMeta(name=name, labels=labels),
        spec=V1NodeSpec(provider_id="gce://project/zone/vm"),
        status=V1NodeStatus(allocatable={"nvidia.com/gpu": "1"}),
    )


class TestOrchestrator:
    def _orch(self, nodes, pods=(), prices=None):
        k8s = MagicMock()
        k8s.list_nodes.return_value = nodes
        k8s.list_all_pods.return_value = list(pods)
        return ScanOrchestrator(k8s_client=k8s, prices=prices)

    def test_idle_node_gets_its_price(self):
        (node,) = self._orch([_node("a", spot=True)], prices=_prices())._analyze_node_capacity()
        assert node.gpu_price == 0.42

    def test_deployment_price_is_the_average_over_its_pods(self):
        orch = self._orch(
            [_node("a"), _node("b", spot=True)], [_pod("v-0", "a"), _pod("v-1", "b")], _prices()
        )
        placement = orch._analyze_workload_placement([_deployment(["v-0", "v-1"])])["inference/vllm"]
        assert placement.gpu_price == pytest.approx((0.71 + 0.42) / 2)

    def test_deployment_price_unknown_if_one_node_has_none(self):
        orch = self._orch(
            [_node("a"), _node("b", region="mars")], [_pod("v-0", "a"), _pod("v-1", "b")], _prices()
        )
        placement = orch._analyze_workload_placement([_deployment(["v-0", "v-1"])])["inference/vllm"]
        assert placement.gpu_price is None

    def test_no_price_without_the_flag(self):
        (node,) = self._orch([_node("a")])._analyze_node_capacity()
        assert node.gpu_price is None


def _render(spec, gpu_price, capacity_type="spot", nodes=None, **kwargs):
    buf = StringIO()
    placements = {
        f"{spec.metadata.namespace}/{spec.metadata.name}": WorkloadPlacement(
            node_count=1, node_gpu_count=1, capacity_type=capacity_type, gpu_price=gpu_price
        )
    }
    TableGenerator(Console(file=buf, width=250), datetime(2026, 12, 18)).generate_summary_table(
        [spec], workload_placements=placements, unallocated_nodes=nodes, **kwargs
    )
    return buf.getvalue()


class TestTable:
    def _spec(self, **kwargs):
        return create_test_modelspec(gpu_type="L4", gpu_count=1, gpu_utilization=50, **kwargs)

    def test_spot_price_is_used_and_credited(self):
        out = _render(self._spec(), 0.42)
        assert "$0.42" in out
        assert "spot*" not in out and "upper bound" not in out
        assert "United Compute GPU Price Tracker (CC BY 4.0), 2026-12-18" in out
        assert "https://unitedcompute.ai/gpu-price-tracker" in out

    def test_without_a_match_the_built_in_price_is_labelled(self):
        out = _render(self._spec(), None)
        assert "$0.80 spot*" in out
        assert "No live price for 1 deployment(s) or idle node(s)" in out
        assert "United Compute" not in out

    def test_gpu_cost_wins(self):
        assert "$9.00" in _render(self._spec(), 0.42, gpu_cost_override=9.0)

    def test_idle_node_price(self):
        node = UnallocatedNodeInfo(
            node_name="n", gpu_type="L4", total_gpus=1, allocated_gpus=0, unallocated_gpus=1,
            capacity_type="spot", gpu_price=0.5,
        )
        out = _render(self._spec(), 0.42, nodes=[node])
        assert "$12.00/day" in out
        assert "idle node(s) on spot" not in out

    def test_node_cost_is_not_reported_as_a_built_in_rate(self):
        node = UnallocatedNodeInfo(
            node_name="n", gpu_type="L4", total_gpus=1, allocated_gpus=0, unallocated_gpus=1,
        )
        out = _render(self._spec(), 0.42, nodes=[node], node_cost_override=3.0)
        assert "$72.00/day" in out
        assert "No live price" not in out
        assert "United Compute" in out

    def test_gpu_cost_leaves_no_price_notes(self):
        out = _render(self._spec(), None, gpu_cost_override=9.0)
        assert "No live price" not in out

    def test_fragmented_node_price(self):
        node = UnallocatedNodeInfo(
            node_name="n", gpu_type="L4", total_gpus=4, allocated_gpus=3, unallocated_gpus=1,
            capacity_type="spot", gpu_price=0.5,
        )
        spec = self._spec()
        spec.resources.gpus = spec.resources.gpus * 2  # needs 2, the node has 1 left
        orch = ScanOrchestrator(k8s_client=MagicMock())
        orch.k8s_client.list_all_pods.return_value = []
        (fragmented,) = orch._analyze_fragmentation([node], [spec])
        assert fragmented.gpu_price == 0.5
        out = _render(spec, 0.42, nodes=[node], fragmented_nodes=[fragmented])
        line = next(line for line in out.splitlines() if "Fragmented nodes" in line)
        assert "$12.00/day" in line
        assert "idle node(s) on spot" not in out

    def test_misplacement_never_exceeds_the_live_cost(self):
        spec = create_test_modelspec(model_name="org/tiny-3B", gpu_type="H100-PCIE-80GB", gpu_count=1)
        gen = TableGenerator(Console(file=StringIO()))
        gen._placements = {
            f"{spec.metadata.namespace}/{spec.metadata.name}": WorkloadPlacement(1, 1, "spot", gpu_price=1.0)
        }
        misplaced, waste, _ = gen._compute_misplacement(spec, None)
        # Built-in H100 $4.00 -> T4 $0.45 saves 88.75%; the same share of $1.00/h
        assert misplaced and waste == pytest.approx(0.8875 * 24)


class TestCli:
    def _run(self, args, fetch, result=None):
        k8s = MagicMock()
        k8s.get_connection_info.return_value = {"context": "ctx", "cluster": "c"}
        with patch.object(commands, "K8sClient", return_value=k8s), \
                patch.object(commands, "fetch_live_prices", fetch), \
                patch.object(commands, "ScanOrchestrator") as orch_cls:
            orch_cls.return_value.scan.return_value = result or ScanResult()
            out = CliRunner().invoke(commands.scan, args)
        assert out.exit_code == 0, out.output
        return out, orch_cls.call_args.kwargs["prices"]

    def test_nothing_is_downloaded_without_the_flag(self):
        fetch = MagicMock()
        assert self._run([], fetch)[1] is None
        fetch.assert_not_called()

    def test_gpu_cost_needs_no_download(self):
        fetch = MagicMock()
        self._run(["--live-prices", "--gpu-cost", "3"], fetch)
        fetch.assert_not_called()

    def test_prices_reach_the_orchestrator(self):
        prices = _prices()
        assert self._run(["--live-prices"], MagicMock(return_value=prices))[1] is prices

    @pytest.mark.parametrize("error", [requests.ConnectionError("no route"), ValueError("out of date")])
    def test_scan_goes_on_with_built_in_prices_when_the_download_fails(self, error):
        out, prices = self._run(["--live-prices"], MagicMock(side_effect=error))
        assert prices is None
        assert "using built-in prices" in out.output

    @pytest.mark.parametrize("output_format", ["table", "json"])
    def test_prices_are_credited_in_the_output(self, output_format, tmp_path):
        result = ScanResult()
        result.unallocated_nodes = [
            UnallocatedNodeInfo(
                node_name="n", gpu_type="L4", total_gpus=1, allocated_gpus=0, unallocated_gpus=1,
                gpu_price=0.5,
            )
        ]
        out, _ = self._run(
            ["--live-prices", "--format", output_format, "-o", str(tmp_path)],
            MagicMock(return_value=_prices()), result,
        )
        assert "$12.00/day" in out.output
        assert "United Compute GPU Price Tracker (CC BY 4.0)" in out.output

    def test_says_when_the_format_shows_no_prices(self, tmp_path):
        notice = "--live-prices has no effect with --format json"
        result = ScanResult()
        result.modelspecs = [create_test_modelspec()]
        fetch = MagicMock(return_value=_prices())
        out, _ = self._run(["--live-prices", "--format", "json", "-o", str(tmp_path)], fetch, result)
        assert notice in out.output
        out, _ = self._run(["--live-prices"], fetch, result)
        assert notice not in out.output
