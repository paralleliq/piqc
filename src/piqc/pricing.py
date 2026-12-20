"""
Live GPU prices (--live-prices), from the United Compute GPU price tracker.

The whole price list is downloaded and matched locally, so the request says
nothing about the cluster. Data licence: CC BY 4.0, credit required wherever
the prices are shown.
"""

import csv
import math
import time
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Optional

import requests

PRICES_URL = (
    "https://raw.githubusercontent.com/United-Compute/gpu-price-tracker/main/data/offers.csv"
)
ATTRIBUTION = "United Compute GPU Price Tracker (CC BY 4.0)"
ATTRIBUTION_URL = "https://unitedcompute.ai/gpu-price-tracker"

# The list is published daily; an older one means publishing stopped.
MAX_AGE = timedelta(days=3)

# About 2 MB today.
MAX_BYTES = 20_000_000

# A market median over fewer clouds than this isn't a market price.
MIN_CLOUDS_FOR_MEDIAN = 3

# GPU product names as the NVIDIA driver and the nvidia.com/gpu.product label
# spell them (see _normalize) -> tracker gpu_id. Exact names only: an unknown
# GPU keeps the built-in price rather than a similar GPU's.
_GPU_IDS = {
    "A10": "a10-24gb",
    "A10G": "a10g-24gb",
    "A30": "a30-24gb",
    "A40": "a40-48gb",
    "A100 PCIE 40GB": "a100-pcie-40gb",
    "A100 80GB PCIE": "a100-pcie-80gb",
    "A100 SXM4 40GB": "a100-sxm-40gb",
    "A100 SXM4 80GB": "a100-sxm-80gb",
    "B200": "b200-sxm-180gb",
    "B300 SXM6 AC": "b300-sxm-288gb",
    "H100 80GB HBM3": "h100-sxm-80gb",
    "H100 NVL": "h100-nvl-94gb",
    "H100 PCIE": "h100-pcie-80gb",
    "H200": "h200-sxm-141gb",
    "H200 NVL": "h200-nvl-141gb",
    "L4": "l4-24gb",
    "L40": "l40-48gb",
    "L40S": "l40s-48gb",
    "T4": "t4-16gb",
}

_CLOUDS = ("aws", "gcp", "azure")


def _normalize(gpu_type: str) -> str:
    """"NVIDIA-H100-80GB-HBM3-SHARED" -> "H100 80GB HBM3"."""
    name = gpu_type.upper().replace("-", " ")
    for prefix in ("NVIDIA ", "TESLA "):
        name = name.removeprefix(prefix)
    return name.removesuffix(" SHARED")


class LivePrices:
    """USD per GPU-hour, looked up by node."""

    def __init__(self, csv_text: str) -> None:
        """Parse the tracker's offers.csv. Raises ValueError if it isn't
        usable (wrong format, or not updated in MAX_AGE)."""
        # (cloud, instance type, region, pricing) -> price
        self._instances: dict[tuple[str, str, str, str], float] = {}
        # (gpu_id, pricing) -> cloud -> its cheapest price
        self._market: dict[tuple[str, str], dict[str, float]] = {}
        last_checked = ""
        try:
            for row in csv.DictReader(csv_text.splitlines()):
                last_checked = max(last_checked, row["checked_at"])
                if row["fresh"] == "true":
                    self._add(row)
            self.updated_at = datetime.fromisoformat(last_checked.replace("Z", "+00:00"))
            age = datetime.now(timezone.utc) - self.updated_at
        except (csv.Error, LookupError, TypeError, ValueError, AttributeError) as e:
            raise ValueError(f"unexpected price list format: {e!r}") from e
        if age > MAX_AGE:
            raise ValueError(f"price list is out of date ({self.updated_at:%Y-%m-%d})")

    def _add(self, row: dict[str, str]) -> None:
        # Marketplaces have no list price, only the price you can rent at now.
        price = float(row["list_price_per_hour"] or row["price_per_hour"] or 0)
        if row["currency"] != "USD" or not math.isfinite(price) or price <= 0:
            return
        cloud, pricing = row["provider_id"], row["pricing"]
        if cloud in _CLOUDS:
            # e.g. "aws|p5.48xlarge@us-east-1|default|spot|8x"
            instance, _, region = row["offer_id"].split("|")[1].partition("@")
            self._instances[(cloud, instance.lower(), region, pricing)] = price
        if row["cloud_type"] == "datacenter" and row["reseller"] == "false":
            clouds = self._market.setdefault((row["gpu_id"], pricing), {})
            clouds[cloud] = min(price, clouds.get(cloud, price))

    def price(
        self,
        cloud: Optional[str],
        labels: dict[str, str],
        capacity_type: Optional[str],
    ) -> Optional[float]:
        """Price of one GPU-hour on a node, or None if it isn't known.

        On AWS, GCP and Azure: the price of that instance type in that region.
        Elsewhere (on-prem, other clouds): the median across clouds for that
        GPU. A spot node never gets an on-demand price, or the reverse.
        """
        pricing = "spot" if capacity_type == "spot" else "on_demand"
        if cloud in _CLOUDS:
            instance = labels.get("node.kubernetes.io/instance-type", "").lower()
            region = labels.get("topology.kubernetes.io/region", "")
            return self._instances.get((cloud, instance, region, pricing))
        gpu_id = _GPU_IDS.get(_normalize(labels.get("nvidia.com/gpu.product", "")))
        prices = self._market.get((gpu_id or "", pricing), {})
        if len(prices) < MIN_CLOUDS_FOR_MEDIAN:
            return None
        return median(prices.values())


def fetch_live_prices(timeout: int = 30) -> LivePrices:
    """Download today's price list, in at most about `timeout` seconds. Raises
    on a network error or a list that can't be used."""
    deadline = time.monotonic() + timeout
    body = bytearray()
    with requests.get(PRICES_URL, timeout=timeout, stream=True) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=16 * 1024):
            body += chunk
            if len(body) > MAX_BYTES:
                raise ValueError(f"price list is too big (over {MAX_BYTES // 1_000_000} MB)")
            if time.monotonic() > deadline:
                raise requests.Timeout(f"price list took over {timeout} s to download")
    return LivePrices(body.decode("utf-8"))
