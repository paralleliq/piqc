"""
CPU metrics collection using /proc/stat.

Collects real-time CPU utilization from pods by executing two /proc/stat
reads a short interval apart inside the target container, then computing
per-field deltas the same way top/vmstat do. No metrics-server or DCGM
dependency - just exec_in_pod(), matching the mechanism gpu_collector.py
already uses.
"""

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from piqc.core.k8s_client import K8sClient
from piqc.utils.exceptions import CPUMetricsUnavailableError
from piqc.utils.logger import get_logger


logger = get_logger(__name__)

# /proc/stat "cpu  " summary line field order (man proc_stat). Fields beyond
# guest/guest_nice exist on newer kernels but aren't needed for utilization math.
_PROC_STAT_FIELDS = [
    "user", "nice", "system", "idle", "iowait",
    "irq", "softirq", "steal", "guest", "guest_nice",
]

_SNAPSHOT_MARKER = "---PIQC-CPU-SNAPSHOT---"

# /proc/stat is host-wide inside a container, so the pod's own CPU usage and
# limit come from its cgroup: v2 cpu.stat/cpu.max, or v1 cpuacct.usage and
# cfs quota/period. Each value is echoed on its own prefixed line; a missing
# file just leaves the line empty. /proc/uptime gives the real elapsed time
# between the two snapshots (sleep alone doesn't include exec overhead).
# Only cat (which /proc/stat already needs) and shell builtins, with stderr
# silenced: a missing tool's "not found" on stderr would otherwise read as
# "no shell" and drop the /proc/stat fallback too.
_SNAPSHOT_COMMAND = (
    "cat /proc/stat; "
    "echo \"piqc_uptime $(cat /proc/uptime 2>/dev/null)\"; "
    "{ while read -r k v; do [ \"$k\" = usage_usec ] && echo \"piqc_cg2_usage_usec $v\"; done "
    "< /sys/fs/cgroup/cpu.stat; } 2>/dev/null; "
    "echo \"piqc_cg2_cpu_max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)\"; "
    "echo \"piqc_cg1_usage_ns $(cat /sys/fs/cgroup/cpuacct/cpuacct.usage 2>/dev/null)\"; "
    "echo \"piqc_cg1_quota_us $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)\"; "
    "echo \"piqc_cg1_period_us $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null)\""
)


@dataclass
class CPUMetrics:
    """CPU utilization computed from two /proc/stat snapshots."""

    utilization_percent: float
    iowait_percent: float
    cpu_count: Optional[int]
    collection_timestamp: datetime


def _parse_cpu_line(line: str) -> dict[str, int]:
    """Parse a '/proc/stat' aggregate 'cpu  ...' line into named jiffy counters."""
    parts = line.split()
    if not parts or parts[0] != "cpu":
        raise ValueError(f"Not a 'cpu' summary line: {line!r}")

    values = parts[1:]
    fields: dict[str, int] = {}
    for name, value in zip(_PROC_STAT_FIELDS, values):
        fields[name] = int(value)
    return fields


def _count_cpus(stat_text: str) -> int:
    """Count per-core 'cpuN' lines (cpu0, cpu1, ...) in a /proc/stat snapshot."""
    return sum(1 for line in stat_text.splitlines() if line.startswith("cpu") and line[3:4].isdigit())


def _snapshot_values(snapshot: str) -> dict[str, list[str]]:
    """Map each 'piqc_<name> ...' line in a snapshot to its (possibly empty) values."""
    values: dict[str, list[str]] = {}
    for line in snapshot.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("piqc_"):
            values[parts[0]] = parts[1:]
    return values


def _cgroup_usage_seconds(values: dict[str, list[str]]) -> Optional[float]:
    """Total CPU seconds the container's cgroup has used (v2, else v1)."""
    if values.get("piqc_cg2_usage_usec"):
        return int(values["piqc_cg2_usage_usec"][0]) / 1e6
    if values.get("piqc_cg1_usage_ns"):
        return int(values["piqc_cg1_usage_ns"][0]) / 1e9
    return None


def _cgroup_cpu_limit(values: dict[str, list[str]]) -> Optional[float]:
    """CPU limit in cores from the cgroup quota/period, or None if unlimited."""
    cpu_max = values.get("piqc_cg2_cpu_max") or []
    if len(cpu_max) == 2 and cpu_max[0] != "max":
        return int(cpu_max[0]) / int(cpu_max[1])
    quota = values.get("piqc_cg1_quota_us") or []
    period = values.get("piqc_cg1_period_us") or []
    if quota and period and int(quota[0]) > 0:
        return int(quota[0]) / int(period[0])
    return None


def _compute_cgroup_utilization(
    snapshot_a: str, snapshot_b: str, fallback_interval: float
) -> Optional[tuple[float, int]]:
    """
    Container CPU utilization % and core count from its cgroup.

    Utilization is cgroup CPU time used over the elapsed time times the
    cores available to the container: its limit, or every node core if it
    has none. Returns None when no cgroup usage counter is readable.
    """
    values_a = _snapshot_values(snapshot_a)
    values_b = _snapshot_values(snapshot_b)

    usage_a = _cgroup_usage_seconds(values_a)
    usage_b = _cgroup_usage_seconds(values_b)
    if usage_a is None or usage_b is None:
        return None

    elapsed = fallback_interval
    if values_a.get("piqc_uptime") and values_b.get("piqc_uptime"):
        elapsed = float(values_b["piqc_uptime"][0]) - float(values_a["piqc_uptime"][0])
    if elapsed <= 0:
        elapsed = fallback_interval

    limit = _cgroup_cpu_limit(values_b)
    cores = limit if limit else _count_cpus(snapshot_b)
    if not cores or elapsed <= 0:
        return None

    utilization_percent = max(0.0, min(100.0, (usage_b - usage_a) / (elapsed * cores) * 100))
    return utilization_percent, math.ceil(cores)


def _compute_utilization(snapshot_a: str, snapshot_b: str) -> tuple[float, float]:
    """
    Compute utilization % and iowait % from two /proc/stat snapshots.

    Returns:
        Tuple of (utilization_percent, iowait_percent).
    """
    line_a = next(line for line in snapshot_a.splitlines() if line.startswith("cpu "))
    line_b = next(line for line in snapshot_b.splitlines() if line.startswith("cpu "))

    fields_a = _parse_cpu_line(line_a)
    fields_b = _parse_cpu_line(line_b)

    deltas = {name: fields_b[name] - fields_a[name] for name in fields_a}
    total_delta = sum(deltas.values())

    if total_delta <= 0:
        return 0.0, 0.0

    idle_delta = deltas["idle"] + deltas["iowait"]
    utilization_percent = max(0.0, min(100.0, (total_delta - idle_delta) / total_delta * 100))
    iowait_percent = max(0.0, min(100.0, deltas["iowait"] / total_delta * 100))

    return utilization_percent, iowait_percent


class CPUCollector:
    """
    Collects CPU utilization metrics from Kubernetes pods.

    Reads /proc/stat twice, a short interval apart, inside the target
    container and computes utilization % and I/O-wait % from the deltas.
    Gracefully degrades if /proc/stat or a shell is unavailable.
    """

    def __init__(self, k8s_client: K8sClient, exec_timeout: int = 10, sample_interval: float = 1.0) -> None:
        """
        Initialize the CPU collector.

        Args:
            k8s_client: Kubernetes client instance.
            exec_timeout: Timeout for the exec command in seconds.
            sample_interval: Seconds between the two /proc/stat reads.
        """
        self.k8s_client = k8s_client
        self.exec_timeout = exec_timeout
        self.sample_interval = sample_interval

    def collect(
        self,
        pod_name: str,
        namespace: str,
        container: Optional[str] = None,
    ) -> Optional[CPUMetrics]:
        """
        Collect CPU utilization metrics from a pod.

        Args:
            pod_name: Name of the target pod.
            namespace: Namespace of the pod.
            container: Specific container name. If None, uses default.

        Returns:
            CPUMetrics if successful, None if /proc/stat is empty/unreadable.

        Raises:
            CPUMetricsUnavailableError: If exec fails (no shell, permission denied, etc).
        """
        _NOT_FOUND_TERMS = ["not found", "command not found", "no such file", "exec failed", "executable file"]

        command = [
            "sh", "-c",
            f"{_SNAPSHOT_COMMAND}; echo {_SNAPSHOT_MARKER}; sleep {self.sample_interval}; {_SNAPSHOT_COMMAND}",
        ]

        try:
            stdout, stderr = self.k8s_client.exec_in_pod(
                pod_name=pod_name,
                namespace=namespace,
                command=command,
                container=container,
                timeout=self.exec_timeout,
            )
        except Exception as e:
            error_str = str(e).lower()

            if "permission denied" in error_str:
                logger.debug(f"/proc/stat read permission denied in {namespace}/{pod_name}")
                raise CPUMetricsUnavailableError(
                    pod_name=pod_name,
                    reason="Permission denied for /proc/stat",
                )

            if any(term in error_str for term in _NOT_FOUND_TERMS):
                logger.debug(f"No shell available in {namespace}/{pod_name}")
                raise CPUMetricsUnavailableError(
                    pod_name=pod_name,
                    reason="No shell available to read /proc/stat",
                )

            logger.warning(f"CPU metrics collection failed for {namespace}/{pod_name}: {e}")
            raise CPUMetricsUnavailableError(
                pod_name=pod_name,
                reason=str(e),
            )

        if any(term in stderr.lower() for term in _NOT_FOUND_TERMS):
            raise CPUMetricsUnavailableError(
                pod_name=pod_name,
                reason="No shell available to read /proc/stat",
            )

        if _SNAPSHOT_MARKER not in stdout:
            logger.debug(f"Incomplete /proc/stat output from {namespace}/{pod_name}")
            return None

        snapshot_a, snapshot_b = stdout.split(_SNAPSHOT_MARKER, 1)
        snapshot_a, snapshot_b = snapshot_a.strip(), snapshot_b.strip()

        if not snapshot_a or not snapshot_b:
            return None

        try:
            utilization_percent, iowait_percent = _compute_utilization(snapshot_a, snapshot_b)
            cpu_count = _count_cpus(snapshot_b) or None
            # Prefer the container's own cgroup numbers; /proc/stat covers
            # the whole node. iowait has no per-cgroup counter, so it stays
            # node-wide.
            cgroup = _compute_cgroup_utilization(snapshot_a, snapshot_b, self.sample_interval)
            if cgroup is not None:
                utilization_percent, cpu_count = cgroup
        except (StopIteration, ValueError, KeyError, IndexError, ZeroDivisionError) as e:
            logger.debug(f"Failed to parse /proc/stat output from {namespace}/{pod_name}: {e}")
            return None

        return CPUMetrics(
            utilization_percent=round(utilization_percent, 2),
            iowait_percent=round(iowait_percent, 2),
            cpu_count=cpu_count,
            collection_timestamp=datetime.utcnow(),
        )
