"""Stand-ins for what piqc reads over HTTP: vLLM, dcgm-exporter and the GPU
price list. One file, standard library only, so every pod can run it from the
piqc image. The role is the first argument.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
REQUESTS_PER_SECOND = 2.0
STARTED = time.monotonic()

# Same fields and values under both sets of names. dcgm-exporter renamed them in 4.9.0.
DCGM_NAMES = {
    "old": ("DCGM_FI_PROF_SM_ACTIVE", "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE", "DCGM_FI_PROF_DRAM_ACTIVE"),
    "new": ("DCGM_FI_PROF_SM_UTIL_RATIO", "DCGM_FI_PROF_TENSOR_UTIL_RATIO", "DCGM_FI_PROF_DRAM_UTIL_RATIO"),
}


def vllm_metrics() -> str:
    """Requests finish at a steady rate, each in 0.5 to 1 s, so what a window
    sees depends only on how long it is."""
    done = int((time.monotonic() - STARTED) * REQUESTS_PER_SECOND)
    label = f'model_name="{MODEL}"'
    lines = [
        "# TYPE vllm:num_requests_running gauge",
        f"vllm:num_requests_running{{{label}}} 3",
        "# TYPE vllm:num_requests_waiting gauge",
        f"vllm:num_requests_waiting{{{label}}} 0",
        "# TYPE vllm:kv_cache_usage_perc gauge",
        f"vllm:kv_cache_usage_perc{{{label}}} 0.42",
        "# TYPE vllm:request_success_total counter",
        f'vllm:request_success_total{{finished_reason="stop",{label}}} {done}',
        "# TYPE vllm:generation_tokens_total counter",
        f"vllm:generation_tokens_total{{{label}}} {done * 100}",
        "# TYPE vllm:e2e_request_latency_seconds histogram",
    ]
    for le, count in (("0.5", 0), ("1.0", done), ("2.0", done), ("+Inf", done)):
        lines.append(f'vllm:e2e_request_latency_seconds_bucket{{le="{le}",{label}}} {count}')
    lines.append(f"vllm:e2e_request_latency_seconds_sum{{{label}}} {done * 0.8}")
    lines.append(f"vllm:e2e_request_latency_seconds_count{{{label}}} {done}")
    return "\n".join(lines) + "\n"


def dcgm_metrics() -> str:
    """One GPU shared by everyone on the node, or two GPUs with the first
    assigned to a pod, as dcgm-exporter labels them in Kubernetes mode."""
    node = os.environ["NODE_NAME"]
    if node == os.environ["TWO_GPU_NODE"]:
        gpus = [(0, (0.8, 0.6, 0.4), ("inference", "vllm-0")), (1, (0.1, 0.1, 0.1), ("", ""))]
    else:
        gpus = [(0, (0.5, 0.3, 0.2), ("", ""))]
    lines = []
    for i, name in enumerate(DCGM_NAMES[os.environ["DCGM_NAMES"]]):
        lines.append(f"# TYPE {name} gauge")
        for gpu, values, (namespace, pod) in gpus:
            lines.append(
                f'{name}{{gpu="{gpu}",UUID="GPU-{node}-{gpu}",device="nvidia{gpu}",'
                f'modelName="Tesla L4",Hostname="{node}",container="{"vllm" if pod else ""}",'
                f'namespace="{namespace}",pod="{pod}"}} {values[i]}'
            )
    return "\n".join(lines) + "\n"


def price_list() -> str:
    """Three clouds for the L4, so its market median is 0.50."""
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        "gpu_id,provider_id,offer_id,pricing,price_per_hour,list_price_per_hour,"
        "currency,cloud_type,reseller,fresh,checked_at"
    ]
    for cloud, price in (("cloud-a", 0.40), ("cloud-b", 0.50), ("cloud-c", 0.90)):
        rows.append(
            f"l4-24gb,{cloud},{cloud}|l4,on_demand,{price},{price},USD,datacenter,false,true,{now}"
        )
    return "\n".join(rows) + "\n"


ROUTES = {
    "vllm": {
        "/health": lambda: "",
        "/version": lambda: json.dumps({"version": "0.11.0"}),
        "/v1/models": lambda: json.dumps({"object": "list", "data": [{"id": MODEL, "root": MODEL}]}),
        "/metrics": vllm_metrics,
    },
    "dcgm": {"/metrics": dcgm_metrics},
    "prices": {"/offers.csv": price_list},
}
PORTS = {"vllm": 8000, "dcgm": 9400, "prices": 8080}


def main() -> None:
    role = sys.argv[1]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = ROUTES[role].get(self.path)
            body = route().encode() if route else b""
            self.send_response(200 if route else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    ThreadingHTTPServer(("0.0.0.0", PORTS[role]), Handler).serve_forever()


if __name__ == "__main__":
    main()
