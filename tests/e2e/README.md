# End-to-end test

Builds the piqc image from this checkout, starts a small Kubernetes cluster
with [kind](https://kind.sigs.k8s.io/), and scans it from inside, with the
permissions in `deploy/rbac.yaml`. The GPUs, vLLM, dcgm-exporter and the price
list are fake, so it needs no GPU, no cloud account and no network access
beyond pulling the base images.

```bash
pip install pytest
./tests/e2e/run.sh            # KEEP=1 to keep the cluster afterwards
```

It runs on every pull request. A release reaches PyPI and the container
registry only if it passes.

## What it checks

| | Passes if |
|---|---|
| Discovery | the three vLLM servers are found with model, version, port and GPU, and the web server is left out |
| Shared GPU | the table says `N/A*` and why, and the cost summary leaves those deployments out |
| DCGM | the figures are the same with the metric names from before and after dcgm-exporter 4.9.0 |
| Two GPUs on a node | their activity isn't given to a deployment that shares one without a request |
| `--metrics-window` | p95 latency has low confidence with the default 5 s and medium with 15 s |
| `--live-prices` | prices come from the list, or from piqc's own table when it can't be downloaded |
| `--no-exec` | the API server sees no exec into any pod |

## What it can't tell

The fake dcgm-exporter sends the names and labels we believe the real one
sends. Only a real GPU shows whether that's still true: `tests/cluster/` does
that by hand, before a release.

## Files

- `kind.yaml`: the kind cluster, one node with one GPU and one with two
- `workloads.yaml`: everything deployed on it
- `fakes.py`: the fake servers
- `run.sh`: builds, deploys, runs `test_e2e.py`, deletes the cluster
