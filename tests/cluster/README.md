# Real-cluster release check

`run.sh` creates a GKE cluster with a real NVIDIA L4, runs real inference
servers on it, runs piqc against them, and checks the facts piqc reports.
It is a **manual pre-release check**, not CI: it costs money, needs cloud
credentials, and GPU stockouts can stop it before it starts.

How it fits with the other test layers:

- `tests/unit/`: logic and parsing with mocked Kubernetes clients. Every commit.
- `tests/integration/`: the collection mechanism against a `kind` cluster with mock containers. No GPU.
- `tests/e2e/`: the piqc image against a `kind` cluster with fake GPUs, vLLM and dcgm-exporter. Every pull request, and before every release.
- `tests/hardware/`: pytest suites for specific rules on a GPU cluster you already have.
- `tests/cluster/` (this directory): builds its own cluster from nothing, runs the
  real engines (vLLM, SGLang, vLLM under Ray, the helm CronJob, DCGM Exporter)
  and deletes everything at the end. Run it before tagging a release.

## Scenarios

Pick them by name with `SCENARIOS` (space separated). Default: `base`.
They always run in this order, whatever order you list them in:

| Scenario | What it deploys | What it checks |
|---|---|---|
| `base` | vLLM (Qwen2.5-0.5B, small KV cache) on 1 L4 | vLLM detected with model, port and GPU type; `obs.vllm.kvCacheUsagePct` is a 0-100 percent and matches vLLM's own `/metrics` under 24 concurrent requests; a Pending second replica is reported per pod; the idle L4 is reported on its node workload; `--aggregate` and `--no-logs` are rejected; the helm chart renders without them |
| `sglang` | an SGLang server (`lmsysorg/sglang`, readiness on `/v1/models` because its `/health` runs a generation), then a vLLM server whose args mention "sglang" | SGLang is not reported as vLLM; the vLLM server is still vLLM (#76). piqc does not detect SGLang as its own engine yet (#8), so `runtime.engineType == sglang` is reported INCONCLUSIVE until it does |
| `ray` | vLLM started as `ray start --head --port=6379 && vllm serve ... --port 8100` in one `sh -c` (Ray is pip-installed first: current vLLM images don't ship it) | detected as vLLM, `endpoint.httpPort` is 8100, and `obs.vllm.*` facts exist. 8100 is on purpose: if piqc took Ray's `--port` (#68) it would fall back to 8000/8080, find nothing, and report no `obs.vllm.*` |
| `cronjob` | piqc via the helm chart, a dummy API key Secret, and a small in-cluster HTTP receiver as `pushUrl` | a Job created from the CronJob completes, and the receiver got `POST /v1/ingest` with the Bearer key and a bundle containing the vLLM workload |
| `dcgm` | GKE's managed DCGM exporter if the node has one (it has no Service; needs #90), else NVIDIA dcgm-exporter (DaemonSet + Service `dcgm-exporter`); piqc running in-cluster from this checkout | `obs.gpu.smActivePct` / `tensorActivePct` / `dramActivePct` on the vLLM workload, in 0-100, nonzero under load; the scan takes at most `DCGM_MAX_SCAN_S` (default 120 s, the chart's `activeDeadlineSeconds`) |
| `spot` | the base vLLM | `hardware.capacityType` is `spot` (or `on-demand`, from the node's `cloud.google.com/gke-spot` label) on the vLLM workload and on the idle node workload. **Needs the PR that adds `hardware.capacityType` (#80); fails on a piqc without it** |
| `tp2` | vLLM with `--tensor-parallel-size 2` on one g2-standard-24 (2 L4s) | `runtime.tensorParallel` and `vllm.tensorParallelSize` are 2, `deployment.parallelismStrategy` is `tensor`, `hardware.gpuCount` is 2, `placement.nodeCount` is 1 |

The `base` flow passed 7/7 on a spot L4 on 2026-12-02, run as a local script
before it was moved here. This port of it, and every other scenario, has not
run on a real cluster yet: they are written and statically checked only, so
expect to fix setup details the first time each runs.

If no L4 can be found, or the base vLLM never starts, later scenarios that
need the same thing are skipped (INCONCLUSIVE) instead of repeating a 48 min
search or a 45 min rollout.

### Why the setup looks the way it does

- **L4 stockouts.** Spot L4s are often out of stock in a zone (us-central1-a
  especially). Each GPU pool is created empty and grown to 1 node, with an
  8 minute give-up per zone: spot in every zone first, then on-demand.
- **One GPU pool at a time.** The project's L4 quota is 2, so a g2-standard-24
  (2 L4s) can't exist next to the 1-L4 pool. `tp2` runs last and deletes the
  1-L4 pool first.
- **`enableServiceLinks: false`.** A Service named `vllm` makes Kubernetes
  inject `VLLM_PORT=tcp://...`, which vLLM reads as its own setting and crashes.
- **`strategy: Recreate`.** With one GPU, a RollingUpdate can never schedule
  the new pod.
- **Slow first start.** The vLLM image is about 10 GB and takes about 5 min to
  pull; the SGLang image (16 GB) about 9 min. Deployments wait up to 45 min for a
  ready pod, polling, so a spot node replaced mid-pull doesn't end the wait early.
- **DCGM needs piqc in-cluster.** piqc scrapes dcgm-exporter pod IPs, which a
  laptop can't reach, so `dcgm` copies this checkout into a `python:3.12-slim`
  pod (with the chart's ServiceAccount) and runs the scan there.
- **The `cronjob` scenario runs the published image**, `ghcr.io/paralleliq/piqc:latest`
  by default, not this checkout. Set `PIQC_IMAGE=repo:tag` to test a release
  candidate image.

## Prerequisites

- `bash` (the stock macOS bash 3.2 works), `gcloud` (with `gke-gcloud-auth-plugin`), `kubectl`, `helm`, `python3`.
- `poetry`, with `poetry install` done in the repo root. Without poetry the
  script falls back to `PYTHONPATH=src python3 -m piqc`, which needs piqc's
  dependencies installed in that python.
- A Google account with `roles/container.admin` and
  `roles/iam.serviceAccountUser` on the project, and the Kubernetes Engine and
  Compute Engine APIs enabled.
- GPU quota. Any of these can cap a run: `NVIDIA_L4_GPUS` (regional, on-demand),
  `PREEMPTIBLE_NVIDIA_L4_GPUS` (regional, used by spot nodes) and `GPUS_ALL_REGIONS`
  (project-wide). Every scenario needs 1 L4 except `tp2`, which needs 2.

## Usage

Run from anywhere; paths are resolved from the script's location.

```bash
ACCOUNT=you@example.com PROJECT=my-gcp-project ./tests/cluster/run.sh

SCENARIOS="base tp2 sglang ray cronjob dcgm spot" \
  ACCOUNT=you@example.com PROJECT=my-gcp-project ./tests/cluster/run.sh
```

`ACCOUNT` and `PROJECT` are required and have no defaults. The script sets
`CLOUDSDK_CORE_ACCOUNT` / `CLOUDSDK_CORE_PROJECT` for its own run, so it never
uses whatever account is active in gcloud.

Optional settings:

| Variable | Default | Meaning |
|---|---|---|
| `DENY_ACCOUNTS` | empty | account substrings to refuse, e.g. `"@client.com,@oldjob.com"` |
| `KEEP` | `0` | `1` leaves the cluster running (delete it yourself) |
| `CLUSTER` | `piqc-rc-MMDD-HHMM` | cluster name |
| `REGION` / `CPU_ZONE` | `us-central1` / `us-central1-a` | where the cluster and its CPU node go |
| `L4_ZONES` | `us-central1-c us-central1-b us-central1-a` | zones tried for the GPU node, in order |
| `L4_KINDS` | `spot ondemand` | `ondemand` alone forces on-demand (e.g. to check `capacityType` is `on-demand`) |
| `MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | model every engine serves |
| `VLLM_IMAGE`, `SGLANG_IMAGE`, `DCGM_IMAGE`, `PY_IMAGE` | see `run.sh` | images |
| `PIQC_IMAGE` | chart default | piqc image the `cronjob` scenario installs |
| `DCGM_MAX_SCAN_S` | `120` | scan time limit in `dcgm` |
| `OUT` | `tests/cluster/out/<cluster>` | where results go (git-ignored) |

Do not edit `run.sh` while it runs: bash reads the file as it goes.

## Cost and time

All estimates, not measurements. Spot prices move, so check current GPU
pricing before a long run.

| Scenario | Time | Cost |
|---|---|---|
| `base` | about 1 h including cluster create, the L4 and the image pull | roughly $2-5 on spot |
| `sglang`, `ray`, `cronjob`, `dcgm`, `spot` | each adds about 10-30 min on the same L4 (SGLang's image pull is the slowest) | same hourly rate as `base` |
| `tp2` | about 30 min: a new pool, a new node and a new image pull | a g2-standard-24 costs several times a g2-standard-4 per hour |

The cluster's control plane and CPU node cost a little even with no GPU.

## Cleanup

On exit, including after a failure or Ctrl-C, the script deletes the cluster
(unless `KEEP=1`). It first waits for any GKE operation still running on the
cluster (a pool create cut off by Ctrl-C, say), then tries the delete up to 5
times, a minute apart; "not found" counts as deleted. A Ctrl-C during the
create itself still deletes the half-made cluster. A second Ctrl-C during
cleanup is ignored so it can't cut the delete short.

It refuses to start if a cluster with the same name already exists, so it
never deletes a cluster it didn't create.

What it can't cover: `kill -9`, a closed terminal or a laptop going to sleep
skip the trap. After those, check `gcloud container clusters list --project <project>`.

If every delete attempt fails it prints `ABORT: cluster delete failed` and a
loud `DELETE <cluster> BY HAND` line; delete it with:

```bash
gcloud container clusters delete <cluster> --region us-central1 --project <project> --account <account>
```

## Reading the results

Every check prints one line, collected in `$OUT/RESULTS.txt` and printed again
at the end with a tally:

```
## base
PASS: detect vllm -- ns/inference/deployment/vllm model=ok port=ok gpuType=L4
PASS: kv cache 0-100 -- piqc=79.3% vLLM /metrics=31.7-99.2% (a fraction like 0.793 would mean the old bug)
...
passed 7 / failed 0 / inconclusive 0 / aborted 0
```

- `PASS`: piqc reported what the check expects.
- `FAIL`: piqc reported something wrong, or a scenario's setup failed (`<scenario> setup`).
  Setup failures save `diag-<scenario>.txt` (nodes, pods, events, logs). A missing
  or unreadable `piqc-facts.json` (piqc crashed) is a FAIL too.
- `INCONCLUSIVE`: the check couldn't decide (no GPU in stock, load too light,
  a feature piqc doesn't have yet, a crash in `check.py` itself). Not a piqc
  failure, but not a pass either.
- `INFO`: context, not counted (which node and capacity type a run got, which DCGM
  exporter `dcgm` used, how many `DCGM_FI_PROF_*` samples it had).
- `ABORT`: the run or a scenario stopped: cluster create or delete failed, or
  `tp2` found a GPU pool it couldn't delete (it won't create a second one on a 2-L4 quota).

The script exits non-zero if there is any FAIL or ABORT. Each scan's raw output
and `piqc-facts.json` are in `$OUT/<step>/` and `$OUT/<step>-scan.txt`, so a
FAIL can be read against the actual facts.

`check.py` holds the assertions and only needs python3's standard library.
`test_check.py` tests it on synthetic bundles (`pytest tests/cluster`, no cluster needed).

## CI later

This could run from GitHub Actions on `workflow_dispatch` (by hand before a
release), authenticating to GCP with workload identity federation instead of
a stored key. It isn't wired up yet: each run costs money and spot stockouts
would make it flaky as a required check.
