# Changelog

All notable changes to **PIQC** will be documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/) and the [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

---

## [Unreleased]

### Added
- `--live-prices` uses today's GPU prices, on-demand and spot, from the [United Compute GPU Price Tracker](https://unitedcompute.ai/gpu-price-tracker) (CC BY 4.0) instead of the built-in table. Spot nodes get the spot price of their instance instead of the on-demand rate as an upper bound. Off by default because it downloads a file from GitHub; without a match or a connection the built-in prices are used and the output says so. (#94)
- `--metrics-window SECONDS` (or `PIQC_METRICS_WINDOW`, or `metricsWindow` in the helm chart) sets the time between the two `/metrics` scrapes that rates and latency percentiles cover. The default stays 5 s, which is too short when requests take minutes: only 1 or 2 finish in the window. (#97)
- Workloads that share a GPU without an `nvidia.com/gpu` request get the DCGM activity of the whole GPU as `node.gpu.smActivePct`, `node.gpu.tensorActivePct` and `node.gpu.dramActivePct` (`runtimeState.nodeDcgm` in YAML/JSON). It includes the load of every pod on that GPU, so it isn't sent as `obs.gpu.*`. Only on nodes with one GPU: with several, nothing says which one the pod uses. The exporter's default metrics file has tensor and DRAM activity but not SM activity, which has to be enabled there. (#99)

### Changed
- `obs.requestLatency.p95Ms` has LOW confidence when fewer than 20 requests finished in the window, and `p99Ms` when fewer than 100. (#97)
- Deployments that use a GPU without an `nvidia.com/gpu` request (shared GPU) say so in the table: `N/A*` with the reason below it, and the GPU model from the node's `nvidia.com/gpu.product` label. The cost summary says they aren't included. YAML and JSON output have `resources.gpuWithoutRequest` and `nodeGpuType`; the facts bundle (`piqc-facts.json`, `--push-url`) doesn't carry them yet. (#96)

### Fixed
- DCGM facts are read again from dcgm-exporter 4.9.0 and later, which renamed the profiling metrics (e.g. `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` is now `DCGM_FI_PROF_TENSOR_UTIL_RATIO`). piqc only knew the old names and reported nothing. Both are read. (#99)
- The Prometheus coverage check finds ServiceMonitors again. It called a Kubernetes client method that doesn't exist in the pinned version (30.1.0), and the error was swallowed, so every cluster reported "vLLM → Prometheus: 0/N matched". (#95)
- When piqc can't list ServiceMonitors (no permission, API error), the coverage report says scrape coverage is unknown instead of "0/N matched". A cluster without Prometheus Operator still counts as none. `rbac/clusterrole.yaml` now grants list on ServiceMonitors, like `deploy/rbac.yaml` and the Helm chart.
- TTFT, TPOT and end-to-end latency percentiles are left out when no request was measured between the two `/metrics` scrapes (idle, cool-down, or the second scrape failed). They used to fall back to the percentiles since the pod started, so an idle server showed old latency as if it were current. `obs.tpot.p95Ms` and `obs.requestLatency.p95Ms`/`p99Ms` are missing from the facts bundle in that case. (#98)
- `--no-exec` now turns off every pod exec. It only stopped the GPU and CPU collectors; vLLM runtime collection still ran `python3` or `curl` inside the vLLM container when the pod IP wasn't reachable. With `--no-exec`, vLLM metrics now come only from direct HTTP to the pod IP, and a warning says so when that isn't possible.

### Security
- Credentials in the pod spec are redacted before any output file is written. Literal env values (`HF_TOKEN`), flags (`--api-key`), probe headers and passwords in URLs ended up in clear text under `podSpecSnapshot` in the JSON/YAML files and `piqc-facts.json`, and a password in a `--model` URL also ended up in the `model.name` fact. They are now `<<REDACTED-SET-THIS-FROM-YOUR-SECRET>>`. Files written by earlier versions still have them, check before sharing one. `--push-url` never sent the snapshot, but it did send `model.name`.

## [1.12.0] - 2026-12-03

This release comes out of a full review of the scanner and the first real-cluster
test on GKE (spot L4s, vLLM v0.34). If you consume the facts bundle, read
**Upgrade notes** first.

### Upgrade notes
- `obs.vllm.kvCacheUsagePct` is now 0-100. It was sent as a 0-1 fraction although its unit was `%`, so an 85% full cache went out as `0.85`. (#62)
- `obs.rps.avg` is now completed requests per second, measured between two `/metrics` scrapes. It used to be the number of requests in flight (24 running requests came out as 24 req/s when the real rate was about 1.6). It is left out when no request finished in the window while some are running, and has LOW confidence below 5 completed requests. (#83)
- Throughput, TTFT, TPOT and latency percentiles cover the last ~5 s (two scrapes) instead of the pod's lifetime. (#40)
- Some facts are now left out when piqc doesn't know them, instead of being sent as a confident `false`: `autoscaling.enabled` (piqc doesn't read HPAs) (#65), and `vllm.enableChunkedPrefill` when no flag sets it (vLLM enables it by default) (#82).
- `runtime.engineVersion` is the version vLLM reports at `GET /version`, not the image tag. A pod on `vllm/vllm-openai:latest` used to report `"latest"`. (#86)
- Pods owned by a Job are reported as that Job, or its CronJob, instead of kind `Pod`. (#43)
- `--aggregate` / `--no-aggregate` and `--no-logs` are removed; they were parsed and ignored. Passing them now fails with `No such option`. The helm chart never passed them. (#66)

### Added
- `hardware.capacityType` (`spot` or `on-demand`) on inference workloads and on node workloads, from the node's labels (GKE, EKS, AKS, Karpenter). On spot nodes the built-in on-demand price is marked as an upper bound. (#84)
- `runtime.dtypeSource` (`explicit` or `default`), and `vllm.dtype` is `auto` (vLLM's own default) when `--dtype` is unset. (#45)
- `PIQC_VLLM_API_KEY` for vLLM servers started with `--api-key`. Without it the model name is read from the `model_name` label on `/metrics`, which needs no key, and the per-scan 401 warning is gone. The key is never logged. (#41)
- `--mode dry-run` now actually turns off pod exec and vLLM API calls. (#66)
- A real-cluster release check, `tests/cluster/run.sh`: creates a throwaway GKE cluster with L4s and checks vLLM, SGLang, vLLM under Ray, the helm CronJob push, DCGM, spot detection and tensor parallel 2 against real servers. (#87, #91)

### Fixed
- **DCGM**
  - GKE's managed DCGM exporter is found. It has no Service, so piqc reported no DCGM facts on GKE. (#90)
  - Each workload gets the DCGM metrics of its own GPUs. The exporter was scraped through its Service, so one random node's numbers were attached to every workload. (#77)
- **GPU capacity and cost**
  - Idle GPUs and pending GPU pods are reported (and pushed) when no inference is running. Before, a cluster of idle GPUs printed "No inference deployments found" and pushed nothing. (#70)
  - A pending pod that is already scheduled (pulling its image, in an init container) holds its GPUs: its node is no longer reported as unallocated, and the pod is no longer counted as blocked demand. (#67)
  - A GPU node shared through the NVIDIA runtime without an `nvidia.com/gpu` request is no longer reported as unallocated. (#37)
  - If the cluster-wide pod list fails, node capacity analysis is skipped with a warning instead of reporting every GPU node as fully unallocated. (#63)
  - Idle and misplaced GPU-hours are no longer counted twice in the total leak. (#64)
  - `$/1K tokens` and MFU are per replica. With 4 replicas they were 4x too high and 4x too low. (#72)
  - GPU tier lookup no longer matches A10 inside A100 or L4 inside L40S. (#71)
  - MoE models are tiered by total parameters (Mixtral-8x7B is no longer treated as a 7B model). (#69)
- **vLLM**
  - KV cache and prefix cache metrics are read under their renamed names, with fallback to the old ones. (#35)
  - The exec health check requires HTTP 200 (a dead server looked healthy and idle) and reads `--port`, including in `ray start --port=... && vllm serve --port ...` commands. (#68)
  - The model is read from a positional `vllm serve <model>` and from `sh -c "..."` scripts. (#73)
  - A value after a boolean flag is read (`--enable-chunked-prefill False` was read as on), and `--no-<flag>` reads as false. (#42)
  - On pods with a sidecar (Istio, Linkerd) exec runs in the vLLM container, not the proxy. (#75)
- **Other**
  - CPU usage and limit come from the container's cgroup, not the host-wide `/proc/stat`. (#74)
  - GPUs reporting `[N/A]` memory (unified memory, e.g. GB10 / DGX Spark) are no longer dropped. (#39)
  - GPU operator pods (operator, validators, toolkit, MIG manager) are no longer reported as inference workloads, and coverage counts nodes per infra category. (#38)
  - ServiceMonitor selectors with `matchExpressions` are matched. (#36)
  - Smaller correctness fixes: `obs.gpu.utilAvgPct` averages all GPUs like the table, memory sizes round instead of truncating, GPU type inferred from node labels has medium confidence. (#76)
  - Lead capture never sends from tests or CI, and only sends real numbers. (#44)

## [1.11.0] — 2026-10-28

### Changed
- **Relicensed under the Apache License 2.0.** piqc was under the Business Source License 1.1 (non-production use only, converting to Apache 2.0 in January 2028); it is now Apache 2.0 immediately, so it can be run on production clusters. `LICENSE`, `pyproject.toml` (`license` and classifier), `piqc.__license__`, the README, `GOVERNANCE.md` and `CONTRIBUTING.md` are updated to match. The previous `LICENSE` also named the wrong licensed work ("ModelSpec"). 1.11.0 is the first PyPI release under Apache 2.0; 1.10.0 and earlier remain under BUSL-1.1.
- **The scan runs in its own namespace.** `rbac/` and `deploy/` create `paralleliq-scan` and run the scan Job and CronJob there instead of `kube-system`. A CronJob created in `kube-system` by an earlier version keeps running there with no permissions after `deploy/rbac.yaml` is re-applied, so recreate it in the new namespace (see the README's upgrade note).
- **The image is published for `linux/arm64` as well as `linux/amd64`.**

## [1.6.0] — 2026-09-14

### Added
- `obs.vllm.promptTokensPerSec` -- the prefill-side counterpart to the already-emitted `obs.vllm.tokensPerSec`. `VLLMRuntimeState.prompt_tokens_per_sec` was already collected end-to-end (the Prometheus scrape of `vllm:avg_prompt_throughput_toks_per_s` through to the runtime-state model) but never turned into a fact -- same "collected, never emitted" gap as `obs.gpu.memBandwidthUtilPct`. Enables a platform-side zero-config unified-serving inference: a pod showing sustained nonzero prompt AND generation throughput at once is doing both prefill and decode itself, without needing `--kv-transfer-config`.

## [1.5.0] — 2026-09-13

### Added
- vLLM KV-transfer role (`vllm.kvRole`: `kv_producer`/`kv_consumer`/`kv_both`, from `--kv-transfer-config`), unblocking `unified_serving_overprovisioned_v1` and `unified_serving_underprovisioned_v1`, plus `vllm.enableChunkedPrefill`, `lmcache.enabled`, and `obs.promptTokens.p95`.
- `obs.gpu.tensorActivePct`/`obs.gpu.dramActivePct`/`obs.gpu.smActivePct`, from NVIDIA DCGM profiling counters when a DCGM Exporter is discoverable (not guaranteed present — e.g. not installed by default on GKE/GCP).
- `obs.gpu.memBandwidthUtilPct` — nvidia-smi's own `utilization.memory` (memory-bus activity), already being collected by `GPUCollector` but silently dropped before reaching a fact.

### Fixed
- Same drift bug as the 1.4.0 bump (63da34f, 7f40528): the KV-transfer-role/DCGM work and the memory-bandwidth fact landed on `main` after the 1.4.0 tag without a version bump of their own, so the published `piqc==1.4.0` wheel (and every installed copy, including `platform/services/piqc-agent`'s vendored `.venv`) predates all three facts above. Neither `unified_serving_overprovisioned_v1` nor `unified_serving_underprovisioned_v1` could actually fire against a real deployed piqc-agent until this ships.

## [1.4.0] — 2026-09-10

### Added
- Cluster-wide fragmentation facts (`cluster.totalFreeGpus`, `cluster.largestContiguousBlock`, `cluster.fragmentedNodeCount`) and per-pending-pod demand facts (`job.pendingGpuCount`, `job.pendingSinceMinutes`), folded onto each pending pod's own workload object so `fragmentation_v1`'s single-workload `when:` evaluation can see both the demand and the cluster-wide capacity picture at once.
- `deployment.parallelismStrategy` (derived from `--tensor-parallel-size`/`--pipeline-parallel-size` launch args) and `placement.nodeCount`/`node.gpuCount` (from real pod-to-node scheduling), unblocking `tensor_parallel_cross_node_v1`.
- Authenticated recurring scans: `--api-key` on `piqc scan` (falls back to `PIQC_API_KEY`), so the free one-shot scan can run on a schedule and actually push to a platform that requires a cluster API key, without needing the always-on agent.
- A Helm chart for the recurring-scan install, collapsing the manual create-secret/apply-rbac/apply-cronjob steps into one `helm install`, supporting both an inline API key and a pre-existing Secret reference.

### Fixed
- `fragmentation_v1` never actually firing on real data — the cluster-wide facts above are now folded onto the pending pod's own object instead of emitted as an unreachable standalone object.

## [1.3.0] — 2026-08-01

### Added
- CPU utilization collection via `/proc/stat`. Reads two snapshots a short interval apart inside the target container and computes utilization %/iowait % from the deltas, the same technique `top`/`vmstat` use — no metrics-server or DCGM dependency, just `exec_in_pod()`, matching how `gpu_collector.py` already works. Wired into `_generate_modelspec` unconditionally (whenever `enable_exec` is on), independent of GPU presence.

## [1.2.1] — 2026-07-31

### Fixed
- The deployments summary table silently crushed every column to 1-2 characters (or blank) when the terminal was narrower than ~100 columns, making it look broken rather than just narrow. Now prints a one-line warning recommending `--format yaml`/`--format json` when the terminal is too narrow to render the table readably.
- Package metadata incorrectly declared Apache-2.0 (`pyproject.toml`'s `license` field, its `License :: OSI Approved :: Apache Software License` classifier, and `piqc.__license__`). piqc is licensed under the Business Source License 1.1, converting to Apache 2.0 in January 2028 per `LICENSE` — this was live and incorrect on the published 1.2.0 PyPI release. The classifier is corrected to `License :: Other/Proprietary License`, since BUSL is not OSI-approved.

### Changed
- README install instructions now recommend `pipx install piqc` over bare `pip install piqc`. piqc requires pydantic v2; installing it with plain `pip` into a shared environment that already has a pydantic-v1-pinned tool (e.g. `dstack`) can silently break that tool. `pipx` avoids this by isolating piqc's dependencies.

---

## [1.2.0] — 2026-06-20

### Added
- `CODE_OF_CONDUCT.md` — Community conduct standards
- `SECURITY.md` — Security policy and vulnerability disclosure process
- `GOVERNANCE.md` — Project governance model and decision-making process
- `CHANGELOG.md` — This file
- `k8s.ageHours` fact — workload age in hours, derived from the pod creation timestamp already collected for the CLI "Age" column. Lets downstream consumers (e.g. the Paralleliq optimization layer) detect long-running idle workloads, not just display age in a terminal table.
- Node-level GPU capacity is now exported as a fact, not just shown in the CLI table. Nodes with unscheduled GPU capacity (see "Node-Level GPU Capacity Analysis" in `1.1.0` below) are emitted as their own node-scoped object (`ns/gpu-pool/node/<name>`) with `hardware.gpuType`, `hardware.gpuCount`, `node.allocatedGpuCount`, and `node.unallocatedGpuCount` — piqc's first node-level (rather than workload-level) object in the facts bundle.
- Published to PyPI for the first time — `pip install piqc` / `pipx install piqc`, no Docker or git clone required.

### Changed
- `CONTRIBUTING.md` — Expanded with development setup, coding standards, and test guidance

---

## [1.1.0] — 2026-03-28

### Revenue Leak & Efficiency Reporting

#### New Table Columns
- **MFU (Model FLOPS Utilization)** — Computes observed FLOPS against theoretical GPU peak, displayed per deployment with color coding (green ≥30%, yellow ≥10%, red <10%)
- **$/1K tokens** — Cost per 1,000 generated tokens, derived from generation throughput and GPU spend rate
- **$/hr** — Total GPU spend rate for the deployment (GPU count × replicas × per-GPU rate)
- **Idle $/day** — Estimated daily waste for deployments with GPU utilization below 60% threshold

#### New Cost Summary Panel
Printed below the deployment table on every `piqc scan`:
- **Total GPU spend rate** across all discovered deployments
- **Leased & idle** — Dollar waste from pods running with GPU util below threshold
- **Unallocated nodes** — Dollar waste from nodes with GPU capacity but no pods scheduled
- **Total estimated leak** per day and annualized ($/yr)
- **Avg MFU** across active deployments with a healthy range indicator (30–60%)

#### Node-Level GPU Capacity Analysis
- Detects GPU nodes with unscheduled capacity (dark/unallocated GPUs)
- Resolves GPU type from node labels (`nvidia.com/gpu.product`, `cloud.google.com/gke-accelerator`)
- Reports unallocated GPU count and estimated daily cost per node

#### New CLI Flags
- `--gpu-cost DOLLARS` — Override GPU cost in $/GPU/hr (default: auto-detect by GPU type from built-in lookup table)
- `--node-cost DOLLARS` — Override cost for unallocated node GPUs separately from active deployment GPUs

#### GPU Cost & Peak FLOPS Lookup Tables
Built-in pricing estimates (USD/hr per GPU) and theoretical peak TFLOPS for:
H100 SXM5/SXM4/NVL/PCIE, A100 SXM4/PCIE (80GB/40GB), L40S, A10G, A10, L4, V100, T4

#### Unknown Runtime Detection
- Pods identified as ML workloads but with unrecognized runtimes (TGI, Triton, etc.) are surfaced with a yellow advisory prompt rather than silently dropped

### Changed
- `--format` default changed from `yaml` to `table` — `piqc scan` with no flags now shows the cost report immediately
- `--collect-runtime` now defaults to **enabled** — runtime metrics (TPS, latency, cache) are collected on every scan; use `--no-collect-runtime` to disable
- `K8sClient` gained `list_nodes()` and `list_all_pods()` methods for cluster-wide GPU capacity analysis

---

## [1.0.0] — 2026-01-30

### 🎉 Initial Release

The first stable release of **PIQC** — Production Inference Quality Control. A Kubernetes-native scanner that discovers LLMs running on vLLM and extracts their deployment and runtime facts.

### Added

#### Core Scanner
- **Cluster Discovery Engine** — Automatically discovers vLLM inference deployments across all Kubernetes namespaces
- **Weighted Confidence Scoring** — Multi-signal detection using container images, environment variables, CLI arguments, and labels
- **Framework Detection** — Identifies vLLM deployments with high accuracy via pattern matching and heuristics
- **Parallel Scanning** — Multi-threaded scanning with configurable worker count (`--workers`)

#### Collectors
- **GPU Metrics Collector** — Real-time GPU utilization, memory, temperature, and power via `nvidia-smi` pod exec
- **vLLM Runtime Collector** — Collects vLLM API metrics including P50/P95/P99 latency, token throughput, KV cache utilization, queue depth, and health status
- **Static Config Collector** — Extracts tensor parallel size, max model length, GPU memory utilization, precision, and serving configuration

#### CLI Commands
- `piqc scan` — Full cluster scan with extensive options
- `piqc test-connection` — Validate cluster connectivity and permissions
- `piqc version` — Display version information

#### Scan Options
- `--format [yaml|json|table]` — Multiple output formats
- `--collect-runtime` — Enable live vLLM API metrics collection
- `--no-exec` — Disable pod exec (skip GPU metrics for read-only environments)
- `--no-logs` — Disable log reading
- `--aggregate/--no-aggregate` — Control metrics aggregation across replicas
- `--combined` — Generate single combined output file
- `--output-piqc` — Generate standardized `piqc-facts.json` bundle
- `--namespace` — Scope scan to a specific namespace
- `--workers` — Configure parallel worker count
- `--timeout` — Configurable operation timeout
- `--mode [auto|remote|incluster|dry-run]` — Execution mode selection
- `--verbose` / `--debug` — Enhanced logging and trace output

#### Output Formats
- **YAML** — Kubernetes-style `ModelSpec` files per deployment
- **JSON** — Machine-readable structured output
- **Table** — Rich console table for human-readable viewing
- **PIQC Facts Bundle** — Standardized `piqc-scan.v0.1` schema for quality assessment systems

#### ModelSpec Schema (`modelspec/v1`)
- `metadata` — Name, namespace, collection timestamp, collector version
- `model` — Model name, architecture, parameter count, identification confidence
- `engine` — Engine name, version, detection confidence
- `inference` — Precision, tensor parallel size, max model length, GPU memory utilization
- `resources` — Replica count, GPU count, per-GPU metrics (type, memory, utilization)
- `runtimeState` — Health status, KV cache usage, prompt/generation throughput
- `dataCompleteness` — Static config, GPU metrics, runtime metrics availability flags

#### PIQC Facts Schema (`piqc-scan.v0.1`)
- Standardized fact keys: `runtime.engineType`, `runtime.engineVersion`, `hardware.gpuType`, `hardware.gpuCount`, `hardware.gpuMemoryTotal`, `observed.gpuUtilization`, `vllm.tensorParallelSize`, `vllm.maxModelLen`, `observed.kvCacheUsage`
- Per-fact `dataConfidence` scoring (`high`, `medium`, `low`)

#### Kubernetes Integration
- **RBAC Manifests** (`rbac/`) — ServiceAccount, ClusterRole, and ClusterRoleBinding
- **In-Cluster Mode** — Runs natively as a Kubernetes Job or CronJob using ServiceAccount tokens
- **Remote Mode** — Uses kubeconfig for local or CI/CD execution
- **Auto-Detection Mode** — Automatically selects in-cluster vs remote

#### Developer Tooling
- **Poetry** project setup with `pyproject.toml`
- **Unit Test Suite** — `tests/unit/` with pytest
- **Integration Tests** — `tests/integration/` for end-to-end validation
- **Black** code formatting
- **Ruff** linting
- **MyPy** type checking
- **Coverage** reporting
- **GitHub Issue Templates** — Bug report and feature request templates
- **Apache 2.0 License**

### Technical Details

- **Python 3.11+** required
- **kubernetes** Python client for cluster access
- **rich** for enhanced console output
- **click** for CLI framework
- **pydantic** for data model validation
- Scans up to **N namespaces** in parallel with configurable worker pool
- Weighted confidence scoring: image patterns (40%), environment variables (30%), CLI args (20%), labels (10%)

---

## Version History Summary

| Version | Date | Highlights |
|---|---|---|
| `1.0.0` | 2026-01-30 | Initial stable release |
| `1.1.0` | 2026-03-28 | Revenue leak & efficiency reporting, node-level GPU capacity analysis (CLI only) |
| `1.2.0` | 2026-06-20 | `k8s.ageHours` + node-level facts exported to the bundle, first PyPI release |

---

## Upcoming (Roadmap)

See [GOVERNANCE.md](GOVERNANCE.md) and open [Issues](https://github.com/paralleliq/piqc/issues) for planned features.

| Feature | Target Version |
|---|---|
| AMD GPU Support (ROCm / `rocm-smi`) | `1.1.0` |
| LLM-D (LLM-Distributed) topology support | `1.2.0` |
| PIQC Advisor integration | `1.x` |
| Extended framework detection (Ray Serve, TGI) | `1.x` |

---

[Unreleased]: https://github.com/paralleliq/piqc/compare/v1.12.0...HEAD
[1.12.0]: https://github.com/paralleliq/piqc/compare/v1.11.0...v1.12.0
[1.2.0]: https://github.com/paralleliq/piqc/releases/tag/v1.2.0

---

*Part of the [PIQC](https://github.com/paralleliq/piqc) project — Maintained by [ParalleliQ](https://paralleliq.ai)*
