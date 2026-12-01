# Changelog

All notable changes to **PIQC** will be documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/) and the [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

---

## [Unreleased]

### Fixed
- vLLM servers started with `--api-key` no longer produce a `/v1/models` 401 warning per scan. Set `PIQC_VLLM_API_KEY` to send the key (never logged); without it, the loaded model name is read from the `model_name` label on `/metrics`, which needs no auth. (#32)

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

[Unreleased]: https://github.com/paralleliq/piqc/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/paralleliq/piqc/releases/tag/v1.2.0

---

*Part of the [PIQC](https://github.com/paralleliq/piqc) project — Maintained by [ParalleliQ](https://paralleliq.ai)*
