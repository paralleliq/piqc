"""
CLI commands for piqc.

Provides the command-line interface for scanning Kubernetes clusters
and collecting facts about vLLM inference deployments.
"""

import os
import sys
from typing import Optional

import click
import requests
from rich.console import Console

from piqc import __version__
from piqc.collectors.vllm_api_client import SCRAPE_INTERVAL_SECONDS
from piqc.core.k8s_client import K8sClient
from piqc.core.modes import ExecutionContext
from piqc.core.orchestrator import ScanOrchestrator
from piqc.generators.json_generator import JSONGenerator
from piqc.generators.piqc_generator import PIQCGenerator
from piqc.generators.table_generator import TableGenerator, format_duration
from piqc.generators.yaml_generator import YAMLGenerator
from piqc.models.coverage import CoverageReport
from piqc.pricing import LivePrices, fetch_live_prices
from piqc.utils.exceptions import (
    KubernetesConnectionError,
    RBACPermissionError,
)
from piqc.utils.logger import setup_logging, get_logger


# Use a wide fixed width when running without a TTY (e.g. kubectl logs, CI)
console = Console() if sys.stdout.isatty() else Console(width=220, force_terminal=True)
logger = get_logger(__name__)


def write_coverage_report(report: CoverageReport, output_format: str, output_dir: str) -> str:
    """Write the coverage report as coverage.json or coverage.yaml and return the path."""
    import dataclasses
    import json

    import yaml

    os.makedirs(output_dir, exist_ok=True)
    data = dataclasses.asdict(report)
    path = os.path.join(output_dir, f"coverage.{output_format}")
    with open(path, "w") as f:
        if output_format == "yaml":
            yaml.safe_dump(data, f, sort_keys=False)
        else:
            json.dump(data, f, indent=2)
    return path


def print_header() -> None:
    """Print application header."""
    console.print(f"piqc v{__version__}")
    console.print("=" * 40)
    console.print()


def print_info(message: str) -> None:
    """Print an info message."""
    console.print(f"[INFO] {message}")


def print_warning(message: str) -> None:
    """Print a warning message."""
    console.print(f"[WARN] {message}", style="yellow")


def print_error(message: str) -> None:
    """Print an error message."""
    console.print(f"[ERROR] {message}", style="red")


def _push_bundle(
    piqc_file: str,
    push_url: str,
    cluster_id: str,
    console: Console,
    debug: bool = False,
    api_key: Optional[str] = None,
) -> None:
    """Read the generated piqc-facts.json and POST it to the platform ingest endpoint."""
    import json
    import requests as _requests

    try:
        with open(piqc_file, "r", encoding="utf-8") as f:
            bundle = json.load(f)
    except Exception as exc:
        console.print(f"[red][ERROR] Could not read piqc bundle for push: {exc}[/red]")
        return

    # Translate PIQCBundle format (uses 'objects') to ingest API format (uses 'workloads').
    workloads = []
    for obj in bundle.get("objects", []):
        workloads.append({
            "workloadId": obj.get("workloadId", ""),
            "facts": obj.get("facts", {}),
        })

    payload = {
        "schemaVersion": bundle.get("schemaVersion", "piqc-scan.v0.1"),
        "cluster_id": cluster_id,
        "workloads": workloads,
    }

    ingest_url = push_url.rstrip("/") + "/v1/ingest"
    console.print()
    console.print(f"[INFO] Pushing {len(workloads)} workload(s) to {ingest_url} ...")

    # Falls back to PIQC_API_KEY so a recurring CronJob can source the key
    # from a mounted Secret env var rather than a literal --api-key argument
    # on the command line (which would otherwise leak via `kubectl describe
    # pod` / process listings).
    resolved_key = api_key or os.environ.get("PIQC_API_KEY")
    headers = {"Authorization": f"Bearer {resolved_key}"} if resolved_key else None
    if not resolved_key:
        console.print(
            "[yellow][WARN] No API key provided (--api-key or PIQC_API_KEY) — "
            "pushing unauthenticated. The platform's /v1/ingest endpoint requires "
            "a cluster API key, so this will likely fail with a 401.[/yellow]"
        )

    try:
        resp = _requests.post(ingest_url, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        results = resp.json()
        total_recs = sum(len(r.get("recommendations", [])) for r in results)
        console.print(f"[green]       Push succeeded — {total_recs} recommendation(s) generated[/green]")
    except _requests.HTTPError as exc:
        console.print(f"[red][ERROR] Platform returned {exc.response.status_code}: {exc.response.text[:200]}[/red]")
        if debug:
            console.print_exception()
    except _requests.RequestException as exc:
        console.print(f"[red][ERROR] Could not reach platform at {ingest_url}: {exc}[/red]")
        if debug:
            console.print_exception()


@click.group()
@click.version_option(version=__version__, prog_name="piqc")
def main() -> None:
    """
    piqc - vLLM-native fact collector for Kubernetes inference fleets.

    Discovers vLLM inference deployments in Kubernetes clusters and
    collects facts on GPU waste, idle capacity, and tier misplacement.
    """
    pass


@main.command()
@click.option(
    "--kubeconfig",
    type=click.Path(exists=True),
    default=None,
    help="Path to kubeconfig file. Default: ~/.kube/config",
)
@click.option(
    "--context",
    type=str,
    default=None,
    help="Kubernetes context to use. Default: current context",
)
@click.option(
    "--namespace",
    "-n",
    type=str,
    default=None,
    help="Specific namespace to scan. Default: all namespaces",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["yaml", "json", "table"]),
    default="table",
    help="Output format. Default: table",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="./output",
    help="Output directory for generated files. Default: ./output",
)
@click.option(
    "--timeout",
    type=int,
    default=30,
    help="Operation timeout in seconds. Default: 30",
)
@click.option(
    "--no-exec",
    is_flag=True,
    default=False,
    help="Never exec into pods. Skips GPU and CPU metrics; vLLM metrics are only read if the pod IP is reachable over HTTP.",
)
@click.option(
    "--coverage",
    is_flag=True,
    default=False,
    help="Also report what GPU infra, serving framework, and observability tooling this scan could see in your cluster.",
)
@click.option(
    "--workers",
    type=int,
    default=10,
    help="Number of parallel workers. Default: 10",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="Enable verbose output",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Enable debug mode with detailed trace",
)
@click.option(
    "--combined",
    is_flag=True,
    default=False,
    help="Generate a single combined output file instead of per-deployment files",
)
@click.option(
    "--collect-runtime/--no-collect-runtime",
    default=True,
    help="Collect runtime metrics via vLLM API. Default: enabled",
)
@click.option(
    "--metrics-window",
    type=click.IntRange(min=1, max=3600),
    default=int(SCRAPE_INTERVAL_SECONDS),
    show_default=True,
    metavar="SECONDS",
    envvar="PIQC_METRICS_WINDOW",
    help="Seconds between the two /metrics scrapes that rates and latency percentiles "
    "cover. Use a longer window (e.g. 60) when requests take longer than a few seconds. "
    "Each deployment's scan waits this long. Env: PIQC_METRICS_WINDOW.",
)
@click.option(
    "--mode",
    type=click.Choice(["auto", "remote", "incluster", "dry-run"]),
    default="auto",
    help="Execution mode. dry-run skips pod exec and vLLM API calls. Default: auto-detect",
)
@click.option(
    "--output-piqc",
    is_flag=True,
    default=False,
    help="Generate piqc-facts.json output (PIQC scan v0.1 schema)",
)
@click.option(
    "--gpu-cost",
    type=float,
    default=None,
    metavar="DOLLARS",
    help="Override GPU cost in $/GPU/hr (e.g. 3.50). Default: auto-detect by GPU type.",
)
@click.option(
    "--node-cost",
    type=float,
    default=None,
    metavar="DOLLARS",
    help="Override cost in $/GPU/hr for unallocated nodes. Defaults to --gpu-cost if set.",
)
@click.option(
    "--live-prices",
    is_flag=True,
    default=False,
    help="Use today's GPU prices (on-demand and spot) instead of the built-in table. "
    "Downloads the United Compute price list from GitHub; sends nothing about your "
    "cluster. Only the table output shows costs. --gpu-cost still wins.",
)
@click.option(
    "--contribute-benchmarks",
    is_flag=True,
    default=False,
    help="Contribute anonymized GPU/model performance data to the ParallelIQ benchmark dataset.",
)
@click.option(
    "--push-url",
    type=str,
    default=None,
    metavar="URL",
    help="Push piqc facts to a ParallelIQ platform API gateway (e.g. http://localhost:8000). Implies --output-piqc.",
)
@click.option(
    "--cluster-id",
    type=str,
    default=None,
    metavar="ID",
    help="Cluster identifier sent with --push-url. Defaults to the Kubernetes cluster name.",
)
@click.option(
    "--api-key",
    type=str,
    default=None,
    metavar="KEY",
    envvar="PIQC_API_KEY",
    help="Cluster API key for --push-url, sent as a Bearer token. Falls back to the "
    "PIQC_API_KEY environment variable — prefer that in scripts/CronJobs so the key "
    "isn't visible in process listings.",
)
def scan(
    kubeconfig: Optional[str],
    context: Optional[str],
    namespace: Optional[str],
    output_format: str,
    output: str,
    timeout: int,
    no_exec: bool,
    coverage: bool,
    workers: int,
    verbose: bool,
    debug: bool,
    combined: bool,
    collect_runtime: bool,
    metrics_window: int,
    mode: str,
    output_piqc: bool,
    gpu_cost: Optional[float],
    node_cost: Optional[float],
    live_prices: bool,
    contribute_benchmarks: bool,
    push_url: Optional[str],
    cluster_id: Optional[str],
    api_key: Optional[str],
) -> None:
    """
    Scan Kubernetes cluster for vLLM model deployments.

    Discovers vLLM inference workloads and collects facts about them,
    including hardware, configuration, and optional runtime metrics.

    \b
    Examples:
        # Scan entire cluster
        piqc scan
        
        # Scan specific namespace
        piqc scan -n production
        
        # Collect runtime metrics via vLLM API
        piqc scan --collect-runtime
        
        # JSON output
        piqc scan --format json
        
        # Table output (no files generated)
        piqc scan --format table
        
        # Skip GPU metrics (faster)
        piqc scan --no-exec

        # Also report what GPU infra, serving framework, and observability
        # tooling this scan could see in your cluster
        piqc scan --coverage

        # Push facts to the ParallelIQ platform (closed-loop demo)
        piqc scan --push-url http://localhost:8000

        # Push with an explicit cluster ID and API key (required against a
        # real deployment — get a key by registering the cluster first)
        piqc scan --push-url https://api.paralleliq.ai --cluster-id prod-cluster-1 --api-key piq_...

        # Same, with the key from an env var instead (recommended for cron/CI —
        # keeps the key out of process listings and shell history)
        PIQC_API_KEY=piq_... piqc scan --push-url https://api.paralleliq.ai --cluster-id prod-cluster-1
    """
    # Setup logging
    setup_logging(verbose=verbose, debug=debug)
    
    # Print header
    print_header()
    
    # Connect to cluster
    print_info("Connecting to cluster...")
    
    try:
        k8s_client = K8sClient(
            kubeconfig_path=kubeconfig,
            context=context,
            timeout=timeout,
        )
        k8s_client.test_connection()
        
        conn_info = k8s_client.get_connection_info()
        console.print(f"       Context: {conn_info['context']}")
        if conn_info['cluster'] != "unknown":
            console.print(f"       Cluster: {conn_info['cluster']}")
        console.print()
        
    except KubernetesConnectionError as e:
        print_error(str(e))
        if e.details:
            console.print(f"       {e.details}")
        sys.exit(1)
    except RBACPermissionError as e:
        print_error(str(e))
        console.print("       See RBAC documentation for required permissions.")
        sys.exit(1)
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        if debug:
            console.print_exception()
        sys.exit(1)
    
    exec_context = ExecutionContext.detect(None if mode == "auto" else mode)

    prices: Optional[LivePrices] = None
    if live_prices and gpu_cost is None:
        try:
            prices = fetch_live_prices(timeout=timeout)
        except (requests.RequestException, ValueError) as e:
            print_warning(f"Live GPU prices unavailable, using built-in prices: {e}")
    prices_updated_at = prices.updated_at if prices else None

    # Initialize orchestrator
    orchestrator = ScanOrchestrator(
        k8s_client=k8s_client,
        enable_exec=not no_exec and exec_context.should_exec_pods(),
        enable_runtime_collection=collect_runtime and exec_context.should_collect_runtime_metrics(),
        enable_coverage=coverage,
        workers=workers,
        timeout=timeout,
        prices=prices,
        metrics_window=metrics_window,
    )
    
    # Log mode if not auto
    if mode != "auto":
        print_info(f"Execution mode: {mode}")
    
    # Execute scan
    print_info("Scanning namespaces...")
    
    namespaces = [namespace] if namespace else None
    
    try:
        result = orchestrator.scan(namespaces=namespaces)
    except Exception as e:
        print_error(f"Scan failed: {e}")
        if debug:
            console.print_exception()
        sys.exit(1)
    
    # Print scan summary
    console.print(f"       Discovered: {result.namespaces_scanned} namespace(s)")
    console.print()
    
    print_info("Detecting inference workloads...")
    console.print(f"       Pods analyzed: {result.pods_analyzed}")
    console.print(f"       Inference deployments found: {result.deployments_found}")
    console.print()
    
    # Print framework distribution
    if result.modelspecs:
        table_gen = TableGenerator(console)
        table_gen.print_framework_summary(result.modelspecs)
        console.print()
    
    # Print warnings
    if result.warnings:
        print_info("Warnings:")
        for warning in result.warnings[:10]:  # Limit to first 10
            console.print(f"       - {warning}", style="yellow")
        if len(result.warnings) > 10:
            console.print(f"       ... and {len(result.warnings) - 10} more")
        console.print()
    
    if no_exec and orchestrator.enable_runtime_collection:
        unread = sum(
            1 for spec in result.modelspecs
            if spec.engine.name == "vllm"
            and not (spec.runtime_state and spec.runtime_state.vllm)
        )
        if unread:
            print_info(
                f"No vLLM runtime metrics for {unread} deployment(s): vLLM couldn't be "
                "read over the pod IP, and --no-exec stops piqc from reading it inside the pod"
            )

    # Generate output. Idle GPU nodes and pending GPU pods are waste worth
    # reporting and bundling even when no inference deployment is running.
    has_gpu_findings = bool(result.unallocated_nodes or result.pending_gpu_pods)
    if result.modelspecs or has_gpu_findings:
        # Show hint for unknown-runtime deployments
        unknown = [s for s in result.modelspecs if s.engine.name == "unknown"]
        if unknown:
            console.print(
                f"[yellow]  {len(unknown)} unknown-runtime pod(s) detected "
                f"(TGI / Triton / other). Run with --verbose to inspect.[/yellow]"
            )
            console.print()

        if live_prices and result.modelspecs and output_format != "table":
            print_info(
                f"--live-prices has no effect with --format {output_format}: "
                "costs are only in the table output"
            )

        # yaml/json write only modelspec files, so show the idle capacity here.
        if not result.modelspecs and output_format != "table":
            print_info("No inference deployments found.")
            TableGenerator(console, prices_updated_at).print_waste_summary(
                [], gpu_cost, result.unallocated_nodes, node_cost,
                result.fragmented_nodes, result.pending_gpu_pods,
                result.workload_placements,
            )

        if output_format == "table":
            # Table output to console
            table_gen = TableGenerator(console, prices_updated_at)
            table_gen.generate_summary_table(
                result.modelspecs,
                gpu_cost_override=gpu_cost,
                unallocated_nodes=result.unallocated_nodes,
                node_cost_override=node_cost,
                fragmented_nodes=result.fragmented_nodes,
                pending_gpu_pods=result.pending_gpu_pods,
                workload_placements=result.workload_placements,
            )
        
        elif output_format == "yaml" and result.modelspecs:
            yaml_gen = YAMLGenerator()
            if combined:
                output_file = f"{output}/modelspecs.yaml"
                yaml_gen.generate_combined(result.modelspecs, output_file)
                print_info(f"Output generated:")
                console.print(f"       File: {output_file}")
            else:
                files = yaml_gen.generate_multi(result.modelspecs, output)
                print_info(f"Output generated:")
                console.print(f"       Directory: {output}")
                console.print(f"       Files: {len(files)} ModelSpec file(s)")
        
        elif output_format == "json" and result.modelspecs:
            json_gen = JSONGenerator()
            if combined:
                output_file = f"{output}/modelspecs.json"
                json_gen.generate_combined(result.modelspecs, output_file)
                print_info(f"Output generated:")
                console.print(f"       File: {output_file}")
            else:
                files = json_gen.generate_multi(result.modelspecs, output)
                print_info(f"Output generated:")
                console.print(f"       Directory: {output}")
                console.print(f"       Files: {len(files)} ModelSpec file(s)")
        
        # Generate PIQC facts bundle if requested (also implied by --push-url)
        if output_piqc or push_url:
            piqc_gen = PIQCGenerator()
            piqc_file = piqc_gen.generate(
                modelspecs=result.modelspecs,
                output_path=output,
                cluster_context=conn_info.get('context'),
                cluster_name=conn_info.get('cluster'),
                namespaces=namespaces,
                unallocated_nodes=result.unallocated_nodes,
                fragmented_nodes=result.fragmented_nodes,
                pending_gpu_pods=result.pending_gpu_pods,
                workload_placements=result.workload_placements,
            )
            print_info(f"PIQC facts bundle generated:")
            console.print(f"       File: {piqc_file}")

            if push_url:
                _push_bundle(
                    piqc_file=piqc_file,
                    push_url=push_url,
                    cluster_id=cluster_id or conn_info.get('cluster') or conn_info.get('context') or 'unknown',
                    console=console,
                    debug=debug,
                    api_key=api_key,
                )
        
        console.print()
    else:
        print_info("No inference deployments found.")
        console.print()

    # Coverage report — independent of whether any inference deployments
    # were found; a cluster's GPU infra/observability coverage is worth
    # reporting even when piqc found nothing running vLLM.
    if result.coverage and output_format == "table":
        print_info("Checking observability coverage...")
        console.print()
        table_gen = TableGenerator(console)
        table_gen.print_coverage_summary(result.coverage)
    elif result.coverage:
        coverage_file = write_coverage_report(result.coverage, output_format, output)
        print_info("Coverage report generated:")
        console.print(f"       File: {coverage_file}")

    # Contribute anonymized benchmarks if requested
    if contribute_benchmarks and result.modelspecs:
        from piqc.telemetry import contribute
        sent, records = contribute(result.modelspecs, __version__)
        if sent > 0:
            console.print(f"[dim]  Contributed {sent} anonymized benchmark record(s) to paralleliq.ai[/dim]")
            if verbose:
                import json
                console.print("[dim]  Payload (no identifying info):[/dim]")
                for r in records:
                    console.print(f"[dim]    {json.dumps(r)}[/dim]")
        else:
            console.print("[dim]  Benchmark contribution failed (non-fatal) — check connectivity[/dim]")
        console.print()

    # Print timing
    print_info(f"Scan completed in {format_duration(result.duration_seconds)}")

    # Optional, skippable post-scan lead capture — only for a real
    # interactive terminal session with table output and results worth
    # following up on; never fires for scripted/CI invocations.
    from piqc.leadcapture import prompt_and_submit, should_prompt
    if should_prompt(result, output_format):
        prompt_and_submit(result, console, __version__)

    # Exit with appropriate code
    if result.errors:
        sys.exit(1)


@main.command()
@click.option(
    "--kubeconfig",
    type=click.Path(exists=True),
    default=None,
    help="Path to kubeconfig file",
)
@click.option(
    "--context",
    type=str,
    default=None,
    help="Kubernetes context to use",
)
def test_connection(
    kubeconfig: Optional[str],
    context: Optional[str],
) -> None:
    """
    Test connection to Kubernetes cluster.
    
    Verifies that the tool can connect to the cluster and has
    necessary permissions for scanning.
    """
    print_header()
    print_info("Testing cluster connection...")
    
    try:
        k8s_client = K8sClient(
            kubeconfig_path=kubeconfig,
            context=context,
        )
        k8s_client.test_connection()
        
        conn_info = k8s_client.get_connection_info()
        
        console.print()
        console.print("[green]Connection successful[/green]")
        console.print()
        console.print(f"Context: {conn_info['context']}")
        console.print(f"Cluster: {conn_info['cluster']}")
        
        # Test namespace listing
        print_info("Testing namespace access...")
        namespaces = k8s_client.list_namespaces()
        console.print(f"       Accessible namespaces: {len(namespaces)}")
        
        console.print()
        console.print("[green]All checks passed[/green]")
        
    except KubernetesConnectionError as e:
        print_error(str(e))
        if e.details:
            console.print(f"       {e.details}")
        sys.exit(1)
    except RBACPermissionError as e:
        print_error(str(e))
        sys.exit(1)
    except Exception as e:
        print_error(f"Connection test failed: {e}")
        sys.exit(1)


@main.command()
def version() -> None:
    """Display version information."""
    console.print(f"piqc v{__version__}")


if __name__ == "__main__":
    main()
