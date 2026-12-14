"""
vLLM-specific configuration collection.

Extracts vLLM configuration from environment variables,
CLI arguments, and volume mounts.
"""

import json
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from piqc.utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class VLLMConfig:
    """
    vLLM configuration extracted from a deployment.
    
    Consolidates configuration from multiple sources:
    environment variables, CLI arguments, and volume mounts.
    """
    
    # Model Information
    model_name: Optional[str] = None
    served_model_name: Optional[str] = None
    model_path: Optional[str] = None
    tokenizer: Optional[str] = None
    trust_remote_code: bool = False
    
    # Inference Configuration
    precision: Optional[str] = None
    quantization: Optional[str] = None
    max_model_len: Optional[int] = None
    max_batch_tokens: Optional[int] = None
    max_sequences: Optional[int] = None
    
    # Parallelism
    tensor_parallel_size: Optional[int] = None
    pipeline_parallel_size: Optional[int] = None
    
    # Resource Management
    gpu_memory_utilization: Optional[float] = None
    swap_space_gb: Optional[int] = None
    
    # Engine Settings
    enforce_eager: bool = False
    kv_cache_dtype: Optional[str] = None
    # None means no flag set it. vLLM's default changed between versions
    # (off in V0, on in V1), so "not set" must not be reported as False.
    enable_chunked_prefill: Optional[bool] = None

    # Disaggregated-serving / KV-transfer settings. kv_transfer_config_raw is
    # the raw --kv-transfer-config JSON string (vLLM's own flag for wiring up
    # a KV connector); kv_role and kv_connector are parsed out of it by
    # derive_kv_transfer_fields() below, not set directly from a mapping
    # table entry, since the flag's value is a JSON blob, not a scalar.
    kv_transfer_config_raw: Optional[str] = None
    kv_role: Optional[str] = None
    kv_connector: Optional[str] = None

    # True only on positive evidence (an LMCache connector name in
    # kv-transfer-config, or an LMCACHE_* env var) -- never set to False,
    # since absence of that evidence doesn't rule out LMCache being wired up
    # some other way this collector doesn't parse. None means "unknown," not
    # "confirmed absent." See derive_lmcache_enabled() below.
    lmcache_enabled: Optional[bool] = None

    # Detection Metadata
    detection_method: str = "unknown"
    confidence: float = 0.0
    collection_timestamp: datetime = field(default_factory=datetime.utcnow)
    
    # Source tracking
    sources: dict[str, str] = field(default_factory=dict)


# Environment variable to config field mapping
ENV_VAR_MAPPING = {
    "MODEL_NAME": "model_name",
    "VLLM_MODEL": "model_name",
    "MODEL": "model_name",
    "SERVED_MODEL_NAME": "served_model_name",
    "TOKENIZER": "tokenizer",
    "TRUST_REMOTE_CODE": "trust_remote_code",
    "DOWNLOAD_DIR": "model_path",
    "DTYPE": "precision",
    "QUANTIZATION": "quantization",
    "MAX_MODEL_LEN": "max_model_len",
    "TENSOR_PARALLEL_SIZE": "tensor_parallel_size",
    "PIPELINE_PARALLEL_SIZE": "pipeline_parallel_size",
    "MAX_NUM_BATCHED_TOKENS": "max_batch_tokens",
    "MAX_NUM_SEQS": "max_sequences",
    "GPU_MEMORY_UTILIZATION": "gpu_memory_utilization",
    "SWAP_SPACE": "swap_space_gb",
    "KV_CACHE_DTYPE": "kv_cache_dtype",
}

# CLI argument to config field mapping
CLI_ARG_MAPPING = {
    "--model": "model_name",
    "--served-model-name": "served_model_name",
    "--tokenizer": "tokenizer",
    "--trust-remote-code": "trust_remote_code",
    "--download-dir": "model_path",
    "--dtype": "precision",
    "--quantization": "quantization",
    "--max-model-len": "max_model_len",
    "--tensor-parallel-size": "tensor_parallel_size",
    "--pipeline-parallel-size": "pipeline_parallel_size",
    "--max-num-batched-tokens": "max_batch_tokens",
    "--max-num-seqs": "max_sequences",
    "--gpu-memory-utilization": "gpu_memory_utilization",
    "--swap-space": "swap_space_gb",
    "--kv-cache-dtype": "kv_cache_dtype",
    "--enforce-eager": "enforce_eager",
    "--enable-chunked-prefill": "enable_chunked_prefill",
    "--kv-transfer-config": "kv_transfer_config_raw",
}

BOOLEAN_FIELDS = ("trust_remote_code", "enforce_eager", "enable_chunked_prefill")

# Shell flags that take a script string: sh -c, bash -lc, sh -ec, ...
_SHELL_C_FLAG = re.compile(r"^-[a-z]*c$")
# Launchers, init wrappers and scripts that can come first; never a model name
_LAUNCHER = re.compile(r"^(python[\d.]*|sh|bash|vllm|tini|dumb-init|env)$|\.(sh|py)$")
# $(VAR) (Kubernetes), ${VAR} and $VAR references
_VAR_REF = re.compile(r"\$\(([A-Za-z_]\w*)\)|\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)")
BOOLEAN_LITERALS = ("true", "false", "1", "0", "yes", "no")


def derive_parallelism_strategy(
    tensor_parallel_size: Optional[int],
    pipeline_parallel_size: Optional[int],
) -> Optional[str]:
    """Categorical parallelism strategy for tensor_parallel_cross_node_v1 and
    fragmentation_v1, derived from the tensor/pipeline parallel sizes both
    rules already require as a raw fact today. Only "tensor" is meaningful
    to either rule (both are gated on it specifically -- tensor parallelism
    is the one strategy that needs a contiguous, node-local GPU block; see
    fragmentation_v1.yaml's own notes), so pipeline is reported for
    completeness but nothing currently reads it.

    A size of 1 means "not using this strategy" (vLLM's own default), not
    "using it with a degree of 1" -- only a size > 1 counts.
    """
    if tensor_parallel_size and tensor_parallel_size > 1:
        return "tensor"
    if pipeline_parallel_size and pipeline_parallel_size > 1:
        return "pipeline"
    return None


_VALID_KV_ROLES = {"kv_producer", "kv_consumer", "kv_both"}


def derive_kv_transfer_fields(
    kv_transfer_config_raw: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Parse vLLM's --kv-transfer-config flag (a JSON blob, e.g.
    '{"kv_connector":"PyNcclConnector","kv_role":"kv_producer",...}') into
    (kv_role, kv_connector).

    Returns (None, None) on anything that isn't confidently parseable --
    missing flag, malformed JSON, or a kv_role value outside the three vLLM
    actually defines. A wrong topology claim is worse than no claim: several
    rules (unified_serving_underprovisioned_v1, disaggregated_prefill_
    starving_decode_v1, the LMCache guards) treat kv_role as a positive
    confirmation, not an inference -- see those rules' own `when:` clauses,
    which require `present: vllm.kvRole` rather than assuming absence means
    unified.
    """
    if not kv_transfer_config_raw:
        return None, None

    try:
        parsed = json.loads(kv_transfer_config_raw)
    except (json.JSONDecodeError, TypeError):
        # Not the value: it can carry a password
        logger.debug("Failed to parse --kv-transfer-config as JSON")
        return None, None

    if not isinstance(parsed, dict):
        return None, None

    kv_role = parsed.get("kv_role")
    if kv_role not in _VALID_KV_ROLES:
        kv_role = None

    kv_connector = parsed.get("kv_connector")
    kv_connector = kv_connector if isinstance(kv_connector, str) else None

    return kv_role, kv_connector


def derive_lmcache_enabled(
    kv_connector: Optional[str],
    env_vars: dict[str, str],
) -> Optional[bool]:
    """True only on positive evidence that LMCache is the active KV
    connector or is otherwise configured -- never False, since the absence
    of these two specific signals doesn't rule out LMCache being wired up
    some other way this collector doesn't parse (e.g. a mounted config file).
    None ("unknown") is the honest default, matching every other fact in
    this system that would rather stay silent than guess.
    """
    if kv_connector and "lmcache" in kv_connector.lower():
        return True
    if any(key.upper().startswith("LMCACHE_") for key in env_vars):
        return True
    return None


class VLLMCollector:
    """
    Collects vLLM-specific configuration from deployments.

    Parses environment variables and CLI arguments to extract
    the complete vLLM configuration.
    """
    
    def collect(
        self,
        env_vars: dict[str, str],
        container_args: list[str],
        has_command: bool = True,
    ) -> VLLMConfig:
        """
        Collect vLLM configuration from available sources.
        
        Args:
            env_vars: Environment variables from the container.
            container_args: Command line arguments from the container.
            has_command: Whether the container sets `command`. Without one
                the image entrypoint runs, so a leading non-flag arg can be
                the `vllm serve` model.
            
        Returns:
            VLLMConfig with extracted configuration.
        """
        config = VLLMConfig()
        sources: dict[str, str] = {}
        
        # Parse environment variables
        env_values = self._parse_env_vars(env_vars)
        for field_name, value in env_values.items():
            if value is not None:
                self._set_field(config, field_name, value)
                sources[field_name] = "env"
        
        # Parse CLI arguments (higher priority, can override env vars)
        cli_values = self._parse_cli_args(container_args, env_vars, has_command)
        for field_name, value in cli_values.items():
            if value is not None:
                self._set_field(config, field_name, value)
                sources[field_name] = "cli"
        
        # Determine detection method
        config.sources = sources
        if sources:
            env_count = sum(1 for v in sources.values() if v == "env")
            cli_count = sum(1 for v in sources.values() if v == "cli")
            
            if env_count > 0 and cli_count > 0:
                config.detection_method = "mixed"
            elif cli_count > 0:
                config.detection_method = "cli_args"
            else:
                config.detection_method = "env_vars"
            
            # Calculate confidence based on critical fields
            config.confidence = self._calculate_confidence(config)
        
        # Infer model architecture if model name is known
        if config.model_name:
            config = self._infer_model_details(config)

        # Parse --kv-transfer-config (a JSON blob, can't go through the flat
        # CLI_ARG_MAPPING like a scalar field) and derive LMCache presence
        # from whichever of its two possible signals is available.
        config.kv_role, config.kv_connector = derive_kv_transfer_fields(
            config.kv_transfer_config_raw
        )
        config.lmcache_enabled = derive_lmcache_enabled(config.kv_connector, env_vars)

        return config
    
    def _parse_env_vars(self, env_vars: dict[str, str]) -> dict[str, Any]:
        """Parse environment variables into config values."""
        values: dict[str, Any] = {}
        
        for env_name, field_name in ENV_VAR_MAPPING.items():
            if env_name in env_vars:
                raw_value = env_vars[env_name]
                parsed_value = self._parse_value(field_name, raw_value)
                if parsed_value is not None:
                    values[field_name] = parsed_value
        
        return values
    
    def _parse_cli_args(
        self,
        args: list[str],
        env_vars: Optional[dict[str, str]] = None,
        has_command: bool = True,
    ) -> dict[str, Any]:
        """Parse CLI arguments into config values."""
        values: dict[str, Any] = {}
        args = self._split_shell_scripts(args)
        
        i = 0
        while i < len(args):
            arg = args[i]
            
            # Handle --flag=value format
            if "=" in arg:
                flag, value = arg.split("=", 1)
                if flag in CLI_ARG_MAPPING:
                    field_name = CLI_ARG_MAPPING[flag]
                    parsed_value = self._parse_value(field_name, value)
                    if parsed_value is not None:
                        values[field_name] = parsed_value
            
            # Handle --no-flag negation (vLLM 0.8+ BooleanOptionalAction)
            elif (
                arg.startswith("--no-")
                and CLI_ARG_MAPPING.get("--" + arg[5:]) in BOOLEAN_FIELDS
            ):
                values[CLI_ARG_MAPPING["--" + arg[5:]]] = False

            # Handle --flag value format
            elif arg in CLI_ARG_MAPPING:
                field_name = CLI_ARG_MAPPING[arg]
                
                # Boolean flags: bare flag means True, but vLLM 0.6/0.7 also
                # accept an optional value, e.g. --enable-chunked-prefill False
                if field_name in BOOLEAN_FIELDS:
                    if i + 1 < len(args) and args[i + 1].strip().lower() in BOOLEAN_LITERALS:
                        values[field_name] = self._parse_value(field_name, args[i + 1])
                        i += 1
                    else:
                        values[field_name] = True
                elif i + 1 < len(args) and not args[i + 1].startswith("-"):
                    value = args[i + 1]
                    parsed_value = self._parse_value(field_name, value)
                    if parsed_value is not None:
                        values[field_name] = parsed_value
                    i += 1
            
            i += 1

        # `vllm serve <model>` takes the model as a positional argument, and
        # vLLM lets it win over --model
        model = self._positional_model(args, env_vars or {}, has_command)
        if model:
            values["model_name"] = model
        
        return values

    @staticmethod
    def _split_shell_scripts(args: list[str]) -> list[str]:
        """Split the script string of `sh -c "<script>"` into tokens."""
        out: list[str] = []
        for i, arg in enumerate(args):
            if i > 0 and _SHELL_C_FLAG.match(args[i - 1]):
                try:
                    out.extend(shlex.split(arg))
                except ValueError:
                    out.extend(arg.split())
            else:
                out.append(arg)
        return out

    @staticmethod
    def _positional_model(
        args: list[str],
        env_vars: dict[str, str],
        has_command: bool,
    ) -> Optional[str]:
        """Model passed positionally: the token right after `serve`, or the
        first arg when there's no command (image entrypoint is `vllm serve`).
        $(VAR)/${VAR}/$VAR are resolved from env_vars; unresolved ones are
        skipped so they can't override the env model name."""
        model: Optional[str] = None
        if "serve" in args:
            i = args.index("serve")
            nxt = args[i + 1] if i + 1 < len(args) else ""
            model = nxt if nxt and not nxt.startswith("-") else None
        elif not has_command and args and not args[0].startswith("-"):
            if not _LAUNCHER.search(args[0].rsplit("/", 1)[-1]):
                model = args[0]
        if model is None:
            return None
        model = _VAR_REF.sub(
            lambda m: env_vars.get(m.group(1) or m.group(2) or m.group(3), m.group(0)),
            model,
        )
        return None if "$" in model else model
    
    def _parse_value(self, field_name: str, raw_value: str) -> Any:
        """Parse a raw string value into the appropriate type."""
        raw_value = raw_value.strip()
        
        if not raw_value:
            return None
        
        # Integer fields
        if field_name in (
            "max_model_len",
            "max_batch_tokens",
            "max_sequences",
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "swap_space_gb",
        ):
            try:
                return int(raw_value)
            except ValueError:
                logger.debug(f"Failed to parse {field_name} as int: {raw_value}")
                return None
        
        # Float fields
        if field_name == "gpu_memory_utilization":
            try:
                value = float(raw_value)
                # Ensure value is between 0 and 1
                if value > 1.0:
                    value = value / 100.0
                return value
            except ValueError:
                logger.debug(f"Failed to parse {field_name} as float: {raw_value}")
                return None
        
        # Boolean fields
        if field_name in BOOLEAN_FIELDS:
            return raw_value.lower() in ("true", "1", "yes")
        
        # String fields
        return raw_value
    
    def _set_field(self, config: VLLMConfig, field_name: str, value: Any) -> None:
        """Set a field on the config object."""
        if hasattr(config, field_name):
            setattr(config, field_name, value)
    
    def _calculate_confidence(self, config: VLLMConfig) -> float:
        """Calculate confidence score based on extracted configuration."""
        confidence = 0.0
        
        # Model name is critical
        if config.model_name:
            confidence += 0.4
        
        # Parallelism settings indicate vLLM
        if config.tensor_parallel_size or config.pipeline_parallel_size:
            confidence += 0.2
        
        # Precision/quantization settings
        if config.precision or config.quantization:
            confidence += 0.15
        
        # Memory settings
        if config.gpu_memory_utilization or config.max_model_len:
            confidence += 0.15
        
        # Served model name
        if config.served_model_name:
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def _infer_model_details(self, config: VLLMConfig) -> VLLMConfig:
        """
        Infer model architecture and parameters from model name.
        
        Note: Architecture and parameter inference is handled by the parser,
        not here. This method is kept for potential future use.
        """
        # Architecture and parameter inference is handled in vllm_parser.py
        # This method kept for potential future additions
        return config


def extract_model_source(model_name: Optional[str], model_path: Optional[str]) -> tuple[str, str]:
    """
    Determine model source from name or path.
    
    Args:
        model_name: Model name or identifier.
        model_path: Model path if available.
        
    Returns:
        Tuple of (source_type, source_path).
        source_type is one of: "huggingface", "s3", "gcs", "local", "unknown".
    """
    path_to_check = model_path or model_name or ""
    
    # Check for cloud storage
    if path_to_check.startswith("s3://"):
        return "s3", path_to_check
    
    if path_to_check.startswith("gs://"):
        return "gcs", path_to_check
    
    # Check for local path
    if path_to_check.startswith("/") or path_to_check.startswith("./"):
        return "local", path_to_check
    
    # Check for HuggingFace pattern (org/model or just model)
    if "/" in path_to_check or re.match(r"^[\w-]+$", path_to_check):
        return "huggingface", path_to_check
    
    return "unknown", path_to_check
