"""
Unit tests for vLLM parser.

Tests configuration parsing, architecture inference, and
parameter extraction.
"""

import pytest

from piqc.collectors.vllm_collector import VLLMCollector, VLLMConfig
from piqc.parsers.vllm_parser import (
    VLLMParser,
    infer_model_architecture,
    infer_model_parameters,
)


class TestVLLMCollector:
    """Tests for VLLMCollector."""
    
    def test_parse_env_vars_basic(self) -> None:
        """Test parsing basic environment variables."""
        collector = VLLMCollector()
        
        env_vars = {
            "MODEL_NAME": "meta-llama/Llama-2-7b-hf",
            "TENSOR_PARALLEL_SIZE": "2",
            "DTYPE": "float16",
        }
        
        config = collector.collect(env_vars, [])
        
        assert config.model_name == "meta-llama/Llama-2-7b-hf"
        assert config.tensor_parallel_size == 2
        assert config.precision == "float16"
    
    def test_parse_cli_args_basic(self) -> None:
        """Test parsing CLI arguments."""
        collector = VLLMCollector()
        
        args = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", "mistralai/Mistral-7B-v0.1",
            "--tensor-parallel-size", "4",
            "--dtype", "bfloat16",
            "--max-model-len", "4096",
        ]
        
        config = collector.collect({}, args)
        
        assert config.model_name == "mistralai/Mistral-7B-v0.1"
        assert config.tensor_parallel_size == 4
        assert config.precision == "bfloat16"
        assert config.max_model_len == 4096
    
    def test_parse_cli_args_with_equals(self) -> None:
        """Test parsing CLI arguments with = syntax."""
        collector = VLLMCollector()
        
        args = [
            "--model=meta-llama/Llama-2-70b-chat-hf",
            "--tensor-parallel-size=8",
            "--gpu-memory-utilization=0.9",
        ]
        
        config = collector.collect({}, args)
        
        assert config.model_name == "meta-llama/Llama-2-70b-chat-hf"
        assert config.tensor_parallel_size == 8
        assert config.gpu_memory_utilization == 0.9
    
    def test_cli_overrides_env(self) -> None:
        """Test that CLI arguments override environment variables."""
        collector = VLLMCollector()
        
        env_vars = {
            "MODEL_NAME": "env-model",
            "TENSOR_PARALLEL_SIZE": "2",
        }
        
        args = [
            "--model", "cli-model",
        ]
        
        config = collector.collect(env_vars, args)
        
        assert config.model_name == "cli-model"
        assert config.tensor_parallel_size == 2  # From env
    
    def test_parse_boolean_flags(self) -> None:
        """Test parsing boolean flags."""
        collector = VLLMCollector()
        
        args = [
            "--model", "test-model",
            "--trust-remote-code",
            "--enforce-eager",
        ]
        
        config = collector.collect({}, args)
        
        assert config.trust_remote_code is True
        assert config.enforce_eager is True
    
    def test_parse_quantization(self) -> None:
        """Test parsing quantization settings."""
        collector = VLLMCollector()
        
        args = [
            "--model", "test-model",
            "--quantization", "awq",
        ]
        
        config = collector.collect({}, args)
        
        assert config.quantization == "awq"
    
    def test_gpu_memory_utilization_percentage(self) -> None:
        """Test that percentage values are normalized to 0-1 range."""
        collector = VLLMCollector()
        
        args = [
            "--gpu-memory-utilization", "90",
        ]
        
        config = collector.collect({}, args)
        
        assert config.gpu_memory_utilization == 0.9
    
    def test_empty_inputs(self) -> None:
        """Test handling of empty inputs."""
        collector = VLLMCollector()

        config = collector.collect({}, [])

        assert config.model_name is None
        assert config.confidence == 0.0

    def test_parse_enable_chunked_prefill(self) -> None:
        """--enable-chunked-prefill is a boolean flag, same shape as
        --enforce-eager above."""
        collector = VLLMCollector()

        config = collector.collect({}, ["--model", "test-model", "--enable-chunked-prefill"])

        assert config.enable_chunked_prefill is True

    def test_boolean_flag_with_explicit_value(self) -> None:
        """vLLM 0.6/0.7 accept an optional value after a boolean flag."""
        collector = VLLMCollector()

        config = collector.collect(
            {}, ["--enable-chunked-prefill", "False", "--model", "test-model"]
        )

        assert config.enable_chunked_prefill is False
        assert config.model_name == "test-model"

    def test_boolean_flag_bare_before_other_flag(self) -> None:
        collector = VLLMCollector()

        config = collector.collect({}, ["--enforce-eager", "--max-model-len", "4096"])

        assert config.enforce_eager is True
        assert config.max_model_len == 4096

    def test_boolean_flag_equals_false(self) -> None:
        collector = VLLMCollector()

        config = collector.collect({}, ["--enable-chunked-prefill=false"])

        assert config.enable_chunked_prefill is False

    def test_boolean_flag_no_prefix(self) -> None:
        """vLLM 0.8+ uses --no-<flag> to turn a boolean off."""
        collector = VLLMCollector()

        config = collector.collect(
            {}, ["--no-enable-chunked-prefill", "--no-enforce-eager"]
        )

        assert config.enable_chunked_prefill is False
        assert config.enforce_eager is False

    def test_chunked_prefill_unset_is_none(self) -> None:
        """No chunked-prefill flag means unknown, not False: vLLM's default
        changed between versions (on by default in V1)."""
        collector = VLLMCollector()

        config = collector.collect({}, ["serve", "Qwen/Qwen2.5-0.5B-Instruct", "--max-model-len", "4096"])

        assert config.enable_chunked_prefill is None

    @pytest.mark.parametrize(
        "args, expected",
        [
            (["--enable-chunked-prefill"], True),
            (["--enable-chunked-prefill=true"], True),
            (["--enable-chunked-prefill", "True"], True),
            (["--enable-chunked-prefill=false"], False),
            (["--enable-chunked-prefill", "False"], False),
            (["--no-enable-chunked-prefill"], False),
        ],
    )
    def test_chunked_prefill_explicit_forms(self, args: list[str], expected: bool) -> None:
        collector = VLLMCollector()

        config = collector.collect({}, ["--model", "test-model", *args])

        assert config.enable_chunked_prefill is expected

    def test_parse_kv_transfer_config_producer(self) -> None:
        """--kv-transfer-config is a JSON blob; kv_role/kv_connector are
        parsed out of it, not copied as a scalar."""
        collector = VLLMCollector()
        kv_config = '{"kv_connector":"PyNcclConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2}'

        config = collector.collect({}, ["--model", "test-model", "--kv-transfer-config", kv_config])

        assert config.kv_role == "kv_producer"
        assert config.kv_connector == "PyNcclConnector"
        assert config.lmcache_enabled is None  # PyNcclConnector isn't LMCache

    def test_parse_kv_transfer_config_lmcache_connector(self) -> None:
        """lmcache_enabled is derived from the connector name inside the
        same --kv-transfer-config JSON, not a separate flag."""
        collector = VLLMCollector()
        kv_config = '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer"}'

        config = collector.collect({}, ["--model", "test-model", "--kv-transfer-config", kv_config])

        assert config.kv_role == "kv_consumer"
        assert config.lmcache_enabled is True

    def test_lmcache_enabled_from_env_var(self) -> None:
        """The other positive-evidence path for LMCache: an LMCACHE_* env
        var, independent of the KV connector name."""
        collector = VLLMCollector()

        config = collector.collect({"LMCACHE_CONFIG_FILE": "/etc/lmcache.yaml"}, ["--model", "test-model"])

        assert config.lmcache_enabled is True

    def test_malformed_kv_transfer_config_stays_unknown(self) -> None:
        """Malformed JSON must never be guessed at -- kv_role/kv_connector
        stay None, same as if the flag were absent entirely."""
        collector = VLLMCollector()

        config = collector.collect({}, ["--model", "test-model", "--kv-transfer-config", "{not valid json"])

        assert config.kv_role is None
        assert config.kv_connector is None

    def test_unrecognized_kv_role_value_stays_unknown(self) -> None:
        """A kv_role value outside vLLM's own three real values is treated
        as unparseable, not passed through -- see _VALID_KV_ROLES. kv_connector
        is parsed independently of kv_role's validity (see
        derive_kv_transfer_fields), so it still comes through here even
        though kv_role doesn't -- confirmed explicitly, not just implied."""
        collector = VLLMCollector()
        kv_config = '{"kv_connector":"SomeConnector","kv_role":"not_a_real_role"}'

        config = collector.collect({}, ["--model", "test-model", "--kv-transfer-config", kv_config])

        assert config.kv_role is None
        assert config.kv_connector == "SomeConnector"

    def test_positional_model_after_serve(self) -> None:
        """`vllm serve <model>` passes the model positionally (issue #47)."""
        collector = VLLMCollector()
        args = ["vllm", "serve", "meta-llama/Llama-3.1-8B-Instruct", "--tensor-parallel-size", "2"]

        config = collector.collect({}, args)

        assert config.model_name == "meta-llama/Llama-3.1-8B-Instruct"
        assert config.tensor_parallel_size == 2

    def test_positional_model_args_only(self) -> None:
        """vllm/vllm-openai's entrypoint is `vllm serve`, so args start with the model."""
        collector = VLLMCollector()

        config = collector.collect(
            {}, ["meta-llama/Llama-3.1-8B-Instruct", "--tensor-parallel-size", "2"], has_command=False
        )

        assert config.model_name == "meta-llama/Llama-3.1-8B-Instruct"
        assert config.tensor_parallel_size == 2

    def test_sh_c_script_is_parsed(self) -> None:
        collector = VLLMCollector()
        args = ["sh", "-c", "vllm serve 'Qwen/Qwen2.5-7B' --tensor-parallel-size 4 --dtype bfloat16"]

        config = collector.collect({}, args)

        assert config.model_name == "Qwen/Qwen2.5-7B"
        assert config.tensor_parallel_size == 4
        assert config.precision == "bfloat16"

    def test_launcher_is_not_a_model(self) -> None:
        collector = VLLMCollector()

        assert collector.collect(
            {}, ["/entrypoint.sh", "--tensor-parallel-size", "2"], has_command=False
        ).model_name is None
        assert collector.collect({}, ["python3", "-m", "vllm.entrypoints.openai.api_server"]).model_name is None
        assert collector.collect({}, ["vllm", "serve", "--model", "m"]).model_name == "m"

    def test_init_wrapper_is_not_a_model(self) -> None:
        collector = VLLMCollector()
        rest = ["--", "python3", "-m", "vllm.entrypoints.openai.api_server", "--model", "m"]

        # command set: no first-arg fallback at all
        assert collector.collect({}, ["dumb-init"] + rest).model_name == "m"
        assert collector.collect({}, ["/usr/bin/tini"] + rest).model_name == "m"
        # wrappers skipped even when they come in args only
        assert collector.collect({}, ["dumb-init"] + rest, has_command=False).model_name == "m"
        assert collector.collect({}, ["/usr/bin/tini"] + rest, has_command=False).model_name == "m"
        assert collector.collect({}, ["env", "FOO=1", "vllm"], has_command=False).model_name is None

    def test_first_arg_fallback_needs_no_command(self) -> None:
        collector = VLLMCollector()

        assert collector.collect({}, ["my-launcher", "--tensor-parallel-size", "2"]).model_name is None

    def test_positional_model_variable_resolved_from_env(self) -> None:
        collector = VLLMCollector()
        env = {"MODEL_NAME": "meta-llama/Llama-3.1-8B"}

        for args in (
            ["vllm", "serve", "$(MODEL_NAME)"],
            ["sh", "-c", "vllm serve $MODEL_NAME --tensor-parallel-size 2"],
            ["sh", "-c", "vllm serve ${MODEL_NAME}"],
        ):
            assert collector.collect(env, args).model_name == "meta-llama/Llama-3.1-8B", args

    def test_unresolved_variable_does_not_override_env(self) -> None:
        collector = VLLMCollector()
        env = {"MODEL": "meta-llama/Llama-3.1-8B"}

        config = collector.collect(env, ["sh", "-c", "vllm serve $MODEL_PATH"])

        assert config.model_name == "meta-llama/Llama-3.1-8B"


class TestVLLMParser:
    """Tests for VLLMParser."""
    
    def test_parse_model_info(self) -> None:
        """Test parsing VLLMConfig to ModelInfo."""
        parser = VLLMParser()
        
        vllm_config = VLLMConfig(
            model_name="meta-llama/Llama-2-7b-chat-hf",
            served_model_name="llama-7b",
            confidence=0.8,
        )
        
        model_info = parser.parse_model_info(vllm_config)
        
        assert model_info.name == "meta-llama/Llama-2-7b-chat-hf"
        assert model_info.served_name == "llama-7b"
        assert model_info.source == "huggingface"
        assert model_info.architecture == "llama"
        assert model_info.parameters == "7B"
    
    def test_parse_inference_config(self) -> None:
        """Test parsing VLLMConfig to InferenceConfig."""
        parser = VLLMParser()
        
        vllm_config = VLLMConfig(
            precision="fp16",
            quantization="gptq",
            max_model_len=4096,
            tensor_parallel_size=4,
        )
        
        config = parser.parse_inference_config(vllm_config)
        
        assert config.precision == "float16"
        assert config.quantization == "gptq"
        assert config.max_model_len == 4096
        assert config.tensor_parallel_size == 4

    def test_parse_inference_config_carries_kv_transfer_fields(self) -> None:
        """enable_chunked_prefill/kv_role/kv_connector/lmcache_enabled must
        survive the VLLMConfig -> InferenceConfig conversion, same as every
        other field this test class already checks."""
        parser = VLLMParser()

        vllm_config = VLLMConfig(
            enable_chunked_prefill=True,
            kv_role="kv_both",
            kv_connector="PyNcclConnector",
            lmcache_enabled=True,
        )

        config = parser.parse_inference_config(vllm_config)

        assert config.enable_chunked_prefill is True
        assert config.kv_role == "kv_both"
        assert config.kv_connector == "PyNcclConnector"
        assert config.lmcache_enabled is True

    def test_parse_inference_config_chunked_prefill_unset(self) -> None:
        """An unset flag stays None through to InferenceConfig, so the
        generator leaves vllm.enableChunkedPrefill out."""
        parser = VLLMParser()

        config = parser.parse_inference_config(VLLMConfig())

        assert config.enable_chunked_prefill is None

    def test_normalize_precision(self) -> None:
        """Test precision normalization."""
        parser = VLLMParser()
        
        assert parser._normalize_precision("fp16") == "float16"
        assert parser._normalize_precision("bf16") == "bfloat16"
        assert parser._normalize_precision("float32") == "float32"
        assert parser._normalize_precision("half") == "float16"
        assert parser._normalize_precision("auto") == "auto"


class TestArchitectureInference:
    """Tests for model architecture inference."""
    
    @pytest.mark.parametrize("model_name,expected", [
        ("meta-llama/Llama-2-7b-hf", "llama"),
        ("codellama/CodeLlama-34b-Instruct-hf", "llama"),
        ("mistralai/Mistral-7B-v0.1", "mistral"),
        ("mistralai/Mixtral-8x7B-v0.1", "mixtral"),
        ("tiiuae/falcon-40b", "falcon"),
        ("bigscience/bloom-560m", "bloom"),
        ("mosaicml/mpt-7b", "mpt"),
        ("microsoft/phi-2", "phi"),
        ("google/gemma-7b", "gemma"),
        ("Qwen/Qwen-7B", "qwen"),
        ("unknown-model", None),
    ])
    def test_infer_architecture(self, model_name: str, expected: str | None) -> None:
        """Test architecture inference for various models."""
        result = infer_model_architecture(model_name)
        assert result == expected


class TestParameterInference:
    """Tests for model parameter count inference."""
    
    @pytest.mark.parametrize("model_name,expected", [
        ("meta-llama/Llama-2-7b-hf", "7B"),
        ("meta-llama/Llama-2-13b-chat-hf", "13B"),
        ("meta-llama/Llama-2-70b-hf", "70B"),
        ("bigscience/bloom-560m", "560M"),
        ("microsoft/phi-1.5b", "1.5B"),
        ("unknown-model", None),
    ])
    def test_infer_parameters(self, model_name: str, expected: str | None) -> None:
        """Test parameter count inference for various models."""
        result = infer_model_parameters(model_name)
        assert result == expected
