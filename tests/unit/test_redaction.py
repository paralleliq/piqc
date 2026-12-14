"""Credentials in a pod spec must not reach any file piqc writes."""

import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from kubernetes.client import (
    V1Container,
    V1EnvVar,
    V1EnvVarSource,
    V1HTTPGetAction,
    V1HTTPHeader,
    V1ObjectMeta,
    V1Pod,
    V1PodSpec,
    V1PodStatus,
    V1Probe,
    V1SecretKeySelector,
)

from piqc.cli import commands
from piqc.utils.redaction import (
    REDACTED,
    is_secret_name,
    redact_command,
    redact_pod_spec,
    redact_text,
    redact_value,
)

# Not shaped like a real token, so only its name can give it away
SECRET = "hunter22secret"


@pytest.mark.parametrize("name", [
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID", "PGPASSWORD", "DB_PASS", "HF_TOKENS", "--api-key", "--hf_token",
    "--authToken", "X-API-Key", "Authorization", "SENTRY_DSN",
])
def test_secret_names(name):
    assert is_secret_name(name)


@pytest.mark.parametrize("name", [
    "--max-num-batched-tokens", "MAX_TOKENS", "--tokenizer", "TOKENIZERS_PARALLELISM",
    "--token-file", "AUTH_URL", "SECRET_NAME", "SORT_KEY", "MODEL_NAME", "--pad-token",
    "NVIDIA_VISIBLE_DEVICES", "",
])
def test_names_that_are_not_secret(name):
    assert not is_secret_name(name)


@pytest.mark.parametrize("command, expected", [
    (["--api-key", SECRET, "--port", "80"], ["--api-key", REDACTED, "--port", "80"]),
    ([f"--api-key={SECRET} {SECRET}"], [f"--api-key={REDACTED}"]),
    # vLLM accepts several keys after one --api-key
    (["--api-key", SECRET, SECRET, "--port", "80"],
     ["--api-key", REDACTED, REDACTED, "--port", "80"]),
    # Any other flag takes one value, what follows is kept
    (["--hf-token", SECRET, "microsoft/phi-4"], ["--hf-token", REDACTED, "microsoft/phi-4"]),
    (["sh", "-c", f"get --hf-token {SECRET} microsoft/phi-4"],
     ["sh", "-c", f"get --hf-token {REDACTED} microsoft/phi-4"]),
    (["--auth-token", "123456789"], ["--auth-token", REDACTED]),
    (["sh", "-c", f"vllm serve m --api-key \\\n  {SECRET} --port 80"],
     ["sh", "-c", f"vllm serve m --api-key \\\n  {REDACTED} --port 80"]),
    (["sh", "-c", f"HF_TOKEN='{SECRET}' vllm serve m"],
     ["sh", "-c", f"HF_TOKEN='{REDACTED}' vllm serve m"]),
    (["sh", "-c", f"foo --password $(echo {SECRET})"], ["sh", "-c", f"foo --password {REDACTED}"]),
    (["curl", "-H", f"X-API-Key: {SECRET}"], ["curl", "-H", f"X-API-Key: {REDACTED}"]),
    (["curl", f"https://h/m?token={SECRET}&v=1"], ["curl", f"https://h/m?token={REDACTED}&v=1"]),
    (["--kv-transfer-config", json.dumps({"hf_token": SECRET, "kv_role": "kv_both"})],
     ["--kv-transfer-config", json.dumps({"hf_token": REDACTED, "kv_role": "kv_both"})]),
])
def test_secrets_in_a_command(command, expected):
    assert redact_command(command) == expected
    assert redact_command(expected) == expected


@pytest.mark.parametrize("command", [
    ["--model", "microsoft/phi-4", "--max-num-batched-tokens", "131072", "--dtype", "auto"],
    ["--long-prefill-token-threshold", "131072"],
    ["--speculative-config", '{"draft_tokens": 4}'],
    ["--api-key", "$(VLLM_API_KEY)"],
    ["sh", "-c", "vllm serve m --api-key $VLLM_API_KEY --port 8000"],
    ["sh", "-c", "vllm serve m --api-key $(cat /run/secrets/key) --port 8000"],
    ["sh", "-c", "ray start --head --port=6379 && vllm serve microsoft/phi-4 -tp 2"],
    ["--kv-transfer-config", '{"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}'],
])
def test_ordinary_commands_are_unchanged(command):
    assert redact_command(command) == command


@pytest.mark.parametrize("text, expected", [
    ("hf_abcdefghijklmnopqrstuv", REDACTED),
    ("redis://:pw1@cache:6379", f"redis://:{REDACTED}@cache:6379"),
    ("postgresql://app:pw1@db/app", f"postgresql://app:{REDACTED}@db/app"),
    ("Bearer abcdefgh1234", f"Bearer {REDACTED}"),
    ("https://huggingface.co/microsoft/phi-4", "https://huggingface.co/microsoft/phi-4"),
])
def test_secrets_by_shape(text, expected):
    assert redact_text(text) == expected
    assert redact_value("ANYTHING", text) == expected


def test_flag_in_command_with_its_value_in_args():
    spec = {"command": ["vllm", "serve", "m", "--api-key"], "args": [SECRET, "--port", "80"]}
    assert redact_pod_spec(spec) == {
        "command": ["vllm", "serve", "m", "--api-key"],
        "args": [REDACTED, "--port", "80"],
    }


def test_csi_volume_attributes():
    csi = {"driver": "d", "volumeAttributes": {"password": SECRET, "secretProviderClass": "kv"}}
    assert redact_pod_spec({"csi": csi})["csi"] == {
        "driver": "d", "volumeAttributes": {"password": REDACTED, "secretProviderClass": "kv"}
    }


def test_numbers_under_token_names():
    assert redact_value("X-Auth-Token", "918273645") == REDACTED
    assert redact_value("LONG_PREFILL_TOKEN_THRESHOLD", "131072") == "131072"


def test_the_input_is_not_modified_and_the_rest_is_kept():
    spec = {
        "containers": [{"name": "c", "image": "repo/token:1", "env": [
            {"name": "HF_TOKEN", "value": SECRET},
            {"name": "HF_HOME", "value": "/models"},
            {"name": "EMPTY_TOKEN"},
        ]}],
        "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists"}],
        "terminationGracePeriodSeconds": 30,
    }
    before = json.dumps(spec)
    out = redact_pod_spec(spec)
    assert json.dumps(spec) == before
    assert json.dumps(out) == before.replace(SECRET, REDACTED)


def _pod(model="microsoft/phi-4"):
    return V1Pod(
        metadata=V1ObjectMeta(name="phi-4-0", namespace="inference", labels={"app": "phi-4"}),
        spec=V1PodSpec(
            init_containers=[
                V1Container(name="fetch", command=["sh", "-c", f"get --password={SECRET} m"])
            ],
            containers=[V1Container(
                name="vllm",
                image="vllm/vllm-openai:v0.10.0",
                command=["vllm", "serve", model],
                args=["--max-model-len", "8192", "--api-key", SECRET],
                env=[
                    V1EnvVar(name="HF_TOKEN", value=SECRET),
                    V1EnvVar(name="LMCACHE_REMOTE_URL", value=f"redis://:{SECRET}@cache:6379"),
                    V1EnvVar(name="OPENAI_API_KEY", value_from=V1EnvVarSource(
                        secret_key_ref=V1SecretKeySelector(name="keys", key="openai"))),
                ],
                liveness_probe=V1Probe(http_get=V1HTTPGetAction(
                    port=8000, http_headers=[V1HTTPHeader(name="Authorization", value=SECRET)])),
            )],
        ),
        status=V1PodStatus(phase="Running", pod_ip="10.0.0.1"),
    )


@pytest.mark.parametrize("args", [
    ["--format", "json"], ["--format", "yaml"], ["--combined", "--format", "json"],
    ["--combined", "--format", "yaml"], ["--output-piqc"],
])
@pytest.mark.parametrize("model", [
    "microsoft/phi-4",
    f"https://bob:{SECRET}@models.local/microsoft/phi-4",
    f"https://models.local/microsoft/phi-4?token={SECRET}",
])
def test_no_output_file_has_the_secret(tmp_path, args, model):
    k8s = MagicMock()
    k8s.get_connection_info.return_value = {"context": "ctx", "cluster": "c"}
    k8s.context = k8s.cluster_name = "test"
    k8s.list_pods.return_value = [_pod(model)]
    k8s.list_nodes.return_value = []
    with patch.object(commands, "K8sClient", return_value=k8s):
        out = CliRunner().invoke(commands.scan, [
            "-n", "inference", "--mode", "dry-run", "-o", str(tmp_path), *args])
    assert out.exit_code == 0, out.output

    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    text = "".join(p.read_text() for p in files)
    assert SECRET not in text
    assert SECRET not in out.output
    if model == "microsoft/phi-4":
        # Password, api key, env, URL and header, in each file that has the spec
        assert text.count(REDACTED) == 5 * text.count("podLabels") > 0
    # The scan itself still reads the real spec
    assert "microsoft/phi-4" in text and "8192" in text
    assert "secretKeyRef" in text
