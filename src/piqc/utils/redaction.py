"""Removes credentials from a pod spec before piqc writes it anywhere.

A pod spec can carry secrets in clear text: literal env values
(`HF_TOKEN=hf_...`), command line flags (`--api-key ...`), headers on a
probe, a password inside a URL. Only the value is replaced, so a reader still
sees that a key was set.

A value goes when its name says it is a credential, or when it has the shape
of one (`hf_...`, `sk-...`, a JWT). A secret under a name that says nothing
(`FOO=hunter2`) is not caught.
"""

import re
from typing import Any

REDACTED = "<<REDACTED-SET-THIS-FROM-YOUR-SECRET>>"

# Names are split into words on "-", "_", "." and camelCase.
_SECRET_PART = re.compile(
    r"password|passwd|passphrase|secret|credential|apikey|accesskey|privatekey"
)
_SECRET_WORDS = {
    "auth", "authorization", "bearer", "dsn", "pwd", "sig", "signature", "jwt", "cookie",
}
# As the last word, what the value is instead of the secret: AUTH_URL, TOKEN_FILE
_DESCRIBES = {
    "file", "path", "dir", "name", "url", "uri", "endpoint", "mode", "type", "method",
    "provider", "ref", "mount", "enabled", "required", "length", "size", "count", "limit",
    "ttl", "timeout", "class",
}
# SORT_KEY, --routing-key: not that kind of key
_OTHER_KEYS = {
    "partition", "sort", "primary", "foreign", "cache", "routing", "row", "shard", "hash",
    "index", "object", "lookup", "group", "public",
}
_KEY_KINDS = {"api", "access", "private", "auth", "license", "encryption", "signing", "account"}
# --max-tokens, --pad-token: model tokens
_MODEL_TOKENS = {
    "max", "min", "num", "new", "prompt", "completion", "total", "input", "output", "special",
    "stop", "generation", "context", "cached", "reasoning", "batch", "batched", "per", "bos",
    "eos", "pad", "unk", "image", "video", "audio",
}

_PLAIN = {"", "0", "1", "true", "false", "yes", "no", "on", "off", "none", "null"}
_NUMBERS = re.compile(r"[\d.,\s]+")
# DRAFT_TOKENS=4, --long-prefill-token-threshold 131072, --start-token-ids 1,2
_COUNTS = {"tokens", "threshold", "ids", "budget", "num", "ratio"}
# $(NAME), ${NAME}, $NAME, or a command that reads the secret from elsewhere
_REFERENCE = re.compile(r"\$(?:\w+|\{\w+\}|\((?!.*(?:\becho\b|\bprintf\b|<<<))[^()]*\))")

_SHAPES = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-[\w-]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}"
    r"|xox[abeprs]-[A-Za-z0-9-]{10,}|A[KS]IA[0-9A-Z]{16}|AIza[\w-]{30,}|nvapi-[\w-]{20,}"
    r"|glpat-[\w-]{16,}|eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]*)"
)
_URL_PASSWORD = re.compile(r"(?<![\w+.-])([\w+.-]+://[^/\s:@]*:)[^/\s]+@")
_AUTH_SCHEME = re.compile(r"\b(Bearer|Basic)\s+[\w.~+/=-]{8,}", re.IGNORECASE)

# One shell word: quoted text, $(...), `...`, or anything up to a blank or operator
_WORD = r"""(?:"(?:[^"\\]|\\.)*"|'[^']*'|\$\([^()]*\)|`[^`]*`|\\.|[^\s;&|<>()"'`\\]|\$\(|["'`])+"""
_GAP = r"(?:[ \t]|\\\r?\n)+"
_WORD_RE = re.compile(_WORD)
_FLAG_NAME = re.compile(r"--?[A-Za-z][\w.-]*")
# --name value [value ...]
_FLAG_VALUES = re.compile(
    rf"(?<![\w-])(?P<name>--?[A-Za-z][\w.-]*)(?P<sep>{_GAP})"
    rf"(?P<value>(?!-){_WORD}(?:{_GAP}(?!-){_WORD})*)"
)
# name=value and --name=value
_ASSIGNMENT = re.compile(
    rf"(?<![\w.-])(?P<name>-{{0,2}}[A-Za-z_][\w.-]*)(?P<sep>=(?:\\\r?\n[ \t]*)*)(?P<value>{_WORD})"
)
# "name": "value", and Name: value up to the end of the line
_PAIR = re.compile(
    r"""(?<![\w./-])(?P<name>[A-Za-z_][\w.-]*)(?P<sep>\\?["']?[ \t]*:[ \t]*(?!//))"""
    r"""(?P<value>\\"[^"\\]*\\"|"(?:[^"\\]|\\.)*"|'[^']*'|[^\s"',}][^"'\n,}]*)"""
)


def _words(name: str) -> list[str]:
    camel_split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name)
    return [w for w in re.split(r"[-_.]+", camel_split.lower()) if w]


def is_secret_name(name: str) -> bool:
    """Whether an env variable, flag or header name says its value is a credential."""
    words = _words(name)
    if not words or words[-1] in _DESCRIBES:
        return False
    for i, word in enumerate(words):
        before = words[i - 1] if i else ""
        last = i == len(words) - 1
        if word in _SECRET_WORDS or _SECRET_PART.search(word) or (word == "pass" and last):
            return True
        if word.endswith(("token", "tokens")) and _MODEL_TOKENS.isdisjoint(words):
            return True
        if word in ("key", "keys") and (
            before in _KEY_KINDS or (last and before not in _OTHER_KEYS)
        ):
            return True
    return False


def _keep(name: str, value: str) -> bool:
    """A value under a secret name that is still not a secret."""
    text = value.strip().replace("\\\"", '"').strip("\"'")
    if text.lower() in _PLAIN or text == REDACTED or _REFERENCE.fullmatch(text):
        return True
    return _words(name)[-1] in _COUNTS and bool(_NUMBERS.fullmatch(text))


def _takes_several(flag: str) -> bool:
    """vLLM's --api-key takes several keys. After any other flag's value, the
    next word is something else, often the model."""
    return _words(flag) in (["api", "key"], ["api", "keys"])


def _redact_word(name: str, word: str) -> str:
    if _keep(name, word):
        return word
    for quote in ('\\"', '"', "'"):
        if len(word) > len(quote) and word.startswith(quote) and word.endswith(quote):
            return f"{quote}{REDACTED}{quote}"
    return REDACTED


def _redact_match(match: "re.Match[str]") -> str:
    name, sep, value = match.group("name", "sep", "value")
    if is_secret_name(name):
        value = _redact_word(name, value)
    return f"{name}{sep}{value}"


def _redact_flag_values(match: "re.Match[str]") -> str:
    name, sep, values = match.group("name", "sep", "value")
    if is_secret_name(name):
        count = 0 if _takes_several(name) else 1
        values = _WORD_RE.sub(lambda m: _redact_word(name, m.group(0)), values, count=count)
    return f"{name}{sep}{values}"


def _redact_shapes(text: str) -> str:
    text = _SHAPES.sub(REDACTED, text)
    text = _URL_PASSWORD.sub(rf"\g<1>{REDACTED}@", text)
    return _AUTH_SCHEME.sub(rf"\g<1> {REDACTED}", text)


def redact_text(text: str) -> str:
    """One argument, shell line, or env value, with the credentials in it replaced."""
    text = _FLAG_VALUES.sub(_redact_flag_values, text)
    text = _ASSIGNMENT.sub(_redact_match, text)
    text = _PAIR.sub(_redact_match, text)
    return _redact_shapes(text)


def redact_value(name: str, value: str) -> str:
    """The value of an env variable or header."""
    if is_secret_name(name) and not _keep(name, value):
        return REDACTED
    return redact_text(value)


def redact_command(parts: list[Any]) -> list[Any]:
    """A container's command and args, as one list."""
    out: list[Any] = []
    secret_flag = ""
    for part in parts:
        if not isinstance(part, str):
            out.append(part)
            continue
        name, equals, value = part.partition("=")
        if part.startswith("-"):
            secret_flag = part if _FLAG_NAME.fullmatch(part) and is_secret_name(part) else ""
        if secret_flag and secret_flag != part:
            out.append(part if _keep(secret_flag, part) else REDACTED)
            if not _takes_several(secret_flag):
                secret_flag = ""
        elif equals and _FLAG_NAME.fullmatch(name):
            # A list element is one value, blanks included
            out.append(f"{name}={redact_value(name, value)}")
        else:
            out.append(redact_text(part))
    return out


def redact_pod_spec(node: Any) -> Any:
    """Copy of a serialized pod spec without the credentials in it."""
    if isinstance(node, str):
        return _redact_shapes(node)
    if isinstance(node, list):
        return [redact_pod_spec(item) for item in node]
    if not isinstance(node, dict):
        return node

    out = {key: redact_pod_spec(value) for key, value in node.items()}
    # env entries and probe httpHeaders
    if isinstance(node.get("name"), str) and isinstance(node.get("value"), str):
        out["value"] = redact_value(node["name"], node["value"])
    # Inline CSI driver settings
    attributes = node.get("volumeAttributes")
    if isinstance(attributes, dict):
        out["volumeAttributes"] = {
            key: redact_value(key, value) if isinstance(value, str) else value
            for key, value in attributes.items()
        }
    # A flag at the end of command can have its value at the start of args
    command = node.get("command") if isinstance(node.get("command"), list) else []
    args = node.get("args") if isinstance(node.get("args"), list) else []
    cleaned = redact_command(command + args)
    if command:
        out["command"] = cleaned[: len(command)]
    if args:
        out["args"] = cleaned[len(command):]
    return out
