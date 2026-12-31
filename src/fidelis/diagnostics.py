"""Read-only Fidelis and Ollama checks for local setup."""

from __future__ import annotations

import http.client
import importlib.util
import ipaddress
import json
import shlex
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from fidelis import __version__
from fidelis.config import load

_MAX_RESPONSE_BYTES = 1024 * 1024
_RUNTIME_PACKAGES = {
    "mem0": "mem0ai", "chromadb": "chromadb", "filelock": "filelock", "ollama": "ollama",
}


class SetupError(RuntimeError):
    """An actionable setup failure."""


class EndpointUnavailable(SetupError):
    """The endpoint could not be reached."""


def exception_causes(exc: BaseException | None):
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def temporary_failure(exc: BaseException | None) -> bool:
    """Whether a timeout, a lost connection or a server error is behind this exception.

    The same request can succeed later, so it says nothing about the note itself.
    """
    for cause in exception_causes(exc):
        status = getattr(cause, "status_code", None)
        if not isinstance(status, int):
            status = getattr(getattr(cause, "response", None), "status_code", None)
        if isinstance(status, int) and status > 0:
            if status >= 500 or status in (408, 429):
                return True
        elif isinstance(cause, (ConnectionError, TimeoutError)) or (
            type(cause).__module__.partition(".")[0] in {"httpx", "httpcore", "urllib3"}
        ):
            return True
    return False


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_json(url: str, payload: dict | None = None, *, timeout: float = 3) -> dict:
    """Call the selected endpoint directly and accept only bounded JSON objects."""
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirects())
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise SetupError(f"HTTP {exc.code}") from None
    except (OSError, ValueError):
        raise EndpointUnavailable("endpoint unavailable") from None
    except http.client.HTTPException:
        raise SetupError("invalid HTTP response") from None
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise SetupError("response exceeds the setup probe limit")
    try:
        result = json.loads(raw)
    except ValueError:
        raise SetupError("invalid JSON response") from None
    if not isinstance(result, dict):
        raise SetupError("expected a JSON object")
    return result


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _checked_ollama_url(value: str, *, require_loopback: bool) -> str:
    error = (
        "Set COGITO_OLLAMA_URL to a loopback HTTP URL."
        if require_loopback else "Set COGITO_OLLAMA_URL to an HTTP(S) URL without credentials."
    )
    if not isinstance(value, str):
        raise SetupError(error)
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise SetupError(error) from None
    if (
        parsed.scheme not in {"http", "https"} or not parsed.hostname
        or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or port == 0
        or not value.isascii() or any(ch.isspace() for ch in value)
    ):
        raise SetupError(error)
    if require_loopback and (
        parsed.scheme != "http" or not _loopback(parsed.hostname) or parsed.path not in {"", "/"}
    ):
        raise SetupError(error)
    return value.rstrip("/")


def check_ollama(value: str, model: str, *, require_loopback: bool = False) -> str:
    """Verify the exact configured model tag before attempting an embedding."""
    from fidelis.embedding_windows import _model_name

    base_url = _checked_ollama_url(value, require_loopback=require_loopback)
    try:
        data = local_json(f"{base_url}/api/tags")
    except EndpointUnavailable:
        raise SetupError(
            "Ollama is unreachable at the configured endpoint. "
            "Install or start Ollama locally with `ollama serve`, or check COGITO_OLLAMA_URL."
        ) from None
    except SetupError as exc:
        raise SetupError(
            f"The configured Ollama endpoint did not return a valid model list ({exc}). "
            "Check COGITO_OLLAMA_URL."
        ) from None
    models = data.get("models")
    if not isinstance(models, list):
        raise SetupError("The configured Ollama endpoint returned no model list. Check COGITO_OLLAMA_URL.")
    if not isinstance(model, str) or not model or any(ch.isspace() for ch in model):
        raise SetupError("Set COGITO_EMBED_MODEL to a valid Ollama model name and tag.")
    for entry in models:
        if not isinstance(entry, dict):
            continue
        name = entry.get("model") or entry.get("name")
        if not isinstance(name, str) or _model_name(name) != _model_name(model):
            continue
        digest = entry.get("digest")
        if not isinstance(digest, str) or not digest:
            raise SetupError("Ollama returned no embedding model digest. Update Ollama and pull the model again.")
        return base_url
    raise SetupError(f"Embedding model is missing. Run `ollama pull {shlex.quote(model)}` on that Ollama host.")


def check_dependencies() -> None:
    missing = [
        distribution for module, distribution in _RUNTIME_PACKAGES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise SetupError(
            f"Missing runtime dependencies ({', '.join(missing)}). "
            "Reinstall fidelis-memory in this Python environment."
        )


def format_health_count(health: dict) -> str:
    """Render the count at probe time, before a later /stats call can load the store."""
    if health.get("store_loaded") is False:
        return "unknown (store not loaded at health check)"
    count = health.get("count")
    refreshing = health.get("probe_refreshing") is True
    if type(count) is not int or count < 0:
        return "unknown (health check in progress)" if refreshing else "unknown"
    return f"{count} (cached, health check in progress)" if refreshing else str(count)


def health_problems(health: dict) -> list[str]:
    """The service's own reasons for being degraded, also from a server that sends no list."""
    problems = health.get("problems")
    if isinstance(problems, list):
        return [str(problem) for problem in problems]
    return [str(health[key]) for key in ("search_error", "dead_letter_note") if health.get(key)]


def _check_server(base_url: str, config_port: int) -> str:
    """Inspect the same loopback port used by regular client commands."""
    try:
        url = urlsplit(base_url)
        port = url.port
        if url.path or url.query or url.fragment or url.hostname != "127.0.0.1" or url.username:
            port = None
    except ValueError:
        port = None
    if not port:
        raise SetupError("Set FIDELIS_PORT or COGITO_PORT to an integer from 1 through 65535.")
    try:
        health = local_json(f"http://127.0.0.1:{port}/health")
        for _ in range(20):
            if health.get("probe_refreshing") is not True:
                break
            time.sleep(0.5)  # The answer is not final while the service is checking itself.
            health = local_json(f"http://127.0.0.1:{port}/health")
    except EndpointUnavailable:
        if type(config_port) is int and 0 < config_port <= 65535 and config_port != port:
            raise SetupError(
                f"No response on client port {port}. The selected server configuration uses {config_port}. "
                f"Set FIDELIS_PORT={config_port} for the client or confirm the running server's port."
            ) from None
        raise SetupError(
            f"No response from Fidelis on port {port}. Start `fidelis-server` or set FIDELIS_PORT "
            "to the running Fidelis service's port."
        ) from None
    except SetupError as exc:
        raise SetupError(
            f"Port {port} did not return Fidelis health ({exc}). "
            "Set FIDELIS_PORT to the Fidelis service's port."
        ) from None
    version, status, count = health.get("version"), health.get("status"), health.get("count")
    if not isinstance(version, str) or status not in ("ok", "degraded") or type(count) is not int:
        raise SetupError(f"Port {port} does not expose Fidelis health. Check FIDELIS_PORT.")
    if version != __version__:
        raise SetupError(
            f"The server on port {port} reports a different Fidelis version. "
            f"Use the {__version__} service with this client, or switch the client to the service's version."
        )
    problems = health_problems(health)
    if problems:
        raise SetupError(f"The Fidelis service on port {port} is degraded. " + " ".join(problems))
    if health.get("probe_refreshing") is True:
        return f"Fidelis {version} is checking its store on port {port}. Run doctor again shortly."
    if status == "degraded":
        raise SetupError(
            f"The Fidelis service on port {port} is degraded. Check Ollama and the server's log."
        )
    if health.get("store_loaded") is False:
        return f"Fidelis {version} is listening on port {port}. The first memory request loads its store."
    if count < 0:
        raise SetupError(f"Fidelis is listening on port {port} but the store is unavailable. Check the server's log.")
    return f"Fidelis {version} is ready on port {port}."


def doctor(base_url: str, config_path: str | None) -> int:
    config = load(config_path)
    if config_path and "_config_file" not in config:
        print("Error: The selected config is missing or invalid JSON.", file=sys.stderr)
        return 1
    failed = False
    checks = (
        (check_dependencies, "Runtime dependencies are installed."),
        (lambda: _check_server(base_url, config["port"]), None),
        (lambda: check_ollama(config["ollama_url"], config["embed_model"]), "Ollama has the embedding model."),
    )
    for check, message in checks:
        try:
            result = check()
            print(message if message is not None else result)
        except SetupError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            failed = True
    return int(failed)
