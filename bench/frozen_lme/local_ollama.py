"""Verify the content-addressed models used by the local memory adapters."""

import json
import re
from http.client import HTTPConnection
from urllib.parse import urlsplit


def verify_ollama(config: dict, *, require_llm: bool = True) -> str:
    url = config["ollama_url"]
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not parsed.port:
        raise ValueError("Ollama must use an explicit IPv4 loopback HTTP port")
    if url != f"http://127.0.0.1:{parsed.port}":
        raise ValueError("Ollama URL cannot include credentials, a path, or parameters")

    connection = HTTPConnection("127.0.0.1", parsed.port, timeout=5)
    try:
        connection.request("GET", "/api/tags")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(
                f"Unexpected response from Ollama /api/tags (HTTP {response.status})"
            )
        tags = {model["name"]: model["digest"] for model in json.load(response)["models"]}
    finally:
        connection.close()

    for kind in ("llm", "embedding") if require_llm else ("embedding",):
        name = config[f"{kind}_model"]
        digest = config[f"{kind}_digest"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{kind}_digest must be the full Ollama model digest")
        if tags.get(name) != digest:
            raise RuntimeError(f"Installed Ollama model {name!r} does not match the frozen digest")
    if type(config["embedding_dimensions"]) is not int or config["embedding_dimensions"] <= 0:
        raise ValueError("embedding_dimensions must be a positive integer")
    return url
