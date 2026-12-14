"""
cogito config — loaded from env vars or .cogito.json.

Priority: env vars > .cogito.json > defaults.
No workspace paths. No internal tooling assumptions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fidelis.budget import DEFAULT_MAX_RECORDS


_TECHNICAL_EXTRACTION_PROMPT = (
    "You are a Technical Memory Organizer for an AI agent workspace. "
    "Extract ALL factual statements from the input — technical decisions, "
    "infrastructure changes, product details, research findings, scores, dates, "
    "names, URLs, versions, and architectural choices.\n\n"
    "Types of information to extract:\n"
    "1. Infrastructure changes (services started/stopped, configs changed, versions installed)\n"
    "2. Technical decisions and their rationale\n"
    "3. Product/project details (names, versions, stars, URLs, status)\n"
    "4. Research findings and experiment results (scores, percentages, benchmarks)\n"
    "5. People, organizations, and relationships\n"
    "6. Dates, deadlines, and timelines\n"
    "7. File paths, port numbers, model names, and system specifics\n"
    "8. Security findings and audit scores\n"
    "9. Architecture patterns and design decisions\n"
    "10. Task assignments and status changes\n\n"
    "Examples:\n\n"
    "Input: We upgraded the server to Ubuntu 24.04 LTS\n"
    "Output: {\"facts\": [\"Server upgraded to Ubuntu 24.04 LTS\"]}\n\n"
    "Input: Recall@1 improved from 58% to 85% after adding the snapshot layer\n"
    "Output: {\"facts\": [\"Recall@1 improved from 58% to 85% after snapshot layer addition\"]}\n\n"
    "Input: Hi, how are you?\n"
    "Output: {\"facts\": []}\n\n"
    "Return facts as JSON with key \"facts\" and a list of strings. "
    "Extract generously — it's better to capture too much than too little. "
    "Every concrete fact matters."
)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"

_DEFAULTS: dict[str, Any] = {
    "port": 19420,
    # Storage namespace, not an authenticated identity. The server binds one
    # user_id per process (server.make_handler) and never reads one from a
    # request, so this partitions a local store — it is not an access control
    # boundary and does not make fidelis multi-user. See agents.md.
    "user_id": "agent",
    "recall_limit": 50,
    "recall_threshold": 400.0,
    "query_threshold": 250.0,
    "filter_model": "anthropic/claude-haiku-4-5",
    "filter_timeout_ms": 12000,
    # Flagship tier (optional; used by recall_hybrid when tier="flagship")
    "flagship_endpoint": "",
    "flagship_token": "",
    "flagship_model": "",
    "flagship_timeout_ms": 30000,
    # Hybrid retrieval tuning (see cogito.recall_hybrid)
    "hybrid_cosine_weight": 0.7,
    "store_path": str(Path.home() / ".cogito" / "store"),
    "max_records": DEFAULT_MAX_RECORDS,
    "collection": "cogito_memory",
    "ollama_url": DEFAULT_OLLAMA_URL,
    "llm_model": "qwen3.5:0.8b",
    "embed_model": DEFAULT_EMBED_MODEL,
    "vocab_map": {},
    "calibrate_model": "qwen3.5:0.8b",
    "custom_fact_extraction_prompt": _TECHNICAL_EXTRACTION_PROMPT,
    # Scaffold memory
    "scaffold_port": 19421,
    "scaffold_model": "qwen3.5:4b",
    "scaffold_budget": 7000,
}

_ENV_MAP = {
    "COGITO_PORT": ("port", int),
    # Every client path (cli, mcp_server, watch, augment) reads FIDELIS_PORT
    # first and falls back to COGITO_PORT. The server resolves its bind port
    # through this map, so FIDELIS_PORT has to land here too or a client and
    # its own server end up on different ports. Listed after COGITO_PORT so
    # that when both are set the FIDELIS_ name wins, matching the clients.
    "FIDELIS_PORT": ("port", int),
    "COGITO_USER_ID": ("user_id", str),
    "COGITO_FILTER_ENDPOINT": ("filter_endpoint", str),
    "COGITO_FILTER_TOKEN": ("filter_token", str),
    "COGITO_FILTER_MODEL": ("filter_model", str),
    "COGITO_FILTER_TIMEOUT_MS": ("filter_timeout_ms", int),
    # Flagship tier (see cogito.recall_hybrid)
    "COGITO_FLAGSHIP_ENDPOINT": ("flagship_endpoint", str),
    "COGITO_FLAGSHIP_TOKEN": ("flagship_token", str),
    "COGITO_FLAGSHIP_MODEL": ("flagship_model", str),
    "COGITO_FLAGSHIP_TIMEOUT_MS": ("flagship_timeout_ms", int),
    "COGITO_HYBRID_COSINE_WEIGHT": ("hybrid_cosine_weight", float),
    "COGITO_STORE_PATH": ("store_path", str),
    "FIDELIS_MAX_RECORDS": ("max_records", int),
    "COGITO_COLLECTION": ("collection", str),
    "COGITO_OLLAMA_URL": ("ollama_url", str),
    "COGITO_LLM_MODEL": ("llm_model", str),
    "COGITO_EMBED_MODEL": ("embed_model", str),
    "COGITO_RECALL_LIMIT": ("recall_limit", int),
    "COGITO_RECALL_THRESHOLD": ("recall_threshold", float),
    "COGITO_QUERY_THRESHOLD": ("query_threshold", float),
    # Also accept raw Anthropic key for direct calls (no gateway needed)
    "ANTHROPIC_API_KEY": ("anthropic_api_key", str),
    "COGITO_SCAFFOLD_MODEL": ("scaffold_model", str),
    "COGITO_SCAFFOLD_BUDGET": ("scaffold_budget", int),
    "COGITO_SCAFFOLD_PORT": ("scaffold_port", int),
}


def load(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load config. Searches for .cogito.json in cwd and home dir if not specified.
    Env vars override file values.
    """
    cfg: dict[str, Any] = dict(_DEFAULTS)

    # File
    paths_to_try: list[Path] = []
    if config_path:
        paths_to_try.append(Path(config_path))
    else:
        paths_to_try += [
            Path.cwd() / ".cogito.json",
            Path.home() / ".cogito" / "config.json",
        ]

    for p in paths_to_try:
        if p.exists():
            try:
                with open(p) as f:
                    file_cfg = json.load(f)
                cfg.update(file_cfg)
                cfg["_config_file"] = str(p)
                break
            except Exception:  # noqa: silent — best-effort config load; malformed file falls back to defaults
                pass

    # Env vars win
    for env_key, (cfg_key, cast) in _ENV_MAP.items():
        val = os.environ.get(env_key)
        if val is not None:
            try:
                cfg[cfg_key] = cast(val)
            except (ValueError, TypeError):
                if cfg_key == "max_records":
                    # Reject an invalid explicit admission limit while keeping reads available.
                    cfg[cfg_key] = val

    # Migration warning: v0.0.8 and earlier defaulted to mistral:7b which was
    # not in the README install path. v0.0.9+ defaults to qwen3.5:0.8b. Warn
    # users with a stale config so they can fix it without auto-rewriting.
    import sys as _sys
    if cfg.get("llm_model") == "mistral:7b":
        print(
            "[fidelis] WARNING: ~/.cogito/config.json pins llm_model=mistral:7b "
            "(legacy default from v0.0.8). v0.0.9+ default is qwen3.5:0.8b. "
            "If mistral:7b is not in your Ollama (`ollama list`), the LLM tier "
            "will hang. Either run `ollama pull mistral:7b` (~4GB) or update "
            "your config to llm_model=qwen3.5:0.8b.",
            file=_sys.stderr,
        )

    return cfg


def mem0_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build the mem0 Memory.from_config() dict from resolved config."""
    store_path = str(Path(cfg["store_path"]).expanduser())

    m = {
        "llm": {
            "provider": "ollama",
            "config": {
                "model": cfg["llm_model"],
                "ollama_base_url": cfg["ollama_url"],
            },
        },
        "embedder": {
            "provider": "ollama",
            "config": {
                "model": cfg["embed_model"],
                "ollama_base_url": cfg["ollama_url"],
            },
        },
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": cfg["collection"],
                "path": store_path,
            },
        },
    }

    if "custom_fact_extraction_prompt" in cfg:
        m["custom_fact_extraction_prompt"] = cfg["custom_fact_extraction_prompt"]

    return m
