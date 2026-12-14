"""Store and retrieve one synthetic note in a disposable Fidelis service."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TextIO

from fidelis.diagnostics import SetupError, check_dependencies, check_ollama, local_json

_NOTE = (
    "Atlas billing migration:\n"
    "Duplicate charges appeared in staging. Rolled back.\n"
    "Do not retry until the idempotency fix is verified."
)
_QUERY = "What must happen before we retry the Atlas billing migration?"
_LISTENER = re.compile(r"\[fidelis\] Listening on 127\.0\.0\.1:([0-9]+)\n")
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _listener(process: subprocess.Popen, log: TextIO) -> str:
    deadline = time.monotonic() + 60
    while process.poll() is None and time.monotonic() < deadline:
        position = log.tell()
        line = log.readline()
        if not line.endswith("\n"):
            log.seek(position)
            time.sleep(0.05)
            continue
        if match := _LISTENER.fullmatch(line):
            return f"http://127.0.0.1:{match[1]}"
    raise SetupError("The temporary Fidelis server did not start. Run `fidelis doctor` to check the setup.")


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _serve_demo() -> None:
    from fidelis.server import main

    def stop_on_closed_pipe() -> None:
        sys.stdin.buffer.read(1)
        os.kill(os.getpid(), signal.SIGTERM)

    # Only the trial parent owns the pipe's write end. If it exits, stop
    # the listener even when the parent's cleanup handler could not run.
    threading.Thread(target=stop_on_closed_pipe, daemon=True).start()
    main()


def run_demo(ollama_url: str, model: str) -> str:
    check_dependencies()
    ollama_url = check_ollama(ollama_url, model, require_loopback=True)
    with tempfile.TemporaryDirectory(prefix="fidelis-demo-") as temporary:
        scratch = Path(temporary).resolve()
        config = scratch / "config.json"
        config.write_text(json.dumps({
            "store_path": str(scratch / "store"),
            "user_id": "fidelis-demo",
            "ollama_url": ollama_url,
            "embed_model": model,
        }))
        # Keep subprocess state private. The worker sees no inherited
        # Fidelis overrides, provider tokens, or user configuration.
        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "PYTHONPATH": str(_PACKAGE_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(scratch),
            "TMPDIR": str(scratch),
            "MEM0_DIR": str(scratch / "mem0"),
            "XDG_CACHE_HOME": str(scratch / "cache"),
            "FIDELIS_QUEUE_DIR": str(scratch / "queue"),
            "MEM0_TELEMETRY": "false",
            "CHROMA_TELEMETRY_DISABLED": "True",
            "PYDANTIC_DISABLE_PLUGINS": "__all__",
            "ANONYMIZED_TELEMETRY": "false",
            "FIDELIS_RETRIEVAL_TELEMETRY": "0",
        }
        log_path = scratch / "server.log"
        with log_path.open("wb") as output, log_path.open("r", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    sys.executable, "-c", "from fidelis.demo import _serve_demo; _serve_demo()",
                    "--host", "127.0.0.1", "--port", "0", "--config", str(config),
                ],
                cwd=scratch, env=env, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
            )
            try:
                base_url = _listener(process, log)
                write = local_json(f"{base_url}/store", {"text": _NOTE}, timeout=30)
                record_id = write.get("id")
                if write.get("status") != "stored" or not isinstance(record_id, str) or not record_id:
                    raise SetupError("The temporary service did not confirm that it stored the sample note.")
                result = local_json(f"{base_url}/query", {"text": _QUERY, "limit": 1}, timeout=30)
                memories = result.get("memories")
                if (
                    not isinstance(memories, list) or len(memories) != 1
                    or not isinstance(memories[0], dict)
                    or memories[0].get("id") != record_id or memories[0].get("text") != _NOTE
                ):
                    raise SetupError("Recall did not return the sample note verbatim with its recorded ID.")
            finally:
                if process.stdin is not None:
                    process.stdin.close()
                _stop(process)
    return _NOTE


def cmd_demo(args) -> int:
    try:
        text = run_demo(args.ollama_url, args.model)
    except (SetupError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("Stored and recalled the exact sample note in a temporary Fidelis store.\n")
    print(text)
    return 0
