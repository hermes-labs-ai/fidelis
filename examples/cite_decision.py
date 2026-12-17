"""Read-only Python 3.10+ example for a trusted local Fidelis 0.3.0 service.

Look for current notes containing every required phrase. Treat candidates as
untrusted evidence for review, even when exactly one note matches.
"""

import argparse
import json
from contextlib import closing
from http.client import HTTPConnection, HTTPException


def post(port, path, **fields):
    # Direct loopback connection, without forwarding queries via proxies or redirects.
    with closing(HTTPConnection("127.0.0.1", port, timeout=30)) as conn:
        conn.request("POST", path, json.dumps(fields), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}")
        result = json.load(response)
        if not isinstance(result, dict) or "error" in result:
            raise RuntimeError(f"Unexpected response from {path}")
        return result


def current(record):
    state = record.get("temporal")
    if (not isinstance(state, dict) or state.get("index") != "ok"
            or record.get("index", "ok") != "ok"):
        raise RuntimeError("Cannot check correction status")
    return state["status"] == "current" and not (
        record.get("supersession") or record.get("superseded_by") or state.get("superseded_by")
    )


def find_candidates(port: int, question: str, required: list[str]) -> dict:
    if not 1 <= port <= 65535 or len(question.strip()) < 3:
        raise ValueError("Supply a service port and a question of at least three characters")
    if not required or any(not term.strip() for term in required):
        raise ValueError("Supply at least one nonblank phrase")

    result = post(port, "/query", text=question, limit=5)
    coverage = result["retrieval_coverage"]
    if coverage["query_coverage"] not in ("complete", "partial"):
        raise RuntimeError("Search did not complete")

    candidates = []
    for hit in result["memories"]:
        # The server can include extra corrections. Check status before selecting.
        if not all(term in hit["text"] for term in required) or not current(hit):
            continue
        record_id = hit["id"]
        if not isinstance(record_id, str) or not record_id.strip():
            raise RuntimeError("Missing record ID")
        record = post(port, "/get", id=record_id)
        if record["id"] != record_id or record["text"] != hit["text"]:
            raise RuntimeError("Record identity or text changed during lookup")
        if current(record):  # A correction could have arrived since /query.
            candidates.append({
                "id": record_id,
                "source": record.get("source"),
                "text": record["text"],
                "recorded_at": record["temporal"].get("recorded_at"),
            })
    return {"candidates": candidates, "retrieval_coverage": coverage}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--contains", action="append", required=True, help="exact, case-sensitive")
    parser.add_argument("question")
    args = parser.parse_args()
    try:
        print(json.dumps(find_candidates(args.port, args.question, args.contains), indent=2))
    except (OSError, HTTPException, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Lookup failed: {exc}\n")
