# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["fidelis-memory==0.2.0"]
# ///
"""Compare retrieved turns on the Landscape harness's synthetic conversation."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = "https://github.com/MrPeppersDev/agent-infrastructure-landscape.git"
REVISION = "a5136628dc2e47dc42bd37812a7ab77f73f0f615"
K = 3


def fetch_harness(root):
    def git(*args):
        return subprocess.check_output(
            ["git", *args],
            cwd=root,
            text=True,
            timeout=120,
            env={"PATH": os.environ["PATH"], "HOME": str(root), "GIT_TERMINAL_PROMPT": "0"},
        ).strip()

    git("init", "-q")
    git("fetch", "-q", "--depth=1", SOURCE, REVISION)
    if git("rev-parse", "FETCH_HEAD") != REVISION:
        raise RuntimeError("Unexpected benchmark revision")
    git("checkout", REVISION, "--", "bench/memory_bench")
    return root / "bench"


def retrieve(system, dataset, turns):
    """Run the shared lifecycle and reject responses outside the ingested history."""
    namespace = "replay"
    (conversation,) = dataset.conversations.values()
    rows = {}
    try:
        system.setup()
        system.reset(namespace)
        for session in conversation.sessions:
            system.ingest(namespace, session, conversation.speakers)
        system.flush(namespace)
        for question in dataset.questions:
            if question.id in rows or question.conversation_id != conversation.id:
                raise ValueError("Duplicate question or unexpected conversation")
            memories = system.retrieve(namespace, question.text, K, question.date)
            if not isinstance(memories, list) or len(memories) > K:
                raise ValueError("Invalid retrieval result")
            if any(text not in turns for text in memories):
                raise ValueError("Retrieved text outside the synthetic history")
            rows[question.id] = memories
    finally:
        system.teardown()
    return rows


def main():
    with tempfile.TemporaryDirectory(prefix="landscape-") as directory:
        root = Path(directory)
        sys.path.insert(0, str(fetch_harness(root)))
        from memory_bench.adapters.base import session_text
        from memory_bench.adapters.baselines import BM25
        from memory_bench.datasets import smoke

        from fidelis_adapter import Fidelis

        os.environ["FIDELIS_BENCH_SCRATCH"] = directory
        dataset = smoke()
        (conversation,) = dataset.conversations.values()
        turns = [text for session in conversation.sessions for text in session_text(session)]
        lexical = retrieve(BM25(), dataset, turns)
        fidelis = Fidelis()
        local = retrieve(fidelis, dataset, turns)
        if len(local) != 4 or not any(local.values()):
            raise RuntimeError("Expected four completed queries and some returned turns")
        print(
            json.dumps(
                {
                    "source_revision": REVISION,
                    "fidelis_memory": "0.2.0",
                    "embed_model": "nomic-embed-text",
                    "model_digest": fidelis.model_digest,
                    "k": K,
                    "turns": len(turns),
                    "questions": [
                        {
                            "id": q.id,
                            "question": q.text,
                            "abstention": q.abstention,
                            "bm25": lexical[q.id],
                            "fidelis": local[q.id],
                        }
                        for q in dataset.questions
                    ],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
