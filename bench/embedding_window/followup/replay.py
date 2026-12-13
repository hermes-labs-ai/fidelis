"""Replay real Ollama and Chroma against synthetic Fidelis controls."""

import contextlib
import hashlib
import importlib.metadata
import json
import logging
import os
import pathlib
import platform
import stat
import sys
import urllib.parse
import urllib.request
from types import SimpleNamespace

MODEL_DIGEST = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"


def manifest_digest(files):
    if not files:
        raise ValueError("Candidate tree has no Python source")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def source_manifest_digest(tree):
    files = {
        str(path.relative_to(tree)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (tree / "src").rglob("*.py")
    }
    return manifest_digest(files)


def project_source(candidate, snapshot):
    source = candidate / "src"
    if not stat.S_ISDIR(source.lstat().st_mode):
        raise ValueError("Candidate src must be a regular directory")
    files = {}
    for directory, subdirectories, names, fd in os.fwalk(source, follow_symlinks=False):
        for name in subdirectories:
            mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            if not stat.S_ISDIR(mode):
                raise ValueError("Candidate source directories cannot be symlinks")
        relative = pathlib.Path(directory).relative_to(candidate)
        for name in names:
            if not name.endswith(".py"):
                continue
            mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            if not stat.S_ISREG(mode):
                raise ValueError("Candidate Python sources must be regular files")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise ValueError("Candidate Python sources must be regular files")
                data = handle.read()
            path = relative / name
            output = snapshot / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            files[str(path)] = hashlib.sha256(data).hexdigest()
    return manifest_digest(files)


def diverse_documents():
    from measure_windows import END_A, END_B, MID_A, MID_B

    colors = (
        "amber",
        "cerulean",
        "ivory",
        "scarlet",
        "ebony",
        "green",
        "lavender",
        "pearl",
    )
    objects = (
        "brackets",
        "gears",
        "jars",
        "tiles",
        "threads",
        "screws",
        "hinges",
        "flanges",
        "coils",
    )
    places = (
        "western corridor",
        "staff depot",
        "north stairwell",
        "second pantry",
        "annex",
        "dispatch shed",
        "lobby",
    )
    sentences = [
        f"Inspection {i:04d} recorded {colors[i % 8]} {objects[i % 9]} in {places[i % 7]}; "
        f"the inventory crew retired crate {(i * 137) % 1093:04d} and kept {(i * 37) % 257:03d} parcels.\n"
        for i in range(1300)
    ]
    prefix = "".join(sentences)[:150015]
    mid = prefix.find("\n", len(prefix) // 2) + 1
    return {
        "a": prefix[:mid] + MID_A + "\n" + prefix[mid:] + "\n" + END_A,
        "b": prefix[:mid] + MID_B + "\n" + prefix[mid:] + "\n" + END_B,
    }


def span_offsets(hit, canonical, fact):
    rows = []
    for span in hit.get("matched_spans", []):
        start, end = span["start"], span["end"]
        valid = (
            0 <= start < end <= len(canonical) and span["text"] == canonical[start:end]
        )
        rows.append(
            {
                "range": [start, end],
                "canonical_slice": valid,
                "contains_fact": valid and fact in span["text"],
            }
        )
    return rows


def nonoverlapping_pair(spans):
    return (
        len(spans) == 2
        and all(span["canonical_slice"] for span in spans)
        and any(span["contains_fact"] for span in spans)
        and (
            spans[0]["range"][1] <= spans[1]["range"][0]
            or spans[1]["range"][1] <= spans[0]["range"][0]
        )
    )


def run_semantic_fixture(emb, measure, root, name, docs):
    from fidelis.passage_index import configure_passage_index
    from measure_windows import END_B, QUERIES, terms
    from mem0.vector_stores.chroma import ChromaDB
    from probe import endpoint, post, result_rank

    store_path = root / name
    store = ChromaDB(collection_name=f"paraphrase-{name}", path=str(store_path))
    memory = SimpleNamespace(embedding_model=emb, vector_store=store)
    index = configure_passage_index(memory)
    if index is None:
        raise RuntimeError("Candidate did not configure a passage index")
    ids = {}
    writes = {}
    results = {}
    with endpoint(memory, store_path, temporal=True) as base:
        for tag, text in docs.items():
            response, profile = measure.measure(base, "/store", {"text": text})
            writes[tag] = {
                "status": response.get("status"),
                "characters": len(text),
                **profile,
            }
            if response.get("status") != "stored":
                return {
                    "writes": writes,
                    "queries": results,
                    "passages": index.collection.count(),
                }
            ids[tag] = response["id"]
        for tag, text in docs.items():
            point = post(base, "/get", {"id": ids[tag]})
            writes[tag]["exact_record"] = point["text"] == text
        tags = {record_id: tag for tag, record_id in ids.items()}
        for ref, (query, fact) in QUERIES.items():
            target = "b" if fact == END_B else "a"
            response, profile = measure.measure(
                base, "/query", {"text": query, "limit": 2}
            )
            hits = response["memories"]
            target_hit = next((hit for hit in hits if hit["id"] == ids[target]), {})
            spans = span_offsets(target_hit, docs[target], fact)
            results[ref] = {
                "lexical_overlap": {
                    tag: len(terms(query) & terms(text)) for tag, text in docs.items()
                },
                "ranked_scores": [[tags[hit["id"]], hit["score"]] for hit in hits],
                "target_rank": result_rank(hits, ids[target]),
                "target_spans": spans,
                "coverage": response.get("retrieval_coverage"),
                "profile": profile,
            }
    return {
        "writes": writes,
        "queries": results,
        "passages": index.collection.count(),
        "distinct_record_ids": len(set(ids.values())) == len(docs),
    }


def profile_valid(profile):
    return (
        profile["model_requests"] == profile["strict_requests"] > 0
        and not profile["model_errors"]
    )


def semantic_verdicts(results):
    repeated = results["repeated"]
    diverse = results["diverse"]
    writes = [write for group in results.values() for write in group["writes"].values()]
    queries = [
        query for group in results.values() for query in group["queries"].values()
    ]
    paraphrases = [
        query
        for group in results.values()
        for ref, query in group["queries"].items()
        if ref.endswith("paraphrase")
    ]
    diverse_middle = diverse["queries"].get("middle_paraphrase", {})
    return {
        "four_distinct_canonical_writes": len(writes) == 4
        and all(group.get("distinct_record_ids") for group in results.values())
        and all(row.get("exact_record") for row in writes),
        "semantic_and_exact_control_top_one": len(queries) == 12
        and all(query["target_rank"] == 1 for query in queries),
        "verified_fact_source_spans": len(queries) == 12
        and all(
            any(span["contains_fact"] for span in query["target_spans"])
            and all(span["canonical_slice"] for span in query["target_spans"])
            for query in queries
        ),
        "six_paraphrases_without_lexical_overlap": len(paraphrases) == 6
        and all(not any(query["lexical_overlap"].values()) for query in paraphrases),
        "diverse_middle_distinct_matches": nonoverlapping_pair(
            diverse_middle.get("target_spans", [])
        ),
        "strict_model_profiles": len(writes) == 4
        and len(queries) == 12
        and all(
            profile_valid(row)
            for row in [*writes, *(query["profile"] for query in queries)]
        ),
        "diverse_controls_exercise_more_model_inputs": sum(
            row["embedding_inputs"] for row in diverse["writes"].values()
        )
        > sum(row["embedding_inputs"] for row in repeated["writes"].values()),
    }


def mechanism_summary(emb):
    from measure_windows import evaluate

    diagnostic = evaluate(emb.client)
    return {
        "strict_distinct_inputs": diagnostic["strict_distinct_inputs"],
        "strict_reported_tokens": diagnostic["strict_reported_tokens"],
        "strategies": {
            name: {
                "record_a_window_count": group["per_record_work_estimate"]["a"][
                    "windows"
                ],
                "smallest_target_cosine_margin": min(
                    row["target_margin"] for row in group["query_diagnostics"].values()
                ),
                "complete_fact_best_spans": sum(
                    row["fact_in_target_top_span"]
                    for row in group["query_diagnostics"].values()
                ),
            }
            for name, group in diagnostic["strategies"].items()
        },
    }


def loopback_url(value):
    endpoint = urllib.parse.urlsplit(value)
    if (
        endpoint.scheme != "http"
        or endpoint.hostname != "127.0.0.1"
        or not endpoint.port
    ):
        raise ValueError("Ollama must use an explicit IPv4 loopback port")
    canonical = f"http://127.0.0.1:{endpoint.port}"
    if value != canonical:
        raise ValueError("Ollama endpoint must be a bare loopback URL")
    return canonical


def run_candidate(source, root):
    import probe
    from fidelis import degrade
    from fidelis.embedding_windows import configure_ollama_embeddings
    from measure_windows import DOCS
    from probe import (
        MODEL,
        ClientMeasurements,
        LoggedEmbedder,
        candidate_probe,
        source_digest,
    )

    if not pathlib.Path(degrade.__file__).resolve().is_relative_to(source / "src"):
        return {"acceptance": {"loaded_candidate_source": False}}
    probe.OLLAMA = loopback_url(
        os.environ.get("FIDELIS_REPRO_OLLAMA_URL", probe.OLLAMA)
    )
    emb = LoggedEmbedder()
    digest = next(
        model.digest
        for model in emb.client.list().models
        if model.model == MODEL + ":latest"
    )
    if digest != MODEL_DIGEST:
        return {
            "acceptance": {"expected_embedding_model": False},
            "model_digest": digest,
        }
    with urllib.request.urlopen(probe.OLLAMA + "/api/version", timeout=3) as response:
        ollama_version = json.load(response)["version"]
    primary_root = root / "primary"
    primary_root.mkdir()
    primary = candidate_probe(LoggedEmbedder(), primary_root)
    measure = ClientMeasurements(emb.client)
    configure_ollama_embeddings(emb)
    results = {
        name: run_semantic_fixture(emb, measure, root, name, docs)
        for name, docs in (("repeated", DOCS), ("diverse", diverse_documents()))
    }
    return {
        "acceptance": {
            "expected_embedding_model": True,
            "loaded_candidate_source": True,
            **primary["acceptance"],
            **semantic_verdicts(results),
        },
        "ollama": ollama_version,
        "ollama_url": probe.OLLAMA,
        "model": MODEL,
        "model_digest": digest,
        "loaded_fidelis_source_digest": source_digest(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("mem0ai", "ollama", "chromadb", "bm25s")
        },
        "primary": primary,
        "semantic": results,
        "window_mechanism": mechanism_summary(emb),
    }


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise SystemExit("Start the replay through run.sh")
    logging.disable(logging.CRITICAL)
    candidate, source, root = map(pathlib.Path, sys.argv[1:4])
    expected = sys.argv[4]
    kit = pathlib.Path(__file__).resolve().parent
    try:
        observed = project_source(candidate, source)
    except (OSError, ValueError) as exc:
        observed = None
        result = {"source_projection_error": type(exc).__name__}
    else:
        result = {}
    if observed != expected:
        result["acceptance"] = {"expected_candidate_source": False}
    else:
        # Activate the selected interpreter's installed dependencies before
        # giving imports access to the content-addressed source projection.
        import site

        site.main()
        sys.path[:0] = [str(kit.parent), str(source / "src")]
        with contextlib.redirect_stdout(sys.stderr):
            result = run_candidate(source.resolve(), root)
        result["acceptance"]["expected_candidate_source"] = (
            source_manifest_digest(source) == observed
        )
    result["source_manifest_sha256"] = observed
    result["expected_source_manifest_sha256"] = expected
    result["harness_sha256"] = {
        str(path.relative_to(kit.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            kit / "replay.py",
            kit / "run.sh",
            kit.parent / "probe.py",
            kit.parent / "measure_windows.py",
        )
    }
    result["python"] = platform.python_version()
    print(json.dumps(result, indent=2, sort_keys=True))
    if not all(result["acceptance"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
