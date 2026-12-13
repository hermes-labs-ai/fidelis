"""Probe Fidelis long-record admission with synthetic data and local Ollama."""

import contextlib
import hashlib
import importlib.metadata
import json
import logging
import math
import pathlib
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

from mem0.configs.embeddings.base import BaseEmbedderConfig
from mem0.embeddings.ollama import OllamaEmbedding
from mem0.vector_stores.chroma import ChromaDB
from ollama import ResponseError

from fidelis import degrade
from fidelis.server import make_handler

MODEL = "nomic-embed-text"
OLLAMA = "http://127.0.0.1:11434"
USER = "synthetic-repro-only"
PREFIX = "The ledger lists ordinary blue cabinets and the daily shelf inspections. " * 2055
TAIL_A = "\nIn this fixture, puzzlebrasscompass unlocks the emergency iris valve."
TAIL_B = "\nIn this fixture, meadowwindmill counts the alpine glacier postcards."
QUERY = "puzzlebrasscompass"


class LoggedStore(ChromaDB):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.searches = []

    def search(self, query, vectors, top_k=5, filters=None):
        result = super().search(query, vectors, top_k=top_k, filters=filters)
        self.searches.append((top_k, [r.id for r in result]))
        return result


class LoggedEmbedder(OllamaEmbedding):
    def __init__(self):
        self.events = []
        super().__init__(BaseEmbedderConfig(model=MODEL, ollama_base_url=OLLAMA))

    def _ensure_model_exists(self):
        expected = self._normalize_model_name(MODEL)
        models = self.client.list().models
        if not any(model.model == expected for model in models):
            raise RuntimeError(f"Ollama must already have {expected} installed")

    def embed(self, text, memory_action=None):
        entry = {"chars": len(text), "memory_action": memory_action}
        self.events.append(entry)
        started = time.perf_counter()
        try:
            return super().embed(text, memory_action=memory_action)
        except ResponseError as exc:
            entry["status"] = exc.status_code
            raise
        finally:
            entry["ms"] = round((time.perf_counter() - started) * 1000, 2)


def post(base, path, payload):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.load(resp)


@contextlib.contextmanager
def endpoint(memory, store_path, *, temporal=False):
    cfg = {"user_id": USER, "ollama_url": OLLAMA, "recall_limit": 50, "store_path": str(store_path)}
    if temporal:
        degrade.configure_temporal(store_path, cfg)
    handler = make_handler(memory, cfg)

    class QuietHandler(handler):
        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()
            if temporal:
                degrade.configure_temporal(None)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def model_probe(emb):
    strict = {}
    vectors = {}
    token_counts = {}
    for name, text in (
        ("short_a", TAIL_A),
        ("short_b", TAIL_B),
        ("long_a", PREFIX + TAIL_A),
        ("long_b", PREFIX + TAIL_B),
    ):
        response = emb.client.embed(model=MODEL, input=text)
        vectors[name] = response.embeddings[0]
        token_counts[name] = response.prompt_eval_count
        if name.startswith("long"):
            try:
                emb.client.embed(model=MODEL, input=text, truncate=False)
            except ResponseError as exc:
                strict[name] = {"status": exc.status_code, "error": exc.error}
            else:
                strict[name] = {"status": 200}
    query_vector = emb.embed(QUERY, memory_action="search")
    result = {
        "dimensions": len(query_vector),
        "long_chars": [len(PREFIX + TAIL_A), len(PREFIX + TAIL_B)],
        "vectors_identical_long": vectors["long_a"] == vectors["long_b"],
        "vectors_identical_short": vectors["short_a"] == vectors["short_b"],
        "prompt_eval_count": token_counts,
        "strict": strict,
        "query_cosine": {
            name: round(cosine(query_vector, vector), 6) for name, vector in vectors.items()
        },
    }
    assert result["vectors_identical_long"] and not result["vectors_identical_short"], result
    assert all(case["status"] == 400 for case in strict.values()), result
    return result


def seed_competitors(emb, store):
    competitor_text = QUERY + " reminder fixture"
    competitors = [f"nearby-{n:02d}" for n in range(24)]
    competitor_vector = emb.embed(competitor_text)
    store.insert(
        ids=competitors,
        vectors=[competitor_vector] * len(competitors),
        payloads=[{"user_id": USER, "data": competitor_text} for _ in competitors],
    )


def seed_temporal(emb, temporal_store):
    from fidelis.temporal import build_temporal_fields

    early_text = "Puzzlebrasscompass identifies the emergency iris valve in the early design."
    early_vector = emb.embed(early_text)
    late_texts = [f"{QUERY} test {n:02d}" for n in range(45)]
    late_vectors = emb.embed_batch(late_texts)
    ids = ["older-evidence"] + [f"late-{n:02d}" for n in range(45)]
    early_payload = {
        "data": early_text,
        "user_id": USER,
        **build_temporal_fields(early_text, now="2020-01-01T00:00:00Z"),
    }
    late_payloads = [
        {
            "data": text,
            "user_id": USER,
            **build_temporal_fields(text, now="2022-01-01T00:00:00Z"),
        }
        for text in late_texts
    ]
    temporal_store.insert([early_vector], [early_payload], ids[:1])
    temporal_store.insert(late_vectors, late_payloads, ids[1:])


def recent_source_probe(emb, root):
    from fidelis.recall_b import _pool_search

    store_path = root / "chroma"
    store = ChromaDB(collection_name="synthetic-embedding-window", path=str(store_path))
    memory = SimpleNamespace(embedding_model=emb, vector_store=store)
    with endpoint(memory, store_path, temporal=True) as base:
        start = len(emb.events)
        a = post(base, "/store", {"text": PREFIX + TAIL_A})
        b = post(base, "/store", {"text": PREFIX + TAIL_B})
        store_events = emb.events[start:]
        assert a.get("status") == b.get("status") == "stored", (list(a), list(b))
        a_id, b_id = a["id"], b["id"]
        vector_rows = store.collection.get(ids=[a_id, b_id], include=["embeddings"])
        indexed_vectors_identical = (
            (vector_rows["embeddings"][0] == vector_rows["embeddings"][1]).all().item()
        )
        by_id = post(base, "/get", {"id": a_id})
        exact_round_trip = by_id["text"] == PREFIX + TAIL_A
        short_control = post(base, "/store", {"text": TAIL_A})["id"]
        query_vector = emb.embed(QUERY, memory_action="search")
        seed_competitors(emb, store)
        dense = store.search(
            query=QUERY, vectors=[query_vector], top_k=40, filters={"user_id": USER}
        )
        dense_rank = {r.id: n for n, r in enumerate(dense, 1)}
        default = post(base, "/query", {"text": QUERY, "limit": 5})["memories"]
        deep = post(base, "/query", {"text": QUERY, "limit": 40})["memories"]
        hybrid = post(base, "/recall_hybrid", {"text": QUERY, "limit": 40, "top_k": 40})
        dense_admitted = _pool_search(memory, QUERY, USER, 20)["results"]
        long_query_prefix = "Ordinary cabinets and daily shelf inspections. " * 450
        long_queries = [long_query_prefix + TAIL_A, long_query_prefix + TAIL_B]
        long_start = len(emb.events)
        long_results = [
            post(base, "/query", {"text": query, "limit": 5})["memories"] for query in long_queries
        ]
        long_query_events = emb.events[long_start:]
        long_rankings = [
            [(hit.get("id"), hit.get("score")) for hit in hits] for hits in long_results
        ]
        evidence = {
            "id_round_trip_exact": exact_round_trip,
            "id_round_trip_chars": len(by_id["text"]),
            "stored_vector_rows_for_two_records": len(vector_rows["ids"]),
            "stored_vectors_identical": indexed_vectors_identical,
            "actual_store_model_events": store_events,
            "dense_rank": {
                "long_a": dense_rank[a_id],
                "long_b": dense_rank[b_id],
                "short_a": dense_rank[short_control],
            },
            "default_result_count": len(default),
            "default_finds_long": any(hit.get("id") == a_id for hit in default),
            "default_finds_short_control": any(hit.get("id") == short_control for hit in default),
            "deep_finds_long": any(hit.get("id") == a_id for hit in deep),
            "dense_admits_long_at_hybrid_cap_20": any(
                hit.get("id") == a_id for hit in dense_admitted
            ),
            "hybrid_method": hybrid["method"],
            "hybrid_result_count": len(hybrid["memories"]),
            "hybrid_finds_long_at_limit_40": any(
                hit.get("id") == a_id for hit in hybrid["memories"]
            ),
            "long_query_chars": [len(query) for query in long_queries],
            "long_query_rankings_identical": long_rankings[0] == long_rankings[1],
            "long_query_model_events": long_query_events,
        }
        assert (
            exact_round_trip
            and indexed_vectors_identical
            and evidence["long_query_rankings_identical"]
        ), evidence
        assert not evidence["default_finds_long"] and evidence["deep_finds_long"], evidence
        assert (
            not evidence["dense_admits_long_at_hybrid_cap_20"]
            and not evidence["hybrid_finds_long_at_limit_40"]
        ), evidence

    temporal_path = root / "temporal-chroma"
    temporal_store = LoggedStore(collection_name="synthetic-as-of-window", path=str(temporal_path))
    temporal_memory = SimpleNamespace(embedding_model=emb, vector_store=temporal_store)
    seed_temporal(emb, temporal_store)
    with endpoint(temporal_memory, temporal_path, temporal=True) as base:
        as_of = "2021-01-01T00:00:00Z"
        one = post(base, "/query", {"text": QUERY, "limit": 1, "as_of": as_of})["memories"]
        limit_one_cap, limit_one_raw_ids = temporal_store.searches[-1]
        two = post(base, "/query", {"text": QUERY, "limit": 2, "as_of": as_of})["memories"]
        limit_two_cap, limit_two_raw_ids = temporal_store.searches[-1]
        temporal_hybrid = post(
            base,
            "/recall_hybrid",
            {"text": QUERY, "limit": 50, "top_k": 2, "as_of": as_of},
        )
        older_rank = (
            limit_two_raw_ids.index("older-evidence") + 1
            if "older-evidence" in limit_two_raw_ids
            else None
        )
        result = {
            "as_of": as_of,
            "dense_rank_of_visible_record": older_rank,
            "requested_limit_1_dense_cap": limit_one_cap,
            "requested_limit_1_ids": [hit["id"] for hit in one],
            "requested_limit_1_admitted_older": "older-evidence" in limit_one_raw_ids,
            "requested_limit_2_dense_cap": limit_two_cap,
            "requested_limit_2_ids": [hit["id"] for hit in two],
            "requested_limit_2_admitted_older": "older-evidence" in limit_two_raw_ids,
            "hybrid_method": temporal_hybrid["method"],
            "hybrid_ids": [hit["id"] for hit in temporal_hybrid["memories"]],
        }
        assert (
            not one
            and [hit["id"] for hit in two] == ["older-evidence"]
            and not result["hybrid_ids"]
        ), result
    return {"store_and_retrieval": evidence, "as_of_starvation": result}


def release_source_probe(emb, root):
    store = ChromaDB(collection_name="synthetic-release-window", path=str(root / "release-chroma"))
    memory = SimpleNamespace(embedding_model=emb, vector_store=store)
    with endpoint(memory, root) as base:
        start = len(emb.events)
        a = post(base, "/store", {"text": PREFIX + TAIL_A})
        store_events = emb.events[start:]
        b = post(base, "/store", {"text": PREFIX + TAIL_B})
        assert a.get("status") == b.get("status") == "stored", (list(a), list(b))
        records = store.collection.get(ids=[a["id"], b["id"]], include=["embeddings", "metadatas"])
        text_by_id = dict(zip(records["ids"], (row["data"] for row in records["metadatas"])))
        exact_round_trip = text_by_id == {
            a["id"]: PREFIX + TAIL_A,
            b["id"]: PREFIX + TAIL_B,
        }
        indexed_vectors_identical = (
            (records["embeddings"][0] == records["embeddings"][1]).all().item()
        )
        assert exact_round_trip and indexed_vectors_identical, (
            exact_round_trip,
            indexed_vectors_identical,
        )
        return {
            "direct_payload_round_trip_exact": exact_round_trip,
            "stored_vectors_identical": indexed_vectors_identical,
            "stored_vector_rows_for_two_records": len(records["ids"]),
            "actual_store_model_events_first_record": store_events,
        }


class ClientMeasurements:
    """Count the real vector requests made by the configured client."""

    def __init__(self, client):
        self.original_embed = client.embed
        self.events = []
        client.embed = self.embed

    def embed(self, *args, **kwargs):
        inputs = kwargs.get("input")
        texts = inputs if isinstance(inputs, list) else [inputs]
        if texts == ["health canary"]:
            return self.original_embed(*args, **kwargs)
        event = {
            "inputs": len(texts),
            "chars": sum(len(text) for text in texts),
            "strict": kwargs.get("truncate") is False,
        }
        self.events.append(event)
        try:
            result = self.original_embed(*args, **kwargs)
            event["status"] = 200
            event["tokens"] = result.get("prompt_eval_count")
            return result
        except ResponseError as exc:
            event["status"] = exc.status_code
            raise

    def measure(self, base, path, payload):
        start = len(self.events)
        began = time.perf_counter()
        response = post(base, path, payload)
        events = self.events[start:]
        return response, {
            "wall_ms": round((time.perf_counter() - began) * 1000, 2),
            "model_requests": len(events),
            "strict_requests": sum(event["strict"] for event in events),
            "embedding_inputs": sum(event["inputs"] for event in events),
            "input_chars": sum(event["chars"] for event in events),
            "prompt_tokens": sum(event.get("tokens") or 0 for event in events),
            "model_errors": [event["status"] for event in events if event.get("status") != 200],
        }


def result_rank(results, record_id):
    return next((rank for rank, hit in enumerate(results, 1) if hit.get("id") == record_id), None)


def matching_span(result, record_id, expected, canonical):
    matching = next((hit for hit in result if hit.get("id") == record_id), {})
    return any(
        0 <= span["start"] < span["end"] <= len(canonical)
        and expected in span["text"]
        and span["text"] == canonical[span["start"] : span["end"]]
        for span in matching.get("matched_spans", [])
    )


def candidate_probe(emb, root):
    from fidelis.embedding_windows import configure_ollama_embeddings
    from fidelis.passage_index import configure_passage_index

    measure = ClientMeasurements(emb.client)
    configure_ollama_embeddings(emb)
    store_path = root / "chroma"
    store = ChromaDB(collection_name="synthetic-embedding-window", path=str(store_path))
    memory = SimpleNamespace(embedding_model=emb, vector_store=store)
    index = configure_passage_index(memory)
    write_profiles = {}
    candidates = {}
    assert index is not None
    with endpoint(memory, store_path, temporal=True) as base:
        for tag, tail in (("a", TAIL_A), ("b", TAIL_B)):
            text = PREFIX + tail
            written, cost = measure.measure(base, "/store", {"text": text})
            write_profiles[tag] = cost
            if written.get("status") != "stored":
                return {
                    "acceptance": {"stored_canonical_records": False},
                    "write_status": written.get("status"),
                    "embedding_request_profiles": {"writes": write_profiles},
                }
            record_id = written["id"]
            point, _ = measure.measure(base, "/get", {"id": record_id})
            canonical = memory.vector_store.get(record_id).payload
            count = index.window_count(record_id, canonical)
            candidates[tag] = {
                "id": record_id,
                "verbatim": point["text"] == text,
                "chars": len(text),
                "windows": count,
            }
        physical_passages = index.collection.count()
        queries = {
            "a": "puzzlebrasscompass unlocks the emergency iris valve",
            "b": "meadowwindmill counts the alpine glacier postcards",
        }
        short = {}
        long = {}
        profiles = {}
        query_prefix = ("Ordinary copper hinges clasp the yellow storeroom. " * 78 + "\n") * 5
        for tag, query in queries.items():
            record = candidates[tag]
            hits, profiles[f"short_{tag}"] = measure.measure(
                base, "/query", {"text": query, "limit": 5}
            )
            short[tag] = {
                "rank": result_rank(hits["memories"], record["id"]),
                "matched_suffix": matching_span(
                    hits["memories"],
                    record["id"],
                    query,
                    PREFIX + (TAIL_A if tag == "a" else TAIL_B),
                ),
            }
            long_query = query_prefix + query
            hits, profiles[f"long_{tag}"] = measure.measure(
                base, "/query", {"text": long_query, "limit": 5}
            )
            long[tag] = {
                "chars": len(long_query),
                "rank": result_rank(hits["memories"], record["id"]),
                "matched_suffix": matching_span(
                    hits["memories"],
                    record["id"],
                    query,
                    PREFIX + (TAIL_A if tag == "a" else TAIL_B),
                ),
            }
        seed_competitors(emb, store)
        full_query, profiles["query_tail_under_contention"] = measure.measure(
            base, "/query", {"text": queries["a"], "limit": 5}
        )
        post(base, "/store", {"text": TAIL_A})
        duplicate_fact, profiles["query_with_duplicate_fact"] = measure.measure(
            base, "/query", {"text": queries["a"], "limit": 5}
        )
        same_query, profiles["query_same_fixture"] = measure.measure(
            base, "/query", {"text": QUERY, "limit": 5}
        )
        same_hybrid, profiles["hybrid_same_fixture"] = measure.measure(
            base, "/recall_hybrid", {"text": QUERY, "limit": 40, "top_k": 40}
        )
        contention = {
            "full_query_rank": result_rank(full_query["memories"], candidates["a"]["id"]),
            "full_query_matched_suffix": matching_span(
                full_query["memories"], candidates["a"]["id"], queries["a"], PREFIX + TAIL_A
            ),
            "duplicate_fact_query_rank": result_rank(
                duplicate_fact["memories"], candidates["a"]["id"]
            ),
            "duplicate_fact_matched_suffix": matching_span(
                duplicate_fact["memories"], candidates["a"]["id"], queries["a"], PREFIX + TAIL_A
            ),
            "query_rank": result_rank(same_query["memories"], candidates["a"]["id"]),
            "hybrid_rank": result_rank(same_hybrid["memories"], candidates["a"]["id"]),
        }
        hybrid, profiles["hybrid_tail"] = measure.measure(
            base, "/recall_hybrid", {"text": queries["a"], "limit": 40, "top_k": 40}
        )
        hybrid_rank = result_rank(hybrid["memories"], candidates["a"]["id"])

    temporal_path = root / "temporal-chroma"
    temporal_store = ChromaDB(collection_name="synthetic-as-of-window", path=str(temporal_path))
    temporal_memory = SimpleNamespace(embedding_model=emb, vector_store=temporal_store)
    configure_passage_index(temporal_memory)
    seed_temporal(emb, temporal_store)
    as_of = "2021-01-01T00:00:00Z"
    with endpoint(temporal_memory, temporal_path, temporal=True) as base:
        current, profiles["as_of_query"] = measure.measure(
            base, "/query", {"text": QUERY, "limit": 1, "as_of": as_of}
        )
        hybrid, profiles["as_of_hybrid"] = measure.measure(
            base, "/recall_hybrid", {"text": QUERY, "limit": 50, "top_k": 2, "as_of": as_of}
        )
    temporal = {
        "query_rank": result_rank(current["memories"], "older-evidence"),
        "hybrid_rank": result_rank(hybrid["memories"], "older-evidence"),
        "query_returned": len(current["memories"]),
        "hybrid_returned": len(hybrid["memories"]),
    }
    for record in candidates.values():
        del record["id"]
    acceptance = {
        "stored_canonical_records": all(record["verbatim"] for record in candidates.values()),
        "short_suffix_reciprocal_top_one": all(
            row["rank"] == 1 and row["matched_suffix"] for row in short.values()
        ),
        "long_suffix_reciprocal_top_one": all(
            row["rank"] == 1 and row["matched_suffix"] for row in long.values()
        ),
        "distinctive_crowded_query_top_one": (
            contention["full_query_rank"] == 1 and contention["full_query_matched_suffix"]
        ),
        "distinctive_duplicate_fact_query_top_two": (
            contention["duplicate_fact_query_rank"] in (1, 2)
            and contention["duplicate_fact_matched_suffix"]
        ),
        "distinctive_hybrid_query_top_two": hybrid_rank in (1, 2),
        "earlier_eligible_record_top_one": temporal["query_rank"] == temporal["hybrid_rank"] == 1,
        "strict_writes_without_model_errors": all(
            cost["model_requests"] > 0 and cost["strict_requests"] == cost["model_requests"]
            for cost in write_profiles.values()
        )
        and not any(
            cost["model_errors"] for cost in [*write_profiles.values(), *profiles.values()]
        ),
    }
    return {
        "acceptance": acceptance,
        "canonical": candidates,
        "physical_passages": physical_passages,
        "short_suffix_query": short,
        "long_suffix_query": long,
        "hybrid_tail_rank": hybrid_rank,
        "same_fixture_contention": contention,
        "as_of": temporal,
        "embedding_request_profiles": {"writes": write_profiles, "queries": profiles},
    }


def source_digest():
    source = pathlib.Path(degrade.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    logging.disable(logging.CRITICAL)
    mode, root, revision = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
    emb = LoggedEmbedder()
    with urllib.request.urlopen(OLLAMA + "/api/version", timeout=3) as resp:
        ollama_version = json.load(resp)["version"]
    digest = next(
        model.digest for model in emb.client.list().models if model.model == MODEL + ":latest"
    )
    output = {
        "mode": mode,
        "revision": revision,
        "source_sha256": source_digest(),
        "ollama": ollama_version,
        "model": MODEL,
        "digest": digest,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("mem0ai", "ollama", "chromadb", "bm25s")
        },
    }
    with contextlib.redirect_stdout(sys.stderr):
        if mode == "base":
            output["loopback_model"] = model_probe(emb)
            output.update(recent_source_probe(emb, root))
        elif mode == "release":
            output.update(release_source_probe(emb, root))
        elif mode == "candidate":
            output.update(candidate_probe(emb, root))
        else:
            raise ValueError(mode)
    if source_digest() != output["source_sha256"]:
        raise RuntimeError("Fidelis source changed during the probe")
    print(json.dumps(output, indent=2, sort_keys=True))
    if mode == "candidate" and not all(output["acceptance"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
