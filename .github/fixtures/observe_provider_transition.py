"""Read-only observers around the installed Fidelis candidate in synthetic CI."""

import hashlib
import json
import sys
from contextvars import ContextVar
from pathlib import Path


def observe(journal):
    from fidelis.passage_index import PassageIndex
    from fidelis.server import main

    active_query = ContextVar("provider_fixture_active_query", default=None)

    def record(index, phase, **data):
        query = active_query.get()
        if query is None or query == "health canary":
            return
        event = {"phase": phase, "provider": index.windows.model_digest, "query": query, **data}
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")

    original_query = PassageIndex._query
    original_canonical = PassageIndex._exact_canonical
    original_passages = PassageIndex._exact_passages
    original_search = PassageIndex.search

    def query(index, collection, vectors, user_id, fetch, *, passages):
        for batch in original_query(index, collection, vectors, user_id, fetch, passages=passages):
            ids = batch["ids"]
            if passages:
                ids = [[row["parent_id"] for row in group] for group in batch["metadatas"]]
            record(index, "passage_ann" if passages else "canonical_ann",
                   collection=collection.name, ids=sorted({key for group in ids for key in group}))
            yield batch

    def exact_canonical(index, vectors, user_id):
        result = original_canonical(index, vectors, user_id)
        record(index, "canonical_exact", collection=index.vector_store.collection.name,
               ids=None if result is None else sorted(result))
        return result

    def exact_passages(index, vectors, user_id):
        result = original_passages(index, vectors, user_id)
        record(index, "passage_exact", collection=index.collection.name,
               ids=None if result is None else sorted({row["parent_id"] for _, row in result}))
        return result

    def search(index, *args, **kwargs):
        request = active_query.set(kwargs.get("query"))
        try:
            result = original_search(index, *args, **kwargs)
            record(index, "ranked", hits=[
                {"id": hit.id, "score_source": hit.score_source} for hit in result.hits
            ])
            return result
        finally:
            active_query.reset(request)

    PassageIndex._query = query
    PassageIndex._exact_canonical = exact_canonical
    PassageIndex._exact_passages = exact_passages
    PassageIndex.search = search
    main()


def snapshot(store):
    import chromadb
    import numpy as np

    from fidelis.chroma_offline import offline_settings

    client = chromadb.PersistentClient(path=str(store), settings=offline_settings())
    try:
        collection = client.get_collection("cogito_memory", embedding_function=None)
        result = collection.get(include=["documents", "metadatas", "embeddings"])
        canonical = {}
        for record_id, document, metadata, vector in zip(
            result["ids"], result["documents"], result["metadatas"], result["embeddings"],
            strict=True,
        ):
            vector = np.asarray(vector, dtype="<f4")
            canonical[record_id] = {
                "document": document,
                "metadata": metadata,
                "embedding_dimension": len(vector),
                "embedding_f32le_sha256": hashlib.sha256(vector.tobytes()).hexdigest(),
            }
        print(json.dumps({"collection_id": str(collection.id), "records": canonical},
                         sort_keys=True, allow_nan=False))
    finally:
        client.close()


if __name__ == "__main__":
    action, target = sys.argv[1:3]
    if action == "snapshot":
        snapshot(Path(target))
    elif action == "serve":
        sys.argv[1:3] = []
        observe(Path(target))
    else:
        raise SystemExit(f"Unknown observer action: {action}")
