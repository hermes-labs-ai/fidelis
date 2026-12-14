"""Isolated synthetic mechanism check with only local nomic embeddings."""

import json
import math
import re
import time

from ollama import Client

MODEL = "nomic-embed-text"
FILLER = "The ledger lists ordinary blue cabinets and the daily shelf inspections. "
MID_A = "The copper dovetail relay postpones irrigation for nine seconds."
MID_B = "The cobalt flywheel counts seven return pulses for the furnace."
END_A = "In this fixture, puzzlebrasscompass unlocks the emergency iris valve."
END_B = "In this fixture, meadowwindmill counts the alpine glacier postcards."
DOCS = {
    "a": FILLER * 1020 + "\n" + MID_A + "\n" + FILLER * 1035 + "\n" + END_A,
    "b": FILLER * 1020 + "\n" + MID_B + "\n" + FILLER * 1035 + "\n" + END_B,
}
QUERIES = {
    "middle_exact": (
        "copper dovetail relay postpones irrigation for nine seconds",
        MID_A,
    ),
    "middle_paraphrase": ("Which switch delays watering, and by how long?", MID_A),
    "end_exact": ("puzzlebrasscompass unlocks the emergency iris valve", END_A),
    "end_paraphrase": ("What mechanical key opens the safety shutoff?", END_A),
    "end_b_exact": ("meadowwindmill counts the alpine glacier postcards", END_B),
    "end_b_paraphrase": (
        "What device tallies the cards from the snowy mountain?",
        END_B,
    ),
}


def cut(text, start, end, priority):
    lower = start + 3 * (end - start) // 4
    for delimiter in priority:
        index = text.rfind(delimiter, lower, end)
        if index >= 0:
            return index + len(delimiter)
    return end


def windows(text, size, overlap, priority):
    start = 0
    while start + size < len(text):
        end = cut(text, start, start + size, priority)
        yield start, end
        start = end - overlap
    yield start, len(text)


def line_anchors(text):
    for match in re.finditer(r"(?m)^[^\n]{20,512}$", text):
        yield match.span()


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.hypot(*a) / math.hypot(*b)


def terms(text):
    return set(re.findall(r"[a-z]{3,}", text.lower())) - {
        "and",
        "the",
        "for",
        "how",
        "which",
        "what",
        "from",
        "fixture",
    }


def lexical_counts(query):
    return {key: len(terms(query) & terms(text)) for key, text in DOCS.items()}


def evaluate(client):
    normal_priority = ("\n\n", "\n", " ")
    sentence_priority = ("\n\n", "\n", ". ", "? ", "! ", " ")
    strategies = {
        "current_4000": {
            key: list(windows(text, 4000, 128, normal_priority)) for key, text in DOCS.items()
        },
        "paragraph_anchors_plus_current": {
            key: list(windows(text, 4000, 128, normal_priority)) + list(line_anchors(text))
            for key, text in DOCS.items()
        },
        **{
            f"sentence_aware_{size}": {
                key: list(windows(text, size, max(32, min(128, size // 8)), sentence_priority))
                for key, text in DOCS.items()
            }
            for size in (2000, 1024, 768, 512, 384)
        },
    }
    snippets = {
        DOCS[key][start:end]
        for mapping in strategies.values()
        for key, spans in mapping.items()
        for start, end in spans
    }
    ordered = sorted(snippets | {query for query, _ in QUERIES.values()})
    assert len(ordered) <= 256, len(ordered)
    vectors = {}
    tokens = 0
    begin = time.perf_counter()
    for begin_batch in range(0, len(ordered), 16):
        batch = ordered[begin_batch : begin_batch + 16]
        response = client.embed(model=MODEL, input=batch, truncate=False)
        vectors.update(zip(batch, response.embeddings))
        tokens += response.prompt_eval_count
    rows = {}
    for strategy, mapping in strategies.items():
        budgets = {
            key: {
                "windows": len(spans),
                "chars_including_overlap": sum(end - start for start, end in spans),
            }
            for key, spans in mapping.items()
        }
        query_rows = {}
        for query_ref, (query, fact) in QUERIES.items():
            target = "b" if fact == END_B else "a"
            decoy = "a" if target == "b" else "b"
            scores = {}
            for key, spans in mapping.items():
                unique = {DOCS[key][start:end] for start, end in spans}
                candidates = [
                    (
                        cosine(vectors[query], vectors[snippet]),
                        fact in snippet,
                        len(snippet),
                    )
                    for snippet in unique
                ]
                scores[key] = max(candidates)
                if key == target:
                    # Includes exact source text before/after each targeted fact where the style supplies it.
                    evidence_score = max((row[0] for row in candidates if row[1]), default=None)
            target_score, fact_won, span_chars = scores[target]
            decoy_score = scores[decoy][0]
            query_rows[query_ref] = {
                "target_margin": round(target_score - decoy_score, 6),
                "fact_in_target_top_span": fact_won,
                "target_top_span_chars": span_chars,
                "fact_span_cosine": round(evidence_score, 6)
                if evidence_score is not None
                else None,
                "shared_or_unrelated_top_cosine": round(decoy_score, 6),
                "source_lexical_overlap": lexical_counts(query),
            }
        rows[strategy] = {
            "per_record_work_estimate": budgets,
            "query_diagnostics": query_rows,
        }
    return {
        "scope": "synthetic isolated window-vector mechanism diagnostics",
        "model": MODEL,
        "digest": next(
            model.digest for model in client.list().models if model.model == MODEL + ":latest"
        ),
        "strict_distinct_inputs": len(ordered),
        "strict_reported_tokens": tokens,
        "diagnostic_elapsed_ms": round((time.perf_counter() - begin) * 1000, 2),
        "strategies": rows,
    }


if __name__ == "__main__":
    client = Client(host="http://127.0.0.1:11434", timeout=45)
    print(json.dumps(evaluate(client), indent=2, sort_keys=True))
