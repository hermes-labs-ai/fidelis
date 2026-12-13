"""Fixed denominators, retrieval metrics and paired QA uncertainty."""

from collections import Counter
import math
import random
from statistics import mean


TOP_KS = (1, 5, 10)
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 461121


def retrieval(hits, gold: frozenset[str]) -> dict:
    # Each returned item may cite several sessions. Preserve native item rank.
    ranks = {}
    for rank, hit in enumerate(hits, 1):
        for source_id in hit.source_ids:
            ranks.setdefault(source_id, rank)
    found = sorted(rank for session, rank in ranks.items() if session in gold)
    result = {"mrr": 1 / found[0] if found else 0.0}
    for k in TOP_KS:
        count = sum(rank <= k for rank in found)
        result[f"hit@{k}"] = float(count > 0)
        result[f"recall@{k}"] = count / len(gold)
        result[f"all@{k}"] = float(count == len(gold))
    # Diagnostic nDCG uses distinct source-session order. A result can cite
    # several source sessions, while Hit/recall@k use native item ranks.
    session_order = list(ranks)
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, source_id in enumerate(session_order[:10], 1)
        if source_id in gold
    )
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(gold)) + 1))
    result["session_ndcg@10_diagnostic"] = dcg / ideal
    return result


def _timing(rows: list[dict], key: str) -> dict:
    observations = sorted(
        row["seconds"][key] for row in rows if row["seconds"].get(key) is not None
    )
    if not observations:
        return {"n": 0}
    return {
        "n": len(observations),
        "total": sum(observations),
        "p50": observations[math.ceil(0.5 * len(observations)) - 1],
        "p95": observations[math.ceil(0.95 * len(observations)) - 1],
    }


def cell(rows: list[dict], *, qa_complete: bool = True) -> dict:
    if not rows:
        return {"n": 0}
    categories = {}
    for stratum in sorted({row["stratum"] for row in rows}):
        subset = [row for row in rows if row["stratum"] == stratum]
        categories[stratum] = {"n": len(subset), "correct": sum(r["correct"] for r in subset)}
    abstention = [row for row in rows if row["stratum"] == "abstention"]
    answerable = [row for row in rows if row["stratum"] != "abstention"]
    scored = [row["retrieval"] for row in answerable if row["retrieval"] is not None]
    packed = [
        row["all_gold_source_ids_in_packed_items"]
        for row in answerable
        if row["all_gold_source_ids_in_packed_items"] is not None
    ]
    errors = Counter(row["error"]["phase"] for row in rows if row["error"])
    return {
        "n": len(rows),
        "correct": sum(row["correct"] for row in rows) if qa_complete else None,
        "qa_accuracy": mean(row["correct"] for row in rows) if qa_complete else None,
        "macro_qa_accuracy": (
            mean(data["correct"] / data["n"] for data in categories.values())
            if qa_complete
            else None
        ),
        "by_category": categories if qa_complete else {},
        "abstention_correct": sum(row["correct"] for row in abstention) if qa_complete else None,
        "abstention_n": len(abstention),
        "answerable_abstained": sum(row["abstained"] for row in answerable),
        "answerable_n": len(answerable),
        "errors": dict(errors),
        "retrieval_n": len(scored),
        "retrieval": {key: mean(row[key] for row in scored) for key in scored[0]} if scored else {},
        "packed_n": len(packed),
        "all_gold_source_ids_in_packed_items": mean(packed) if packed else None,
        "native_provenance_item_coverage": _optional_mean(rows, "provenance_item_coverage"),
        "input_sessions": sum(row["input_sessions"] for row in rows),
        "unavailable_gold_questions": sum(row["unavailable_gold"] for row in rows),
        "indexed_sessions_acknowledged": sum(row["indexed_sessions"] or 0 for row in rows),
        "rejected_sessions": sum(len(row["rejected_sessions"]) for row in rows),
        "indexed_bytes_max": max(row["state_bytes"] for row in rows),
        "reader_input_tokens": sum(row["reader_input_tokens"] or 0 for row in rows),
        "reader_output_tokens": sum(row["reader_output_tokens"] or 0 for row in rows),
        "judge_input_tokens": sum(row["judge_input_tokens"] or 0 for row in rows),
        "judge_output_tokens": sum(row["judge_output_tokens"] or 0 for row in rows),
        "seconds": {
            key: _timing(rows, key)
            for key in (
                "open",
                "index",
                "retrieve",
                "read",
                "judge",
                "query_to_answer",
                "end_to_end",
                "close",
            )
        },
    }


def _optional_mean(rows: list[dict], key: str) -> float | None:
    data = [row[key] for row in rows if row[key] is not None]
    return mean(data) if data else None


def paired(left: dict, right: dict) -> dict:
    if not left or left.keys() != right.keys():
        raise ValueError("Paired comparisons require identical complete question IDs")
    clusters = {}
    wins = losses = 0
    for key in sorted(left):
        delta = int(left[key]["correct"]) - int(right[key]["correct"])
        wins += delta == 1
        losses += delta == -1
        cluster = left[key]["cluster"]
        if cluster != right[key]["cluster"]:
            raise ValueError("Cluster identity differs within the matched pair")
        total, size = clusters.get(cluster, (0, 0))
        clusters[cluster] = (total + delta, size + 1)
    observed = sum(delta for delta, _ in clusters.values())
    # Exact two-sided sign randomization over clusters, via integer convolution.
    distribution = Counter({0: 1})
    for delta, _ in clusters.values():
        if delta:
            updated = Counter()
            for value, count in distribution.items():
                updated[value + delta] += count
                updated[value - delta] += count
            distribution = updated
    p = sum(count for value, count in distribution.items() if abs(value) >= abs(observed)) / (
        distribution.total()
    )
    randomizer = random.Random(BOOTSTRAP_SEED)
    blocks = list(clusters.values())
    bootstrap = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = randomizer.choices(blocks, k=len(blocks))
        bootstrap.append(sum(delta for delta, _ in sample) / sum(size for _, size in sample))
    bootstrap.sort()
    return {
        "n": len(left),
        "clusters": len(blocks),
        "delta_accuracy": observed / len(left),
        "wins": wins,
        "losses": losses,
        "ties": len(left) - wins - losses,
        "p_exact": p,
        "ci95_paired_cluster_bootstrap": [bootstrap[249], bootstrap[9749]],
    }


def holm(comparisons: dict[str, dict]) -> None:
    adjusted = 0.0
    for rank, key in enumerate(sorted(comparisons, key=lambda key: comparisons[key]["p_exact"])):
        row = comparisons[key]
        adjusted = min(1.0, max(adjusted, row["p_exact"] * (len(comparisons) - rank)))
        row["p_holm"] = adjusted
