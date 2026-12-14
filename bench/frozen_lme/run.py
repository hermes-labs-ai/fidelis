"""Freeze, run and report local matched evaluation on LongMemEval-S."""

from argparse import ArgumentParser
from dataclasses import asdict
import fcntl
from hashlib import sha256
from importlib import import_module, metadata
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from . import metrics
from .baselines import Baseline, session_hit
from .contracts import Hit, Session, Turn
from .dataset import (
    DATASET_REVISION,
    DATASET_SHA256,
    DATASET_URL,
    PILOT_SEED,
    cluster_ids,
    load_dataset,
    select_pilot,
)


SCHEMA = "fidelis.frozen-lme.v1"
TOP_K = 10
PACKAGE = Path(__file__).resolve().parent
NATIVE = {"fidelis", "mem0", "hindsight"}
BASELINES = {"bm25", "dense", "recent"}
CONTROLS = {"no-memory", "gold-context"}
STAGES = ("retrieve", "read", "judge")


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _hash(value) -> str:
    return sha256(_json_bytes(value)).hexdigest()


def _read(path: Path):
    return json.loads(path.read_bytes())


def _write(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _source_hashes() -> dict:
    return {
        path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(PACKAGE.glob("*.py"))
    }


def _environment() -> dict:
    relevant = ("chromadb", "httpx", "mem0ai", "numpy", "ollama", "qdrant-client", "tokenizers")
    versions = {}
    for name in relevant:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
    }


def _cohort(questions, cohort):
    return select_pilot(questions) if cohort == "pilot" else questions


def _sessions(question, corpus):
    if corpus == "strict-as-of":
        return tuple(session for session in question.sessions if session.date <= question.date)
    return question.sessions


def _configuration(config: dict) -> None:
    if set(config) != {"primary", "comparators", "systems", "reader", "judge"}:
        raise ValueError("Config must declare primary, comparators, systems, reader, and judge")
    systems = config["systems"]
    primary = config["primary"]
    comparators = config["comparators"]
    if primary not in systems or set(comparators) - systems.keys() or primary in comparators:
        raise ValueError("Invalid primary/comparator family")
    if not comparators or len(set(comparators)) != len(comparators):
        raise ValueError("Comparators must be nonempty and unique")
    for name, spec in systems.items():
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
            raise ValueError(f"Invalid system name {name!r}")
        if spec.keys() != {"adapter", "provenance", "config"}:
            raise ValueError(f"{name}: expected adapter, provenance and config")
        adapter, provenance = spec["adapter"], spec["provenance"]
        if adapter not in NATIVE | BASELINES | CONTROLS:
            raise ValueError(f"{name}: unknown adapter {adapter}")
        if adapter in NATIVE and find_spec(f"{__package__}.{adapter}_adapter") is None:
            raise ValueError(f"{name}: {adapter} adapter is not installed in this checkout")
        if provenance not in {"complete", "partial", "unavailable"}:
            raise ValueError(f"{name}: invalid provenance setting")
        if adapter in CONTROLS and (name == primary or name in comparators):
            raise ValueError("Controls are diagnostic and cannot be in the superiority family")


def _plan(questions, corpus: str) -> dict:
    strata = {}
    for question in questions:
        strata[question.stratum] = strata.get(question.stratum, 0) + 1
    return {
        "questions": len(questions),
        "strata": strata,
        "question_ids_sha256": _hash([question.id for question in questions]),
        "input_sessions_per_indexed_system": sum(len(_sessions(q, corpus)) for q in questions),
        "sessions_timestamped_after_question": sum(
            session.date > q.date for q in questions for session in q.sessions
        ),
        "questions_with_timestamp_inversion": sum(
            any(session.date > q.date for session in q.sessions) for q in questions
        ),
        "gold_sessions_after_question": sum(
            session.date > q.date and session.source_id in q.gold
            for q in questions
            for session in q.sessions
        ),
        "answerable_questions_with_any_gold_after_question": sum(
            any(session.date > q.date and session.source_id in q.gold for session in q.sessions)
            for q in questions
        ),
        "answerable_questions_with_all_gold_after_question": sum(
            bool(q.gold)
            and q.gold.isdisjoint(
                session.source_id for session in q.sessions if session.date <= q.date
            )
            for q in questions
        ),
    }


def _preflight(config: dict, scratch: Path) -> None:
    from .fidelis_adapter import DECLARED_SESSION_SOURCE
    from .judge import Judge
    from .reader import Reader

    Reader(config["reader"]).verify()
    Judge(config["judge"]).verify()
    probe = Session(
        "probe", "2024-03-01T12:00", (Turn("user", "The Alder Observatory uses a violet atlas."),)
    )
    for name, spec in config["systems"].items():
        if spec["adapter"] in CONTROLS:
            continue
        source_aware = (
            spec["adapter"] == "fidelis"
            and spec["config"].get("source_mode") == DECLARED_SESSION_SOURCE
        )
        probes = (probe,)
        if source_aware:
            probes += (Session("probe-second-origin", probe.date, probe.turns),)
        try:
            with TemporaryDirectory(prefix="lme-preflight-", dir=scratch) as directory:
                adapter = _adapter(spec, Path(directory))
                try:
                    report = adapter.index(probes)
                    if (
                        report.infrastructure_error
                        or report.indexed_sessions != len(probes)
                        or report.rejected_sessions
                    ):
                        if report.infrastructure_error:
                            raise RuntimeError(report.infrastructure_error)
                        if source_aware:
                            raise RuntimeError("synthetic index did not retain both declared sources")
                        raise RuntimeError("synthetic index failed")
                    if source_aware and report.details.get("shared_texts_across_verified_sources") != 1:
                        raise RuntimeError("synthetic index could not verify both declared sources")
                    hits = adapter.search("What atlas does Alder Observatory use?", probe.date, 1)
                    source_ids = {session.source_id for session in probes}
                    if not any(
                        source_ids.intersection(hit.source_ids) and "violet atlas" in hit.text.casefold()
                        for hit in hits
                    ):
                        raise RuntimeError("synthetic query did not return the indexed evidence")
                    if spec["adapter"] in NATIVE:
                        spec["config"]["runtime_identity"] = report.details[spec["adapter"]]
                finally:
                    adapter.close()
        except Exception as exc:
            raise ValueError(f"{name}: environment preflight failed: {exc}") from exc


def freeze(args) -> None:
    from .judge import JUDGE_CONFIG
    from .reader import READER_CONFIG

    if args.lock.exists():
        raise FileExistsError(f"Frozen manifest already exists: {args.lock}")
    questions = load_dataset(args.data)
    config = _read(args.config)
    _configuration(config)
    config["reader"] = READER_CONFIG | config["reader"]
    config["judge"] = JUDGE_CONFIG | config["judge"]
    if config["reader"]["top_k"] != TOP_K or config["reader"]["max_evidence_tokens"] != 6144:
        raise ValueError("The reader must use ten returned items and a 6,144 token evidence cap")
    args.scratch.mkdir(parents=True, exist_ok=True)
    _preflight(config, args.scratch)
    clusters = cluster_ids(questions)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PACKAGE, text=True).strip()
    manifest = {
        "schema": SCHEMA,
        "dataset": {"url": DATASET_URL, "revision": DATASET_REVISION, "sha256": DATASET_SHA256},
        "protocol": {
            "pilot_seed": PILOT_SEED,
            "top_k": TOP_K,
            "cluster_bootstrap_seed": metrics.BOOTSTRAP_SEED,
            "cluster_bootstrap_samples": metrics.BOOTSTRAP_SAMPLES,
            "clusters": len(set(clusters.values())),
            "clusters_sha256": _hash(clusters),
            "previously_examined_public_dataset": True,
        },
        "cohorts": {
            cohort: {
                corpus: _plan(_cohort(questions, cohort), corpus)
                for corpus in ("published", "strict-as-of")
            }
            for cohort in ("pilot", "full")
        },
        "config": config,
        "evaluation_source_sha256": _source_hashes(),
        "evaluation_checkout_head": git_head,
        "environment": _environment(),
    }
    manifest["manifest_sha256"] = _hash(manifest)
    args.lock.parent.mkdir(parents=True, exist_ok=True)
    with args.lock.open("x") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        json.dumps(
            {"manifest_sha256": manifest["manifest_sha256"], "cohorts": manifest["cohorts"]},
            indent=2,
        )
    )


def _manifest(path: Path) -> dict:
    manifest = _read(path)
    claimed_hash = manifest.pop("manifest_sha256")
    if manifest["schema"] != SCHEMA or claimed_hash != _hash(manifest):
        raise ValueError("Benchmark manifest hash or schema differs")
    if manifest["evaluation_source_sha256"] != _source_hashes():
        raise ValueError("Benchmark source differs from the frozen manifest")
    if manifest["environment"] != _environment():
        raise ValueError("Benchmark environment differs from the frozen manifest")
    manifest["manifest_sha256"] = claimed_hash
    return manifest


def _adapter(spec, state):
    name, config = spec["adapter"], spec["config"]
    if name in BASELINES:
        return Baseline(name, config)
    return import_module(f".{name}_adapter", package=__package__).create(state, dict(config))


def _tree_bytes(path: Path) -> int:
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file() and not item.is_symlink()
    )


def _peak_rss_bytes(scope: int) -> int:
    maximum = resource.getrusage(scope).ru_maxrss
    return maximum if sys.platform == "darwin" else 1024 * maximum


def _retrieve(question, cluster: str, spec, scratch: Path, corpus: str) -> dict:
    sessions = _sessions(question, corpus)
    valid_ids = {session.source_id for session in sessions}
    provenance = spec["provenance"]
    typed_retrieval = (
        bool(question.gold) and provenance != "unavailable" and spec["adapter"] not in CONTROLS
    )
    row = {
        "question_id": question.id,
        "question_type": question.type,
        "stratum": question.stratum,
        "cluster": cluster,
        "question": question.question,
        "question_date": question.date,
        "reference": question.reference,
        "gold_source_ids": sorted(question.gold),
        "input_sessions": len(sessions),
        "unavailable_gold": bool(question.gold - valid_ids),
        "unavailable_gold_source_ids": sorted(question.gold - valid_ids),
        "indexed_sessions": None,
        "rejected_sessions": [],
        "index_details": None,
        "state_bytes": 0,
        "hits": [],
        "query_diagnostics": {},
        "packed_source_ids": [],
        "evidence_tokens": None,
        "retrieval": metrics.retrieval([], question.gold) if typed_retrieval else None,
        "all_gold_source_ids_in_packed_items": None,
        "provenance_item_coverage": None,
        "answer": None,
        "correct": False,
        "abstained": False,
        "error": None,
        "seconds": {},
        "reader_input_tokens": None,
        "reader_output_tokens": None,
        "judge_input_tokens": None,
        "judge_output_tokens": None,
    }
    overall_started = perf_counter()
    adapter = None
    phase = "open"
    started = overall_started
    with TemporaryDirectory(prefix="corpus-", dir=scratch) as directory:
        state = Path(directory)
        try:
            if spec["adapter"] not in CONTROLS:
                adapter = _adapter(spec, state)
            row["seconds"][phase] = perf_counter() - started
            phase, started = "index", perf_counter()
            if adapter:
                report = adapter.index(sessions)
                if (
                    not 0 <= report.indexed_sessions <= len(sessions)
                    or set(report.rejected_sessions) - valid_ids
                ):
                    raise ValueError("Adapter index receipt does not match its input sessions")
                row["indexed_sessions"] = report.indexed_sessions
                row["rejected_sessions"] = list(report.rejected_sessions)
                row["index_details"] = report.details
                if "source_readback_seconds" in report.details:
                    row["seconds"]["source_readback"] = report.details["source_readback_seconds"]
                if report.infrastructure_error:
                    raise RuntimeError(report.infrastructure_error)
            row["seconds"][phase] = perf_counter() - started
            phase, started = "retrieve", perf_counter()
            if adapter:
                hits = adapter.search(question.question, question.date, TOP_K)
                row["query_diagnostics"] = getattr(adapter, "query_diagnostics", {})
            elif spec["adapter"] == "gold-context":
                hits = [session_hit(s) for s in sessions if s.source_id in question.gold]
            else:
                hits = []
            hits = hits[:TOP_K]
            row["seconds"][phase] = perf_counter() - started
            if any(
                not isinstance(hit, Hit) or not set(hit.source_ids) <= valid_ids for hit in hits
            ):
                raise ValueError("Adapter returned a hit with unbound provenance")
            if provenance == "complete" and any(not hit.source_ids for hit in hits):
                raise ValueError("Adapter declared complete provenance but a hit lacks source IDs")
            row["hits"] = [asdict(hit) for hit in hits]
            if hits:
                row["provenance_item_coverage"] = sum(bool(hit.source_ids) for hit in hits) / len(
                    hits
                )
            if typed_retrieval:
                row["retrieval"] = metrics.retrieval(hits, question.gold)
        except Exception as exc:
            row["seconds"].setdefault(phase, perf_counter() - started)
            row["error"] = {"phase": phase, "type": type(exc).__name__, "message": str(exc)[:600]}
        finally:
            started = perf_counter()
            try:
                if adapter:
                    adapter.close()
                row["state_bytes"] = _tree_bytes(state)
            except Exception as exc:
                if not row["error"]:
                    row["error"] = {
                        "phase": "close",
                        "type": type(exc).__name__,
                        "message": str(exc)[:600],
                    }
                    row["correct"] = False
            row["seconds"]["close"] = perf_counter() - started
    return row


def _error(phase: str, exc: Exception) -> dict:
    return {"phase": phase, "type": type(exc).__name__, "message": str(exc)[:600]}


def _model_error(phase: str, exc: Exception, started: float, score_packing: bool = False) -> dict:
    result = {"error": _error(phase, exc), "seconds": {phase: perf_counter() - started}}
    if phase == "read" and score_packing:
        result["all_gold_source_ids_in_packed_items"] = False
    usage = getattr(exc, "usage", None)
    if usage is not None:
        role = "reader" if phase == "read" else "judge"
        result.update(
            {
                f"{role}_usage": asdict(usage),
                f"{role}_input_tokens": usage.input_tokens,
                f"{role}_output_tokens": usage.output_tokens,
            }
        )
    return result


def _read_answer(row: dict, reader) -> dict:
    if row["error"]:
        return {
            "all_gold_source_ids_in_packed_items": False if row["retrieval"] is not None else None
        }
    started = perf_counter()
    try:
        hits = [Hit(hit["text"], tuple(hit["source_ids"]), hit["date"]) for hit in row["hits"]]
        result = reader.read(row["question"], row["question_date"], hits)
    except Exception as exc:
        return _model_error("read", exc, started, row["retrieval"] is not None)
    elapsed = perf_counter() - started
    seconds = row["seconds"]
    packed_gold = (
        set(row["gold_source_ids"]).issubset(result.included_source_ids)
        if row["retrieval"] is not None
        else None
    )
    return {
        "answer": result.answer,
        "packed_source_ids": list(result.included_source_ids),
        "cited_source_ids": list(result.cited_source_ids),
        "evidence_tokens": result.evidence_tokens,
        "packed_hit_count": result.packed_hit_count,
        "evidence_clipped": result.clipped,
        "reader_input_tokens": result.input_tokens,
        "reader_output_tokens": result.output_tokens,
        "reader_usage": asdict(result.usage),
        "abstained": result.answer.strip().casefold().rstrip(".!?") == "not mentioned",
        "all_gold_source_ids_in_packed_items": packed_gold,
        "seconds": {
            "read": elapsed,
            "query_to_answer": seconds["retrieve"] + elapsed,
            "end_to_end": sum(seconds[key] for key in ("open", "index", "retrieve")) + elapsed,
        },
    }


def _grade(row: dict, judge) -> dict:
    if row["error"]:
        return {}
    started = perf_counter()
    try:
        verdict = judge.grade(
            row["question"],
            row["question_type"],
            row["reference"],
            row["answer"],
            row["stratum"] == "abstention",
        )
    except Exception as exc:
        return _model_error("judge", exc, started)
    return {
        "correct": verdict.correct,
        "judge_input_tokens": verdict.input_tokens,
        "judge_output_tokens": verdict.output_tokens,
        "judge_usage": asdict(verdict.usage),
        "seconds": {"judge": perf_counter() - started},
    }


def _merge(row: dict, stage: str, values: dict) -> None:
    if len(row["stages"]) == len(STAGES) or stage != STAGES[len(row["stages"])]:
        raise ValueError(f"Repeated or out-of-order measurement stage: {stage}")
    row["stages"].append(stage)
    row["seconds"].update(values.get("seconds", {}))
    row.update({key: value for key, value in values.items() if key != "seconds"})


def _log_rows(
    path: Path, manifest_sha: str, names: list[str], questions, corpus: str, *,
    recover_tail: bool = False,
) -> dict:
    records = {}
    if not path.exists():
        return records
    question_ids = {question.id for question in questions}
    with path.open("r+b" if recover_tail else "rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # The synced newline is the append protocol's commit marker.
                if recover_tail:
                    handle.truncate(offset)
                    os.fsync(handle.fileno())
                    print(f"Discarded incomplete checkpoint at byte {offset}", file=sys.stderr)
                break
            event = json.loads(line)
            if event["manifest_sha256"] != manifest_sha:
                raise ValueError("Run log binds a different frozen manifest")
            if (
                event["corpus"] != corpus
                or event["system"] not in names
                or event["question_id"] not in question_ids
            ):
                continue
            key = (event["corpus"], event["system"], event["question_id"])
            row = records.setdefault(key, {"stages": [], "seconds": {}})
            _merge(row, event["stage"], event["values"])
    return records


def _report(args, manifest, questions, records) -> bool:
    config = manifest["config"]
    cells, selected = {}, {}
    for name, spec in config["systems"].items():
        rows = {q.id: row for q in questions if (row := records.get((args.corpus, name, q.id)))}
        graded = [row for row in rows.values() if "judge" in row["stages"]]
        cells[name] = metrics.cell(
            graded if len(graded) == len(rows) else list(rows.values()),
            qa_complete=len(graded) == len(questions),
        )
        cells[name]["stage_rows"] = {
            stage: sum(stage in row["stages"] for row in rows.values()) for stage in STAGES
        }
        cells[name]["expected_n"] = len(questions)
        cells[name]["provenance"] = spec["provenance"]
        selected[name] = rows
    complete = all(row["stage_rows"]["judge"] == len(questions) for row in cells.values())
    comparisons = {}
    failed_arms = [
        name for name in (config["primary"], *config["comparators"]) if cells[name].get("errors")
    ]
    if complete and args.cohort == "full" and args.corpus == "published":
        if not failed_arms:
            for name in config["comparators"]:
                comparisons[name] = metrics.paired(selected[config["primary"]], selected[name])
            metrics.holm(comparisons)
    output = {
        "manifest_sha256": manifest["manifest_sha256"],
        "complete": complete,
        "cohort": args.cohort,
        "corpus": args.corpus,
        "local_provider_spend_usd": 0,
        "healthy": complete and not any(row.get("errors") for row in cells.values()),
        "cohort_plan": manifest["cohorts"][args.cohort][args.corpus],
        "systems": cells,
        "primary": config["primary"],
        "comparisons": comparisons,
        "comparisons_withheld_for_errors": failed_arms,
        "harness_peak_rss_bytes": _peak_rss_bytes(resource.RUSAGE_SELF),
        "reaped_child_max_rss_bytes": _peak_rss_bytes(resource.RUSAGE_CHILDREN),
    }
    _write(args.output / f"{args.corpus}-{args.cohort}-summary.json", output)
    return complete


def execute(args) -> bool:
    manifest = _manifest(args.lock)
    dataset = load_dataset(args.data)
    clusters = cluster_ids(dataset)
    if _hash(clusters) != manifest["protocol"]["clusters_sha256"]:
        raise ValueError("Cluster identity differs from the frozen manifest")
    questions = _cohort(dataset, args.cohort)
    config = manifest["config"]
    systems = list(config["systems"])
    chosen = getattr(args, "system", None) or systems
    if set(chosen) - set(systems) or len(set(chosen)) != len(chosen):
        raise ValueError("Run selection must reference unique systems in the manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "measurements.jsonl"
    with path.open("a+", encoding="utf-8", newline="\n") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = _log_rows(
            path, manifest["manifest_sha256"], systems, questions, args.corpus,
            recover_tail=args.command == "run",
        )
        if args.command == "report":
            return _report(args, manifest, questions, records)
        args.scratch.mkdir(parents=True, exist_ok=True)
        stages = STAGES if args.stage == "all" else (args.stage,)
        with TemporaryDirectory(prefix="frozen-lme-", dir=args.scratch) as directory:
            for stage in stages:
                pending = [
                    (name, q)
                    for name in chosen
                    for q in questions
                    if stage not in records.get((args.corpus, name, q.id), {}).get("stages", ())
                ]
                _execute_stage(
                    stage,
                    pending,
                    config,
                    manifest,
                    args,
                    records,
                    handle,
                    clusters,
                    Path(directory),
                )
        _report(args, manifest, questions, records)
        return not any(row["error"] for row in records.values())


def _model(stage: str, config: dict, output: Path):
    if stage == "read":
        from .reader import Reader

        model = Reader(config["reader"])
    elif stage == "judge":
        from .judge import Judge

        model = Judge(config["judge"])
    else:
        return None
    identity = model.verify()
    identity_file = output / f"{stage}-model-identity.json"
    if identity_file.exists() and _read(identity_file) != identity:
        raise ValueError(f"Model identity for {stage} differs from the first run")
    _write(identity_file, identity)
    return model


def _execute_stage(stage, pending, config, manifest, args, records, handle, clusters, scratch):
    if not pending:
        return
    position = STAGES.index(stage)
    if any(
        len(records.get((args.corpus, name, question.id), {}).get("stages", [])) != position
        for name, question in pending
    ):
        raise ValueError(
            f"Finish the preceding stages for the whole selected cohort before {stage}"
        )
    model = _model(stage, config, args.output)
    for done, (name, question) in enumerate(pending, 1):
        row_key = (args.corpus, name, question.id)
        row = records.setdefault(row_key, {"stages": [], "seconds": {}})
        if stage == "retrieve":
            values = _retrieve(
                question, clusters[question.id], config["systems"][name], scratch, args.corpus
            )
        elif stage == "read":
            values = _read_answer(row, model)
        else:
            values = _grade(row, model)
        event = {
            "manifest_sha256": manifest["manifest_sha256"],
            "corpus": args.corpus,
            "system": name,
            "question_id": question.id,
            "stage": stage,
            "values": values,
        }
        handle.write(_json_bytes(event).decode() + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        _merge(row, stage, values)
        if done % 10 == 0 or done == len(pending):
            print(f"{stage} {args.corpus} {done}/{len(pending)} new rows", flush=True)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "freeze", "run", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--data", type=Path, required=True)
        if command in {"plan", "run", "report"}:
            sub.add_argument("--cohort", choices=("pilot", "full"), required=True)
            sub.add_argument("--corpus", choices=("published", "strict-as-of"), default="published")
        if command != "plan":
            sub.add_argument("--lock", type=Path, required=True)
        if command == "freeze":
            sub.add_argument("--config", type=Path, required=True)
            sub.add_argument("--scratch", type=Path, required=True)
        if command in {"run", "report"}:
            sub.add_argument("--output", type=Path, required=True)
        if command == "run":
            sub.add_argument("--scratch", type=Path, required=True)
            sub.add_argument("--system", action="append")
            sub.add_argument("--stage", choices=(*STAGES, "all"), required=True)
    from .scale import SIZES, measure

    scale = commands.add_parser("scale")
    scale.add_argument("--data", type=Path, required=True)
    scale.add_argument("--lock", type=Path, required=True)
    scale.add_argument("--output", type=Path, required=True)
    scale.add_argument("--scratch", type=Path, required=True)
    scale.add_argument("--system", required=True)
    scale.add_argument("--size", type=int, choices=SIZES, required=True)
    args = parser.parse_args()
    if args.command == "scale":
        measure(args)
        return 0
    if args.command == "plan":
        print(
            json.dumps(_plan(_cohort(load_dataset(args.data), args.cohort), args.corpus), indent=2)
        )
        return 0
    if args.command == "freeze":
        freeze(args)
        return 0
    return 0 if execute(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
