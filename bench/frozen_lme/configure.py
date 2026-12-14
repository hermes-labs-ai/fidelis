"""Generate portable evaluation profiles with local runtime paths resolved at use."""

from argparse import ArgumentParser
import ast
import json
from pathlib import Path

from .baselines import NOMIC_DIGEST, OLLAMA_URL
from .fidelis_adapter import DECLARED_SESSION_SOURCE, source_tree_sha256


PROFILES = (
    "matched-raw", "whole-session", "matched-span-sensitivity",
    "matched-source-sensitivity", "native-extraction",
)
GPT_OSS_DIGEST = "17052f91a42e97930aa6e28a6c6c06a983e6a58dbb00434885a0cf5313e376f7"


def _system(adapter: str, config: dict | None = None, provenance: str = "complete") -> dict:
    return {"adapter": adapter, "provenance": provenance, "config": config or {}}


def _source_version(package: Path) -> str:
    source = ast.parse((package / "__init__.py").read_bytes())
    for assignment in source.body:
        if (
            isinstance(assignment, ast.Assign)
            and any(isinstance(name, ast.Name) and name.id == "__version__" for name in assignment.targets)
            and isinstance(assignment.value, ast.Constant)
            and isinstance(assignment.value.value, str)
            and assignment.value.value
        ):
            return assignment.value.value
    raise ValueError("No literal Fidelis version found in the source; supply a version explicitly")


def _fidelis(
    args, source: Path, *, ingest: str = "whole-session", packing: str = "canonical",
    version: str | None = None,
) -> dict:
    source = source.resolve(strict=True)
    package = source / "fidelis"
    return _system(
        "fidelis",
        {
            "python": str(args.fidelis_python.absolute()),
            "source": str(source),
            "version": version or _source_version(package),
            "source_sha256": source_tree_sha256(package),
            "ollama_url": args.ollama_origin,
            "model_digest": NOMIC_DIGEST,
            "ingest_mode": ingest,
            "packing_mode": packing,
        },
        "partial",
    )


def _alternative_systems(args, *, native: bool) -> dict:
    shared = {
        "ollama_url": args.ollama_origin,
        "embedding_model": "nomic-embed-text:latest",
        "embedding_digest": NOMIC_DIGEST,
        "embedding_dimensions": 768,
        "ingest_mode": "native" if native else "verbatim",
    }
    if native:
        shared.update(llm_model="gpt-oss:20b", llm_digest=GPT_OSS_DIGEST)
    suffix = "native" if native else "raw"
    return {
        f"mem0-{suffix}": _system(
            "mem0",
            shared
            | {
                "version": "2.2.1",
                "bm25_cache": str(args.mem0_bm25_cache.resolve(strict=True)),
            },
            "partial",
        ),
        f"hindsight-{suffix}": _system(
            "hindsight",
            shared
            | {
                "version": "1.3.2",
                "server_python": str(args.hindsight_python.absolute()),
                "reranker_cache": str(args.hindsight_reranker_cache.resolve(strict=True)),
                "postgres_bin": str(args.hindsight_postgres_bin.resolve(strict=True)),
                "socket_root": str(args.hindsight_socket_root.resolve(strict=True)),
            },
            "partial",
        ),
    }


def _configuration(args) -> dict:
    primary = "fidelis-whole"
    systems = {primary: _fidelis(args, args.candidate_source, version=args.fidelis_version)}
    if args.profile == "whole-session":
        comparators = ["fidelis-prior-whole"]
        systems[comparators[0]] = _fidelis(
            args, args.prior_source, version=args.prior_fidelis_version
        )
    elif args.profile == "matched-span-sensitivity":
        comparators = [primary]
        primary = "fidelis-spans"
        systems[primary] = _fidelis(
            args, args.candidate_source, packing="matched-spans", version=args.fidelis_version
        )
    elif args.profile == "matched-source-sensitivity":
        primary = "fidelis-chunks-source"
        comparators = ["fidelis-chunks"]
        control = _fidelis(
            args, args.candidate_source, ingest="session-chunks", version=args.fidelis_version
        )
        systems = {
            "fidelis-chunks": control,
            primary: _system(
                "fidelis",
                {**control["config"], "source_mode": DECLARED_SESSION_SOURCE},
                "complete",
            ),
        }
    elif args.profile == "native-extraction":
        alternatives = _alternative_systems(args, native=True)
        comparators = list(alternatives)
        systems.update(alternatives)
    else:
        primary = "fidelis-chunks"
        comparators = ["mem0-raw", "hindsight-raw", "dense", "bm25"]
        systems = {
            primary: _fidelis(
                args, args.candidate_source, ingest="session-chunks", version=args.fidelis_version
            ),
            **_alternative_systems(args, native=False),
            "bm25": _system("bm25"),
            "dense": _system("dense", {"ollama_url": args.ollama_origin}),
            "recent": _system("recent"),
            "no-memory": _system("no-memory", provenance="unavailable"),
            "gold-context": _system("gold-context", provenance="unavailable"),
        }
    model = {"origin": args.ollama_origin}
    return {
        "primary": primary,
        "comparators": comparators,
        "systems": systems,
        "reader": model,
        "judge": model,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--candidate-source", type=Path, required=True)
    parser.add_argument("--prior-source", type=Path)
    parser.add_argument("--fidelis-python", type=Path, required=True)
    parser.add_argument("--fidelis-version", help="Override the version read from --candidate-source")
    parser.add_argument(
        "--prior-fidelis-version",
        help="Override the version read from --prior-source",
    )
    parser.add_argument("--ollama-origin", default=OLLAMA_URL)
    parser.add_argument("--mem0-bm25-cache", type=Path)
    parser.add_argument("--hindsight-python", type=Path)
    parser.add_argument("--hindsight-reranker-cache", type=Path)
    parser.add_argument("--hindsight-postgres-bin", type=Path)
    parser.add_argument("--hindsight-socket-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mandatory = ["fidelis_python"]
    if args.profile == "whole-session":
        mandatory.append("prior_source")
    if args.profile in {"matched-raw", "native-extraction"}:
        mandatory.extend(
            (
                "mem0_bm25_cache",
                "hindsight_python",
                "hindsight_reranker_cache",
                "hindsight_postgres_bin",
                "hindsight_socket_root",
            )
        )
    for name in mandatory:
        value = getattr(args, name)
        if value is None or not value.exists():
            parser.error(f"--{name.replace('_', '-')} must name an existing resource")
    config = _configuration(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as destination:
        json.dump(config, destination, indent=2, sort_keys=True)
        destination.write("\n")


if __name__ == "__main__":
    main()
