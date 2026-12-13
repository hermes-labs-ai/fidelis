"""Run the pinned Vault judge in the owner's environment and bind verdicts to its inputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .candidate import check_harness
from .validate import LME_SHA256, file_sha256, lme_judge_inputs, require


def judge(run: Path, harness: Path, arm: str, model: str, workers: int) -> None:
    require(
        os.environ.get("BAKEOFF_DRY_RUN", "") in ("", "0", "false"),
        "unset BAKEOFF_DRY_RUN before running the real judge",
    )
    require(run.name == "lme", "the pinned runner expects an R6/lme directory")
    check_harness(harness)
    runner = harness / "bakeoff/round6/lme_run.py"
    judge_helper = run.parent / "scripts/gpt_judge.py"
    require(
        file_sha256(judge_helper) == file_sha256(runner.with_name("gpt_judge.py")),
        "stage the pinned GPT judge helper in R6/scripts",
    )
    dataset = run / "data/longmemeval_s_cleaned.json"
    require(
        file_sha256(dataset) == LME_SHA256, "dataset differs from official cleaned LongMemEval-S"
    )
    inputs = lme_judge_inputs(run, arm)
    result = run / "results" / f"{arm}_eval.jsonl"
    receipt = result.with_name(f"{arm}_qa_binding.json")
    require(not result.exists(), "grader requires a fresh output file")
    evidence = receipt.open("x", encoding="utf-8")
    try:
        with evidence:
            subprocess.run(
                [sys.executable, str(runner), "judge", arm, str(workers)],
                cwd=harness,
                env=dict(os.environ, R6=str(run.parent), LME_JUDGE=model, PYTHONPATH=str(harness)),
                check=True,
            )
            require(file_sha256(dataset) == LME_SHA256, "dataset changed during grading")
            require(lme_judge_inputs(run, arm) == inputs, "reader inputs changed during grading")
            json.dump(
                inputs | {"judge": model, "grades_sha256": file_sha256(result)},
                evidence,
                sort_keys=True,
                indent=2,
            )
            evidence.write("\n")
    except BaseException:
        receipt.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--arm", default="fidelis")
    parser.add_argument("--judge", default="gpt-6.1-sol")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", args.arm)), "invalid arm")
        require(args.workers > 0, "worker count must be positive")
        judge(args.run.resolve(), args.harness.resolve(), args.arm, args.judge, args.workers)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Judge binding failed: {exc}\n")


if __name__ == "__main__":
    main()
