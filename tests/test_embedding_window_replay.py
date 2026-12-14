import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bench.embedding_window.followup import replay


@pytest.fixture
def candidate(tmp_path):
    tree = tmp_path / "candidate"
    package = tree / "src" / "fidelis"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# synthetic package\n", encoding="utf-8")
    return tree


def test_projection_includes_only_python_source(candidate, tmp_path):
    package = candidate / "src" / "fidelis"
    (package / "native.so").write_bytes(b"native sibling")
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "cached.pyc").write_bytes(b"bytecode sibling")
    projected = tmp_path / "projection"

    digest = replay.project_source(candidate, projected)

    source = package / "__init__.py"
    relative = "src/fidelis/__init__.py"
    manifest = {relative: hashlib.sha256(source.read_bytes()).hexdigest()}
    assert digest == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    assert sorted(
        path.relative_to(projected).as_posix() for path in projected.rglob("*") if path.is_file()
    ) == [relative]
    assert (projected / relative).read_bytes() == source.read_bytes()


@pytest.mark.parametrize("target_type", ["directory", "file"])
def test_projection_rejects_source_symlinks(candidate, tmp_path, target_type):
    if target_type == "file":
        target = tmp_path / "outside.py"
        target.write_text("# outside checkout\n", encoding="utf-8")
        link = candidate / "src" / "linked.py"
    else:
        target = tmp_path / "outside"
        target.mkdir()
        link = candidate / "src" / "linked"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symlinks|regular files"):
        replay.project_source(candidate, tmp_path / "projection")


def test_wrong_source_digest_stops_before_site_or_candidate_import(candidate, tmp_path):
    # An ambient startup module or the candidate initializer would leave this marker.
    marker = tmp_path / "executed"
    code = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    (tmp_path / "sitecustomize.py").write_text(code, encoding="utf-8")
    (candidate / "src" / "fidelis" / "__init__.py").write_text(code, encoding="utf-8")
    launcher = Path(replay.__file__).with_name("run.sh")

    result = subprocess.run(
        ["sh", str(launcher), str(tmp_path), str(candidate), "0" * 64],
        cwd=tmp_path,
        env={**os.environ, "PYTHON": sys.executable, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert result.returncode == 1, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["acceptance"] == {"expected_candidate_source": False}
    assert receipt["source_manifest_sha256"] == replay.source_manifest_digest(candidate)
    assert not marker.exists()
    assert list(tmp_path.glob("fidelis-followup.*")) == []
