"""Exercise the release workflow's actual classification shell without publishing."""

import os
import subprocess
import textwrap
from pathlib import Path

import pytest

WORKFLOW = (Path(__file__).resolve().parents[1] / ".github/workflows/release.yml").read_text()


def test_only_the_registry_job_depends_on_stable_output():
    build, downstream = WORKFLOW.split("\n  publish-pypi:\n")
    pypi, registry = downstream.split("\n  publish-mcp-registry:\n")
    assert "stable: ${{ steps.verify-tag.outputs.stable }}" in build
    assert "needs: build-and-test" in pypi and "outputs.stable" not in pypi
    assert "\n    if: needs.build-and-test.outputs.stable == 'true'\n" in registry
    assert "needs: [build-and-test, publish-pypi]" in registry
    assert "ref: ${{ needs.build-and-test.outputs.source-sha }}" in registry
    assert "mcp-publisher publish" in registry
    assert "mcp-publisher" not in build + pypi


@pytest.mark.parametrize(("version", "stable"), [
    ("0.3.0rc2", "false"), ("0.3.0a1", "false"), ("0.3.0.dev2", "false"),
    ("0.2.1", "true"), ("1.2.30", "true"),
])
def test_registry_gate_classifies_final_versions_only(tmp_path, version, stable):
    # Execute the exact Bash block following the existing tag/version equality check.
    step = WORKFLOW.split("id: verify-tag", 1)[1].split("\n      - name:", 1)[0]
    assert 'if [ "$RELEASE_TAG" != "v$PKG_VERSION" ]' in step
    block = step[step.index("          if [["):step.index("          printf 'source-sha=")]
    output = tmp_path / "output"
    subprocess.run(
        ["bash", "-eu", "-c", textwrap.dedent(block)],
        env={"PATH": os.defpath, "GITHUB_OUTPUT": str(output), "PKG_VERSION": version},
        check=True,
    )
    assert output.read_text() == f"stable={stable}\n"
