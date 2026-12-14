"""Keep public install and evidence links bound to this repository."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SURFACES = (
    ROOT / "README.md",
    ROOT / "llms.txt",
    ROOT / "agents.md",
    ROOT / "docs" / "full-reference.md",
)
RELEASE_NOTES = ROOT / "docs" / "releases" / "0.2.2.md"


def _package_version() -> str:
    match = re.search(
        r'^version\s*=\s*"([^"]+)"',
        (ROOT / "pyproject.toml").read_text(),
        re.MULTILINE,
    )
    assert match is not None
    return match.group(1)


def test_public_surfaces_do_not_install_unrelated_pypi_project():
    for path in PUBLIC_SURFACES:
        text = path.read_text()
        assert "pip install fidelis\n" not in text, path
        assert "pip install fidelis " not in text, path
        assert not re.search(r"pypi\.org/project/fidelis(?!-memory)\b", text), path


def test_primary_surfaces_install_the_fidelis_memory_distribution():
    version = _package_version()
    for path in (ROOT / "README.md", ROOT / "llms.txt", ROOT / "docs" / "full-reference.md"):
        text = path.read_text()
        assert f'python3 -m pip install "fidelis-memory=={version}"' in text, path


def test_python_and_citation_versions_match_package():
    version = _package_version()
    package_init = (ROOT / "src" / "fidelis" / "__init__.py").read_text()
    citation = (ROOT / "CITATION.cff").read_text()
    assert f'__version__ = "{version}"' in package_init
    assert f'version: "{version}"' in citation


def test_current_release_notes_and_container_metadata_track_package_version():
    """Bind release-facing, non-historical surfaces to the package version."""
    version = _package_version()
    notes = RELEASE_NOTES.read_text()
    assert notes.startswith(f"<!-- release-version: {version} -->\n")
    assert f"# Fidelis Memory {version} " in notes
    assert f'fidelis-memory=={version}' in notes

    dockerfile = (ROOT / "Dockerfile").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    assert f'org.opencontainers.image.version="{version}"' in dockerfile
    assert f"image: fidelis:{version}" in compose


def test_readme_distinguishes_current_registry_record_from_release_manifest():
    """Do not claim an unpublished registry record just because it is prepared."""
    readme = (ROOT / "README.md").read_text()
    normalized_readme = " ".join(readme.split())
    manifest = json.loads((ROOT / "server.json").read_text())
    name = manifest["name"]
    package = manifest["packages"][0]
    registry_path = name.replace("/", "%2F")
    release_registry_url = (
        "https://registry.modelcontextprotocol.io/v0.1/servers/"
        f"{registry_path}/versions/{manifest['version']}"
    )
    assert package["version"] == manifest["version"] == _package_version()
    assert package["registryType"] == "pypi"
    assert package["runtimeHint"] == "uvx"

    assert "environmentVariables" not in package
    assert "runtimeArguments" not in package
    assert package["identifier"] == "fidelis-memory"
    assert package["packageArguments"] == [
        {"type": "positional", "value": value} for value in ("mcp", "serve")
    ]
    documented_command = f'uvx {package["identifier"]}=={package["version"]} mcp serve'
    scripts = (ROOT / "pyproject.toml").read_text().split("[project.scripts]")[1].split("[")[0]
    for launcher in ("fidelis", "fidelis-memory"):
        assert scripts.splitlines().count(f'{launcher} = "fidelis.cli:main"') == 1

    if release_registry_url in readme:
        assert "currently registered" in normalized_readme
    else:
        assert "must be published separately after its package release" in normalized_readme
    assert documented_command in readme


def test_current_readme_links_shipped_benchmark_receipts():
    readme = (ROOT / "README.md").read_text()
    assert "bench/runs/zeroLLM-full-20260424/aggregate.json" not in readme
    retrieval = ROOT / "bench" / "runs" / "runP-v35" / "aggregate.json"
    qa = ROOT / "experiments" / "zeroLLM-FLAGSHIP-evidence" / "SUMMARY.json"
    assert retrieval.is_file()
    assert qa.is_file()
    assert "bench/runs/runP-v35/aggregate.json" in readme
    assert "experiments/zeroLLM-FLAGSHIP-evidence/SUMMARY.json" in readme
    recall = json.loads(retrieval.read_text())["stage1_metrics"]["recall_any"]
    assert recall["R@1"] == 0.832
    assert recall["R@5"] == 0.983


def test_llms_txt_headline_matches_readme_retrieval_claim():
    """llms.txt is the agent-facing summary; its headline R@1 must be the same
    zero-LLM stage-1 figure the README and aggregate.json carry, never the
    opt-in LLM-filter (stage 2) figure presented as the default-path result."""
    llms = (ROOT / "llms.txt").read_text()
    headline = llms.splitlines()[1]
    retrieval = ROOT / "bench" / "runs" / "runP-v35" / "aggregate.json"
    stage1 = json.loads(retrieval.read_text())["stage1_metrics"]["recall_any"]
    expected = f"{stage1['R@1'] * 100:.1f}% R@1"
    assert expected in headline, headline
    assert "zero-LLM" in headline, headline
    assert "96.4% R@1" not in headline, headline
    assert "bench/runs/runP-v35/aggregate.json" in llms


def test_readme_scopes_no_telemetry_claim_to_documented_defaults():
    readme = (ROOT / "README.md").read_text()
    assert "no outbound network calls" not in readme
    assert "Direct server launches disable mem0 telemetry by default" in readme
    assert "MEM0_TELEMETRY=True" in readme
    assert "ANONYMIZED_TELEMETRY=False" in readme
    assert "CHROMA_TELEMETRY_DISABLED=True" in readme
