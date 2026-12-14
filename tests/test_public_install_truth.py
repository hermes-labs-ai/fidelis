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


def test_public_install_guides_pin_the_distribution_and_reference_points_to_setup():
    version = _package_version()
    for path in (ROOT / "README.md", ROOT / "llms.txt"):
        text = path.read_text()
        assert re.search(
            rf'python3 -m pip install "fidelis-memory(?:\[hybrid\])?=={re.escape(version)}"',
            text,
        ), path
    assert "## Install Fidelis\n" in (ROOT / "README.md").read_text()
    assert "../README.md#install-fidelis" in (ROOT / "docs" / "full-reference.md").read_text()
    assert (
        "claude mcp add --scope user --transport stdio fidelis -- uvx "
        f"--from fidelis-memory=={version} fidelis mcp serve"
    ) in (ROOT / "README.md").read_text()


def test_python_and_citation_versions_match_package():
    version = _package_version()
    package_init = (ROOT / "src" / "fidelis" / "__init__.py").read_text()
    citation = (ROOT / "CITATION.cff").read_text()
    assert f'__version__ = "{version}"' in package_init
    assert f'version: "{version}"' in citation


def test_current_release_notes_and_container_metadata_track_package_version():
    """Bind release-facing, non-historical surfaces to the package version."""
    version = _package_version()
    notes = (ROOT / "docs" / "releases" / f"{version}.md").read_text()
    assert notes.startswith(f"<!-- release-version: {version} -->\n")
    assert f"# Fidelis Memory {version} " in notes
    assert f'fidelis-memory=={version}' in notes

    dockerfile = (ROOT / "Dockerfile").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    assert f'org.opencontainers.image.version="{version}"' in dockerfile
    assert f"image: fidelis:{version}" in compose


def test_registry_manifest_pins_the_released_distribution():
    manifest = json.loads((ROOT / "server.json").read_text())
    package = manifest["packages"][0]
    assert package["version"] == manifest["version"] == _package_version()
    assert package["registryType"] == "pypi"
    assert package["runtimeHint"] == "uvx"
    # Registry clients insert the distribution launcher before package arguments.
    # An explicit --from or executable here would duplicate it in VS Code.
    assert package["identifier"] == "fidelis-memory"
    assert "runtimeArguments" not in package
    assert "environmentVariables" not in package
    assert "registryBaseUrl" not in package
    assert package["packageArguments"] == [
        {"type": "positional", "value": "mcp"},
        {"type": "positional", "value": "serve"},
    ]
    scripts = (ROOT / "pyproject.toml").read_text().split("[project.scripts]")[1].split("\n[")[0]
    for name in ("fidelis", package["identifier"]):
        assert f'{name} = "fidelis.cli:main"' in scripts.splitlines()


def test_release_surfaces_do_not_recycle_historical_scores():
    for name in ("README.md", "llms.txt", "agents.md"):
        text = (ROOT / name).read_text()
        assert "83.2%" not in text
        assert "73.0%" not in text


def test_readme_scopes_no_telemetry_claim_to_documented_defaults():
    readme = (ROOT / "README.md").read_text()
    assert "no outbound network calls" not in readme


def test_claude_install_guide_and_experimental_formula_share_the_package_pin():
    version = _package_version()
    expected = f"fidelis-memory=={version}"
    commands = re.findall(r'uvx --from "([^"]+)"', (ROOT / "claude-plugin/README.md").read_text())
    assert commands and set(commands) == {expected}
    formula = (ROOT / "Formula/fidelis.rb").read_text()
    assert f'tag: "v{version}"' in formula
    assert f'version "{version}"' in formula
    license_id = re.search(r'^license = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE)
    assert license_id and f'license "{license_id.group(1)}"' in formula


def test_release_metadata_binds_client_launchers_and_version_urls():
    version = _package_version()
    code_meta = json.loads((ROOT / "codemeta.json").read_text())
    assert code_meta["version"] == version
    assert code_meta["downloadUrl"] == f"https://pypi.org/project/fidelis-memory/{version}/"
    assert code_meta["releaseNotes"] == (
        f"https://github.com/hermes-labs-ai/fidelis/releases/tag/v{version}"
    )

    for plugin in ("plugin.json", "claude-plugin/.claude-plugin/plugin.json"):
        assert json.loads((ROOT / plugin).read_text())["version"] == version, plugin
    for path in ("mcp.json", "claude-plugin/.mcp.json"):
        launcher = json.loads((ROOT / path).read_text())["mcpServers"]["fidelis"]
        assert launcher["command"] == "uvx", path
        assert launcher["args"] == [
            "--from", f"fidelis-memory=={version}", "fidelis", "mcp", "serve",
        ], path
