"""Keep the agent's first action runnable before a persistent service exists."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agent_skill_uses_release_bridge_package_for_disposable_demo():
    skill = (ROOT / ".agents/skills/fidelis/SKILL.md").read_text()
    manifest = json.loads((ROOT / "server.json").read_text())
    package = manifest["packages"][0]
    spec = f'{package["identifier"]}=={package["version"]}'
    commands = re.findall(r"^```bash\n(.*?)\n```", skill, re.MULTILINE | re.DOTALL)
    assert commands[0] == f"uvx --from {spec} fidelis demo"
    launchers = re.findall(r"uvx --from (\S+) fidelis ", skill)
    assert set(launchers) == {spec}
