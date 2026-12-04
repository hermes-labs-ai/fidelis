"""Prepare Haystack chat messages from a Fidelis scaffold and synthetic evidence."""

import json

from fidelis.scaffold import SCAFFOLD_CLOSE, SCAFFOLD_OPEN, preflight_or_raise, wrap_system_prompt
from haystack import Pipeline, component
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage


@component
class FidelisScaffold:
    def __init__(self, max_tokens: int = 200) -> None:
        self.max_tokens = max_tokens

    @component.output_types(scaffold=str)
    def run(self, question_type: str) -> dict[str, str]:
        scaffold = wrap_system_prompt(question_type)
        preflight_or_raise(scaffold, max_tokens=self.max_tokens)
        return {"scaffold": scaffold}


def build_pipeline(max_tokens: int = 200) -> Pipeline:
    template = [
        ChatMessage.from_system("{{ scaffold }}"),
        ChatMessage.from_user("Evidence:\n{{ evidence }}\n\nQuestion: {{ question }}"),
    ]
    pipeline = Pipeline()
    pipeline.add_component("fidelis", FidelisScaffold(max_tokens=max_tokens))
    pipeline.add_component(
        "prompt", ChatPromptBuilder(template, required_variables=["scaffold", "evidence", "question"])
    )
    pipeline.connect("fidelis.scaffold", "prompt.scaffold")
    return pipeline


def main() -> None:
    evidence = "2026-02-03: Pickup moved from the north desk to the lobby."
    question = "Where is pickup now?"
    result = build_pipeline().run(
        {
            "fidelis": {"question_type": "knowledge-update"},
            "prompt": {"evidence": evidence, "question": question},
        }
    )
    system, user = result["prompt"]["prompt"]
    system_text = system.text or ""
    roles = [system.role.value, user.role.value]
    markers_preserved = system_text.count(SCAFFOLD_OPEN) == system_text.count(SCAFFOLD_CLOSE) == 1
    user_message_matches = user.text == f"Evidence:\n{evidence}\n\nQuestion: {question}"
    receipt = {
        "roles": roles,
        "scaffold_markers_preserved": markers_preserved,
        "user_message_matches_fixture": user_message_matches,
    }
    print(json.dumps(receipt, indent=2))
    if roles != ["system", "user"] or not markers_preserved or not user_message_matches:
        raise SystemExit("Haystack output did not match the example fixture.")


if __name__ == "__main__":
    main()
