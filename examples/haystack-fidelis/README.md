# Prepare a Haystack prompt with Fidelis

This pipeline uses the published [Fidelis scaffold](../../docs/scaffold.md) to prepare
a Haystack chat prompt for a question about a corrected fact. The Fidelis component
builds and checks the versioned scaffold. Haystack’s `ChatPromptBuilder` puts the
scaffold in a system message and carries the supplied evidence and question in a
separate user message.

From the repository root, create a fresh virtual environment with Python 3.11+ and run:

```sh
python -m pip install fidelis-memory==0.2.0 haystack-ai==3.5.0
HAYSTACK_TELEMETRY_ENABLED=false python examples/haystack-fidelis/run.py
```

After package installation the example runs offline. It uses one synthetic record
and ends at message construction, before retrieval, model calls, or answer generation.
Fidelis preflight checks the scaffold’s structure and approximate length. The JSON
output records the message roles, the retained scaffold markers, and whether the
user message matches the fixture exactly.
