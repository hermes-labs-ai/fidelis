# Which move does the retriever find?

The speaker moves to Lisbon in January and to Hong Kong in March. When asked in April where the speaker lives now, a retriever can return both places. Which turn would you want a reader to use?

This example runs [Agent Infrastructure Landscape’s synthetic conversation and BM25 baseline](https://github.com/MrPeppersDev/agent-infrastructure-landscape/tree/a5136628dc2e47dc42bd37812a7ab77f73f0f615/bench) alongside [Fidelis 0.2.0](https://pypi.org/project/fidelis-memory/0.2.0/). It uses the upstream adapter interface. Hermes Labs maintains this example separately.

## Run from the Fidelis checkout

Use macOS or Linux with Git, [uv](https://docs.astral.sh/uv/), `lsof` and Ollama running at `127.0.0.1:11434`. Check `ollama list` for `nomic-embed-text:latest`. If you need the embedding model, download it first with `ollama pull nomic-embed-text`.

```sh
uv run --no-project --python 3.12 examples/landscape/replay.py
```

The command downloads Python dependencies and fetches the pinned Git revision above. It starts a separate loopback Fidelis process with a temporary home, store and queue. It stops that process and removes the temporary files on normal exit or a handled failure. You can leave an existing Fidelis service running. No API key or generative model is needed.

## Read the JSON

Both systems receive the same six dated turns before the first query. Each of the four questions shows up to three turns per system. BM25 returns matches in conversation order. The Fidelis list preserves the order from `/query`. Compare the text and dates across the lists.

- For the current city, find the March update. In a local run both lists contained it alongside the older Lisbon reference.
- Check whether the dog's name and the month training began appear in the next two results.
- For the favourite film, `abstention` is true. Neither system has evidence of a film preference, even if both return text.

The output records the harness revision and local embedding model digest. No reader or judge runs here. These four questions illustrate retrieval behavior and cannot establish comparative accuracy or a leaderboard result.
