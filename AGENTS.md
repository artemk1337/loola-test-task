# Loola coding agent

- `loola/agent.py` owns the conversation, token budget and completed turns. Keep one assistant message per group of tool calls and match each result by `tool_call_id`.
- `loola/tools.py` owns skill discovery, argument validation and local execution. Keep the model-facing dispatcher schemas stable and load details through tool results. Keep the set of loaded skills scoped to a run.
- `loola/client.py` owns the Chat Completions transport and bounded retries. A tool timeout never reruns a command.
- `loola/benchmark.py` uses a deterministic model substitute and a temporary project. Keep benchmark runs reproducible without an LLM API key.
- Run `python -m unittest discover -s tests -v` and `python -m loola.benchmark` from the repository root before submitting changes.
