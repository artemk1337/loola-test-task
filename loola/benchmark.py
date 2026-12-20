"""Deterministic offline benchmark for the Loola coding harness."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent import Agent, AgentError, ContextLimitError
from .tokens import count_tokens
from .tools import Skill, Tool, ToolRegistry, make_registry


DEFAULT_WINDOW = 1_024
RESPONSE_BUDGET = 256
CASE_COUNT = 10


def _call(identifier: int, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "bench-{}".format(identifier),
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class _OfflineClient:
    """Tiny context-enforcing model stub that follows the observed task state."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.max_response_tokens = 0
        self.calls: List[Dict[str, Any]] = []
        self._id = 0
        self._contract_seen = False
        self.protocol_errors: List[str] = []

    def complete(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], *, max_tokens: int) -> Dict[str, Any]:
        self._validate_protocol(messages)
        request_tokens = count_tokens({"messages": messages, "tools": tools or []})
        if request_tokens + max_tokens > self.window:
            raise ContextLimitError("request needs {} tokens, window is {}".format(request_tokens + max_tokens, self.window))
        self.max_response_tokens = max_tokens
        self.calls.append({"request": request_tokens, "completion": 0, "tools": tools or [], "messages": messages})

        # Derive a summary from the messages selected by the harness.
        if messages and messages[0].get("role") == "system" and str(messages[0].get("content", "")).startswith("Summarize completed agent turns"):
            payload = json.loads(messages[1]["content"])
            source_messages = list(payload.get("messages", []))
            if payload.get("previous_summary"):
                source_messages.insert(0, {"role": "user", "content": "Earlier progress (reference only):\n" + payload["previous_summary"]})
            text = "\n".join(self._evidence(source_messages))
            evidence = []
            contract = self._contract(text)
            if contract:
                paths, name = contract
                evidence.append(f"FILES={','.join(paths)}; FUNCTION={name}")
            steps = re.findall(r"CASE_(\d+)", text)
            if steps:
                evidence.append(f"Last inspected example: CASE_{max(map(int, steps)):02d}.")
            if "VERIFIED_TASK" in text:
                evidence.append("VERIFIED_TASK")
            return self._answer("Observed task evidence: " + ("; ".join(evidence) or "no completed checks"))

        transcript = "\n".join(self._evidence(messages))
        cases = [int(value) for value in re.findall(r"CASE_(\d+)", transcript)]
        verified = "VERIFIED_TASK" in transcript
        contract = self._contract(transcript)
        # The early constraint is obtained from a real repository file. Lazy mode
        # must discover and invoke the skill to read it.
        if not contract:
            if self._contract_seen:
                raise AgentError("The early repository constraint was lost from the retained context.")
            if any(t["function"]["name"] == "load_skill" for t in tools or []):
                loaded = any(
                    json.loads(message["content"]).get("name") == "files"
                    for message in messages if message["role"] == "tool"
                )
                if loaded:
                    return self._tool("run_tool", {"name": "read_text", "arguments": {"path": "CONSTRAINTS.txt"}})
                return self._tool("load_skill", {"name": "files"})
            return self._tool("bash", {"command": "cat CONSTRAINTS.txt"})

        self._contract_seen = True
        last_case = max(cases, default=0)
        if last_case < CASE_COUNT:
            return self._tool("bash", {"command": f"cat cases/case-{last_case + 1:02d}.txt"})
        if verified:
            return self._answer("Implemented the required API and verified all repository examples.")

        (source, test), function = contract
        command = (
            f"mkdir -p src tests && cat > {source} <<'EOF'\ndef {function}(items):\n    return sum(items)\nEOF\n"
            f"cat > {test} <<'EOF'\nimport unittest\nfrom pathlib import Path\n"
            f"from {source[:-3].replace('/', '.')} import {function}\n\n"
            "class TotalTests(unittest.TestCase):\n    def test_examples(self):\n"
            "        for case in sorted(Path('cases').glob('*.txt')):\n"
            "            _, left, right, total = case.read_text().splitlines()[0].split()\n"
            f"            self.assertEqual({function}([int(left), int(right)]), int(total))\n"
            f"        self.assertEqual({function}([]), 0)\nEOF\n"
            "python3 -m unittest discover -s tests -q && echo VERIFIED_TASK"
        )
        return self._tool("bash", {"command": command})

    @staticmethod
    def _contract(transcript: str) -> Optional[tuple[List[str], str]]:
        match = re.search(r"FILES=(src/[A-Za-z_][A-Za-z_0-9]*\.py),(tests/test_[A-Za-z_0-9]+\.py);\s*FUNCTION=([A-Za-z_]\w*)", transcript)
        if not match:
            return None
        return [match.group(1), match.group(2)], match.group(3)

    @staticmethod
    def _evidence(messages: List[Dict[str, Any]]) -> List[str]:
        evidence: List[str] = []
        for message in messages:
            if message.get("role") == "tool":
                try:
                    payload = json.loads(message.get("content", ""))
                except (TypeError, json.JSONDecodeError):
                    continue
                if payload.get("ok") and isinstance(payload.get("output"), str):
                    evidence.append(payload["output"])
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if content.startswith("Earlier progress (reference only):"):
                evidence.append(content)
        return evidence

    def _tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        self._id += 1
        return self._answer(None, [_call(self._id, name, arguments)])

    def _answer(self, content: Optional[str], tool_calls: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        result: Dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            result["tool_calls"] = tool_calls
        tokens = count_tokens(result)
        if self.calls:
            self.calls[-1]["completion"] = tokens
        if tokens > self.max_response_tokens:
            self.protocol_errors.append("stub completion exceeded its configured response budget")
        if tool_calls and any(call["id"] in {""} for call in tool_calls):
            self.protocol_errors.append("stub emitted an empty tool call ID")
        return result

    def _validate_protocol(self, messages: List[Dict[str, Any]]) -> None:
        pending: set[str] = set()
        for message in messages:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                if pending:
                    self.protocol_errors.append("assistant started a new turn before prior tool results arrived")
                pending = {call.get("id", "") for call in message["tool_calls"]}
                if "" in pending:
                    self.protocol_errors.append("assistant tool call was missing an ID")
            elif message.get("role") == "tool":
                identifier = message.get("tool_call_id")
                if identifier not in pending:
                    self.protocol_errors.append("tool result did not match a pending assistant call")
                else:
                    pending.remove(identifier)
                try:
                    payload = json.loads(message.get("content", ""))
                    if not isinstance(payload, dict) or not isinstance(payload.get("ok"), bool):
                        self.protocol_errors.append("tool result was not the expected JSON envelope")
                except (TypeError, json.JSONDecodeError):
                    self.protocol_errors.append("tool result was not valid JSON")
        if pending:
            self.protocol_errors.append("assistant tool calls were missing results")


def _fixture(workspace: Path) -> None:
    (workspace / "CONSTRAINTS.txt").write_text(
        "CONSTRAINT: FILES=src/total.py,tests/test_total.py; FUNCTION=render_total. "
        "Return the sum of integer items, including 0 for an empty list. Keep names in snake_case.\n",
        encoding="utf-8",
    )
    cases = workspace / "cases"
    cases.mkdir()
    for number in range(1, CASE_COUNT + 1):
        (cases / f"case-{number:02d}.txt").write_text(
            f"CASE_{number:02d} {number} {number * 2} {number * 3}\n"
            + " archived example provenance" * 65 + "\n",
            encoding="utf-8",
        )


def _verify(workspace: Path) -> Dict[str, Any]:
    source = workspace / "src/total.py"
    test = workspace / "tests/test_total.py"
    if not source.exists() or not test.exists():
        return {"ok": False, "reason": "expected implementation and test files are missing"}
    try:
        completed = subprocess.run(["python3", "-m", "unittest", "discover", "-s", "tests"], cwd=workspace, capture_output=True, text=True, timeout=15)
        behavior = subprocess.run(
            ["python3", "-c", "from src.total import render_total; assert render_total([2, 3]) == 5; assert render_total([]) == 0"],
            cwd=workspace, capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"ok": False, "reason": "standard-library unittest verification could not run"}
    ok = completed.returncode == 0 and behavior.returncode == 0
    detail = completed.stderr[-300:] or behavior.stderr[-300:]
    return {"ok": ok, "reason": "verified files and behavior" if ok else "verification failed: {}".format(detail)}


def _run_mode(mode: str, root: Path, window: int) -> Dict[str, Any]:
    workspace = root / mode
    workspace.mkdir()
    _fixture(workspace)
    client = _OfflineClient(window)
    agent = Agent(client, make_registry(workspace), context_window=window, max_output_tokens=RESPONSE_BUDGET,
                  keep_turns=1, max_turns=30, mode=mode)
    result: Dict[str, Any] = {"mode": mode, "status": "success"}
    try:
        result["answer"] = agent.run("Read the repository constraint and inspect its ten examples. Implement the required API and tests, then verify the examples.")
    except ContextLimitError as error:
        result.update(status="failure", reason="context limit: {}".format(error))
    except AgentError as error:
        result.update(status="failure", reason="{}: {}".format(type(error).__name__, error))
    result["verification"] = _verify(workspace)
    result["requests"] = len(client.calls)
    result["request_tokens"] = sum(c["request"] for c in client.calls)
    result["completion_tokens"] = sum(c["completion"] for c in client.calls)
    result["peak_request_tokens"] = max((c["request"] for c in client.calls), default=0)
    result["compactions"] = sum(1 for c in client.calls if c["tools"] == [] and c["messages"] and str(c["messages"][0].get("content", "")).startswith("Summarize completed agent turns"))
    result["protocol_errors"] = client.protocol_errors
    result["stable_prefix"] = _stable_prefix(client.calls)
    if not result["verification"]["ok"]:
        result["status"] = "failure"
        result["reason"] = result.get("reason", result["verification"]["reason"])
    elif result["protocol_errors"] or not result["stable_prefix"]:
        result.update(status="failure", reason="request protocol or prefix verification failed")
    return result


def _stable_prefix(calls: List[Dict[str, Any]]) -> bool:
    regular = [c for c in calls if not (c["messages"] and str(c["messages"][0].get("content", "")).startswith("Summarize completed agent turns"))]
    if len(regular) < 2:
        return True
    first = regular[0]
    prefix = first["messages"][:1]
    return all(c["tools"] == first["tools"] and c["messages"][:1] == prefix for c in regular[1:])


class _CaptureClient:
    def __init__(self) -> None:
        self.tokens = 0

    def complete(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], *, max_tokens: int) -> Dict[str, Any]:
        self.tokens = count_tokens({"messages": messages, "tools": tools or []})
        return {"role": "assistant", "content": "Cold prompt captured."}


def _cold_registry(workspace: Path) -> ToolRegistry:
    base = make_registry(workspace)
    skills = list(base.skills.values())
    for number in range(20):
        description = f"Look up the local reference for repository workflow {number}."
        instructions = (
            f"For workflow {number}, start by locating the requested subsystem and its owners. "
            "Inspect existing tests and compare the behavior with the documented contract. "
            "Review the relevant reference before proposing a change. Keep the change focused and run "
            "the checks that cover the modified behavior and its direct callers. Record the files and results."
        )
        tool = Tool(f"lookup_{number}", f"Search reference material for workflow {number}.", {"query": str},
                    lambda **_: {"ok": True, "output": ""})
        skills.append(Skill(f"reference_{number}", description, instructions, (tool,)))
    return ToolRegistry(base.bash, tuple(skills))


def _capture_cold_prompt(registry: ToolRegistry, mode: str) -> Dict[str, int]:
    client = _CaptureClient()
    agent = Agent(client, registry, context_window=20_000, max_output_tokens=128, mode=mode)
    agent.run("Capture the initial task and available tools without doing work.")
    return {"tokens": client.tokens, "skills": len(registry.skills)}


def run_benchmark(window: int = DEFAULT_WINDOW) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="loola-benchmark-") as temporary:
        root = Path(temporary)
        baseline = _run_mode("baseline", root, window)
        lazy = _run_mode("lazy", root, window)
        registry = _cold_registry(root / "lazy")
        eager_cold = _capture_cold_prompt(registry, "eager")
        lazy_cold = _capture_cold_prompt(registry, "lazy")
    return {"window": window, "baseline": baseline, "lazy": lazy, "cold_prompt": {"eager": eager_cold, "lazy": lazy_cold}}


def _markdown(report: Dict[str, Any]) -> str:
    lines = ["# Loola offline benchmark", "",
             f"Context window: {report['window']} tokens. Completion budget: {RESPONSE_BUDGET} tokens.", "",
             "Token counts include request and completion estimates from the local tokenizer, including summaries.", "",
             "| Mode | Outcome | Requests | Request tokens | Completion tokens | Peak request tokens | Compactions | Verification |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for mode in ("baseline", "lazy"):
        row = report[mode]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(mode, row["status"], row["requests"], row["request_tokens"], row["completion_tokens"], row["peak_request_tokens"], row["compactions"], row["verification"]["reason"]))
    for mode in ("baseline", "lazy"):
        reason = report[mode].get("reason")
        if reason:
            lines.extend(["", f"{mode} stopped: {reason}"])
    lines += ["", "An early stop yields partial token totals.", "",
              "Cold prompts use the same synthetic skill registry in eager and lazy modes.", "",
              "| Cold prompt | Tokens |", "|---|---:|"]
    for mode in ("eager", "lazy"):
        lines.append("| {} | {} |".format(mode, report["cold_prompt"][mode]["tokens"]))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    args = parser.parse_args(argv)
    if args.window <= RESPONSE_BUDGET:
        parser.error(f"The window must exceed the {RESPONSE_BUDGET}-token completion budget.")
    report = run_benchmark(args.window)
    print(json.dumps(report, indent=2) if args.format == "json" else _markdown(report))
    return 0 if report["lazy"]["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
