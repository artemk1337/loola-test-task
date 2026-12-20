import json
import unittest
from pathlib import Path
from unittest.mock import patch

from loola.agent import Agent, AgentError, CompactionError, ContextLimitError, TurnLimitError
from loola.client import ClientError, ContextLengthExceeded
from loola.tokens import count_tokens
from loola.tools import make_registry


def reply(content=None, calls=None):
    result = {"role": "assistant", "content": content}
    if calls is not None:
        result["tool_calls"] = calls
    return result


def tool_call(name, arguments, call_id):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def request_size(request):
    messages, tools, max_tokens = request
    return count_tokens({"messages": messages, "tools": tools}) + max_tokens


class Client:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def complete(self, messages, tools, *, max_tokens):
        self.requests.append((json.loads(json.dumps(messages)), json.loads(json.dumps(tools)), max_tokens))
        if not self.responses:
            raise AssertionError("unexpected completion request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class Registry:
    def __init__(self, results=None, schemas=None):
        self.results = results or {}
        self.specs = schemas or {
            name: {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
            for name in ("bash", "load_skill", "run_tool", "read_text")
        }
        self.invocations = []

    def schemas(self, mode):
        if mode == "baseline":
            names = ["bash"]
        elif mode == "eager":
            names = ["bash", "read_text"]
        else:
            names = ["bash", "load_skill", "run_tool"]
        return [self.specs[name] for name in names]

    def prompt(self, mode):
        return ""

    def execute(self, call, mode, loaded):
        self.invocations.append((call, mode, set(loaded)))
        name = call["function"]["name"]
        if name == "load_skill":
            return self.results.get(name, {
                "ok": True, "name": "files", "instructions": "Use read_text", "tools": [self.specs["read_text"]],
            })
        return self.results.get(name, {"ok": True, "output": "result"})


class AgentTests(unittest.TestCase):
    def test_returns_final_text_without_tools(self):
        client = Client(reply("done"))
        agent = Agent(client, Registry())
        self.assertEqual(agent.run("hello"), "done")
        self.assertEqual(client.requests[0][0][-1], {"role": "user", "content": "hello"})

    def test_grouped_tool_calls_keep_order_and_match_ids(self):
        calls = [tool_call("bash", {"command": "one"}, "a"), tool_call("bash", {"command": "two"}, "b")]
        client = Client(reply(calls=calls), reply("finished"))
        registry = Registry()
        self.assertEqual(Agent(client, registry).run("run both"), "finished")
        messages = client.requests[1][0]
        self.assertEqual(messages[-3]["role"], "assistant")
        self.assertEqual([m["tool_call_id"] for m in messages[-2:]], ["a", "b"])
        self.assertEqual([json.loads(m["content"]) for m in messages[-2:]], [{"ok": True, "output": "result"}] * 2)

    def test_lazy_skill_schemas_are_added_without_changing_existing_schemas(self):
        first = reply(calls=[tool_call("load_skill", {"name": "files"}, "load")])
        client = Client(first, reply(calls=[tool_call("run_tool", {"name": "read_text", "arguments": {"path": "a"}}, "read")]), reply("ok"))
        registry = Registry()
        self.assertEqual(Agent(client, registry, mode="lazy").run("read"), "ok")
        schema_names = [[tool["function"]["name"] for tool in req[1]] for req in client.requests]
        self.assertEqual(schema_names, [["bash", "load_skill", "run_tool"]] * 3)
        for earlier, later in zip(client.requests, client.requests[1:]):
            self.assertEqual(later[0][:len(earlier[0])], earlier[0])
        self.assertEqual(registry.invocations[1][2], {"files"})

    def test_oversized_skill_does_not_enable_tools(self):
        client = Client(
            reply(calls=[tool_call("load_skill", {"name": "files"}, "load")]),
            reply(calls=[tool_call("run_tool", {"name": "read_text", "arguments": {"path": "a"}}, "read")]),
            reply("done"),
        )
        registry = Registry(results={"load_skill": {
            "ok": True, "name": "files", "instructions": "Too long. " * 100, "tools": [],
        }})
        Agent(client, registry, max_tool_result_tokens=64).run("load a skill")
        load_result = json.loads(client.requests[1][0][-1]["content"])
        self.assertEqual(load_result["error"], "result_too_large")
        self.assertEqual(registry.invocations[1][2], set())

    def test_loaded_skills_are_scoped_to_one_run(self):
        client = Client(
            reply(calls=[tool_call("load_skill", {"name": "files"}, "load")]), reply("first run done"),
            reply(calls=[tool_call("run_tool", {"name": "read_text", "arguments": {"path": "a"}}, "read")]),
            reply("second run done"),
        )
        registry = Registry()
        agent = Agent(client, registry)
        agent.run("load a skill")
        agent.run("read a file")
        self.assertEqual(registry.invocations[1][2], set())

    def test_duplicate_call_ids_are_rejected_before_execution(self):
        client = Client(reply(calls=[tool_call("bash", {"command": "x"}, "same")] * 2))
        registry = Registry()
        with self.assertRaisesRegex(AgentError, "duplicate"):
            Agent(client, registry).run("run both")
        self.assertEqual(registry.invocations, [])

    def test_load_then_use_skill_tool_and_bound_large_result(self):
        calls = [
            tool_call("load_skill", {"name": "files"}, "load"),
            tool_call("run_tool", {"name": "read_text", "arguments": {"path": "long.txt"}}, "read"),
        ]
        registry = Registry(results={"run_tool": {"ok": True, "output": "word " * 500}})
        client = Client(reply(calls=calls), reply("done"))
        self.assertEqual(Agent(client, registry, max_tool_result_tokens=64).run("read file"), "done")
        tool_message = client.requests[1][0][-1]
        self.assertEqual(tool_message["tool_call_id"], "read")
        result = json.loads(tool_message["content"])
        self.assertTrue(result["ok"])
        self.assertIn("output clipped", result["output"])
        self.assertLessEqual(count_tokens(tool_message["content"]), 64)

    def test_turn_limit_raises_after_configured_number(self):
        client = Client(reply(calls=[tool_call("bash", {"command": "x"}, "1")]))
        with self.assertRaises(TurnLimitError):
            Agent(client, Registry(), max_turns=1).run("loop")
        self.assertEqual(len(client.requests), 1)

    def test_no_compaction_when_budget_fits(self):
        for tokens in (8, 10):
            with self.subTest(tokens=tokens):
                client = Client(reply("finished"))
                with patch("loola.agent.count_tokens", return_value=tokens):
                    agent = Agent(client, Registry(), context_window=20, max_output_tokens=10)
                    self.assertEqual(agent.run("small"), "finished")
                self.assertEqual(len(client.requests), 1)
                self.assertTrue(client.requests[0][1])

    def test_failed_or_empty_compaction_does_not_send_overflow(self):
        for response in (reply("   "), ClientError("failed")):
            client = Client(reply(calls=[tool_call("bash", {"command": "x"}, "1")]), response)
            with patch.object(Agent, "_fits", side_effect=[True, False, True]):
                with self.assertRaises(CompactionError):
                    Agent(client, Registry(), context_window=50, max_output_tokens=10, keep_turns=0).run("go")
            self.assertEqual(len(client.requests), 2)
            self.assertEqual(client.requests[1][1], [])

    def test_compacts_first_completed_turn_when_recent_history_is_too_large(self):
        client = Client(
            reply(calls=[tool_call("bash", {"command": "cat build.log"}, "facts")]),
            reply("The build completed."),
            reply("finished"),
        )
        registry = make_registry(Path.cwd())
        with patch.object(registry, "execute", return_value={"ok": True, "output": " log" * 504}) as execute:
            agent = Agent(client, registry, context_window=1024, max_output_tokens=256)
            self.assertEqual(agent.run("Inspect the build log."), "finished")

        execute.assert_called_once()
        summary_request, tools, _ = client.requests[1]
        self.assertEqual(tools, [])
        payload = json.loads(summary_request[1]["content"])
        self.assertEqual(payload["task"], "Inspect the build log.")
        self.assertEqual(payload["messages"][1]["tool_call_id"], "facts")
        self.assertIn("The build completed.", client.requests[2][0][-1]["content"])

    def test_compaction_prefers_to_keep_recent_turns(self):
        responses = [reply(calls=[tool_call("bash", {"command": "x"}, str(i))]) for i in range(3)]
        client = Client(*responses, reply("first step"), reply("finished"))
        with patch.object(Agent, "_fits", side_effect=[True, True, True, False, True, True]):
            self.assertEqual(Agent(client, Registry()).run("task"), "finished")

        payload = json.loads(client.requests[3][0][-1]["content"])
        self.assertEqual(payload["messages"][1]["tool_call_id"], "0")
        self.assertEqual(len(payload["messages"]), 2)
        recent = [msg["tool_call_id"] for msg in client.requests[4][0] if msg["role"] == "tool"]
        self.assertEqual(recent, ["1", "2"])

    def test_compacts_group_with_several_large_tool_results(self):
        calls = [tool_call("bash", {"command": f"cat {name}.log"}, name) for name in ("first", "second")]
        client = Client(reply(calls=calls), reply("Inspected both logs."), reply("finished"))
        registry = make_registry(Path.cwd())
        results = [
            {"ok": True, "output": " log" * 401},
            {"ok": False, "error": "command_failed", "exit_code": 7, "output": " log" * 401},
        ]
        with patch.object(registry, "execute", side_effect=results) as execute:
            agent = Agent(client, registry, context_window=1024, max_output_tokens=256)
            self.assertEqual(agent.run("Inspect the two build logs."), "finished")

        self.assertEqual(execute.call_count, 2)
        summary_request = client.requests[1]
        self.assertLessEqual(request_size(summary_request), 1024)
        payload = json.loads(summary_request[0][1]["content"])
        self.assertEqual(payload["messages"][0]["tool_calls"], calls)
        messages = payload["messages"][1:]
        self.assertEqual([message["tool_call_id"] for message in messages], ["first", "second"])
        first, second = [json.loads(message["content"]) for message in messages]
        self.assertIn("[output clipped]", first["output"])
        self.assertIn("[output clipped]", second["output"])
        self.assertTrue(first["ok"])
        self.assertFalse(second["ok"])
        self.assertEqual(second["exit_code"], 7)

    def test_compaction_clips_long_command_arguments_only_in_the_summary_copy(self):
        task = "Generate a report using the sample columns in this order:" + " field" * 480
        command = "printf '%s' '" + " value" * 205 + "' > report.txt"
        write = tool_call("bash", {"command": command}, "write")
        result = {"ok": True, "exit_code": 0, "output": ""}
        client = Client(reply(calls=[write]), reply("Report written."), reply("finished"))
        registry = make_registry(Path.cwd())

        with patch.object(registry, "execute", return_value=result) as execute:
            agent = Agent(client, registry, context_window=1024, max_output_tokens=256)
            self.assertEqual(agent.run(task), "finished")

        execute.assert_called_once_with(write, "lazy", set())
        self.assertEqual(json.loads(write["function"]["arguments"]), {"command": command})
        self.assertLessEqual(request_size(client.requests[1]), 1024)
        self.assertLessEqual(request_size(client.requests[2]), 1024)
        payload = json.loads(client.requests[1][0][1]["content"])
        summary_call = payload["messages"][0]["tool_calls"][0]
        self.assertEqual(summary_call["id"], "write")
        self.assertEqual(summary_call["function"]["name"], "bash")
        args = json.loads(summary_call["function"]["arguments"])
        self.assertTrue(args["clipped"])
        self.assertIn("printf", args["preview"])
        self.assertIn("report.txt", args["preview"])
        summary_result = payload["messages"][1]
        self.assertEqual(summary_result["tool_call_id"], "write")
        self.assertEqual(json.loads(summary_result["content"]), result)

    def test_compaction_clips_long_assistant_content_without_changing_tool_arguments(self):
        task = "Generate a report using the sample columns in this order:" + " field" * 480
        write = tool_call("bash", {"command": "touch report.txt"}, "write")
        reply_text = "Preparing the report." + " finding" * 205 + " Output file: report.txt."
        client = Client(reply(reply_text, [write]), reply("Report written."), reply("finished"))
        registry = Registry(results={"bash": {"ok": True, "output": ""}})

        agent = Agent(client, registry, context_window=1024, max_output_tokens=256)
        self.assertEqual(agent.run(task), "finished")

        payload = json.loads(client.requests[1][0][1]["content"])
        assistant = payload["messages"][0]
        self.assertIn("[clipped]", assistant["content"])
        self.assertIn("report.txt", assistant["content"])
        self.assertEqual(assistant["tool_calls"], [write])

    def test_final_request_uses_available_tokens_after_all_turns_are_compacted(self):
        task = "Generate a report using the sample columns in this order:" + " field" * 510
        write = tool_call("bash", {"command": "touch report.txt"}, "write")
        client = Client(reply(calls=[write]), reply("Report written."), reply("finished"))
        registry = make_registry(Path.cwd())

        with patch.object(registry, "execute", return_value={"ok": True, "exit_code": 0, "output": ""}) as execute:
            agent = Agent(client, registry, context_window=1024, max_output_tokens=256)
            self.assertEqual(agent.run(task), "finished")

        execute.assert_called_once_with(write, "lazy", set())
        self.assertEqual(client.requests[0][2], 256)
        self.assertEqual(client.requests[1][1], [])
        messages, _, budget = client.requests[2]
        self.assertEqual(budget, 242)
        self.assertEqual(request_size(client.requests[2]), 1024)
        self.assertIn("Report written.", messages[-1]["content"])

    def test_no_final_request_when_task_and_summary_leave_no_response_room(self):
        task = "Generate a report using the sample columns in this order:" + " field" * 510
        write = tool_call("bash", {"command": "touch report.txt"}, "write")
        client = Client(reply(calls=[write]), reply(" finding" * 255))
        registry = make_registry(Path.cwd())

        with patch.object(registry, "execute", return_value={"ok": True, "exit_code": 0, "output": ""}):
            with self.assertRaisesRegex(ContextLimitError, "task and summary leave no room"):
                Agent(client, registry, context_window=1024, max_output_tokens=256).run(task)

        self.assertEqual(len(client.requests), 2)

    def test_server_context_rejection_retries_summary_with_a_smaller_group_batch(self):
        server_limit = 900
        first = tool_call("bash", {"command": "cat first.log"}, "1")
        second = tool_call("bash", {"command": "cat second.log"}, "2")
        client = Client(
            reply(calls=[first]),
            reply(calls=[second]),
            ContextLengthExceeded("conversation too long"),
            ContextLengthExceeded("summary too long"),
            reply("The first log was read."),
            reply("finished"),
        )
        registry = make_registry(Path.cwd())
        with patch.object(registry, "execute", return_value={"ok": True, "output": " log" * 280}) as execute:
            agent = Agent(client, registry, context_window=1400, max_output_tokens=256, keep_turns=0)
            self.assertEqual(agent.run("Inspect the logs and report the result."), "finished")

        self.assertEqual(execute.call_count, 2)
        large, small = client.requests[3:5]
        self.assertGreater(request_size(large), server_limit)
        self.assertLessEqual(request_size(small), server_limit)
        self.assertLessEqual(request_size(client.requests[5]), server_limit)
        payload = json.loads(small[0][1]["content"])
        self.assertEqual(payload["messages"][0]["tool_calls"], [first])
        self.assertEqual(client.requests[5][0][-1]["tool_call_id"], "2")

    def test_summary_rejection_reduces_tool_output_with_bounded_attempts(self):
        client = Client(
            reply(calls=[tool_call("bash", {"command": "cat build.log"}, "1")]),
            ContextLengthExceeded("conversation too long"),
            ContextLengthExceeded("original summary too long"),
            ContextLengthExceeded("reduced summary too long"),
            ContextLengthExceeded("smallest attempted summary too long"),
        )
        registry = Registry(results={"bash": {"ok": True, "output": " log" * 420}})
        with self.assertRaisesRegex(CompactionError, "rejected the reduced history summaries"):
            Agent(client, registry, context_window=1400, max_output_tokens=256).run("Read the build log.")

        summaries = client.requests[2:]
        self.assertEqual(len(summaries), 3)
        sizes = [request_size(request) for request in summaries]
        self.assertGreater(sizes[0], sizes[1])
        self.assertGreater(sizes[1], sizes[2])
        self.assertEqual(len(registry.invocations), 1)

    def test_summary_rejection_does_not_resend_an_unchanged_request(self):
        client = Client(
            reply(calls=[tool_call("bash", {"command": "x"}, "1")]),
            ContextLengthExceeded("conversation too long"),
            ContextLengthExceeded("summary too long"),
        )
        with self.assertRaisesRegex(CompactionError, "rejected the smallest history summary request"):
            Agent(client, Registry()).run("task")
        self.assertEqual(len(client.requests), 3)

    def test_server_context_rejection_compacts_and_retries_without_replaying_tools(self):
        client = Client(
            reply(calls=[tool_call("bash", {"command": "x"}, "1")]),
            ContextLengthExceeded("overflow"),
            reply("First step completed."),
            reply("finished"),
        )
        registry = Registry()
        self.assertEqual(Agent(client, registry).run("Retain the first result."), "finished")

        self.assertEqual(len(registry.invocations), 1)
        self.assertEqual(client.requests[2][1], [])
        self.assertEqual(client.requests[0][1], client.requests[3][1])
        self.assertIn("First step completed.", client.requests[3][0][-1]["content"])

    def test_server_context_rejection_is_retried_at_most_once_per_turn(self):
        client = Client(
            reply(calls=[tool_call("bash", {"command": "x"}, str(i)) for i in range(2)]),
            ContextLengthExceeded("overflow"),
            reply("Both commands completed."),
            ContextLengthExceeded("overflow"),
        )
        registry = Registry()
        with self.assertRaisesRegex(ContextLimitError, "chat API rejected"):
            Agent(client, registry).run("task")

        self.assertEqual(len(client.requests), 4)
        self.assertEqual(len(registry.invocations), 2)

    def test_baseline_keeps_full_history_when_server_rejects_context(self):
        client = Client(
            reply(calls=[tool_call("bash", {"command": "x"}, "1")]),
            ContextLengthExceeded("overflow"),
        )
        with self.assertRaises(ContextLimitError):
            Agent(client, Registry(), mode="baseline").run("task")
        self.assertEqual(len(client.requests), 2)

    def test_repeated_compaction_carries_summary_and_only_complete_groups(self):
        client = Client(
            reply(calls=[tool_call("bash", {"command": "first"}, "first-id")]),
            reply("Keep the early fact: amber."),
            reply(calls=[tool_call("bash", {"command": "second"}, "second-id")]),
            reply("Amber; then second step."),
            reply("finished"),
        )
        fits = [True, False, True, True, False, True, True]
        with patch.object(Agent, "_fits", side_effect=fits):
            result = Agent(client, Registry(), context_window=100, max_output_tokens=20, keep_turns=0).run("retain context")
        self.assertEqual(result, "finished")
        compact_requests = [request for request in client.requests if request[1] == []]
        self.assertEqual(len(compact_requests), 2)
        first_payload = json.loads(compact_requests[0][0][1]["content"])
        second_payload = json.loads(compact_requests[1][0][1]["content"])
        self.assertEqual(first_payload["task"], "retain context")
        self.assertEqual(second_payload["task"], "retain context")
        self.assertEqual(first_payload["previous_summary"], "")
        self.assertEqual(first_payload["messages"][0]["tool_calls"][0]["id"], "first-id")
        self.assertEqual(second_payload["previous_summary"], "Keep the early fact: amber.")
        self.assertEqual(second_payload["messages"][0]["tool_calls"][0]["id"], "second-id")
        self.assertNotIn("first-id", json.dumps(second_payload["messages"]))
        self.assertEqual(client.requests[0][0][:2], client.requests[-1][0][:2])
        self.assertEqual(client.requests[0][1], client.requests[-1][1])

    def test_tool_from_loaded_skill_remains_available_after_compaction(self):
        client = Client(
            reply(calls=[tool_call("load_skill", {"name": "files"}, "load")]),
            reply("The files skill was loaded."),
            reply(calls=[tool_call("run_tool", {"name": "read_text", "arguments": {"path": "a"}}, "read")]),
            reply("done"),
        )
        registry = Registry()
        with patch.object(Agent, "_fits", side_effect=[True, False, True, True, True]):
            agent = Agent(client, registry, context_window=100, max_output_tokens=20, keep_turns=0)
            self.assertEqual(agent.run("read a file"), "done")
        self.assertEqual(registry.invocations[1][2], {"files"})

    def test_unshrinkable_prompt_raises_context_limit(self):
        client = Client()
        with patch("loola.agent.count_tokens", return_value=100):
            with self.assertRaises(ContextLimitError):
                Agent(client, Registry(), context_window=20, max_output_tokens=10).run("too large")
        self.assertEqual(client.requests, [])


if __name__ == "__main__":
    unittest.main()
