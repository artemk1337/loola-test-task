import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from loola.tools import make_registry, run_bash


def call(name, arguments, call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class ToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)
        self.registry = make_registry(self.workspace)

    def tearDown(self):
        self.temp.cleanup()

    def invoke(self, name, arguments, *, mode="lazy", loaded=None):
        return self.registry.execute(call(name, arguments), mode, loaded or set())

    def test_files_are_allowlisted_and_skill_is_loaded_once(self):
        (self.workspace / "allowed.txt").write_text("hello", encoding="utf-8")
        outside = self.workspace.parent / (self.workspace.name + "-outside.txt")
        outside.write_text("outside", encoding="utf-8")
        self.addCleanup(outside.unlink, missing_ok=True)

        before_load = self.invoke("read_text", {"path": "allowed.txt"})
        self.assertFalse(before_load["ok"])
        before_load = self.invoke("run_tool", {"name": "read_text", "arguments": {"path": "allowed.txt"}})
        self.assertEqual(before_load["error"], "skill_not_loaded")
        loaded = self.invoke("load_skill", {"name": "files"})
        self.assertTrue(loaded["ok"])
        self.assertEqual(loaded["name"], "files")
        self.assertTrue(loaded["instructions"])
        self.assertEqual([tool["function"]["name"] for tool in loaded["tools"]], ["read_text"])
        repeated = self.invoke("load_skill", {"name": "files"})
        self.assertEqual(repeated, loaded)

        result = self.invoke("run_tool", {"name": "read_text", "arguments": {"path": "allowed.txt"}}, loaded={"files"})
        self.assertEqual(result["output"], "hello")
        for path in ("../" + outside.name, str(outside)):
            result = self.invoke("run_tool", {"name": "read_text", "arguments": {"path": path}}, loaded={"files"})
            self.assertFalse(result["ok"], path)

    def test_unknown_tool_and_bad_arguments_are_errors(self):
        cases = (
            ("missing", {}, set(), "unknown_tool"),
            ("load_skill", {"name": "missing"}, set(), "unknown_skill"),
            ("run_tool", {"name": "missing", "arguments": {}}, set(), "unknown_tool"),
            ("run_tool", {"name": "read_text", "arguments": {"unknown": "x"}}, {"files"}, "invalid_arguments"),
        )
        for tool_name, arguments, loaded, expected in cases:
            with self.subTest(tool=tool_name, arguments=arguments):
                result = self.invoke(tool_name, arguments, loaded=loaded)
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"], expected)

        malformed = self.registry.execute({
            "id": "bad",
            "type": "function",
            "function": {"name": "read_text", "arguments": "{"},
        }, "lazy", {"files"})
        self.assertEqual(malformed["error"], "invalid_json")

    def test_read_text_success(self):
        (self.workspace / "note.txt").write_text("line one\nline two", encoding="utf-8")
        result = self.invoke("run_tool", {"name": "read_text", "arguments": {"path": "note.txt"}}, loaded={"files"})
        self.assertEqual(result, {"ok": True, "output": "line one\nline two"})

    def test_baseline_and_eager_schemas(self):
        baseline = [schema["function"]["name"] for schema in self.registry.schemas("baseline")]
        eager = [schema["function"]["name"] for schema in self.registry.schemas("eager")]
        self.assertEqual(baseline, ["bash"])
        self.assertEqual(eager, ["bash", "read_text"])

    def test_bash_reports_nonzero_status_and_caps_large_output(self):
        result = run_bash("printf large; exit 7", self.workspace, max_output_bytes=3)
        self.assertFalse(result["ok"])
        self.assertEqual(result["exit_code"], 7)
        self.assertEqual(result["output"], "lar\n[output clipped]")

    def test_bash_timeout_is_an_error_without_retry(self):
        result = run_bash("sleep 10", self.workspace, timeout=0.01)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "timeout")

        with patch("loola.tools.run_bash", return_value=result) as runner:
            registry = make_registry(self.workspace)
            self.assertEqual(registry.execute(call("bash", {"command": "sleep 10"}), "lazy", set()), result)
        runner.assert_called_once_with(command="sleep 10", workspace=self.workspace.resolve())


if __name__ == "__main__":
    unittest.main()
