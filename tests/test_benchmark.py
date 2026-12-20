import unittest

from loola.benchmark import run_benchmark


class BenchmarkTest(unittest.TestCase):
    def test_offline_end_to_end_comparison(self):
        report = run_benchmark()

        self.assertEqual(report["baseline"]["status"], "failure")
        self.assertIn("context limit", report["baseline"]["reason"])
        self.assertEqual(report["baseline"]["verification"]["ok"], False)
        self.assertEqual(report["lazy"]["status"], "success", report["lazy"].get("reason"))
        self.assertTrue(report["lazy"]["verification"]["ok"])
        self.assertGreaterEqual(report["lazy"]["requests"], 12)
        self.assertGreater(report["lazy"]["compactions"], 0)
        self.assertTrue(report["lazy"]["stable_prefix"])
        self.assertFalse(report["lazy"]["protocol_errors"])
        self.assertGreater(report["lazy"]["request_tokens"], 0)
        self.assertGreater(report["lazy"]["completion_tokens"], 0)
        self.assertGreater(report["lazy"]["peak_request_tokens"], 0)
        self.assertGreater(report["cold_prompt"]["eager"]["tokens"], report["cold_prompt"]["lazy"]["tokens"])
        self.assertEqual(report["cold_prompt"]["eager"]["skills"], report["cold_prompt"]["lazy"]["skills"])


if __name__ == "__main__":
    unittest.main()
