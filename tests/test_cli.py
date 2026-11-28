import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliTest(unittest.TestCase):
    def command(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "repo_docs_agent.cli", *args],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            capture_output=True, text=True, timeout=15,
        )

    def test_train_ask_and_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = str(Path(tmp) / "weights.json")
            fit = self.command("train", "--output", weights)
            self.assertEqual(fit.returncode, 0, fit.stderr)
            result = self.command("ask", "--repo", "examples/starling", "--weights", weights,
                                  "--json", "Which flag previews sync changes?")
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["evidence"]["citation"], "README.md:9-9")
            self.assertEqual([step["action"] for step in payload["trace"]], ["search", "read", "answer"])
            evaluation = self.command("evaluate", "--weights", weights, "--json")
            self.assertEqual(evaluation.returncode, 0, evaluation.stderr)
            self.assertEqual(set(json.loads(evaluation.stdout)), {"rules", "learned"})

    def test_missing_repo_is_an_actionable_error(self):
        result = self.command("ask", "--repo", "does-not-exist", "How do I start?")
        self.assertEqual(result.returncode, 2)
        self.assertIn("does-not-exist", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
