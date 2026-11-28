import unittest
from pathlib import Path

from repo_docs_agent.agent import RulesPolicy
from repo_docs_agent.evaluation import evaluate, load_tasks
from repo_docs_agent.policy import load_examples, train

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTest(unittest.TestCase):
    def test_holdout_is_disjoint_and_keeps_grounded_routing_quality(self):
        examples = load_examples(ROOT / "data/train.jsonl")
        tasks = load_tasks(ROOT / "data/holdout.jsonl")
        self.assertTrue({row.query.casefold() for row in examples}.isdisjoint(
            task.query.casefold() for task in tasks
        ))
        report = evaluate(tasks, ROOT / "examples",
                          {"rules": RulesPolicy(), "learned": train(examples)})
        learned = report["learned"]
        self.assertGreaterEqual(learned["successes"] / learned["cases"], 0.9)
        self.assertGreaterEqual(learned["first_actions_correct"] / learned["cases"], 0.9)
        self.assertEqual(learned["valid_citations"], learned["citations"])
        self.assertLessEqual(learned["mean_tool_calls"], report["rules"]["mean_tool_calls"])
