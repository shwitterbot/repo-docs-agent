import math
import tempfile
import unittest
from pathlib import Path

from repo_docs_agent.agent import Action, State
from repo_docs_agent.policy import LearnedPolicy, load_examples, mean_loss, train

DATA = Path(__file__).resolve().parents[1] / "data" / "train.jsonl"


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = load_examples(DATA)
        cls.policy = train(cls.examples)

    def test_training_reduces_loss_from_uniform_baseline(self):
        self.assertLess(mean_loss(self.policy, self.examples), math.log(4) / 5)

    def test_model_routes_new_queries_by_file_state(self):
        self.assertEqual(self.policy.choose(State("Is daylight saving supported?")), Action.SEARCH)
        query = "What is the retry ceiling in retries.md?"
        self.assertEqual(self.policy.choose(State(query, explicit="retries.md", known_file=True)), Action.READ)
        self.assertEqual(self.policy.choose(State(query, explicit="retries.md")), Action.ABSTAIN)

    def test_json_round_trip_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            self.policy.save(path)
            original = path.read_bytes()
            self.assertEqual(LearnedPolicy.load(path).weights, self.policy.weights)
            train(self.examples).save(path)
            self.assertEqual(path.read_bytes(), original)
            path.write_text('{"schema": 99, "weights": {}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid policy artifact"):
                LearnedPolicy.load(path)

    def test_rejects_untyped_training_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"query":"x","stage":"start","file_status":"none",'
                            '"supported":"False","action":"search"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                load_examples(path)
