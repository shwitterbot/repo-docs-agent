import unittest

from repo_docs_agent.agent import Action, RulesPolicy, run
from repo_docs_agent.index import Evidence, Index


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.evidence = Evidence("serve.md", 6, 6, "The default HTTP port is 7788.")
        self.index = Index({"serve.md": (self.evidence,)})

    def test_search_read_then_quote(self):
        result = run(self.index, RulesPolicy(), "What is the default HTTP port?")
        self.assertEqual(result.evidence, self.evidence)
        self.assertEqual([step.action for step in result.trace], ["search", "read", "answer"])

    def test_direct_read_stays_in_named_file(self):
        result = run(self.index, RulesPolicy(), "What is the HTTP port in missing.md?")
        self.assertEqual(result.status, "abstained")
        self.assertEqual([step.action for step in result.trace], ["read", "abstain"])

    def test_no_evidence_results_in_abstention(self):
        result = run(self.index, RulesPolicy(), "How many pancakes can it bake?")
        self.assertEqual(result.status, "abstained")
        self.assertEqual([step.action for step in result.trace], ["search", "abstain"])

    def test_policy_cannot_answer_before_read(self):
        class PrematureAnswer:
            def choose(self, state):
                return Action.ANSWER

        result = run(self.index, PrematureAnswer(), "What is the default HTTP port?")
        self.assertIsNone(result.evidence)
        self.assertIn("blocked", result.trace[0].observation)
