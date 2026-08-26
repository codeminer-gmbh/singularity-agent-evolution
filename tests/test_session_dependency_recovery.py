import unittest

from evolving_agent.model import ModelUnavailableError
from evolving_agent.session import Deadline, ToolAgentSession, compact_history


class FailingReplies:
    def reply(self, *, conversation, tools=()):
        raise ModelUnavailableError("context_length_exceeded")


class UnusedTools:
    def call(self, name, arguments):  # pragma: no cover - failure occurs first
        raise AssertionError("no tool call expected")


class DependencyRecoveryTests(unittest.TestCase):
    def test_session_preserves_dependency_failure_for_outer_recovery(self):
        outcome = ToolAgentSession(
            FailingReplies(), UnusedTools(), deadline=Deadline(5), max_steps=2
        ).run(instructions="system", opening="task")

        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.dependency_error, "context_length_exceeded")
        self.assertEqual([item["role"] for item in outcome.conversation], ["system", "user"])

    def test_emergency_compaction_drops_whole_oversized_latest_exchange(self):
        conversation = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "useful earlier answer"},
            {"type": "function_call", "call_id": "large", "name": "read_file", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "large", "output": "x" * 10_000},
        ]

        compacted = compact_history(conversation, character_limit=500)

        # The matching call/output pair is atomic; neither half may leak into
        # a retry request rejected by strict Responses-compatible providers.
        self.assertEqual(compacted, conversation[:2])

    def test_normal_compaction_can_retain_a_single_oversized_exchange(self):
        conversation = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"type": "function_call", "call_id": "one", "name": "read_file", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "one", "output": "x" * 2_000},
        ]

        compacted = compact_history(
            conversation, character_limit=100, retain_oversized_newest=True
        )

        self.assertEqual(compacted, conversation)


if __name__ == "__main__":
    unittest.main()
