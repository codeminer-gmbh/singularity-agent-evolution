"""Regression tests for recovery in the model/tool loop."""

import unittest

from evolving_agent.model import ModelReply, ToolCall
from evolving_agent.session import Deadline, ToolAgentSession


class _Replies:
    def __init__(self) -> None:
        self.calls = 0
        self.observations = []

    def reply(self, *, conversation, tools=()):
        self.calls += 1
        if self.calls == 1:
            return ModelReply(
                text="",
                tool_calls=(ToolCall("call-1", "broken_tool", "{}"),),
                output=({"type": "function_call", "call_id": "call-1"},),
            )
        self.observations = [
            item["output"]
            for item in conversation
            if item.get("type") == "function_call_output"
        ]
        return ModelReply(text="recovered answer", tool_calls=())


class _CrashingTools:
    def call(self, name, arguments):
        raise RuntimeError("temporary tool failure")


class ToolAgentSessionTests(unittest.TestCase):
    def test_unexpected_tool_exception_is_returned_to_the_model(self) -> None:
        replies = _Replies()
        outcome = ToolAgentSession(
            replies, _CrashingTools(), deadline=Deadline(5), max_steps=2
        ).run(instructions="test", opening="test")

        self.assertTrue(outcome.finished)
        self.assertEqual("recovered answer", outcome.summary)
        self.assertEqual(2, outcome.steps)
        self.assertEqual(1, len(replies.observations))
        self.assertIn("RuntimeError: temporary tool failure", replies.observations[0])


if __name__ == "__main__":
    unittest.main()
