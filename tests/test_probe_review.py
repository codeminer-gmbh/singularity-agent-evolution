"""Tests for the probe draft-review-deliver workflow."""

import unittest
from collections.abc import Mapping, Sequence
from typing import Any

from evolving_agent.model import ModelReply, ToolCall
from evolving_agent.modes import _review_probe_answer
from evolving_agent.session import Deadline, ToolAgentSession


class _NoTools:
    def call(self, name: str, arguments: Mapping[str, Any]):  # pragma: no cover
        raise AssertionError("no tool call was expected")


class _Replies:
    def __init__(self, replies: Sequence[ModelReply]) -> None:
        self.replies = list(replies)
        self.conversations: list[list[Mapping[str, Any]]] = []

    def reply(self, *, conversation, tools=()):
        self.conversations.append(list(conversation))
        return self.replies.pop(0)


class ProbeReviewTests(unittest.TestCase):
    def test_finished_session_retains_candidate_turn_for_review(self) -> None:
        model = _Replies([ModelReply("candidate answer", ())])
        outcome = ToolAgentSession(
            model, _NoTools(), deadline=Deadline(10), max_steps=2
        ).run(instructions="system", opening="question")

        self.assertTrue(outcome.finished)
        self.assertEqual(
            outcome.conversation[-1],
            {"role": "assistant", "content": "candidate answer"},
        )

    def test_review_can_replace_candidate_and_sees_it(self) -> None:
        model = _Replies([ModelReply("corrected complete answer", ())])
        history = (
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "candidate"},
        )

        answer, reviewed = _review_probe_answer(
            model, "candidate", history, Deadline(10)
        )

        self.assertTrue(reviewed)
        self.assertEqual(answer, "corrected complete answer")
        self.assertEqual(model.conversations[0][-2], history[-1])
        self.assertIn("Return only the complete answer", model.conversations[0][-1]["content"])

    def test_failed_review_preserves_completed_candidate(self) -> None:
        call = ToolCall("call-1", "read_file", "{}")
        model = _Replies([ModelReply("I need a tool", (call,))])

        answer, reviewed = _review_probe_answer(
            model,
            "safe candidate",
            ({"role": "assistant", "content": "safe candidate"},),
            Deadline(10),
        )

        self.assertFalse(reviewed)
        self.assertEqual(answer, "safe candidate")

    def test_expired_deadline_skips_review(self) -> None:
        model = _Replies([ModelReply("should not be used", ())])

        answer, reviewed = _review_probe_answer(
            model, "candidate", (), Deadline(-1)
        )

        self.assertEqual((answer, reviewed), ("candidate", False))
        self.assertEqual(model.conversations, [])


if __name__ == "__main__":
    unittest.main()
