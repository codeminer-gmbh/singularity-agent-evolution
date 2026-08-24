"""Regression tests for the stateless Responses history compactor."""

import unittest

from evolving_agent.session import _HISTORY_LIMIT, _recent


class RecentHistoryTests(unittest.TestCase):
    def test_keeps_a_large_parallel_tool_turn_when_cut_hits_its_outputs(self) -> None:
        """All observations survive when calls and outputs exceed the limit."""
        conversation = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "question"},
        ]
        identifiers = [f"call-{number}" for number in range(_HISTORY_LIMIT)]
        conversation.extend(
            {
                "type": "function_call",
                "call_id": identifier,
                "name": "read_file",
                "arguments": "{}",
            }
            for identifier in identifiers
        )
        conversation.extend(
            {
                "type": "function_call_output",
                "call_id": identifier,
                "output": "observation",
            }
            for identifier in identifiers
        )

        recent = _recent(conversation)

        self.assertEqual(recent[:2], conversation[:2])
        self.assertEqual(
            {item["call_id"] for item in recent if item.get("type") == "function_call"},
            set(identifiers),
        )
        self.assertEqual(
            {item["call_id"] for item in recent if item.get("type") == "function_call_output"},
            set(identifiers),
        )

    def test_discards_an_output_without_any_matching_call(self) -> None:
        """Malformed or truncated history cannot leave a dangling output."""
        conversation = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "question"},
            {"role": "user", "content": "older context"},
            {"type": "function_call_output", "call_id": "missing", "output": "old"},
        ] + [{"role": "user", "content": str(index)} for index in range(_HISTORY_LIMIT - 1)]

        recent = _recent(conversation)

        self.assertNotIn("missing", [item.get("call_id") for item in recent])


if __name__ == "__main__":
    unittest.main()
