"""Image-bearing MCP results reach the model as multimodal tool output."""

import base64
import unittest
from collections.abc import Mapping, Sequence
from typing import Any

from evolving_agent.mcp_client import ToolImage, ToolOutcome
from evolving_agent.model import ModelReply, ToolCall
from evolving_agent.session import Deadline, ToolAgentSession, _observe


class _ImageTools:
    def __init__(self, outcome: ToolOutcome) -> None:
        self.outcome = outcome

    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        return self.outcome


class _InspectingModel:
    def __init__(self) -> None:
        self.conversations: list[Sequence[Mapping[str, Any]]] = []

    def reply(self, *, conversation: Sequence[Mapping[str, Any]], tools: Sequence[Any] = ()) -> ModelReply:
        self.conversations.append(conversation)
        if len(self.conversations) == 1:
            return ModelReply(
                "",
                (ToolCall("image-call", "inspect_image", '{"path":"plot.png"}'),),
                ({"type": "function_call", "call_id": "image-call", "name": "inspect_image", "arguments": '{"path":"plot.png"}'},),
            )
        return ModelReply("I can see the plot.", ())


class MultimodalToolOutputTests(unittest.TestCase):
    def test_image_outcome_becomes_text_and_data_url_parts(self) -> None:
        pixels = b"small-png-payload"
        result = _observe(
            _ImageTools(ToolOutcome("Rendered plot.png", False, (ToolImage(pixels, "image/png"),))),
            ToolCall("call-1", "inspect_image", '{"path":"plot.png"}'),
        )

        self.assertIsInstance(result, list)
        assert isinstance(result, list)
        self.assertEqual(result[0], {"type": "input_text", "text": "Rendered plot.png"})
        self.assertEqual(result[1]["type"], "input_image")
        self.assertEqual(
            result[1]["image_url"],
            "data:image/png;base64," + base64.b64encode(pixels).decode("ascii"),
        )

    def test_session_carries_multimodal_output_to_next_exchange(self) -> None:
        model = _InspectingModel()
        session = ToolAgentSession(
            model,
            _ImageTools(ToolOutcome("The requested image.", False, (ToolImage(b"pixels", "image/webp"),))),
            deadline=Deadline(5),
            max_steps=2,
        )

        outcome = session.run(instructions="inspect", opening="look")

        self.assertTrue(outcome.finished)
        output = model.conversations[1][-1]
        self.assertEqual(output["type"], "function_call_output")
        self.assertEqual(output["call_id"], "image-call")
        self.assertEqual(output["output"][1]["type"], "input_image")
        self.assertTrue(output["output"][1]["image_url"].startswith("data:image/webp;base64,"))

    def test_malformed_alternate_adapter_image_is_contained(self) -> None:
        # The public Tools protocol may be implemented without McpToolClient;
        # retain MCP's MIME and size/type safety at this final provider boundary.
        outcome = ToolOutcome("bad", False, (ToolImage(b"pixels", "image/svg+xml"),))
        result = _observe(
            _ImageTools(outcome),
            ToolCall("call-1", "inspect_image", "{}"),
        )
        self.assertIn("invalid image", result)

    def test_text_only_results_keep_the_original_string_shape(self) -> None:
        result = _observe(
            _ImageTools(ToolOutcome("ordinary observation", False)),
            ToolCall("call-1", "read_file", "{}"),
        )
        self.assertEqual(result, "ordinary observation")


if __name__ == "__main__":
    unittest.main()
