import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from evolving_agent.mcp_client import McpClient, ToolImage, ToolOutcome
from evolving_agent.model import ToolCall
from evolving_agent.session import Deadline, ToolAgentSession


class CoordinatedTools:
    def __init__(self) -> None:
        self.barrier = threading.Barrier(2)
        self.entered: list[str] = []
        self._lock = threading.Lock()

    def call(self, name, arguments):
        with self._lock:
            self.entered.append(arguments["value"])
        self.barrier.wait(timeout=1)
        return ToolOutcome(text=arguments["value"], is_error=False)


class ImageTools:
    def call(self, name, arguments):
        return ToolOutcome(
            text="Rendered screenshot.png (2 bytes, image/png)",
            is_error=False,
            images=(ToolImage(data=b"\x00\xff", mime_type="image/png"),),
        )


class RecordingTools:
    def __init__(self) -> None:
        self.entered: list[str] = []
        self.active = 0
        self.maximum_active = 0
        self._lock = threading.Lock()

    def call(self, name, arguments):
        with self._lock:
            self.entered.append(name)
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
        time.sleep(0.02)
        with self._lock:
            self.active -= 1
        return ToolOutcome(text=name, is_error=False)


class ParallelToolBatchTests(unittest.TestCase):
    def session(self, tools):
        return ToolAgentSession(
            model=None,
            tools=tools,
            deadline=Deadline(5),
            max_steps=2,
        )

    def test_read_only_batch_overlaps_and_preserves_output_order(self):
        tools = CoordinatedTools()
        calls = (
            ToolCall("one", "read_file", json.dumps({"value": "first"})),
            ToolCall("two", "fetch_url", json.dumps({"value": "second"})),
        )

        outputs = self.session(tools)._tool_outputs(calls)

        self.assertEqual(outputs, ["first", "second"])
        self.assertCountEqual(tools.entered, ["first", "second"])

    def test_image_observation_is_forwarded_as_multimodal_content(self):
        calls = (ToolCall("image", "inspect_image", "{}"),)

        outputs = self.session(ImageTools())._tool_outputs(calls)

        self.assertEqual(
            outputs,
            [[
                {
                    "type": "input_text",
                    "text": "Rendered screenshot.png (2 bytes, image/png)",
                },
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,AP8=",
                    "detail": "auto",
                },
            ]],
        )

    def test_single_reads_around_mutation_remain_strictly_serial(self):
        tools = RecordingTools()
        calls = (
            ToolCall("one", "read_file", "{}"),
            ToolCall("two", "write_file", "{}"),
            ToolCall("three", "read_file", "{}"),
        )

        outputs = self.session(tools)._tool_outputs(calls)

        self.assertEqual(outputs, ["read_file", "write_file", "read_file"])
        self.assertEqual(tools.entered, ["read_file", "write_file", "read_file"])
        self.assertEqual(tools.maximum_active, 1)

    def test_read_phases_overlap_without_crossing_mutation_fence(self):
        tools = RecordingTools()
        calls = (
            ToolCall("one", "code_map", "{}"),
            ToolCall("two", "inspect_data", "{}"),
            ToolCall("three", "write_file", "{}"),
            ToolCall("four", "workspace_diff", "{}"),
            ToolCall("five", "search_files", "{}"),
        )

        outputs = self.session(tools)._tool_outputs(calls)

        self.assertEqual(
            outputs,
            ["code_map", "inspect_data", "write_file", "workspace_diff", "search_files"],
        )
        # The write is entered only after the first executor has joined, and
        # the second executor is not created until the write returns.
        self.assertEqual(tools.entered[2], "write_file")
        self.assertEqual(tools.maximum_active, 2)

    def test_call_cap_does_not_serialize_valid_read_prefix(self):
        tools = RecordingTools()
        calls = tuple(
            ToolCall(str(index), "read_file", "{}") for index in range(25)
        )

        outputs = self.session(tools)._tool_outputs(calls)

        self.assertEqual(len(tools.entered), 24)
        self.assertGreater(tools.maximum_active, 1)
        self.assertIn("more than 24 calls", outputs[-1])


class ConcurrentServer:
    def __init__(self) -> None:
        self.barrier = threading.Barrier(2)

    def handle(self, request):
        self.barrier.wait(timeout=1)
        return {
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": {
                "content": [{"type": "text", "text": str(request["id"])}],
                "isError": False,
            },
        }


class ConcurrentMcpClientTests(unittest.TestCase):
    def test_out_of_order_safe_request_ids(self):
        client = McpClient(ConcurrentServer())
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(client.call, "read_file", {}) for _ in range(2)]
            results = [future.result() for future in futures]

        self.assertCountEqual([result.text for result in results], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
