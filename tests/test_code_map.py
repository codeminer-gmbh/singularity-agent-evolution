import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class CodeMapToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "pkg").mkdir()
        (self.root / "pkg" / "api.py").write_text(
            '''"""Public API."""
import os

MAX_RETRIES: int = 3
_private = 2

class Client:
    """Makes requests to the service."""
    timeout = 5

    def fetch(self, url: str, *, retry: bool = True) -> bytes:
        """Fetch one resource."""
        return b""

async def serve(port: int = 8000) -> None:
    """Start the server."""
    return None
''',
            encoding="utf-8",
        )
        (self.root / "pkg" / "broken.py").write_text("def nope(:\n", encoding="utf-8")
        (self.root / "other.py").write_text(
            "def helper(value):\n    return value\n", encoding="utf-8"
        )
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_extracts_signatures_docs_classes_and_public_constants(self) -> None:
        result = self.tools.call("code_map", {"path": "pkg/api.py"})

        self.assertIn('pkg/api.py:1: module api — Public API.', result)
        self.assertIn('pkg/api.py:4: constant MAX_RETRIES: int', result)
        self.assertIn('pkg/api.py:7-13: class Client — Makes requests to the service.', result)
        self.assertIn(
            'pkg/api.py:11-13: method Client.fetch(self, url: str, *, retry: bool=True) -> bytes — Fetch one resource.',
            result,
        )
        self.assertIn('pkg/api.py:15-17: async function serve(port: int=8000) -> None', result)
        self.assertNotIn("_private", result)
        self.assertNotIn("timeout", result)

    def test_scope_pattern_query_parse_warning_and_paging(self) -> None:
        filtered = self.tools.call(
            "code_map", {"path": "pkg", "pattern": "*.py", "query": "fetch"}
        )
        self.assertIn("Client.fetch", filtered)
        self.assertNotIn("MAX_RETRIES", filtered)
        self.assertIn("parse warning", filtered)

        first = self.tools.call("code_map", {"max_results": 2})
        self.assertIn("next_start=3", first)
        second = self.tools.call("code_map", {"max_results": 2, "start": 3})
        first_symbols = [line for line in first.splitlines() if not line.startswith("[")]
        second_symbols = [line for line in second.splitlines() if not line.startswith("[")]
        self.assertFalse(set(first_symbols) & set(second_symbols))

    def test_bad_inputs_and_non_python_file_are_actionable(self) -> None:
        (self.root / "notes.txt").write_text("hello", encoding="utf-8")
        empty = self.tools.call("code_map", {"path": "notes.txt"})
        self.assertIn("No matching Python symbols", empty)
        with self.assertRaisesRegex(ToolFailureError, "does not exist"):
            self.tools.call("code_map", {"path": "missing"})
        with self.assertRaisesRegex(ToolFailureError, "must not be blank"):
            self.tools.call("code_map", {"query": "  "})
        with self.assertRaisesRegex(ToolFailureError, "no greater than 500"):
            self.tools.call("code_map", {"max_results": 501})

    def test_maps_polyglot_tree_and_filters_by_symbol(self) -> None:
        (self.root / "web.ts").write_text(
            """export interface Request { url: string }
export async function fetchOne(url: string): Promise<void> {
  if (url) { console.log(url) }
}
export const decode = (value: string) => value;
""",
            encoding="utf-8",
        )
        (self.root / "server.go").write_text(
            """package main
type Server struct{}
func (s *Server) Serve(port int) error { return nil }
func main() {}
""",
            encoding="utf-8",
        )
        (self.root / "lib.rs").write_text(
            """pub struct Client;
impl Client {
    pub async fn send(&self) {}
}
pub trait Transport {}
""",
            encoding="utf-8",
        )

        result = self.tools.call("code_map", {"pattern": "*.*"})
        self.assertIn("web.ts:1: interface Request", result)
        self.assertIn("web.ts:2: function fetchOne", result)
        self.assertIn("web.ts:5: function decode", result)
        self.assertNotIn("function if", result)
        self.assertIn("server.go:2: type Server", result)
        self.assertIn("server.go:3: method Serve", result)
        self.assertIn("server.go:4: function main", result)
        self.assertIn("lib.rs:1: struct Client", result)
        self.assertIn("lib.rs:3: function send", result)
        self.assertIn("lib.rs:5: trait Transport", result)

        filtered = self.tools.call("code_map", {"query": "transport"})
        self.assertIn("trait Transport", filtered)
        self.assertNotIn("struct Client", filtered)

    def test_maps_jvm_c_ruby_and_shell_without_mapping_calls(self) -> None:
        samples = {
            "Service.java": """public class Service {
  public String load(int id) {
    consume(id);
    return \"ok\";
  }
}
""",
            "worker.kt": """data class Job(val id: Int)
suspend fun runJob(job: Job): Unit { println(job) }
""",
            "native.c": """typedef struct Item { int id; } Item;
static int count_items(Item *items) { return 0; }
""",
            "task.rb": """module Tasks
  class Runner
    def run(value)
    end
  end
end
""",
            "build.sh": """#!/bin/sh
readonly ROOT=/tmp
build_image() {
  echo ok
}
""",
        }
        for name, source in samples.items():
            (self.root / name).write_text(source, encoding="utf-8")

        result = self.tools.call("code_map", {"pattern": "*.*"})
        for expected in (
            "class Service", "function load", "class Job", "function runJob",
            "type Item", "function count_items", "module Tasks", "class Runner",
            "function run", "constant ROOT", "function build_image",
        ):
            self.assertIn(expected, result)
        self.assertNotIn("function consume", result)
        self.assertNotIn("function println", result)

    def test_unsupported_and_binary_source_are_handled(self) -> None:
        (self.root / "ignored.txt").write_text("def not_source(): pass", encoding="utf-8")
        (self.root / "bad.ts").write_bytes(b"export function ok() {}\n\xff")
        result = self.tools.call("code_map", {})
        self.assertNotIn("not_source", result)
        self.assertIn("bad.ts: cannot decode source as UTF-8", result)
        self.assertIn("parse warning", result)

    def test_definition_is_published_with_navigation_controls(self) -> None:
        definition = next(d for d in self.tools.definitions() if d.name == "code_map")
        self.assertEqual(
            set(definition.input_schema["properties"]),
            {"path", "pattern", "query", "start", "max_results"},
        )
        self.assertEqual(definition.input_schema["properties"]["max_results"]["maximum"], 500)


if __name__ == "__main__":
    unittest.main()
