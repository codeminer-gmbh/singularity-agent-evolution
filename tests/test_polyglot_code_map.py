import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import WorkspaceTools
from evolving_agent.workspace import Workspace


class PolyglotCodeMapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "src").mkdir()
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_maps_typescript_functions_classes_methods_and_arrows(self) -> None:
        (self.root / "src" / "client.ts").write_text(
            '''// function decoy() {}
export interface Options {
  retries: number;
}
export class Client {
  async fetch(url: string): Promise<string> {
    return "class Fake { nope() {} }";
  }
}
export function create(options: Options): Client {
  return new Client();
}
export const normalize = (value: string) => value.trim();
''',
            encoding="utf-8",
        )
        result = self.tools.call("code_map", {"path": "src/client.ts"})

        self.assertIn("src/client.ts:2-4: interface Options", result)
        self.assertIn("src/client.ts:5-9: class Client", result)
        self.assertIn("src/client.ts:6-8: method Client.fetch(url: string)", result)
        self.assertIn("src/client.ts:10-12: function create(options: Options)", result)
        self.assertIn("src/client.ts:13: function normalize(value: string)", result)
        self.assertNotIn("decoy", result)
        self.assertNotIn("Fake", result)

    def test_maps_go_and_rust_and_filters_across_a_tree(self) -> None:
        (self.root / "src" / "server.go").write_text(
            '''package server

type Server struct { Name string }
type Runner interface { Run() error }
func NewServer(name string) *Server { return &Server{Name: name} }
func (s *Server) Start(port int) error { return nil }
''', encoding="utf-8")
        (self.root / "src" / "worker.rs").write_text(
            '''pub struct Worker { id: u64 }
pub trait Runnable { fn run(&self); }
pub async fn dispatch(worker: Worker) -> Result<(), Error> {
    Ok(())
}
fn hidden() {}
''', encoding="utf-8")

        result = self.tools.call("code_map", {"path": "src"})
        self.assertIn("struct Server", result)
        self.assertIn("function NewServer(name string) *Server", result)
        self.assertIn("method Server.Start(port int) error", result)
        self.assertIn("struct Worker", result)
        self.assertIn("trait Runnable", result)
        self.assertIn("async function dispatch(worker: Worker) -> Result<(), Error>", result)

        filtered = self.tools.call("code_map", {"path": "src", "query": "dispatch"})
        self.assertIn("dispatch", filtered)
        self.assertNotIn("NewServer", filtered)

    def test_pattern_can_select_one_supported_language(self) -> None:
        (self.root / "src" / "one.js").write_text("function javascript() {}\n")
        (self.root / "src" / "two.go").write_text("func Golang() {}\n")
        result = self.tools.call("code_map", {"path": "src", "pattern": "*.go"})
        self.assertIn("Golang", result)
        self.assertNotIn("javascript", result)


if __name__ == "__main__":
    unittest.main()
