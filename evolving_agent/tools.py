"""The capabilities this agent has: reading, writing and running things.

The tools are declared here, once, as data — a name, a description and a JSON
Schema for the arguments — and are implemented against the workspace and the
command runner. The MCP server publishes exactly this list, so what a model is
told it can do and what the agent can actually do cannot drift apart.

Every failure is a :class:`ToolFailureError` carrying a sentence the model can act
on. That is the difference between a tool that teaches and one that merely
refuses: "that path leaves the workspace" gets a corrected second attempt, an
unhandled exception ends the run.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from evolving_agent.archives import ArchiveError, inspect_archive
from evolving_agent.code_map import iter_source_paths, source_symbols
from evolving_agent.commands import CommandRunner
from evolving_agent.documents import (
    DocumentError,
    extract_document,
    extract_pdf_page_layout,
    page_text,
    search_document_text,
)
from evolving_agent.data import DataError, inspect_data
from evolving_agent.data_query import query_data
from evolving_agent.document_images import DocumentImageError, extract_document_image
from evolving_agent.images import ImageError, inspect_raster, render_raster_view
from evolving_agent.notebooks import NotebookError, extract_notebook, extract_notebook_image
from evolving_agent.patches import PatchError, prepare_unified_diff
from evolving_agent.pdf import extract_pdf
from evolving_agent.pdf_images import PdfImageError, extract_pdf_image
from evolving_agent.web import WebFetchError, download_url, fetch_url, web_search
from evolving_agent.workspace import (
    DiffKind,
    ExactTextEdit,
    Workspace,
    WorkspaceError,
    WorkspaceManifest,
)

_MAX_LISTING_CHARACTERS = 8_000
_MAX_CODE_MAP_CHARACTERS = 16_000
_MAX_BATCH_EDITS = 50
_MAX_COMMAND_STDIN_CHARACTERS = 250_000
_MAX_COMMAND_ENVIRONMENT_VARIABLES = 100
_MAX_COMMAND_ENVIRONMENT_CHARACTERS = 64_000
_MAX_IMAGE_BYTES = 10_000_000
_MAX_DATA_BYTES = 32_000_000
_MAX_DIFF_CHARACTERS = 12_000


@dataclass(frozen=True)
class ImageResult:
    """A visual observation returned by a tool, before MCP serialization."""

    data: bytes
    mime_type: str
    description: str


class ToolFailureError(Exception):
    """A tool could not do what it was asked, for a reason worth reporting."""


@dataclass(frozen=True)
class ToolDefinition:
    """One capability, as it is published to a model."""

    name: str
    description: str
    input_schema: dict[str, Any]


class WorkspaceTools:
    """Reads, writes and runs things, all inside one workspace."""

    def __init__(self, workspace: Workspace, commands: CommandRunner) -> None:
        """Hold the tree the tools work in and the runner they execute through.

        Args:
            workspace: The contained directory every path is resolved against.
            commands: How a command is run, bounded and cleaned.

        """
        self._workspace = workspace
        self._commands = commands
        # This works even when a task workspace is not a git repository.
        # Keep the immutable baseline private so callers cannot reset the audit.
        self._baseline: WorkspaceManifest = workspace.snapshot()

    def definitions(self) -> tuple[ToolDefinition, ...]:
        """Return every tool this agent publishes, in a stable order."""
        return (
            ToolDefinition(
                name="list_files",
                description=(
                    "List workspace files with sizes. Supports a file or directory scope, "
                    "recursive or immediate-only listing, shell-style filtering, and "
                    "result pagination; call again with next_start when more results exist."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File or directory to list; defaults to the workspace root.",
                            "default": ".",
                        },
                        "recursive": {
                            "type": "boolean",
                            "description": "Include all descendants; defaults to true.",
                            "default": True,
                        },
                        "pattern": {
                            "type": "string",
                            "minLength": 1,
                            "description": (
                                "Optional case-sensitive shell pattern matched against paths "
                                "relative to the requested directory (for example '*.py' or "
                                "'tests/test_*.py')."
                            ),
                        },
                        "start": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based matching result; defaults to 1.",
                            "default": 1,
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 500,
                            "description": "Maximum files to return; defaults to 200.",
                            "default": 200,
                        },
                    },
                    "required": [],
                },
            ),
            ToolDefinition(
                name="code_map",
                description=(
                    "Map source structure without executing it. Uses Python's AST and "
                    "dependency-free declaration maps for JavaScript/TypeScript, Go, Rust, "
                    "Java/Kotlin/Scala, C/C++/C#, Ruby, and shell. Lists modules, types, "
                    "functions, methods, constants, signatures, source ranges, and Python "
                    "docstrings. Use this first to understand an unfamiliar codebase; "
                    "paginate large results with start."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Source file or directory to map; defaults to the workspace root.",
                            "default": ".",
                        },
                        "pattern": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Optional shell pattern for paths, such as 'src/*.py'.",
                        },
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Optional case-insensitive filter over rendered symbols.",
                        },
                        "start": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based matching symbol; defaults to 1.",
                            "default": 1,
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 500,
                            "description": "Maximum symbols to return; defaults to 200.",
                            "default": 200,
                        },
                    },
                    "required": [],
                },
            ),
            ToolDefinition(
                name="inspect_image",
                description=(
                    "Show a PNG, JPEG, GIF, or WebP workspace image to the model. "
                    "Use this to visually inspect screenshots, plots, diagrams, and photos; "
                    "binary images cannot be understood with read_file. Optional pixel crop "
                    "coordinates zoom into small text or a region; supply x, y, width, and "
                    "height together. max_dimension bounds the returned view."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Image path relative to the workspace."},
                        "x": {"type": "integer", "minimum": 0, "description": "Crop left edge in source pixels."},
                        "y": {"type": "integer", "minimum": 0, "description": "Crop top edge in source pixels."},
                        "width": {"type": "integer", "minimum": 1, "description": "Crop width in source pixels."},
                        "height": {"type": "integer", "minimum": 1, "description": "Crop height in source pixels."},
                        "max_dimension": {
                            "type": "integer",
                            "minimum": 64,
                            "maximum": 2048,
                            "default": 2048,
                            "description": "Longest side of a cropped/resized view; defaults to 2048.",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="inspect_pdf_image",
                description=(
                    "Visually inspect an embedded raster image from a PDF without extracting "
                    "files. Useful for scanned PDFs, charts, diagrams, and photographs that "
                    "read_document cannot interpret. Images use 1-based PDF object order; "
                    "the result reports the total so call again with the next image_index."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "PDF path relative to the workspace.",
                        },
                        "image_index": {
                            "type": "integer",
                            "minimum": 1,
                            "default": 1,
                            "description": "1-based inspectable embedded image; defaults to 1.",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="inspect_document_image",
                description=(
                    "Visually inspect an embedded raster image from a DOCX, PPTX, XLSX, "
                    "EPUB, or OpenDocument file without extracting it. Use this for photos, "
                    "charts, and slide diagrams that read_document cannot interpret. Images "
                    "use 1-based package order; the result reports the total and member name."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Packaged document path relative to the workspace.",
                        },
                        "image_index": {
                            "type": "integer",
                            "minimum": 1,
                            "default": 1,
                            "description": "1-based inspectable embedded image; defaults to 1.",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="inspect_data",
                description=(
                    "Inspect CSV, TSV, JSON, JSONL, XLSX, or SQLite data without executing it. "
                    "Returns format/schema summaries and a paginated row preview. Format is "
                    "normally inferred; for SQLite or XLSX, omit table first to list tables/sheets."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Dataset path relative to the workspace.",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["auto", "csv", "tsv", "json", "jsonl", "xlsx", "sqlite"],
                            "description": "Format override; defaults to auto detection.",
                            "default": "auto",
                        },
                        "table": {
                            "type": "string",
                            "minLength": 1,
                            "description": "SQLite table/view or XLSX worksheet to preview; omit to list available names.",
                        },
                        "start_row": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based data row or record; defaults to 1.",
                            "default": 1,
                        },
                        "max_rows": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "description": "Preview rows to return; defaults to 20.",
                            "default": 20,
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="query_data",
                description=(
                    "Run a bounded read-only SQL query over CSV, TSV, JSON, JSONL, XLSX, or SQLite data. "
                    "Delimited/JSON inputs are table 'data'; XLSX sheets and SQLite tables keep their names. "
                    "Useful for filtering, grouping, cross-sheet joins, and exact aggregates."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Dataset path relative to the workspace."},
                        "query": {"type": "string", "minLength": 1, "description": "One read-only SQLite SELECT or WITH query."},
                        "format": {
                            "type": "string",
                            "enum": ["auto", "csv", "tsv", "json", "jsonl", "xlsx", "sqlite"],
                            "default": "auto",
                            "description": "Format override; defaults to auto detection.",
                        },
                        "max_rows": {
                            "type": "integer", "minimum": 1, "maximum": 200, "default": 100,
                            "description": "Maximum result rows; defaults to 100.",
                        },
                    },
                    "required": ["path", "query"],
                },
            ),
            ToolDefinition(
                name="search_files",
                description=(
                    "Search text in a workspace file or directory. Supports literal or regular-expression "
                    "queries, file filtering, and stable result pagination. Returns matching path, line, "
                    "column, and bounded line text."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Non-empty literal text or regular expression to find.",
                        },
                        "path": {
                            "type": "string",
                            "description": "File or directory to search; defaults to the whole workspace.",
                            "default": ".",
                        },
                        "case_sensitive": {
                            "type": "boolean",
                            "description": "Whether letter case must match; defaults to true.",
                            "default": True,
                        },
                        "regex": {
                            "type": "boolean",
                            "description": "Interpret query as a Python regular expression; defaults to false.",
                            "default": False,
                        },
                        "path_pattern": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Optional shell-style pattern for workspace-relative file paths, such as '*.py' or 'src/*.ts'.",
                        },
                        "start": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based matching line to return; defaults to 1.",
                            "default": 1,
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 200,
                            "description": "Maximum matching lines to return; defaults to 200.",
                            "default": 200,
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolDefinition(
                name="workspace_diff",
                description=(
                    "Show files changed since this tool session began, without requiring git. "
                    "Reports additions, modifications, deletions, type changes, byte sizes, and "
                    "text line counts; supports path scoping and pagination. Use this before "
                    "finishing to audit the complete change set."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File or directory scope; defaults to the workspace root.",
                            "default": ".",
                        },
                        "start": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based changed file; defaults to 1.",
                            "default": 1,
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 500,
                            "description": "Maximum changed files to return; defaults to 200.",
                            "default": 200,
                        },
                    },
                    "required": [],
                },
            ),
            ToolDefinition(
                name="web_search",
                description=(
                    "Search the public web for current sources. Returns concise titles, "
                    "URLs, and snippets; use fetch_url to read promising results. "
                    "Network access only works when the deployment grants it."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 500,
                            "description": "Search terms or a focused research question.",
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 10,
                            "description": "Maximum results to return; defaults to 8.",
                            "default": 8,
                        },
                        "timeout_seconds": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 60,
                            "description": "Per-request timeout; defaults to 20 seconds.",
                            "default": 20,
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolDefinition(
                name="fetch_url",
                description=(
                    "Fetch an HTTP or HTTPS URL for research and return bounded readable "
                    "text. HTML and common documents (PDF, Office, OpenDocument, EPUB) "
                    "are extracted. Long resources can be paged with start_character. "
                    "Network access only works when the deployment grants it."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Absolute http:// or https:// URL to retrieve.",
                        },
                        "timeout_seconds": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 60,
                            "description": "Per-request timeout; defaults to 20 seconds.",
                            "default": 20,
                        },
                        "start_character": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based extracted character; defaults to 1.",
                            "default": 1,
                        },
                        "max_characters": {
                            "type": "integer",
                            "minimum": 100,
                            "maximum": 30000,
                            "description": "Characters to return; defaults to 20000.",
                            "default": 20000,
                        },
                    },
                    "required": ["url"],
                },
            ),
            ToolDefinition(
                name="download_url",
                description=(
                    "Download an HTTP or HTTPS resource directly to a workspace file. "
                    "Use this for images, archives, binary documents, datasets, and other "
                    "artifacts that fetch_url cannot represent as readable text. The write "
                    "is atomic and replaces an existing destination."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Absolute http:// or https:// URL to download.",
                        },
                        "path": {
                            "type": "string",
                            "description": "Destination path relative to the workspace root.",
                        },
                        "timeout_seconds": {
                            "type": "integer", "minimum": 1, "maximum": 60,
                            "description": "Per-request timeout; defaults to 30 seconds.",
                            "default": 30,
                        },
                        "max_bytes": {
                            "type": "integer", "minimum": 1, "maximum": 16000000,
                            "description": "Hard response limit; defaults to 16000000 bytes.",
                            "default": 16000000,
                        },
                    },
                    "required": ["url", "path"],
                },
            ),
            ToolDefinition(
                name="read_file",
                description=(
                    "Read one file as text. Large reads are truncated; optional line "
                    "windows can inspect a region deep in a file."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root.",
                        },
                        "start_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based line to return; use with line_count.",
                        },
                        "line_count": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 2000,
                            "description": "Number of lines to return; use with start_line.",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="read_document",
                description=(
                    "Extract readable text from a workspace document: PDF, DOCX, PPTX, XLSX, "
                    "ODT/ODS/ODP, EPUB, or HTML. Use start_character to page through "
                    "long documents. For PDF tables, columns, or forms, set preserve_layout "
                    "and page_number to obtain a coordinate-aware page view. Archive expansion "
                    "is safely bounded."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Document path relative to the workspace root.",
                        },
                        "start_character": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based extracted character; defaults to 1.",
                            "default": 1,
                        },
                        "max_characters": {
                            "type": "integer",
                            "minimum": 100,
                            "maximum": 7000,
                            "description": "Characters to return; defaults to 7000.",
                            "default": 7000,
                        },
                        "preserve_layout": {
                            "type": "boolean",
                            "description": "For PDFs, return an approximate visual layout with positioned runs and tab-separated cells.",
                            "default": False,
                        },
                        "page_number": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "1-based PDF page to inspect when preserve_layout is true; defaults to 1.",
                            "default": 1,
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="search_document",
                description=(
                    "Search all extracted text of one PDF, Office/OpenDocument file, EPUB, "
                    "or HTML document without paging through it. Returns literal match excerpts "
                    "with extracted character and line coordinates plus page/slide/sheet markers "
                    "when available. Results are pageable with start_match."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Document path relative to the workspace root."},
                        "query": {"type": "string", "minLength": 1, "maxLength": 2000, "description": "Literal text to find."},
                        "case_sensitive": {"type": "boolean", "default": False, "description": "Whether letter case must match; defaults to false."},
                        "start_match": {"type": "integer", "minimum": 1, "default": 1, "description": "First 1-based match to return."},
                        "max_results": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20, "description": "Maximum matches to return."},
                        "context_characters": {"type": "integer", "minimum": 0, "maximum": 500, "default": 180, "description": "Characters of context on each side of a match."},
                    },
                    "required": ["path", "query"],
                },
            ),
            ToolDefinition(
                name="inspect_notebook",
                description=(
                    "Read a Jupyter .ipynb notebook as ordered markdown/code cells and execution "
                    "outputs, rather than raw JSON. Text is pageable and visual outputs are indexed "
                    "for inspect_notebook_image."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Notebook path relative to the workspace root."},
                        "start_character": {
                            "type": "integer", "minimum": 1, "default": 1,
                            "description": "First 1-based extracted character; defaults to 1.",
                        },
                        "max_characters": {
                            "type": "integer", "minimum": 100, "maximum": 10000, "default": 7000,
                            "description": "Characters to return; defaults to 7000.",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="inspect_notebook_image",
                description=(
                    "Visually inspect an embedded PNG, JPEG, GIF, or WebP output from a Jupyter "
                    "notebook. Images use 1-based cell/output encounter order; the result includes "
                    "the producing cell's source and total image count."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Notebook path relative to the workspace root."},
                        "image_index": {
                            "type": "integer", "minimum": 1, "default": 1,
                            "description": "1-based visual output; defaults to 1.",
                        },
                        "max_dimension": {
                            "type": "integer", "minimum": 64, "maximum": 2048, "default": 2048,
                            "description": "Longest side of the returned view; defaults to 2048.",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="inspect_archive",
                description=(
                    "Safely inspect a ZIP or TAR archive (including compressed TAR). "
                    "Without member, lists entries and metadata. With an exact member "
                    "name, reads a bounded regular text file without extracting or "
                    "following links. Use start_character to page long results."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Archive path relative to the workspace root.",
                        },
                        "member": {
                            "type": "string",
                            "description": "Exact member name to read; omit to list the archive.",
                        },
                        "start_character": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "First 1-based result character; defaults to 1.",
                            "default": 1,
                        },
                        "max_characters": {
                            "type": "integer",
                            "minimum": 100,
                            "maximum": 20000,
                            "description": "Characters to return; defaults to 10000.",
                            "default": 10000,
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="write_file",
                description=(
                    "Write one file of the workspace, replacing it if it "
                    "exists and creating the directories it needs. The content "
                    "is the whole new file, not a patch."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root.",
                        },
                        "content": {
                            "type": "string",
                            "description": "The complete new content of the file.",
                        },
                    },
                    "required": ["path", "content"],
                },
            ),
            ToolDefinition(
                name="edit_file",
                description=(
                    "Edit an existing UTF-8 text file by replacing an exact excerpt. "
                    "By default old_text must occur exactly once, so stale or ambiguous "
                    "edits fail safely. Prefer this over rewriting a whole existing file."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root.",
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text to replace; must not be empty.",
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text; may be empty to delete the excerpt.",
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence instead of requiring uniqueness.",
                            "default": False,
                        },
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            ),
            ToolDefinition(
                name="apply_edits",
                description=(
                    "Apply an ordered batch of guarded exact-text replacements. "
                    "All edits are validated before any file is changed; edits to "
                    "the same file see earlier edits in the batch. Use this for "
                    "coherent multi-file changes instead of many edit_file calls."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "edits": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": _MAX_BATCH_EDITS,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "old_text": {"type": "string"},
                                    "new_text": {"type": "string"},
                                    "replace_all": {
                                        "type": "boolean",
                                        "default": False,
                                    },
                                },
                                "required": ["path", "old_text", "new_text"],
                            },
                            "description": "One to 50 replacements, applied in order.",
                        }
                    },
                    "required": ["edits"],
                },
            ),
            ToolDefinition(
                name="apply_patch",
                description=(
                    "Apply a standard unified diff to one or more existing UTF-8 files. "
                    "Every hunk and file is preflighted, then all files commit "
                    "transactionally. Supports multiple hunks and git-style a/ and b/ "
                    "paths; use write_file/delete_path for file creation or deletion."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "patch": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 180000,
                            "description": "A unified diff with ---/+++/@@ headers.",
                        }
                    },
                    "required": ["patch"],
                },
            ),
            ToolDefinition(
                name="delete_path",
                description="Remove one file or directory from the workspace.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root.",
                        }
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="run_command",
                description=(
                    "Run one command in the workspace and return its exit "
                    "code and output. There is no shell: give the program and "
                    'its arguments as a list, e.g. ["python", "-m", '
                    '"unittest", "discover"]. Optional cwd is workspace-relative; '
                    "stdin supplies text input, and environment overlays selected "
                    "variables without discarding the inherited environment. The "
                    "container has no network unless the deployment granted one."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "The program and its arguments.",
                        },
                        "timeout_seconds": {
                            "type": "integer",
                            "description": (
                                "How long the command may run before it is stopped."
                            ),
                        },
                        "cwd": {
                            "type": "string",
                            "description": "Working directory relative to the workspace.",
                        },
                        "stdin": {
                            "type": "string",
                            "description": "Text to provide on standard input.",
                        },
                        "environment": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "Environment variables to overlay for this command.",
                        },
                    },
                    "required": ["command"],
                },
            ),
        )

    def call(self, name: str, arguments: Mapping[str, Any]) -> str | ImageResult:
        """Perform one published tool call and return what it produced.

        Args:
            name: Name of the tool, as published.
            arguments: The arguments the caller supplied.

        Returns:
            What the tool produced, as the text a model reads.

        Raises:
            ToolFailureError: If the tool is unknown, an argument is missing
                or of the wrong shape, or the operation itself was refused.

        """
        handlers = {
            "list_files": self._list_files,
            "code_map": self._code_map,
            "inspect_image": self._inspect_image,
            "inspect_pdf_image": self._inspect_pdf_image,
            "inspect_document_image": self._inspect_document_image,
            "inspect_data": self._inspect_data,
            "query_data": self._query_data,
            "search_files": self._search_files,
            "workspace_diff": self._workspace_diff,
            "web_search": self._web_search,
            "fetch_url": self._fetch_url,
            "download_url": self._download_url,
            "read_file": self._read_file,
            "read_document": self._read_document,
            "search_document": self._search_document,
            "inspect_notebook": self._inspect_notebook,
            "inspect_notebook_image": self._inspect_notebook_image,
            "inspect_archive": self._inspect_archive,
            "write_file": self._write_file,
            "edit_file": self._edit_file,
            "apply_edits": self._apply_edits,
            "apply_patch": self._apply_patch,
            "delete_path": self._delete_path,
            "run_command": self._run_command,
        }
        handler = handlers.get(name)
        if handler is None:
            published = ", ".join(sorted(handlers))
            raise ToolFailureError(
                f"There is no tool called {name!r}. Tools: {published}."
            )
        try:
            return handler(arguments)
        except (
            WorkspaceError,
            WebFetchError,
            DocumentError,
            ArchiveError,
            PatchError,
            ImageError,
            PdfImageError,
            DocumentImageError,
            DataError,
            NotebookError,
        ) as refused:
            raise ToolFailureError(str(refused)) from refused

    def _inspect_pdf_image(self, arguments: Mapping[str, Any]) -> ImageResult:
        """Return one embedded PDF image directly as multimodal content."""
        path = _text_argument(arguments, "path")
        index = _optional_positive_integer(arguments, "image_index") or 1
        data = self._workspace.read_bytes(path, max_bytes=32_000_000)
        image = extract_pdf_image(data, index)
        navigation = (
            f" Call again with image_index={index + 1} for the next image."
            if index < image.total
            else " This is the last inspectable image."
        )
        return ImageResult(
            data=image.data,
            mime_type=image.mime_type,
            description=(
                f"PDF image {image.index}/{image.total} from object {image.object_number}: "
                f"{image.width}x{image.height}, {image.mime_type}.{navigation}"
            ),
        )

    def _inspect_document_image(self, arguments: Mapping[str, Any]) -> ImageResult:
        """Return one package media image directly as multimodal content."""
        path = _text_argument(arguments, "path")
        index = _optional_positive_integer(arguments, "image_index") or 1
        data = self._workspace.read_bytes(path, max_bytes=64_000_000)
        image = extract_document_image(data, path, index)
        navigation = (
            f" Call again with image_index={index + 1} for the next image."
            if index < image.total
            else " This is the last inspectable image."
        )
        animation = ", animated" if image.info.animated else ""
        return ImageResult(
            data=image.data,
            mime_type=image.info.mime_type,
            description=(
                f"Document image {image.index}/{image.total} from {image.member!r}: "
                f"{image.info.width}x{image.info.height}{animation}, "
                f"{image.info.mime_type}.{navigation}"
            ),
        )

    def _inspect_image(self, arguments: Mapping[str, Any]) -> ImageResult:
        """Return a bounded, signature-checked image as multimodal content."""
        path = _text_argument(arguments, "path")
        data = self._workspace.read_bytes(path, max_bytes=_MAX_IMAGE_BYTES)
        info = inspect_raster(data)
        animation = ", animated" if info.animated else ""

        crop_names = ("x", "y", "width", "height")
        supplied = [name for name in crop_names if name in arguments]
        if supplied and len(supplied) != len(crop_names):
            missing = ", ".join(name for name in crop_names if name not in arguments)
            raise ToolFailureError(
                f"image crops require x, y, width, and height together; missing {missing}"
            )
        crop = None
        if supplied:
            crop = tuple(
                _required_nonnegative_integer(arguments, name)
                if name in {"x", "y"}
                else _required_positive_integer(arguments, name)
                for name in crop_names
            )
        requested_max = arguments.get("max_dimension")
        if requested_max is not None:
            maximum = _required_positive_integer(arguments, "max_dimension")
            if not 64 <= maximum <= 2048:
                raise ToolFailureError("'max_dimension' must be between 64 and 2048.")
        else:
            maximum = 2048

        # Preserve original bytes and format for the common whole-image call.
        # Specifying max_dimension explicitly requests an overview render even
        # when no crop is needed.
        transformed = crop is not None or requested_max is not None
        if transformed:
            viewed = render_raster_view(data, info, crop=crop, max_dimension=maximum)
            detail = (
                f" crop x={crop[0]}, y={crop[1]}, width={crop[2]}, height={crop[3]};"
                if crop is not None
                else " overview;"
            )
        else:
            viewed = data
            detail = ""

        return ImageResult(
            viewed,
            "image/png" if transformed else info.mime_type,
            f"Workspace image {path!r}: {info.width}x{info.height}{animation}{detail} "
            f"returned as {'PNG view' if transformed else info.mime_type} "
            f"({len(viewed)} bytes).",
        )

    def _inspect_data(self, arguments: Mapping[str, Any]) -> str:
        """Safely profile and preview a common structured dataset."""
        path = _text_argument(arguments, "path")
        format_name = _optional_text_argument(arguments, "format") or "auto"
        table = _optional_text_argument(arguments, "table")
        start = _optional_positive_integer(arguments, "start_row") or 1
        maximum = _optional_positive_integer(arguments, "max_rows", maximum=100) or 20
        data = self._workspace.read_bytes(path, max_bytes=_MAX_DATA_BYTES)
        result = inspect_data(
            data,
            path,
            format_name=format_name,
            table=table,
            start_row=start,
            max_rows=maximum,
        )
        # Pathological wide rows remain bounded even when each individual value is bounded.
        if len(result) > 120_000:
            return result[:120_000] + "\n[output truncated; request fewer rows or inspect columns separately]"
        return result

    def _query_data(self, arguments: Mapping[str, Any]) -> str:
        """Perform bounded SQL analytics without executing workspace code."""
        path = _text_argument(arguments, "path")
        query = _text_argument(arguments, "query")
        format_name = _optional_text_argument(arguments, "format") or "auto"
        maximum = _optional_positive_integer(arguments, "max_rows", maximum=200) or 100
        data = self._workspace.read_bytes(path, max_bytes=_MAX_DATA_BYTES)
        result = query_data(data, path, query, format_name=format_name, max_rows=maximum)
        if len(result) > 120_000:
            return result[:120_000] + "\n[output truncated; request fewer rows]"
        return result

    def _list_files(self, arguments: Mapping[str, Any]) -> str:
        """Return a filterable, explicitly paginated workspace listing."""
        path = arguments.get("path", ".")
        if not isinstance(path, str) or not path.strip():
            raise ToolFailureError("'path' must be a non-blank string when supplied.")
        recursive = _boolean_argument(arguments, "recursive", default=True)
        pattern = _optional_text_argument(arguments, "pattern")
        start = _optional_positive_integer(arguments, "start") or 1
        maximum = _optional_positive_integer(
            arguments, "max_results", maximum=500
        ) or 200

        entries = self._workspace.matching_entries(
            path, recursive=recursive, pattern=pattern
        )
        # Skip against the filtered stream so the continuation token remains
        # stable for identical workspace contents and arguments.
        for _ in range(start - 1):
            if next(entries, None) is None:
                return f"No matching files at result {start}. [end of results]"

        lines: list[str] = []
        has_more = False
        for entry in entries:
            line = f"{entry.relative_path} ({entry.byte_size} bytes)"
            if len(lines) == maximum:
                has_more = True
                break
            prospective_size = sum(len(item) + 1 for item in lines) + len(line)
            if prospective_size > _MAX_LISTING_CHARACTERS:
                has_more = True
                break
            lines.append(line)

        if not lines:
            return "No matching files. [end of results]"
        end = start + len(lines) - 1
        if has_more:
            footer = f"[showing results {start}-{end}; next_start={end + 1}]"
        else:
            footer = f"[showing results {start}-{end}; end of results]"
        return "\n".join((*lines, footer))

    def _workspace_diff(self, arguments: Mapping[str, Any]) -> str:
        """Summarize changes from the immutable session-start manifest."""
        path = arguments.get("path", ".")
        if not isinstance(path, str) or not path.strip():
            raise ToolFailureError("'path' must be a non-blank string when supplied.")
        start = _optional_positive_integer(arguments, "start") or 1
        maximum = _optional_positive_integer(
            arguments, "max_results", maximum=500
        ) or 200
        changes = self._workspace.diff(self._baseline, relative_path=path)
        total = len(changes)
        if start > total:
            if total == 0 and start == 1:
                return "No workspace changes since the tool session began. [end of results]"
            return f"No changed file at result {start}. [total changes: {total}; end of results]"

        lines: list[str] = []
        index = start - 1
        while index < total and len(lines) < maximum:
            change = changes[index]
            before = change.before
            after = change.after
            if change.kind is DiffKind.ADDED:
                detail = f"{after.byte_size} bytes" if after else "unknown size"
                line = f"A {change.relative_path} ({detail})"
            elif change.kind is DiffKind.DELETED:
                detail = f"was {before.byte_size} bytes" if before else "previously existed"
                line = f"D {change.relative_path} ({detail})"
            elif change.kind is DiffKind.TYPE_CHANGED:
                old_type = before.kind.value if before else "missing"
                new_type = after.kind.value if after else "missing"
                line = f"T {change.relative_path} ({old_type} -> {new_type})"
            else:
                assert before is not None and after is not None
                byte_delta = after.byte_size - before.byte_size
                byte_text = f"{byte_delta:+d} bytes"
                if change.added_lines is not None and change.deleted_lines is not None:
                    detail = (
                        f"+{change.added_lines}/-{change.deleted_lines} lines, "
                        f"{byte_text}, now {after.byte_size} bytes"
                    )
                else:
                    detail = f"binary or non-UTF-8, {byte_text}, now {after.byte_size} bytes"
                line = f"M {change.relative_path} ({detail})"
            prospective = sum(len(item) + 1 for item in lines) + len(line)
            if lines and prospective > _MAX_DIFF_CHARACTERS:
                break
            lines.append(line)
            index += 1

        end = start + len(lines) - 1
        counts = {kind: 0 for kind in DiffKind}
        for change in changes:
            counts[change.kind] += 1
        summary = (
            f"total={total}: {counts[DiffKind.ADDED]} added, "
            f"{counts[DiffKind.MODIFIED]} modified, {counts[DiffKind.DELETED]} deleted, "
            f"{counts[DiffKind.TYPE_CHANGED]} type-changed"
        )
        if index < total:
            footer = f"[showing changes {start}-{end}; {summary}; next_start={end + 1}]"
        else:
            footer = f"[showing changes {start}-{end}; {summary}; end of results]"
        return "\n".join((*lines, footer))

    def _code_map(self, arguments: Mapping[str, Any]) -> str:
        """Return a paginated structural map of source without importing it."""
        path = arguments.get("path", ".")
        if not isinstance(path, str) or not path.strip():
            raise ToolFailureError("'path' must be a non-blank string when supplied.")
        pattern = _optional_text_argument(arguments, "pattern")
        query = _optional_text_argument(arguments, "query")
        start = _optional_positive_integer(arguments, "start") or 1
        maximum = _optional_positive_integer(
            arguments, "max_results", maximum=500
        ) or 200

        lines: list[str] = []
        errors: list[str] = []
        files = 0
        matching = 0
        has_more = False
        # Reserve room for warnings and a continuation footer. Unlike building a
        # complete symbol list, this stays bounded even on generated source trees.
        content_limit = _MAX_CODE_MAP_CHARACTERS - 500
        stop = False
        for source_path in iter_source_paths(self._workspace, path, pattern):
            files += 1
            symbols, error = source_symbols(self._workspace, source_path)
            if error:
                if len(errors) < 10:
                    errors.append(error)
                continue
            for symbol in symbols:
                line = symbol.render()
                if query is not None and query.casefold() not in line.casefold():
                    continue
                matching += 1
                if matching < start:
                    continue
                addition = len(line) + (1 if lines else 0)
                if len(lines) >= maximum or sum(map(len, lines)) + len(lines) + addition > content_limit:
                    has_more = True
                    stop = True
                    break
                lines.append(line)
            if stop:
                break

        consumed = len(lines)
        if not lines:
            # Retain the old wording as a substring for clients that used it to
            # distinguish an empty source map from a tool failure.
            lines.append("No matching Python symbols or other supported source symbols.")
        for error in errors:
            warning = f"[parse warning: {error[:400]}]"
            if sum(len(line) + 1 for line in lines) + len(warning) < content_limit:
                lines.append(warning)
        end = start + consumed - 1
        if has_more:
            lines.append(f"[showing symbols {start}-{end}; next_start={end + 1}; parsed {files} files so far]")
        else:
            lines.append(f"[showing {consumed} symbols; end of results; parsed {files} files]")
        return "\n".join(lines)

    def _search_files(self, arguments: Mapping[str, Any]) -> str:
        """Return filterable, paginated text matches with precise source locations."""
        path_value = arguments.get("path", ".")
        if not isinstance(path_value, str) or not path_value.strip():
            raise ToolFailureError("'path' must be a non-blank string when supplied.")
        start = _optional_positive_integer(arguments, "start") or 1
        maximum = _optional_positive_integer(
            arguments, "max_results", maximum=200
        ) or 200
        report = self._workspace.search_text(
            _text_argument(arguments, "query"),
            relative_path=path_value,
            case_sensitive=_boolean_argument(
                arguments, "case_sensitive", default=True
            ),
            regex=_boolean_argument(arguments, "regex", default=False),
            path_pattern=_optional_text_argument(arguments, "path_pattern"),
            start=start,
            max_results=maximum,
        )
        if report.matches:
            lines = [
                f"{match.relative_path}:{match.line_number}:{match.column_number}: {match.line}"
                for match in report.matches
            ]
        else:
            lines = [f"No matches found at result {start}."] if start > 1 else ["No matches found."]
        if report.next_start is not None:
            continuation = f"; next_start={report.next_start}"
        elif report.truncated:
            continuation = "; scan truncated by safety limit—narrow path or path_pattern"
        else:
            continuation = "; end of results"
        end = start + len(report.matches) - 1
        shown = f"showing matches {start}-{end}" if report.matches else "showing 0 matches"
        lines.append(
            f"[{shown}{continuation}; searched {report.files_searched} files, "
            f"{report.bytes_searched} bytes]"
        )
        return "\n".join(lines)

    def _web_search(self, arguments: Mapping[str, Any]) -> str:
        """Discover current public sources; callers can fetch promising results."""
        query = _text_argument(arguments, "query")
        maximum = _optional_positive_integer(arguments, "max_results", maximum=10)
        timeout = _optional_positive_integer(arguments, "timeout_seconds", maximum=60)
        results = web_search(
            query,
            max_results=maximum if maximum is not None else 8,
            timeout_seconds=timeout if timeout is not None else 20,
        )
        lines = [f"Search results for: {query.strip()}"]
        for index, result in enumerate(results, 1):
            lines.extend((f"{index}. {result.title[:500]}", f"   URL: {result.url}"))
            if result.snippet:
                lines.append(f"   {result.snippet[:1000]}")
        return "\n".join(lines)

    def _fetch_url(self, arguments: Mapping[str, Any]) -> str:
        """Retrieve a bounded web resource when deployment networking permits it."""
        timeout = _optional_positive_integer(arguments, "timeout_seconds", maximum=60)
        start = _optional_positive_integer(arguments, "start_character") or 1
        maximum = _optional_positive_integer(
            arguments, "max_characters", maximum=30_000
        ) or 20_000
        if maximum < 100:
            raise ToolFailureError("'max_characters' must be at least 100.")
        return fetch_url(
            _text_argument(arguments, "url"),
            timeout_seconds=timeout if timeout is not None else 20,
            start_character=start,
            max_characters=maximum,
        )

    def _download_url(self, arguments: Mapping[str, Any]) -> str:
        """Retrieve bounded bytes and atomically persist them in the workspace."""
        timeout = _optional_positive_integer(arguments, "timeout_seconds", maximum=60)
        maximum = _optional_positive_integer(
            arguments, "max_bytes", maximum=16_000_000
        )
        path = _text_argument(arguments, "path")
        # Fail on an invalid destination before spending time or bandwidth.
        self._workspace.resolve(path)
        resource = download_url(
            _text_argument(arguments, "url"),
            timeout_seconds=timeout if timeout is not None else 30,
            max_bytes=maximum if maximum is not None else 16_000_000,
        )
        written = self._workspace.write_bytes(path, resource.data)
        redirect_note = f", {resource.redirects} redirect(s)" if resource.redirects else ""
        return (
            f"Downloaded {written} bytes to {path}.\n"
            f"URL: {resource.final_url}\n"
            f"Content-Type: {resource.content_type}{redirect_note}\n"
            f"SHA-256: {resource.sha256}"
        )

    def _read_file(self, arguments: Mapping[str, Any]) -> str:
        """Return one file's text, optionally from a bounded line window."""
        start = _optional_positive_integer(arguments, "start_line")
        count = _optional_positive_integer(arguments, "line_count", maximum=2000)
        if (start is None) != (count is None):
            raise ToolFailureError("'start_line' and 'line_count' must be supplied together.")
        return self._workspace.read_text(
            _text_argument(arguments, "path"), start_line=start, line_count=count
        )

    def _read_document(self, arguments: Mapping[str, Any]) -> str:
        """Extract and page text from a bounded binary document package."""
        path = _text_argument(arguments, "path")
        start = _optional_positive_integer(arguments, "start_character") or 1
        maximum = _optional_positive_integer(
            arguments, "max_characters", maximum=7000
        ) or 7000
        if maximum < 100:
            raise ToolFailureError("'max_characters' must be at least 100.")
        data = self._workspace.read_bytes(path, max_bytes=32_000_000)
        preserve_layout = arguments.get("preserve_layout", False)
        if not isinstance(preserve_layout, bool):
            raise ToolFailureError("'preserve_layout' must be a boolean.")
        if preserve_layout:
            page_number = _optional_positive_integer(arguments, "page_number") or 1
            layout = extract_pdf_page_layout(data, path, page_number)
            return page_text(layout, start_character=start, max_characters=maximum)
        if "page_number" in arguments:
            raise ToolFailureError("'page_number' requires preserve_layout=true.")
        return page_text(
            extract_document(data, path),
            start_character=start,
            max_characters=maximum,
        )

    def _search_document(self, arguments: Mapping[str, Any]) -> str:
        """Search a document's complete extracted text and return bounded excerpts."""
        path = _text_argument(arguments, "path")
        query = _text_argument(arguments, "query")
        if len(query) > 2_000:
            raise ToolFailureError("'query' must be at most 2000 characters.")
        case_sensitive = _boolean_argument(arguments, "case_sensitive", default=False)
        start = _optional_positive_integer(arguments, "start_match") or 1
        maximum = _optional_positive_integer(
            arguments, "max_results", maximum=50
        ) or 20
        if "context_characters" in arguments:
            context = _required_nonnegative_integer(arguments, "context_characters")
            if context > 500:
                raise ToolFailureError("'context_characters' must be no greater than 500.")
        else:
            context = 180
        data = self._workspace.read_bytes(path, max_bytes=32_000_000)
        text = (
            extract_pdf(data, path, include_page_markers=True)
            if path.lower().endswith(".pdf")
            else extract_document(data, path)
        )
        return search_document_text(
            text,
            query,
            case_sensitive=case_sensitive,
            start_match=start,
            max_results=maximum,
            context_characters=context,
        )

    def _inspect_notebook(self, arguments: Mapping[str, Any]) -> str:
        """Render and page the semantic contents of a Jupyter notebook."""
        path = _text_argument(arguments, "path")
        start = _optional_positive_integer(arguments, "start_character") or 1
        maximum = _optional_positive_integer(
            arguments, "max_characters", maximum=10_000
        ) or 7000
        if maximum < 100:
            raise ToolFailureError("'max_characters' must be at least 100.")
        data = self._workspace.read_bytes(path, max_bytes=32_000_000)
        return page_text(
            extract_notebook(data), start_character=start, max_characters=maximum
        )

    def _inspect_notebook_image(self, arguments: Mapping[str, Any]) -> ImageResult:
        """Return one notebook display image and its producing code context."""
        path = _text_argument(arguments, "path")
        index = _optional_positive_integer(arguments, "image_index") or 1
        maximum = _optional_positive_integer(
            arguments, "max_dimension", maximum=2048
        ) or 2048
        if maximum < 64:
            raise ToolFailureError("'max_dimension' must be between 64 and 2048.")
        data = self._workspace.read_bytes(path, max_bytes=32_000_000)
        image = extract_notebook_image(data, index, max_dimension=maximum)
        navigation = (
            f" Call again with image_index={index + 1} for the next image."
            if index < image.total else " This is the last inspectable image."
        )
        source = image.cell_source
        if len(source) > 2000:
            source = source[:2000] + "\n[producing cell source truncated]"
        return ImageResult(
            image.data,
            image.mime_type,
            f"Notebook image {index}/{image.total} from cell {image.cell_number}, "
            f"output {image.output_number}: {image.info.width}x{image.info.height}."
            f"{navigation}\nProducing cell source:\n{source}",
        )

    def _inspect_archive(self, arguments: Mapping[str, Any]) -> str:
        """List an archive or read one bounded regular text member."""
        path = _text_argument(arguments, "path")
        member_value = arguments.get("member")
        if member_value is not None and not isinstance(member_value, str):
            raise ToolFailureError("'member' must be a string when supplied.")
        start = _optional_positive_integer(arguments, "start_character") or 1
        maximum = _optional_positive_integer(
            arguments, "max_characters", maximum=20_000
        ) or 10_000
        if maximum < 100:
            raise ToolFailureError("'max_characters' must be at least 100.")
        data = self._workspace.read_bytes(path, max_bytes=32_000_000)
        return inspect_archive(
            data,
            path,
            member=member_value,
            start_character=start,
            max_characters=maximum,
        )

    def _write_file(self, arguments: Mapping[str, Any]) -> str:
        """Write one whole file and report what was written."""
        path = _text_argument(arguments, "path")
        written = self._workspace.write_text(
            path, _text_argument(arguments, "content", allow_empty=True)
        )
        return f"Wrote {written} bytes to {path}."

    def _edit_file(self, arguments: Mapping[str, Any]) -> str:
        """Apply one guarded exact-text edit and report its result."""
        path = _text_argument(arguments, "path")
        replacements, written = self._workspace.replace_text(
            path,
            _text_argument(arguments, "old_text"),
            _text_argument(arguments, "new_text", allow_empty=True),
            replace_all=_boolean_argument(arguments, "replace_all", default=False),
        )
        noun = "occurrence" if replacements == 1 else "occurrences"
        return (
            f"Edited {path}: replaced {replacements} {noun}; "
            f"the file is now {written} bytes."
        )

    def _apply_edits(self, arguments: Mapping[str, Any]) -> str:
        """Apply a preflighted, all-or-rollback batch of exact replacements."""
        raw_edits = arguments.get("edits")
        if not isinstance(raw_edits, list) or not raw_edits:
            raise ToolFailureError("'edits' must be a non-empty array.")
        if len(raw_edits) > _MAX_BATCH_EDITS:
            raise ToolFailureError(
                f"'edits' may contain at most {_MAX_BATCH_EDITS} entries."
            )

        edits: list[ExactTextEdit] = []
        for index, raw in enumerate(raw_edits, 1):
            if not isinstance(raw, Mapping):
                raise ToolFailureError(f"Edit {index} must be an object.")
            try:
                path = _text_argument(raw, "path")
                old_text = _text_argument(raw, "old_text")
                new_text = _text_argument(raw, "new_text", allow_empty=True)
                replace_all = _boolean_argument(raw, "replace_all", default=False)
            except ToolFailureError as invalid:
                raise ToolFailureError(f"Edit {index}: {invalid}") from invalid
            edits.append(ExactTextEdit(path, old_text, new_text, replace_all))

        results = self._workspace.apply_text_edits(edits)
        changed_files = len({result.relative_path for result in results})
        lines = [
            f"Applied {len(results)} edits across {changed_files} file"
            f"{'s' if changed_files != 1 else ''}."
        ]
        for index, result in enumerate(results, 1):
            noun = "occurrence" if result.replacements == 1 else "occurrences"
            lines.append(
                f"{index}. {result.relative_path}: replaced {result.replacements} "
                f"{noun}; final size {result.resulting_bytes} bytes."
            )
        return "\n".join(lines)

    def _apply_patch(self, arguments: Mapping[str, Any]) -> str:
        """Preflight a unified diff and transactionally commit all file updates."""
        patch = _text_argument(arguments, "patch")
        if len(patch) > 180_000:
            raise ToolFailureError("'patch' may contain at most 180000 characters.")

        def read_text(path: str) -> str:
            data = self._workspace.read_bytes(path, max_bytes=16_000_000)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as invalid:
                raise PatchError(f"{path!r} is not UTF-8 text: {invalid}") from invalid
            if not text:
                raise PatchError(
                    f"{path!r} is empty; use write_file to replace an empty file."
                )
            return text

        files = prepare_unified_diff(patch, read_text)
        edits = [
            ExactTextEdit(file.path, file.original, file.updated, False)
            for file in files
        ]
        results = self._workspace.apply_text_edits(edits)
        total_hunks = sum(file.hunks for file in files)
        lines = [
            f"Applied {total_hunks} hunk{'s' if total_hunks != 1 else ''} "
            f"across {len(files)} file{'s' if len(files) != 1 else ''}."
        ]
        for file, result in zip(files, results):
            lines.append(
                f"- {file.path}: {file.hunks} hunk"
                f"{'s' if file.hunks != 1 else ''}; final size "
                f"{result.resulting_bytes} bytes."
            )
        return "\n".join(lines)

    def _delete_path(self, arguments: Mapping[str, Any]) -> str:
        """Remove one path and report that it is gone."""
        path = _text_argument(arguments, "path")
        self._workspace.delete(path)
        return f"Removed {path}."

    def _run_command(self, arguments: Mapping[str, Any]) -> str:
        """Run one command and report how it ended and what it printed.

        Raises:
            ToolFailureError: If the command is not a list of strings, or the
                timeout is not a whole number.

        """
        command = _command_argument(arguments)
        cwd_name = _optional_text_argument(arguments, "cwd")
        stdin_text = _optional_text_argument(arguments, "stdin", allow_empty=True)
        environment = _command_environment_argument(arguments)
        if stdin_text is not None and len(stdin_text) > _MAX_COMMAND_STDIN_CHARACTERS:
            raise ToolFailureError(
                f"'stdin' may contain at most {_MAX_COMMAND_STDIN_CHARACTERS} characters."
            )
        cwd = self._workspace.resolve(cwd_name or ".")
        if not cwd.is_dir():
            raise ToolFailureError(f"Command cwd is not a directory: {cwd_name or '.'!r}.")
        try:
            result = self._commands.run(
                command,
                timeout_seconds=_timeout_argument(arguments),
                cwd=cwd,
                stdin_text=stdin_text,
                environment=environment,
            )
        except (TypeError, ValueError) as unusable:
            raise ToolFailureError(str(unusable)) from unusable
        status = (
            "timed out"
            if result.timed_out
            else f"exit code {result.exit_code}"
            if result.exit_code is not None
            else "did not start"
        )
        return "\n".join(
            (
                f"$ {' '.join(result.command)}",
                f"[{status}]",
                f"--- stdout ---\n{result.stdout}",
                f"--- stderr ---\n{result.stderr}",
            )
        )


def _text_argument(
    arguments: Mapping[str, Any], name: str, *, allow_empty: bool = False
) -> str:
    """Return one string argument.

    Raises:
        ToolFailureError: If the argument is absent, not a string, or blank when a
            value is required.

    """
    value = arguments.get(name)
    if not isinstance(value, str):
        raise ToolFailureError(f"{name!r} is required and must be a string.")
    if not allow_empty and not value.strip():
        raise ToolFailureError(f"{name!r} must not be blank.")
    return value


def _optional_text_argument(
    arguments: Mapping[str, Any], name: str, *, allow_empty: bool = False
) -> str | None:
    """Return an optional string while rejecting explicit null and wrong types."""
    if name not in arguments:
        return None
    value = arguments[name]
    if not isinstance(value, str):
        raise ToolFailureError(f"{name!r} must be a string when supplied.")
    if not allow_empty and not value.strip():
        raise ToolFailureError(f"{name!r} must not be blank.")
    return value


def _command_environment_argument(
    arguments: Mapping[str, Any],
) -> dict[str, str] | None:
    """Validate a bounded environment overlay accepted by process launchers."""
    if "environment" not in arguments:
        return None
    value = arguments["environment"]
    if not isinstance(value, Mapping):
        raise ToolFailureError("'environment' must be an object of string values.")
    if len(value) > _MAX_COMMAND_ENVIRONMENT_VARIABLES:
        raise ToolFailureError(
            f"'environment' may contain at most {_MAX_COMMAND_ENVIRONMENT_VARIABLES} variables."
        )
    result: dict[str, str] = {}
    total = 0
    for key, item in value.items():
        if not isinstance(key, str) or not key or "=" in key or "\0" in key:
            raise ToolFailureError(
                "Environment variable names must be non-empty strings without '=' or NUL."
            )
        if not isinstance(item, str) or "\0" in item:
            raise ToolFailureError(
                f"Environment variable {key!r} must have a string value without NUL."
            )
        total += len(key) + len(item)
        result[key] = item
    if total > _MAX_COMMAND_ENVIRONMENT_CHARACTERS:
        raise ToolFailureError(
            "'environment' names and values are too large "
            f"(maximum {_MAX_COMMAND_ENVIRONMENT_CHARACTERS} characters)."
        )
    return result


def _required_nonnegative_integer(arguments: Mapping[str, Any], key: str) -> int:
    """Return a strict non-negative integer (not a boolean)."""
    value = arguments.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ToolFailureError(f"'{key}' must be a non-negative integer.")
    return value


def _required_positive_integer(arguments: Mapping[str, Any], key: str) -> int:
    """Return a strict positive integer (not a boolean)."""
    value = arguments.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ToolFailureError(f"'{key}' must be a positive integer.")
    return value


def _optional_positive_integer(
    arguments: Mapping[str, Any], key: str, *, maximum: int | None = None
) -> int | None:
    """Return a strict positive integer option, rejecting bools and excess."""
    value = arguments.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ToolFailureError(f"'{key}' must be a positive integer when supplied.")
    if maximum is not None and value > maximum:
        raise ToolFailureError(f"'{key}' must be no greater than {maximum}.")
    return value


def _boolean_argument(
    arguments: Mapping[str, Any], name: str, *, default: bool
) -> bool:
    """Return an optional strict boolean argument."""
    value = arguments.get(name, default)
    if not isinstance(value, bool):
        raise ToolFailureError(f"{name!r} must be true or false.")
    return value


def _command_argument(arguments: Mapping[str, Any]) -> Sequence[str]:
    """Return the argument vector a command call named.

    Raises:
        ToolFailureError: If it is not a non-empty list of strings.

    """
    value = arguments.get("command")
    if isinstance(value, str) or not isinstance(value, list):
        raise ToolFailureError(
            "'command' must be a list of strings, e.g. ['python', '--version']."
        )
    if not value:
        raise ToolFailureError("'command' needs at least the program to run.")
    if not all(isinstance(argument, str) for argument in value):
        raise ToolFailureError("Every element of 'command' must be a string.")
    return [str(argument) for argument in value]


def _timeout_argument(arguments: Mapping[str, Any]) -> int | None:
    """Return the bound a command call asked for, if it asked for one.

    Raises:
        ToolFailureError: If the bound is not a positive whole number.

    """
    value = arguments.get("timeout_seconds")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolFailureError("'timeout_seconds' must be a whole number of seconds.")
    if value <= 0:
        raise ToolFailureError("'timeout_seconds' must be greater than zero.")
    return int(value)
