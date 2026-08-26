from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.spreadsheets import SpreadsheetError, inspect_spreadsheet
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


def workbook(*, worksheet: str, date_1904: bool = False) -> bytes:
    parts = {
        "xl/workbook.xml": (
            '<workbook xmlns="urn:x" xmlns:r="urn:r">'
            f'<workbookPr date1904="{1 if date_1904 else 0}"/>'
            '<sheets><sheet name="Sales &amp; Ops" sheetId="7" r:id="rId5"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<Relationships xmlns="urn:rels"><Relationship Id="rId5" '
            'Target="worksheets/custom.xml" Type="worksheet"/></Relationships>'
        ),
        "xl/worksheets/custom.xml": worksheet,
        "xl/sharedStrings.xml": (
            '<sst xmlns="urn:x"><si><t>Product</t></si>'
            '<si><r><t>North </t></r><r><t>Zone</t></r></si></sst>'
        ),
        "xl/styles.xml": (
            '<styleSheet xmlns="urn:x"><numFmts count="1">'
            '<numFmt numFmtId="165" formatCode="yyyy-mm-dd"/></numFmts>'
            '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="165"/></cellXfs>'
            '</styleSheet>'
        ),
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    return output.getvalue()


SHEET = (
    '<worksheet xmlns="urn:x"><dimension ref="A1:E42"/><sheetData>'
    '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>Amount</t></is></c></row>'
    '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" t="b"><v>1</v></c>'
    '<c r="C2"><f>SUM(C3:C9)</f><v>42</v></c><c r="D2" s="1"><v>45292</v></c></row>'
    '<row r="42"><c r="E42"><v>9</v></c></row>'
    '</sheetData><mergeCells><mergeCell ref="A1:B1"/></mergeCells></worksheet>'
)


class SpreadsheetInspectionTests(unittest.TestCase):
    def test_lists_relationship_mapped_sheets_and_ranges(self) -> None:
        result = inspect_spreadsheet(workbook(worksheet=SHEET), "book.xlsx")
        self.assertIn("Sheets: 1", result)
        self.assertIn("1: Sales & Ops (used range A1:E42)", result)

    def test_rectangular_preview_preserves_blanks_types_dates_formulas_and_merges(self) -> None:
        result = inspect_spreadsheet(
            workbook(worksheet=SHEET), "book.xlsx", sheet="sales & ops", max_rows=3, max_columns=4
        )
        self.assertIn("row\tA\tB\tC\tD", result)
        self.assertIn("1\tProduct\t\tAmount\t", result)
        self.assertIn("2\tNorth Zone\tTRUE\t=SUM(C3:C9) => 42\t2024-01-01", result)
        self.assertIn("Merged ranges intersecting window: A1:B1", result)
        self.assertIn("[more rows: call again with start_row=4]", result)
        self.assertIn("[more columns: call again with start_column=5]", result)

    def test_pages_sparse_rows_and_can_hide_formulas(self) -> None:
        result = inspect_spreadsheet(
            workbook(worksheet=SHEET), "book.xlsm", sheet="1", start_row=40,
            max_rows=3, start_column=3, max_columns=3, formulas=False,
        )
        self.assertIn("Window: C40:E42", result)
        self.assertTrue(result.count("\n40\t\t\t") == 1)
        self.assertIn("42\t\t\t9", result)

    def test_rejects_wrong_types_invalid_packages_and_unknown_sheet(self) -> None:
        with self.assertRaisesRegex(SpreadsheetError, "supports XLSX"):
            inspect_spreadsheet(b"", "book.ods")
        with self.assertRaisesRegex(SpreadsheetError, "valid XLSX"):
            inspect_spreadsheet(b"broken", "book.xlsx")
        with self.assertRaisesRegex(SpreadsheetError, "No sheet"):
            inspect_spreadsheet(workbook(worksheet=SHEET), "book.xlsx", sheet="missing")


class SpreadsheetToolTests(unittest.TestCase):
    def test_tool_is_published_and_operates_on_workspace_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "book.xlsx").write_bytes(workbook(worksheet=SHEET))
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            definition = next(item for item in tools.definitions() if item.name == "inspect_spreadsheet")
            self.assertEqual(["path"], definition.input_schema["required"])
            result = tools.call("inspect_spreadsheet", {"path": "book.xlsx", "sheet": "1", "max_rows": 2})
            self.assertIn("Sheet: Sales & Ops", result)

    def test_tool_translates_spreadsheet_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.xlsx").write_bytes(b"bad")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            with self.assertRaisesRegex(ToolFailureError, "valid XLSX"):
                tools.call("inspect_spreadsheet", {"path": "bad.xlsx"})


if __name__ == "__main__":
    unittest.main()
