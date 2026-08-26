import io
import json
import sqlite3
import zipfile
import tempfile
import unittest
from pathlib import Path

from evolving_agent.data import DataError, inspect_data
from evolving_agent.mcp_client import connect


class DataInspectionTests(unittest.TestCase):
    def test_csv_profiles_types_handles_duplicate_headers_and_pages(self):
        source = b"name,score,name\nAda,10,x\nBob,,y\nCyd,2.5,z\n"

        result = inspect_data(source, "people.csv", start_row=2, max_rows=1)

        self.assertIn("Rows: 3; columns: 3", result)
        self.assertIn("- name_2:", result)
        self.assertIn("score: non-null 2", result)
        self.assertIn("inferred integer 1, number 1", result)
        self.assertIn("Bob | NULL | y", result)
        self.assertIn("start_row=3", result)

    def test_jsonl_reports_schema_optionality_and_bad_line_number(self):
        source = b'{"id":1,"name":"A"}\n\n{"id":2,"active":true}\n'
        result = inspect_data(source, "items.ndjson")

        self.assertIn("Format: JSONL", result)
        self.assertIn("name: text; present 1/2", result)
        self.assertIn("active: boolean; present 1/2", result)

        with self.assertRaisesRegex(DataError, "line 2"):
            inspect_data(b'{"ok":1}\nnot-json\n', "bad.jsonl")

    def test_sqlite_lists_then_previews_quoted_table_read_only(self):
        connection = sqlite3.connect(":memory:")
        connection.execute('CREATE TABLE "odd table" (id INTEGER PRIMARY KEY, note TEXT)')
        connection.executemany(
            'INSERT INTO "odd table" (note) VALUES (?)', [("first",), ("second",)]
        )
        data = connection.serialize()
        connection.close()

        listing = inspect_data(data, "sample.db")
        preview = inspect_data(data, "sample.db", table="odd table", max_rows=1)

        self.assertIn("odd table (table): id INTEGER, note TEXT", listing)
        self.assertIn("Table: odd table; rows: 2", preview)
        self.assertIn("1 | first", preview)
        self.assertIn("start_row=2", preview)

    def test_xlsx_lists_sheets_and_profiles_sparse_rows(self):
        package = io.BytesIO()
        files = {
            "xl/workbook.xml": b'''<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Sales &amp; Returns" sheetId="1" r:id="rId1"/></sheets></workbook>''',
            "xl/_rels/workbook.xml.rels": b'''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/></Relationships>''',
            "xl/sharedStrings.xml": b'''<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>name</t></si><si><t>score</t></si><si><r><t>A</t></r><r><t>da</t></r></si><si><t>date</t></si></sst>''',
            "xl/styles.xml": b'''<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14" applyNumberFormat="1"/></cellXfs></styleSheet>''',
            "xl/worksheets/sheet1.xml": b'''<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c><c r="D1" t="s"><v>3</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="C2"><v>10</v></c><c r="D2" s="1"><v>45292</v></c></row><row r="3"><c r="A3" t="inlineStr"><is><t>Bob</t></is></c><c r="B3" t="b"><v>1</v></c><c r="C3"><v>2.5</v></c></row></sheetData></worksheet>''',
        }
        with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        data = package.getvalue()

        listing = inspect_data(data, "book.xlsx")
        preview = inspect_data(data, "book.xlsx", sheet="Sales & Returns")

        self.assertIn("Worksheets: 1", listing)
        self.assertIn("Sales & Returns", listing)
        self.assertIn("rows: 2; columns: 4", preview)
        self.assertIn("name | column_2 | score | date", preview)
        self.assertIn("Bob | True | 2.5 | NULL", preview)
        self.assertIn("2024-01-01", preview)
        self.assertIn("inferred date 1", preview)
        self.assertIn("score: non-null 2", preview)

    def test_xlsx_rejects_missing_sheet_and_oversized_member(self):
        package = io.BytesIO()
        with zipfile.ZipFile(package, "w") as archive:
            archive.writestr("xl/workbook.xml", b"x" * 8_000_001)
        with self.assertRaisesRegex(DataError, "too large"):
            inspect_data(package.getvalue(), "bad.xlsx")

    def test_format_and_bounds_fail_actionably(self):
        with self.assertRaisesRegex(DataError, "infer"):
            inspect_data(b"a,b\n1,2", "unknown.dat")
        with self.assertRaisesRegex(DataError, "max_rows"):
            inspect_data(b"[]", "x.json", max_rows=101)
        with self.assertRaisesRegex(DataError, "UTF-8"):
            inspect_data(b"name\n\xff", "x.csv")


class PublishedDataToolTests(unittest.TestCase):
    def test_tool_is_published_and_previews_workspace_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.json").write_text(json.dumps([{"x": 1}, {"x": 2}]))
            client = connect(root)

            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_data", published)
            self.assertEqual(published["inspect_data"].input_schema["required"], ["path"])
            self.assertIn("xlsx", published["inspect_data"].input_schema["properties"]["format"]["enum"])
            self.assertIn("sheet", published["inspect_data"].input_schema["properties"])
            outcome = client.call("inspect_data", {"path": "data.json", "max_rows": 1})

            self.assertFalse(outcome.is_error)
            self.assertIn("Records: 2", outcome.text)
            self.assertIn("start_row=2", outcome.text)

    def test_bad_data_and_oversized_max_rows_are_tool_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "bad.json").write_text("{")
            client = connect(root)

            malformed = client.call("inspect_data", {"path": "bad.json"})
            invalid_argument = client.call(
                "inspect_data", {"path": "bad.json", "max_rows": 101}
            )

            self.assertTrue(malformed.is_error)
            self.assertIn("malformed", malformed.text)
            self.assertTrue(invalid_argument.is_error)
            self.assertIn("no greater than 100", invalid_argument.text)


if __name__ == "__main__":
    unittest.main()
