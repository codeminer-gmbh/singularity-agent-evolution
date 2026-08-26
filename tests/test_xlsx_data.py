from __future__ import annotations

import io
import unittest
import zipfile

from evolving_agent.data import DataError, inspect_data
from evolving_agent.data_query import query_data


def workbook() -> bytes:
    shared = """<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
      <si><t>product</t></si><si><t>amount</t></si><si><t>apple</t></si><si><t>pear</t></si><si><t>date</t></si>
    </sst>"""
    first = """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
      <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>4</v></c></row>
      <row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>12.5</v></c><c r="C2" s="1"><v>45658</v></c></row>
      <row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><f>10+10</f><v>20</v></c></row>
    </sheetData></worksheet>"""
    second = """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
      <row r="1"><c r="A1" t="inlineStr"><is><t>product</t></is></c><c r="B1" t="inlineStr"><is><t>category</t></is></c></row>
      <row r="2"><c r="A2" t="inlineStr"><is><t>apple</t></is></c><c r="B2" t="inlineStr"><is><t>fruit</t></is></c></row>
    </sheetData></worksheet>"""
    wb = """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>
      <sheet name="Sales 2025" sheetId="1" r:id="rId1"/><sheet name="Lookup" sheetId="2" r:id="rId2"/>
    </sheets></workbook>"""
    rels = """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="rId1" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Target="worksheets/sheet2.xml"/>
    </Relationships>"""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", wb)
        archive.writestr("xl/_rels/workbook.xml.rels", rels)
        archive.writestr("xl/sharedStrings.xml", shared)
        archive.writestr("xl/styles.xml", '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>')
        archive.writestr("xl/worksheets/sheet1.xml", first)
        archive.writestr("xl/worksheets/sheet2.xml", second)
    return stream.getvalue()


class XlsxDataTests(unittest.TestCase):
    def test_lists_sheets_and_previews_selected_sheet(self) -> None:
        data = workbook()
        listing = inspect_data(data, "report.xlsx")
        self.assertIn("Sales 2025: 2 data rows, 3 columns", listing)
        preview = inspect_data(data, "report.xlsx", table="Sales 2025")
        self.assertIn("amount: non-null 2", preview)
        self.assertIn("2025-01-01", preview)
        self.assertIn("apple | 12.5", preview)
        self.assertIn("pear | 20", preview)  # cached formula result

    def test_cross_sheet_sql_join(self) -> None:
        result = query_data(
            workbook(), "report.xlsx",
            'SELECT l.category, sum(s.amount) total FROM "Sales 2025" s JOIN Lookup l USING(product) GROUP BY l.category',
        )
        self.assertIn("fruit | 12.5", result)

    def test_unknown_sheet_has_available_names(self) -> None:
        with self.assertRaisesRegex(DataError, "Available.*Sales 2025"):
            inspect_data(workbook(), "report.xlsx", table="missing")

    def test_malformed_archive_is_clean_error(self) -> None:
        with self.assertRaisesRegex(DataError, "XLSX.*malformed"):
            inspect_data(b"not zip", "bad.xlsx")


if __name__ == "__main__":
    unittest.main()
