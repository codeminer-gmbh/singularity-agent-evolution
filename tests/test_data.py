import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from evolving_agent.data import DataError, inspect_data, query_data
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

    def test_format_and_bounds_fail_actionably(self):
        with self.assertRaisesRegex(DataError, "infer"):
            inspect_data(b"a,b\n1,2", "unknown.dat")
        with self.assertRaisesRegex(DataError, "max_rows"):
            inspect_data(b"[]", "x.json", max_rows=101)
        with self.assertRaisesRegex(DataError, "UTF-8"):
            inspect_data(b"name\n\xff", "x.csv")


class DataQueryTests(unittest.TestCase):
    def test_csv_aggregation_cte_and_result_bound(self):
        source = b"team,score\nred,10\nblue,7\nred,5\nblue,20\n"
        result = query_data(
            source,
            "scores.csv",
            "WITH totals AS (SELECT team, SUM(score) AS total FROM data GROUP BY team) "
            "SELECT team, total FROM totals ORDER BY total DESC",
            max_rows=1,
        )

        self.assertIn("team | total", result)
        self.assertIn("blue | 27", result)
        self.assertIn("results truncated", result)

    def test_json_objects_and_nested_values_are_queryable(self):
        source = json.dumps([
            {"kind": "a", "meta": {"x": 2}},
            {"kind": "a", "meta": {"x": 4}},
            {"kind": "b", "meta": {"x": 9}},
        ]).encode()
        result = query_data(
            source,
            "items.json",
            "SELECT kind, AVG(json_extract(meta, '$.x')) AS average "
            "FROM data GROUP BY kind ORDER BY kind",
        )

        self.assertIn("a | 3.0", result)
        self.assertIn("b | 9.0", result)

    def test_sqlite_keeps_tables_and_denies_mutation_and_attach(self):
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE items (amount INTEGER)")
        connection.executemany("INSERT INTO items VALUES (?)", [(2,), (3,)])
        source = connection.serialize()
        connection.close()

        self.assertIn("5", query_data(source, "x.db", "SELECT SUM(amount) FROM items"))
        with self.assertRaisesRegex(DataError, "Only a SELECT"):
            query_data(source, "x.db", "DELETE FROM items")
        with self.assertRaisesRegex(DataError, "not authorized|unsupported"):
            query_data(source, "x.db", "WITH x AS (SELECT 1) DELETE FROM items")
        with self.assertRaisesRegex(DataError, "Only a SELECT"):
            query_data(source, "x.db", "ATTACH DATABASE '/tmp/nope' AS other")


class PublishedDataToolTests(unittest.TestCase):
    def test_tool_is_published_and_previews_workspace_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.json").write_text(json.dumps([{"x": 1}, {"x": 2}]))
            client = connect(root)

            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_data", published)
            self.assertEqual(published["inspect_data"].input_schema["required"], ["path"])
            outcome = client.call("inspect_data", {"path": "data.json", "max_rows": 1})

            self.assertFalse(outcome.is_error)
            self.assertIn("Records: 2", outcome.text)
            self.assertIn("start_row=2", outcome.text)

    def test_query_tool_is_published_and_aggregates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("category,value\na,2\na,3\nb,7\n")
            client = connect(root)

            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("query_data", published)
            outcome = client.call(
                "query_data",
                {"path": "data.csv", "query": "SELECT category, SUM(value) FROM data GROUP BY category"},
            )

            self.assertFalse(outcome.is_error)
            self.assertIn("a | 5", outcome.text)
            self.assertIn("b | 7", outcome.text)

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
