import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from evolving_agent.data import DataError
from evolving_agent.data_query import query_data
from evolving_agent.mcp_client import connect


class DataQueryTests(unittest.TestCase):
    def test_csv_group_filter_and_numeric_inference(self):
        source = b"region,amount,code\nwest,10,001\neast,20,002\nwest,7.5,003\n"

        result = query_data(
            source,
            "sales.csv",
            "SELECT region, sum(amount) AS total, min(code) AS first_code "
            "FROM data GROUP BY region ORDER BY total DESC",
        )

        self.assertIn("east | 20 | 002", result)
        self.assertIn("west | 17.5 | 001", result)

    def test_json_nested_values_can_be_queried_with_json_functions(self):
        source = json.dumps([
            {"name": "Ada", "meta": {"score": 4}},
            {"name": "Bob", "meta": {"score": 7}},
        ]).encode()

        result = query_data(
            source, "people.json",
            "SELECT name, json_extract(meta, '$.score') score FROM data "
            "WHERE json_extract(meta, '$.score') > 5",
        )

        self.assertIn("Bob | 7", result)
        self.assertNotIn("Ada | 4", result)

    def test_sqlite_retains_tables_and_supports_joins(self):
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE customers(id INTEGER, name TEXT)")
        connection.execute("CREATE TABLE orders(customer_id INTEGER, amount REAL)")
        connection.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "A"), (2, "B")])
        connection.executemany("INSERT INTO orders VALUES (?, ?)", [(1, 3), (1, 4), (2, 10)])
        data = connection.serialize()
        connection.close()

        result = query_data(
            data, "shop.sqlite",
            "SELECT name, sum(amount) total FROM customers "
            "JOIN orders ON id=customer_id GROUP BY name ORDER BY total DESC",
        )

        self.assertIn("B | 10.0", result)
        self.assertIn("A | 7.0", result)

    def test_mutation_pragma_dangerous_functions_and_runaway_queries_are_denied(self):
        source = b"x\n1\n"
        for statement in (
            "DELETE FROM data",
            "PRAGMA table_info(data)",
            "SELECT randomblob(100)",
        ):
            with self.subTest(statement=statement), self.assertRaisesRegex(DataError, "read-only"):
                query_data(source, "x.csv", statement)

        with self.assertRaisesRegex(DataError, "computation limit"):
            query_data(
                source, "x.csv",
                "WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n) "
                "SELECT sum(x) FROM n",
            )

    def test_result_is_row_bounded_and_malformed_query_is_actionable(self):
        source = b"x\n1\n2\n3\n"
        result = query_data(source, "x.csv", "SELECT * FROM data", max_rows=2)
        self.assertIn("truncated after 2 rows", result)
        with self.assertRaisesRegex(DataError, "query failed"):
            query_data(source, "x.csv", "SELECT missing FROM data")


class PublishedDataQueryToolTests(unittest.TestCase):
    def test_tool_is_published_and_queries_workspace_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "items.jsonl").write_text('{"kind":"a","n":2}\n{"kind":"a","n":3}\n')
            client = connect(root)

            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("query_data", published)
            self.assertEqual(published["query_data"].input_schema["required"], ["path", "query"])
            outcome = client.call(
                "query_data",
                {"path": "items.jsonl", "query": "SELECT kind, sum(n) FROM data GROUP BY kind"},
            )

            self.assertFalse(outcome.is_error)
            self.assertIn("a | 5", outcome.text)

    def test_invalid_sql_is_a_normal_tool_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "x.csv").write_text("x\n1\n")
            outcome = connect(root).call("query_data", {"path": "x.csv", "query": "DROP TABLE data"})
            self.assertTrue(outcome.is_error)
            self.assertIn("read-only", outcome.text)


if __name__ == "__main__":
    unittest.main()
