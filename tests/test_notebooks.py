import base64
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

from evolving_agent.mcp_client import connect
from evolving_agent.notebooks import NotebookError, extract_notebook


def _png(width=5, height=3):
    buffer = BytesIO()
    Image.new("RGB", (width, height), (20, 80, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


def _notebook(*cells):
    return json.dumps({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"language_info": {"name": "python"}},
        "cells": list(cells),
    }).encode()


class NotebookExtractionTests(unittest.TestCase):
    def test_semantic_text_preserves_cells_and_common_outputs(self):
        data = _notebook(
            {"cell_type": "markdown", "metadata": {}, "source": ["# Report\n", "context"]},
            {
                "cell_type": "code", "metadata": {}, "execution_count": 7,
                "source": ["print('hello')"],
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["hello\n"]},
                    {"output_type": "execute_result", "execution_count": 7,
                     "metadata": {}, "data": {"text/plain": ["{'score': 42}"]}},
                ],
            },
        )
        text = extract_notebook(data)
        self.assertIn("Jupyter notebook: 2 cells, language=python", text)
        self.assertIn("Cell 1 [markdown]", text)
        self.assertIn("# Report\ncontext", text)
        self.assertIn("Cell 2 [code execution=7]", text)
        self.assertIn("stream stdout", text)
        self.assertIn("{'score': 42}", text)

    def test_rich_outputs_are_summarized_and_images_indexed(self):
        encoded = base64.b64encode(_png()).decode()
        # Base64 split across notebook source-style strings is legal in practice.
        split_encoded = [encoded[:20] + "\n", encoded[20:]]
        data = _notebook({
            "cell_type": "code", "metadata": {}, "execution_count": None,
            "source": "plot()",
            "outputs": [{"output_type": "display_data", "metadata": {}, "data": {
                "text/html": "<b>summary</b>",
                "application/json": {"x": [1, 2]},
                "image/png": split_encoded,
            }}],
        })
        text = extract_notebook(data)
        self.assertIn("<b>summary</b>", text)
        self.assertIn('application/json: {"x":[1,2]}', text)
        self.assertIn("[visual image 1: image/png]", text)

    def test_invalid_shape_has_actionable_error(self):
        with self.assertRaisesRegex(NotebookError, "cells"):
            extract_notebook(b'{"nbformat":4,"cells":{}}')


class NotebookToolIntegrationTests(unittest.TestCase):
    def test_tools_publish_page_text_and_return_visual_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            encoded = base64.b64encode(_png(8, 6)).decode()
            path = root / "analysis.ipynb"
            path.write_bytes(_notebook({
                "cell_type": "code", "metadata": {}, "execution_count": 1,
                "source": ["make_chart()\n", "# important context"],
                "outputs": [{"output_type": "display_data", "metadata": {},
                             "data": {"image/png": encoded}}],
            }))
            original = path.read_bytes()
            client = connect(root)
            published = {tool.name for tool in client.list_tools()}
            self.assertIn("inspect_notebook", published)
            self.assertIn("inspect_notebook_image", published)

            text_result = client.call("inspect_notebook", {
                "path": "analysis.ipynb", "max_characters": 100,
            })
            self.assertFalse(text_result.is_error, text_result.text)
            self.assertIn("characters", text_result.text)

            image_result = client.call("inspect_notebook_image", {
                "path": "analysis.ipynb", "image_index": 1,
            })
            self.assertFalse(image_result.is_error, image_result.text)
            self.assertIn("cell 1, output 1", image_result.text)
            self.assertIn("make_chart()", image_result.text)
            self.assertEqual(len(image_result.images), 1)
            self.assertEqual(image_result.images[0].mime_type, "image/png")
            with Image.open(BytesIO(image_result.images[0].data)) as viewed:
                self.assertEqual(viewed.size, (8, 6))
            self.assertEqual(path.read_bytes(), original)

    def test_out_of_range_image_is_a_recoverable_tool_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "empty.ipynb").write_bytes(_notebook({
                "cell_type": "markdown", "metadata": {}, "source": "none"
            }))
            result = connect(root).call("inspect_notebook_image", {
                "path": "empty.ipynb", "image_index": 1,
            })
            self.assertTrue(result.is_error)
            self.assertIn("contains no inspectable", result.text)


if __name__ == "__main__":
    unittest.main()
