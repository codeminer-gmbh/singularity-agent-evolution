"""Bounded, dependency-free inspection of Jupyter notebook documents.

Notebooks are JSON but generic JSON previews obscure their most important semantics:
ordered code/markdown cells and typed execution outputs.  This module renders those
semantics as readable text and exposes raster display outputs for visual inspection.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any

from evolving_agent.images import ImageError, ImageInfo, inspect_raster, render_raster_view

_MAX_NOTEBOOK_BYTES = 32_000_000
_MAX_CELLS = 20_000
_MAX_OUTPUTS = 100_000
_MAX_EXTRACTED_CHARACTERS = 4_000_000
_IMAGE_MIMES = ("image/png", "image/jpeg", "image/gif", "image/webp")


class NotebookError(ValueError):
    """The input is not a safely inspectable Jupyter notebook."""


@dataclass(frozen=True)
class NotebookImage:
    data: bytes
    mime_type: str
    info: ImageInfo
    index: int
    total: int
    cell_number: int
    output_number: int
    cell_source: str


def _parse(data: bytes) -> dict[str, Any]:
    if not isinstance(data, bytes):
        raise NotebookError("notebook data must be bytes")
    if len(data) > _MAX_NOTEBOOK_BYTES:
        raise NotebookError("the notebook exceeds the 32 MB inspection limit")
    try:
        value = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise NotebookError(f"the file is not valid UTF-8 Jupyter notebook JSON: {error}") from error
    if not isinstance(value, dict) or not isinstance(value.get("cells"), list):
        raise NotebookError("notebook JSON must be an object with a cells array")
    if len(value["cells"]) > _MAX_CELLS:
        raise NotebookError(f"the notebook has more than {_MAX_CELLS} cells")
    return value


def _text(value: Any, *, label: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "".join(value)
    raise NotebookError(f"{label} must be a string or an array of strings")


def _display_text(data: Any, label: str, image_offset: int) -> tuple[list[str], int]:
    if not isinstance(data, dict):
        raise NotebookError(f"{label} data must be an object")
    lines: list[str] = []
    # MIME bundles can contain complementary representations. Preserve common
    # textual forms instead of hiding JSON or HTML behind a plain fallback.
    if "text/plain" in data:
        lines.append(_text(data["text/plain"], label=f"{label} text/plain"))
    if "text/markdown" in data:
        lines.append("[Markdown]\n" + _text(data["text/markdown"], label=f"{label} text/markdown"))
    if "text/html" in data:
        lines.append("[HTML]\n" + _text(data["text/html"], label=f"{label} text/html"))
    if "application/json" in data:
        try:
            compact = json.dumps(data["application/json"], ensure_ascii=False, separators=(",", ":"))
            lines.append("application/json: " + compact)
        except (TypeError, ValueError, RecursionError):
            lines.append("[unrenderable application/json output]")
    image_types = [mime for mime in _IMAGE_MIMES if mime in data]
    image_count = 1 if image_types else 0
    if image_types:
        lines.append(f"[visual image {image_offset + 1}: " + ", ".join(image_types) + "]")
    if not lines:
        shown = ", ".join(sorted(str(key) for key in data)[:12])
        lines.append(f"[rich output types: {shown or 'none'}]")
    return lines, image_count


def extract_notebook(data: bytes) -> str:
    """Render notebook cells and outputs as bounded, readable text."""
    notebook = _parse(data)
    cells = notebook["cells"]
    language = ""
    metadata = notebook.get("metadata")
    if isinstance(metadata, dict):
        language_info = metadata.get("language_info")
        kernelspec = metadata.get("kernelspec")
        if isinstance(language_info, dict) and isinstance(language_info.get("name"), str):
            language = language_info["name"]
        elif isinstance(kernelspec, dict) and isinstance(kernelspec.get("language"), str):
            language = kernelspec["language"]
    rendered = [f"[Jupyter notebook: {len(cells)} cells" + (f", language={language}" if language else "") + "]"]
    rendered_characters = len(rendered[0])
    output_count = 0
    visual_count = 0
    for cell_index, cell in enumerate(cells, 1):
        if not isinstance(cell, dict):
            raise NotebookError(f"cell {cell_index} must be an object")
        kind = cell.get("cell_type")
        if kind not in {"code", "markdown", "raw"}:
            kind = str(kind) if kind is not None else "unknown"
        source = _text(cell.get("source", ""), label=f"cell {cell_index} source")
        execution = cell.get("execution_count")
        suffix = f" execution={execution}" if kind == "code" and (execution is None or isinstance(execution, int)) else ""
        cell_text = f"\n--- Cell {cell_index} [{kind}{suffix}] ---\n{source}"
        rendered.append(cell_text)
        rendered_characters += len(cell_text)
        outputs = cell.get("outputs", [])
        if outputs is None:
            outputs = []
        if not isinstance(outputs, list):
            raise NotebookError(f"cell {cell_index} outputs must be an array")
        output_count += len(outputs)
        if output_count > _MAX_OUTPUTS:
            raise NotebookError(f"the notebook has more than {_MAX_OUTPUTS} outputs")
        for output_index, output in enumerate(outputs, 1):
            if not isinstance(output, dict):
                raise NotebookError(f"cell {cell_index} output {output_index} must be an object")
            output_type = output.get("output_type", "unknown")
            label = f"cell {cell_index} output {output_index}"
            pieces: list[str]
            if output_type == "stream":
                stream_name = output.get("name", "stream")
                pieces = [f"[stream {stream_name}]\n" + _text(output.get("text", ""), label=f"{label} text")]
            elif output_type == "error":
                traceback = output.get("traceback", [])
                if isinstance(traceback, list) and all(isinstance(item, str) for item in traceback):
                    pieces = ["\n".join(traceback)]
                else:
                    pieces = [f"{output.get('ename', 'Error')}: {output.get('evalue', '')}"]
            elif output_type in {"display_data", "execute_result"}:
                pieces, added_images = _display_text(output.get("data", {}), label, visual_count)
                visual_count += added_images
            else:
                pieces = [f"[unsupported output type {output_type!r}]"]
            output_text = f"\n[Output {output_index}: {output_type}]\n" + "\n".join(pieces)
            rendered.append(output_text)
            rendered_characters += len(output_text)
        if rendered_characters > _MAX_EXTRACTED_CHARACTERS:
            rendered.append("\n[notebook extraction truncated at the safe character limit]")
            break
    return "".join(rendered)


def _decode_image(value: Any, label: str) -> tuple[bytes, ImageInfo]:
    encoded = "".join(_text(value, label=label).split())
    # Reject oversized payloads before allocating their decoded form.
    if len(encoded) > 14_000_000:
        raise NotebookError(f"{label} exceeds the safe image size limit")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise NotebookError(f"{label} is not valid base64") from error
    if len(data) > 10_000_000:
        raise NotebookError(f"{label} exceeds the 10 MB decoded image limit")
    try:
        return data, inspect_raster(data)
    except ImageError as error:
        raise NotebookError(f"{label} is not a valid supported image: {error}") from error


def extract_notebook_image(data: bytes, image_index: int, *, max_dimension: int = 2048) -> NotebookImage:
    """Return one validated raster output, in cell/output encounter order."""
    if not isinstance(image_index, int) or isinstance(image_index, bool) or image_index < 1:
        raise NotebookError("image_index must be a positive integer")
    notebook = _parse(data)
    found: list[tuple[bytes, ImageInfo, int, int, str]] = []
    output_count = 0
    for cell_index, cell in enumerate(notebook["cells"], 1):
        if not isinstance(cell, dict):
            raise NotebookError(f"cell {cell_index} must be an object")
        source = _text(cell.get("source", ""), label=f"cell {cell_index} source")
        outputs = cell.get("outputs", []) or []
        if not isinstance(outputs, list):
            raise NotebookError(f"cell {cell_index} outputs must be an array")
        output_count += len(outputs)
        if output_count > _MAX_OUTPUTS:
            raise NotebookError(f"the notebook has more than {_MAX_OUTPUTS} outputs")
        for output_index, output in enumerate(outputs, 1):
            if not isinstance(output, dict) or output.get("output_type") not in {"display_data", "execute_result"}:
                continue
            bundle = output.get("data", {})
            if not isinstance(bundle, dict):
                continue
            # One output may advertise fallbacks of the same visual; select the
            # first supported encoding rather than counting duplicates.
            for mime in _IMAGE_MIMES:
                if mime in bundle:
                    image_data, info = _decode_image(bundle[mime], f"cell {cell_index} output {output_index} {mime}")
                    if info.mime_type != mime:
                        raise NotebookError(
                            f"cell {cell_index} output {output_index} declares {mime} but contains {info.mime_type}"
                        )
                    found.append((image_data, info, cell_index, output_index, source))
                    break
    if not found:
        raise NotebookError("the notebook contains no inspectable PNG, JPEG, GIF, or WebP outputs")
    if image_index > len(found):
        raise NotebookError(f"image_index {image_index} is beyond the notebook's {len(found)} inspectable images")
    image_data, info, cell_number, output_number, source = found[image_index - 1]
    try:
        viewed = render_raster_view(image_data, info, max_dimension=max_dimension)
    except ImageError as error:
        raise NotebookError(str(error)) from error
    return NotebookImage(viewed, "image/png", info, image_index, len(found), cell_number, output_number, source)
