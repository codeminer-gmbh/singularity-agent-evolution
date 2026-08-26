"""Safe structural inspection of model-supported raster images.

Image bytes are untrusted and are forwarded to a multimodal model.  Signature
checks alone are not enough: malformed files fail later at the API boundary and
huge canvas declarations can trigger expensive decoding.  This module reads
only container headers, validates their framing, and bounds dimensions without
allocating a pixel buffer.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

_MAX_DIMENSION = 16_384
_MAX_PIXELS = 64_000_000
_MAX_RENDERED_BYTES = 10_000_000


class ImageError(Exception):
    """Bytes do not describe a safe supported raster image."""


@dataclass(frozen=True)
class ImageInfo:
    mime_type: str
    width: int
    height: int
    animated: bool = False


@dataclass(frozen=True)
class RenderedImage:
    """A model-friendly view derived from a validated source image."""

    data: bytes
    mime_type: str
    width: int
    height: int
    frame: int
    frame_count: int
    crop: tuple[int, int, int, int] | None


def render_raster(
    data: bytes,
    info: ImageInfo,
    *,
    crop: tuple[int, int, int, int] | None = None,
    frame: int = 0,
    max_dimension: int = 2048,
) -> RenderedImage:
    """Decode, crop, and downscale one view for visual inspection.

    Callers first validate the complete untrusted container and its canvas
    bounds with :func:`inspect_raster`, and only then opt into decoding.
    Cropping lets a model zoom into dense screenshots and diagrams instead of
    repeatedly receiving an unreadably scaled whole image.
    """
    if not isinstance(info, ImageInfo):
        raise ImageError("image metadata must come from inspect_raster")
    if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
        raise ImageError("image frame must be a non-negative integer")
    if not isinstance(max_dimension, int) or isinstance(max_dimension, bool):
        raise ImageError("maximum image dimension must be an integer")
    if not 256 <= max_dimension <= 4096:
        raise ImageError("maximum image dimension must be between 256 and 4096")

    try:
        with Image.open(BytesIO(data)) as source:
            frame_count = int(getattr(source, "n_frames", 1))
            if frame >= frame_count:
                raise ImageError(
                    f"frame {frame} does not exist; valid frames are 0 through {frame_count - 1}"
                )
            source.seek(frame)
            # Coordinates follow the orientation viewers use, rather than an
            # unrotated JPEG storage canvas.
            view = ImageOps.exif_transpose(source).copy()
    except ImageError:
        raise
    except (EOFError, OSError, SyntaxError, ValueError) as exc:
        raise ImageError(f"the requested image view could not be decoded: {exc}") from exc

    applied_crop = None
    if crop is not None:
        x, y, width, height = crop
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ImageError("crop x/y must be non-negative and width/height must be positive")
        if x + width > view.width or y + height > view.height:
            raise ImageError(
                f"crop ({x}, {y}, {width}, {height}) exceeds the displayed "
                f"image bounds {view.width}x{view.height}"
            )
        view = view.crop((x, y, x + width, y + height))
        applied_crop = crop

    if max(view.size) > max_dimension:
        view.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)

    # PNG preserves screenshot text and transparency. Pathological noisy PNGs
    # can exceed the input/API payload bound, so fall back to a compact JPEG.
    output = BytesIO()
    if view.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"):
        view = view.convert("RGBA" if "A" in view.getbands() else "RGB")
    view.save(output, format="PNG", optimize=True)
    mime_type = "image/png"
    if output.tell() > _MAX_RENDERED_BYTES:
        background = Image.new("RGB", view.size, "white")
        if "A" in view.getbands():
            background.paste(view, mask=view.getchannel("A"))
        else:
            background.paste(view.convert("RGB"))
        # High-entropy 4096px views can still produce very large JPEGs. Keep
        # shrinking until the actual encoded representation satisfies the hard
        # payload bound rather than assuming a quality setting will do so.
        while True:
            output = BytesIO()
            background.save(output, format="JPEG", quality=85, optimize=True)
            if output.tell() <= _MAX_RENDERED_BYTES:
                break
            next_size = (
                max(1, int(background.width * 0.8)),
                max(1, int(background.height * 0.8)),
            )
            background.thumbnail(next_size, Image.Resampling.LANCZOS)
        view = background
        mime_type = "image/jpeg"
    return RenderedImage(
        output.getvalue(), mime_type, view.width, view.height,
        frame, frame_count, applied_crop,
    )


def inspect_raster(data: bytes) -> ImageInfo:
    """Return metadata after bounded structural validation.

    No decompression is performed.  PNG chunk CRCs and outer framing are
    checked; the other formats are walked far enough to prove that a real image
    header and finite canvas are present.
    """
    if not isinstance(data, bytes):
        raise ImageError("image data must be bytes")
    try:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            info = _png(data)
        elif data.startswith(b"\xff\xd8"):
            info = _jpeg(data)
        elif data.startswith((b"GIF87a", b"GIF89a")):
            info = _gif(data)
        elif len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            info = _webp(data)
        else:
            raise ImageError("the file is not a valid supported image (PNG, JPEG, GIF, or WebP)")
    except (IndexError, struct.error, OverflowError) as exc:
        raise ImageError("the file has a truncated or malformed image header") from exc
    _safe_dimensions(info.width, info.height)
    _verify_with_decoder(data, info)
    return info


def _verify_with_decoder(data: bytes, info: ImageInfo) -> None:
    """Have the real decoder prove that compressed/container data is intact.

    Header walking rejects dangerous dimensions before Pillow sees the file.
    ``verify`` then checks the complete stream without allocating a decoded
    pixel canvas. Both layers matter: Pillow intentionally supports many more
    input formats and applies its own, substantially looser size threshold.
    """
    expected = {
        "image/png": "PNG",
        "image/jpeg": "JPEG",
        "image/gif": "GIF",
        "image/webp": "WEBP",
    }[info.mime_type]
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != expected:
                raise ImageError(
                    f"image signature and decoded format disagree ({expected} vs {image.format})"
                )
            if image.size != (info.width, info.height):
                raise ImageError("image container contains inconsistent dimensions")
            image.verify()
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageError(f"the {expected} image is corrupt or incomplete: {exc}") from exc


def _safe_dimensions(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ImageError("image dimensions must be positive")
    if width > _MAX_DIMENSION or height > _MAX_DIMENSION or width * height > _MAX_PIXELS:
        raise ImageError(
            f"image dimensions exceed the safe limit ({width}x{height}; "
            f"maximum side {_MAX_DIMENSION}, maximum {_MAX_PIXELS} pixels)"
        )


def _png(data: bytes) -> ImageInfo:
    position = 8
    width = height = 0
    saw_ihdr = saw_iend = False
    animated = False
    while position + 12 <= len(data):
        length = struct.unpack_from(">I", data, position)[0]
        kind = data[position + 4 : position + 8]
        end = position + 12 + length
        if end > len(data):
            raise ImageError("the PNG contains a truncated chunk")
        payload = data[position + 8 : position + 8 + length]
        expected_crc = struct.unpack_from(">I", data, position + 8 + length)[0]
        # Read IHDR dimensions before checksum validation so hostile dimensions
        # are rejected at the resource-policy boundary even when the rest of
        # the header is corrupt. No allocation or decoding occurs here.
        if not saw_ihdr and kind == b"IHDR" and length == 13:
            width, height = struct.unpack_from(">II", payload)
            _safe_dimensions(width, height)
        if zlib.crc32(kind + payload) & 0xFFFFFFFF != expected_crc:
            raise ImageError("the PNG contains a chunk with an invalid checksum")
        if not saw_ihdr:
            if kind != b"IHDR" or length != 13:
                raise ImageError("the PNG does not begin with a valid IHDR chunk")
            saw_ihdr = True
            # Reject impossible method values while leaving legal color modes
            # to the decoder used by the model provider.
            if payload[10] != 0 or payload[11] != 0 or payload[12] not in (0, 1):
                raise ImageError("the PNG IHDR declares unsupported methods")
        elif kind == b"IHDR":
            raise ImageError("the PNG contains more than one IHDR chunk")
        if kind == b"acTL":
            animated = True
        if kind == b"IEND":
            if length != 0:
                raise ImageError("the PNG IEND chunk is malformed")
            saw_iend = True
            position = end
            break
        position = end
    if not saw_ihdr or not saw_iend:
        raise ImageError("the PNG is incomplete (missing IHDR or IEND)")
    if any(byte not in b" \t\r\n" for byte in data[position:]):
        raise ImageError("the PNG has unexpected data after IEND")
    return ImageInfo("image/png", width, height, animated)


# Start-of-frame markers carrying sample precision and dimensions.  DHT (C4),
# JPG (C8), DAC (CC), and restart markers do not have this shape.
_JPEG_SOF = frozenset((*range(0xC0, 0xC4), *range(0xC5, 0xC8), *range(0xC9, 0xCC), *range(0xCD, 0xD0)))


def _jpeg(data: bytes) -> ImageInfo:
    position = 2
    width = height = 0
    while position < len(data):
        # Padding and fill bytes are legal between marker segments.
        if data[position] != 0xFF:
            position += 1
            continue
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            break
        marker = data[position]
        position += 1
        if marker == 0xD9:  # EOI
            break
        if marker in range(0xD0, 0xD8) or marker == 0x01:
            continue
        if marker == 0x00:  # stuffed byte in entropy data
            continue
        if position + 2 > len(data):
            raise ImageError("the JPEG contains a truncated marker")
        length = struct.unpack_from(">H", data, position)[0]
        if length < 2 or position + length > len(data):
            raise ImageError("the JPEG contains an invalid marker length")
        if marker in _JPEG_SOF:
            if length < 8:
                raise ImageError("the JPEG frame header is too short")
            height, width = struct.unpack_from(">HH", data, position + 3)
            _safe_dimensions(width, height)
        position += length
    if not width or not height:
        raise ImageError("the JPEG has no valid frame header")
    if b"\xff\xd9" not in data:
        raise ImageError("the JPEG is incomplete (missing end marker)")
    return ImageInfo("image/jpeg", width, height)


def _gif(data: bytes) -> ImageInfo:
    if len(data) < 14:
        raise ImageError("the GIF header is truncated")
    width, height = struct.unpack_from("<HH", data, 6)
    _safe_dimensions(width, height)
    if data[-1] != 0x3B:
        raise ImageError("the GIF is incomplete (missing trailer)")
    # Netscape's loop extension is the conventional animation indicator.  A
    # second image descriptor also catches animated GIFs without that block.
    animated = b"NETSCAPE2.0" in data or data.count(b"\x2c") > 1
    return ImageInfo("image/gif", width, height, animated)


def _webp(data: bytes) -> ImageInfo:
    declared = struct.unpack_from("<I", data, 4)[0]
    if declared + 8 > len(data):
        raise ImageError("the WebP RIFF container is truncated")
    position = 12
    animated = False
    width = height = 0
    limit = declared + 8
    while position + 8 <= limit:
        kind = data[position : position + 4]
        size = struct.unpack_from("<I", data, position + 4)[0]
        payload_start = position + 8
        end = payload_start + size
        if end > limit:
            raise ImageError("the WebP contains a truncated chunk")
        payload = data[payload_start:end]
        if kind == b"VP8X" and size >= 10:
            animated = bool(payload[0] & 0x02)
            width = int.from_bytes(payload[4:7], "little") + 1
            height = int.from_bytes(payload[7:10], "little") + 1
        elif kind == b"VP8L" and size >= 5 and payload[0] == 0x2F and not width:
            bits = int.from_bytes(payload[1:5], "little")
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
        elif kind == b"VP8 " and size >= 10 and payload[3:6] == b"\x9d\x01\x2a" and not width:
            width = struct.unpack_from("<H", payload, 6)[0] & 0x3FFF
            height = struct.unpack_from("<H", payload, 8)[0] & 0x3FFF
        position = end + (size & 1)
    if not width or not height:
        raise ImageError("the WebP has no valid image header")
    return ImageInfo("image/webp", width, height, animated)
