"""Bounded retrieval of public text resources for model research.

This deliberately uses the standard library.  The container's network policy is
the authority on what can be reached; this module makes individual requests
predictable in time and size and turns HTML into model-friendly text.
"""

from __future__ import annotations

import re
import socket
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_MAX_DOWNLOAD_BYTES = 2_000_000
_DEFAULT_CHARACTERS = 20_000
_MAX_REDIRECTS = 5
_USER_AGENT = "EvolvingAgent/1.0 (bounded text fetcher)"
_TEXT_TYPES = (
    "application/json",
    "application/ld+json",
    "application/xml",
    "application/xhtml+xml",
)


class WebFetchError(Exception):
    """A URL could not safely be turned into useful bounded text."""



def _validate_url(url: str) -> None:
    if not isinstance(url, str) or not url or len(url) > 8_000:
        raise WebFetchError("url must be a non-empty string no longer than 8000 characters")
    try:
        parsed = urlsplit(url)
        # Accessing port separately detects malformed/non-numeric ports.
        parsed.port
    except ValueError as exc:
        raise WebFetchError(f"invalid URL: {exc}") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise WebFetchError("only http and https URLs can be fetched")
    if not parsed.hostname:
        raise WebFetchError("URL must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise WebFetchError("URLs containing credentials are not accepted")


class _Redirects(HTTPRedirectHandler):
    def __init__(self) -> None:
        super().__init__()
        self.destinations: list[str] = []

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        if len(self.destinations) >= _MAX_REDIRECTS:
            raise WebFetchError(f"more than {_MAX_REDIRECTS} redirects")
        absolute = urljoin(req.full_url, newurl)
        _validate_url(absolute)
        self.destinations.append(absolute)
        return super().redirect_request(req, fp, code, msg, headers, absolute)


class _ReadableHTML(HTMLParser):
    """Small tolerant HTML-to-text renderer with useful link destinations."""

    _hidden = {"script", "style", "noscript", "template", "svg", "canvas"}
    _breaks = {
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl",
        "dt", "figcaption", "footer", "form", "h1", "h2", "h3", "h4", "h5",
        "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
        "table", "td", "th", "tr", "ul",
    }

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._hidden_depth = 0
        self._parts: list[str] = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._hidden:
            self._hidden_depth += 1
            return
        if self._hidden_depth:
            return
        if tag == "title":
            self._in_title = True
        if tag in self._breaks:
            self._parts.append("\n")
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                absolute = urljoin(self._base_url, href)
                if urlsplit(absolute).scheme.lower() in {"http", "https"}:
                    self._parts.append(f" [link: {absolute}] ")
        elif tag == "img":
            alt = dict(attrs).get("alt")
            if alt:
                self._parts.append(f" [image: {alt}] ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._hidden:
            if self._hidden_depth:
                self._hidden_depth -= 1
            return
        if self._hidden_depth:
            return
        if tag == "title":
            self._in_title = False
        if tag in self._breaks:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._hidden_depth:
            return
        if self._in_title:
            self.title += data
        else:
            self._parts.append(data)

    def text(self) -> str:
        # Preserve paragraph boundaries while collapsing formatting whitespace.
        lines = []
        for line in "".join(self._parts).splitlines():
            cleaned = re.sub(r"\s+", " ", line).strip()
            if cleaned and (not lines or cleaned != lines[-1]):
                lines.append(cleaned)
        return "\n".join(lines)


def _is_html(content_type: str, data: bytes) -> bool:
    return "html" in content_type or data.lstrip()[:32].lower().startswith(
        (b"<!doctype html", b"<html")
    )


def _is_textual(content_type: str) -> bool:
    return (
        not content_type
        or content_type.startswith("text/")
        or any(kind in content_type for kind in _TEXT_TYPES)
        or content_type.endswith("+json")
        or content_type.endswith("+xml")
    )


def fetch_url(
    url: str,
    *,
    timeout_seconds: int = 20,
    max_characters: int = _DEFAULT_CHARACTERS,
) -> str:
    """Fetch one HTTP(S) URL and return metadata plus readable bounded text."""
    _validate_url(url)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int):
        raise WebFetchError("timeout_seconds must be an integer")
    if not 1 <= timeout_seconds <= 60:
        raise WebFetchError("timeout_seconds must be between 1 and 60")
    if isinstance(max_characters, bool) or not isinstance(max_characters, int):
        raise WebFetchError("max_characters must be an integer")
    if not 1_000 <= max_characters <= 30_000:
        raise WebFetchError("max_characters must be between 1000 and 30000")

    redirects = _Redirects()
    opener = build_opener(redirects)
    request = Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain,application/json,application/xml;q=0.9,*/*;q=0.2"},
    )
    try:
        with opener.open(request, timeout=timeout_seconds) as response:
            final_url = response.geturl()
            _validate_url(final_url)
            content_type = response.headers.get_content_type().lower()
            declared = response.headers.get("Content-Length")
            if declared:
                try:
                    if int(declared) > _MAX_DOWNLOAD_BYTES:
                        raise WebFetchError(
                            f"response is larger than the {_MAX_DOWNLOAD_BYTES}-byte download limit"
                        )
                except ValueError:
                    pass
            data = response.read(_MAX_DOWNLOAD_BYTES + 1)
            if len(data) > _MAX_DOWNLOAD_BYTES:
                raise WebFetchError(
                    f"response exceeded the {_MAX_DOWNLOAD_BYTES}-byte download limit"
                )
            if not _is_textual(content_type) and not _is_html(content_type, data):
                raise WebFetchError(
                    f"response is not a text format (Content-Type: {content_type or 'unknown'})"
                )
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                decoded = data.decode(charset, errors="replace")
            except LookupError:
                decoded = data.decode("utf-8", errors="replace")
    except WebFetchError:
        raise
    except HTTPError as exc:
        raise WebFetchError(f"HTTP {exc.code} while fetching {url}: {exc.reason}") from exc
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise WebFetchError(f"could not fetch {url}: {reason}") from exc

    title = ""
    if _is_html(content_type, data):
        parser = _ReadableHTML(final_url)
        try:
            parser.feed(decoded)
            parser.close()
        except Exception as exc:
            raise WebFetchError(f"could not parse HTML response: {exc}") from exc
        body = parser.text()
        title = re.sub(r"\s+", " ", parser.title).strip()
    else:
        body = decoded.strip()

    if not body:
        body = "(The response contained no readable text.)"
    truncated = len(body) > max_characters
    if truncated:
        body = body[:max_characters].rstrip() + "\n[content truncated]"
    metadata = [f"URL: {final_url}", f"Content-Type: {content_type or 'unknown'}"]
    if title:
        metadata.append(f"Title: {title[:500]}")
    if redirects.destinations:
        metadata.append(f"Redirects: {len(redirects.destinations)} redirect(s)")
    return "\n".join(metadata) + "\n\n" + body
