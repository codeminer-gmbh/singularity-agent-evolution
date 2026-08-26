"""Bounded retrieval of public text resources for model research.

This deliberately uses the standard library.  The container's network policy is
the authority on what can be reached; this module makes individual requests
predictable in time and size and turns HTML into model-friendly text.
"""

from __future__ import annotations

import base64
import hashlib
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .documents import DocumentError, extract_document, page_text

_MAX_DOWNLOAD_BYTES = 16_000_000
_DEFAULT_CHARACTERS = 20_000
_MAX_REDIRECTS = 5
_USER_AGENT = "EvolvingAgent/1.0 (bounded text fetcher)"
# Kept as a module setting so deployments and deterministic tests can point
# discovery at a compatible HTML endpoint without changing request logic.
_SEARCH_ENDPOINT = "https://www.bing.com/search"
_FALLBACK_SEARCH_ENDPOINT = "https://html.duckduckgo.com/html/"
_TEXT_TYPES = (
    "application/json",
    "application/ld+json",
    "application/xml",
    "application/xhtml+xml",
)
_DOCUMENT_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.oasis.opendocument.text": ".odt",
    "application/vnd.oasis.opendocument.spreadsheet": ".ods",
    "application/vnd.oasis.opendocument.presentation": ".odp",
    "application/epub+zip": ".epub",
}
_DOCUMENT_SUFFIXES = frozenset(_DOCUMENT_TYPES.values())


class WebFetchError(Exception):
    """A URL could not safely be turned into useful bounded text."""


@dataclass(frozen=True)
class DownloadedResource:
    """A bounded public resource retrieved without text conversion."""

    data: bytes
    final_url: str
    content_type: str
    sha256: str
    redirects: int


def download_url(
    url: str, *, timeout_seconds: int = 30, max_bytes: int = _MAX_DOWNLOAD_BYTES
) -> DownloadedResource:
    """Retrieve arbitrary HTTP(S) bytes for saving in a workspace.

    Unlike :func:`fetch_url`, this intentionally does not decode or extract the
    response. It bridges images, archives, datasets, and other artifacts into
    local tools while retaining hard URL, redirect, time, and size bounds.
    """
    _validate_url(url)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int):
        raise WebFetchError("timeout_seconds must be an integer")
    if not 1 <= timeout_seconds <= 60:
        raise WebFetchError("timeout_seconds must be between 1 and 60")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise WebFetchError("max_bytes must be an integer")
    if not 1 <= max_bytes <= _MAX_DOWNLOAD_BYTES:
        raise WebFetchError(f"max_bytes must be between 1 and {_MAX_DOWNLOAD_BYTES}")

    redirects = _Redirects()
    request = Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "*/*"})
    try:
        with build_opener(redirects).open(request, timeout=timeout_seconds) as response:
            final_url = response.geturl()
            _validate_url(final_url)
            declared = response.headers.get("Content-Length")
            if declared:
                try:
                    if int(declared) > max_bytes:
                        raise WebFetchError(
                            f"response is larger than the {max_bytes}-byte download limit"
                        )
                except ValueError:
                    pass
            data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise WebFetchError(f"response exceeded the {max_bytes}-byte download limit")
            content_type = response.headers.get_content_type().lower()
    except WebFetchError:
        raise
    except HTTPError as exc:
        raise WebFetchError(f"HTTP {exc.code} while downloading {url}: {exc.reason}") from exc
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise WebFetchError(f"could not download {url}: {reason}") from exc
    return DownloadedResource(
        data=data,
        final_url=final_url,
        content_type=content_type or "application/octet-stream",
        sha256=hashlib.sha256(data).hexdigest(),
        redirects=len(redirects.destinations),
    )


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


def _document_name(
    content_type: str, final_url: str, data: bytes, content_disposition: str
) -> str | None:
    """Return a usable extraction filename for a recognized remote document."""
    suffix = _DOCUMENT_TYPES.get(content_type)
    # Signed download URLs commonly preserve a filename only in this header.
    disposition_match = re.search(
        r"filename\*?\s*=\s*(?:UTF-8''|\")?([^\";]+)",
        content_disposition,
        flags=re.IGNORECASE,
    )
    disposition_name = unquote(disposition_match.group(1)).lower() if disposition_match else ""
    path_name = urlsplit(final_url).path.lower().rsplit("/", 1)[-1]
    # Do not let a misleading .pdf URL override an authoritative text/HTML MIME type.
    if not suffix and not _is_textual(content_type) and not _is_html(content_type, data):
        candidates = (disposition_name, path_name)
        suffix = next(
            (
                extension
                for name in candidates
                for extension in _DOCUMENT_SUFFIXES
                if name.endswith(extension)
            ),
            None,
        )
    # Magic handles generic or incorrect MIME types on opaque download URLs.
    if data.lstrip().startswith(b"%PDF-"):
        suffix = ".pdf"
    return f"remote{suffix}" if suffix else None


def fetch_url(
    url: str,
    *,
    timeout_seconds: int = 20,
    start_character: int = 1,
    max_characters: int = _DEFAULT_CHARACTERS,
) -> str:
    """Fetch one HTTP(S) URL and return a page of its readable text."""
    _validate_url(url)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int):
        raise WebFetchError("timeout_seconds must be an integer")
    if not 1 <= timeout_seconds <= 60:
        raise WebFetchError("timeout_seconds must be between 1 and 60")
    if isinstance(start_character, bool) or not isinstance(start_character, int):
        raise WebFetchError("start_character must be an integer")
    if start_character < 1:
        raise WebFetchError("start_character must be at least 1")
    if isinstance(max_characters, bool) or not isinstance(max_characters, int):
        raise WebFetchError("max_characters must be an integer")
    if not 100 <= max_characters <= 30_000:
        raise WebFetchError("max_characters must be between 100 and 30000")

    redirects = _Redirects()
    opener = build_opener(redirects)
    request = Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain,application/json,application/pdf,application/xml;q=0.9,*/*;q=0.2"},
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
            document_name = _document_name(
                content_type,
                final_url,
                data,
                response.headers.get("Content-Disposition", ""),
            )
            if not _is_textual(content_type) and not _is_html(content_type, data) and not document_name:
                raise WebFetchError(
                    f"response is not a text or readable document format "
                    f"(Content-Type: {content_type or 'unknown'})"
                )
            decoded = ""
            if not document_name:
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
    if document_name:
        try:
            body = extract_document(data, document_name)
        except DocumentError as exc:
            raise WebFetchError(f"could not extract remote document: {exc}") from exc
    elif _is_html(content_type, data):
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
    try:
        body = page_text(
            body, start_character=start_character, max_characters=max_characters
        )
    except DocumentError as exc:
        raise WebFetchError(str(exc)) from exc
    metadata = [f"URL: {final_url}", f"Content-Type: {content_type or 'unknown'}"]
    if title:
        metadata.append(f"Title: {title[:500]}")
    if redirects.destinations:
        metadata.append(f"Redirects: {len(redirects.destinations)} redirect(s)")
    return "\n".join(metadata) + "\n\n" + body


@dataclass(frozen=True)
class SearchResult:
    """One concise result extracted from a public search response."""

    title: str
    url: str
    snippet: str


class _BingResults(HTMLParser):
    """Extract organic results without depending on a browser or JavaScript."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._active = False
        self._in_heading = False
        self._in_title_link = False
        self._in_snippet = False
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []
        self._url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        if not self._active and tag == "li" and "b_algo" in classes:
            self._active = True
            self._title_parts = []
            self._snippet_parts = []
            self._url = ""
            return
        if not self._active:
            return
        if tag == "h2":
            self._in_heading = True
        elif tag == "a" and self._in_heading and not self._url:
            href = values.get("href")
            if href:
                self._url = href
                self._in_title_link = True
        elif tag == "p" and self._title_parts and not self._snippet_parts:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if not self._active:
            return
        if tag == "a":
            self._in_title_link = False
        elif tag == "h2":
            self._in_heading = False
            self._in_title_link = False
        elif tag == "p":
            self._in_snippet = False
        elif tag == "li":
            if self._url and self._title_parts:
                title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
                snippet = re.sub(r"\s+", " ", "".join(self._snippet_parts)).strip()
                self.results.append(SearchResult(title, _direct_bing_url(self._url), snippet))
            self._active = False
            self._in_heading = False
            self._in_title_link = False
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._title_parts.append(data)
        elif self._in_snippet:
            self._snippet_parts.append(data)


class _DuckDuckGoResults(HTMLParser):
    """Extract results from DuckDuckGo's lightweight HTML response.

    This is also a useful fallback parser for search-compatible mirrors.  The
    primary backend has changed formats and availability over time, so keeping
    parsing independent from transport prevents a harmless markup variation
    from disabling research entirely.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []
        self._url = ""
        self._in_title = False
        self._snippet_tag = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._finish_result()
            href = values.get("href") or ""
            direct = _direct_duckduckgo_url(href)
            try:
                _validate_url(direct)
            except WebFetchError:
                return
            self._url = direct
            self._in_title = True
        elif "result__snippet" in classes and self._url:
            self._snippet_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        if tag == self._snippet_tag:
            self._snippet_tag = ""

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        elif self._snippet_tag:
            self._snippet_parts.append(data)

    def close(self) -> None:
        super().close()
        self._finish_result()

    def _finish_result(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
        snippet = re.sub(r"\s+", " ", "".join(self._snippet_parts)).strip()
        if self._url and title:
            self.results.append(SearchResult(title, self._url, snippet))
        self._title_parts = []
        self._snippet_parts = []
        self._url = ""
        self._in_title = False
        self._snippet_tag = ""


def _direct_duckduckgo_url(url: str) -> str:
    """Turn a DuckDuckGo redirect link into its public destination."""
    absolute = urljoin("https://duckduckgo.com", url)
    try:
        parsed = urlsplit(absolute)
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if parsed.hostname and parsed.hostname.endswith("duckduckgo.com") and target:
            _validate_url(target)
            return target
    except (ValueError, UnicodeError):
        pass
    return absolute


def _direct_bing_url(url: str) -> str:
    """Decode Bing's documented-in-HTML `u=a1<base64>` redirect when possible."""
    try:
        parsed = urlsplit(url)
        encoded = parse_qs(parsed.query).get("u", [""])[0]
        if parsed.hostname and parsed.hostname.endswith("bing.com") and encoded.startswith("a1"):
            payload = encoded[2:]
            payload += "=" * (-len(payload) % 4)
            direct = base64.urlsafe_b64decode(payload).decode("utf-8")
            _validate_url(direct)
            return direct
    except (ValueError, UnicodeError):
        pass
    return url


def _search_endpoint(
    endpoint: str, query: str, timeout_seconds: int
) -> list[SearchResult]:
    """Query and parse one HTML search backend."""
    separator = "&" if "?" in endpoint else "?"
    url = endpoint + separator + "q=" + quote_plus(query) + "&setlang=en-US&cc=US"
    redirects = _Redirects()
    request = Request(url, headers={
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.8",
    })
    try:
        with build_opener(redirects).open(request, timeout=timeout_seconds) as response:
            content_type = response.headers.get_content_type().lower()
            data = response.read(_MAX_DOWNLOAD_BYTES + 1)
            if len(data) > _MAX_DOWNLOAD_BYTES:
                raise WebFetchError("response exceeded the download limit")
            if not _is_html(content_type, data):
                raise WebFetchError("returned a non-HTML response")
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                decoded = data.decode(charset, errors="replace")
            except LookupError:
                decoded = data.decode("utf-8", errors="replace")
    except WebFetchError:
        raise
    except HTTPError as exc:
        raise WebFetchError(f"returned HTTP {exc.code}: {exc.reason}") from exc
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise WebFetchError(f"could not be reached: {reason}") from exc

    parsers = (_BingResults(), _DuckDuckGoResults())
    try:
        for parser in parsers:
            parser.feed(decoded)
            parser.close()
    except Exception as exc:
        raise WebFetchError(f"could not parse results: {exc}") from exc
    results = parsers[0].results or parsers[1].results
    if not results:
        raise WebFetchError(
            "returned no recognizable results (it may be blocking automated traffic)"
        )
    return results


def web_search(
    query: str,
    *,
    max_results: int = 8,
    timeout_seconds: int = 20,
) -> list[SearchResult]:
    """Search the public web and return bounded titles, direct URLs, and snippets.

    Search is deliberately separate from :func:`fetch_url`: discovery and reading
    are different operations, and callers can fetch only the promising results.
    The public backend may refuse automated traffic; that is reported as a normal
    tool failure rather than returning a challenge page as if it were evidence.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise WebFetchError("query must be a non-blank string no longer than 500 characters")
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= 10:
        raise WebFetchError("max_results must be an integer between 1 and 10")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 1 <= timeout_seconds <= 60:
        raise WebFetchError("timeout_seconds must be an integer between 1 and 60")

    # Public HTML endpoints periodically rate-limit or challenge automated
    # clients.  Discovery should not disappear merely because one provider is
    # unavailable, so fail over to a separately operated backend.  Keep the
    # configured primary first: tests and private compatible mirrors can patch
    # it without changing parser behavior.
    failures: list[str] = []
    endpoints = dict.fromkeys((_SEARCH_ENDPOINT, _FALLBACK_SEARCH_ENDPOINT))
    for endpoint in endpoints:
        try:
            return _search_endpoint(endpoint, query.strip(), timeout_seconds)[:max_results]
        except WebFetchError as exc:
            failures.append(f"{endpoint}: {exc}")
    raise WebFetchError("all search backends failed; " + "; ".join(failures))
