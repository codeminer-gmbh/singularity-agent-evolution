"""Bounded retrieval of public text resources for model research.

This deliberately uses the standard library.  The container's network policy is
the authority on what can be reached; this module makes individual requests
predictable in time and size and turns HTML into model-friendly text.
"""

from __future__ import annotations

import base64
import re
import socket
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_MAX_DOWNLOAD_BYTES = 2_000_000
_DEFAULT_CHARACTERS = 20_000
_MAX_REDIRECTS = 5
_USER_AGENT = "EvolvingAgent/1.0 (bounded text fetcher)"
_SEARCH_ENDPOINT = "https://html.duckduckgo.com/html/"
_BING_SEARCH_ENDPOINT = "https://www.bing.com/search"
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


@dataclass(frozen=True)
class SearchResult:
    """One concise result extracted from a public search response."""

    title: str
    url: str
    snippet: str


class _DuckDuckGoResults(HTMLParser):
    """Extract results from DuckDuckGo's deliberately script-free HTML page.

    Search result markup changes more often than APIs do, so this parser relies
    only on the two public semantic classes used by both the ``html`` and
    ``lite`` result pages.  Depth counters retain text nested in emphasis tags.
    A result is committed when the next title starts (or parsing finishes),
    which associates the following snippet without depending on wrapper tags.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._title_depth = 0
        self._snippet_depth = 0
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []
        self._url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._commit()
            self._url = _direct_duckduckgo_url(values.get("href") or "")
            self._title_depth = 1
            return
        if "result__snippet" in classes:
            self._snippet_depth = 1
            return
        if self._title_depth:
            self._title_depth += 1
        if self._snippet_depth:
            self._snippet_depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # Search titles/snippets rarely contain void tags, but treating one as
        # a balanced pair avoids leaving a depth counter permanently active.
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._title_depth:
            self._title_depth -= 1
        if self._snippet_depth:
            self._snippet_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._title_depth:
            self._title_parts.append(data)
        elif self._snippet_depth:
            self._snippet_parts.append(data)

    def close(self) -> None:
        super().close()
        self._commit()

    def _commit(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
        snippet = re.sub(r"\s+", " ", "".join(self._snippet_parts)).strip()
        if self._url and title:
            self.results.append(SearchResult(title, self._url, snippet))
        self._title_parts = []
        self._snippet_parts = []
        self._url = ""
        self._title_depth = 0
        self._snippet_depth = 0


def _direct_duckduckgo_url(url: str) -> str:
    """Return and validate the target of a DuckDuckGo result redirect."""
    try:
        absolute = urljoin("https://duckduckgo.com/", url)
        parsed = urlsplit(absolute)
        if parsed.hostname and (parsed.hostname == "duckduckgo.com" or parsed.hostname.endswith(".duckduckgo.com")):
            redirected = parse_qs(parsed.query).get("uddg", [""])[0]
            if redirected:
                absolute = redirected
        _validate_url(absolute)
        return absolute
    except (ValueError, WebFetchError):
        # Invalid and non-HTTP links are omitted when the result is committed.
        return ""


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
                direct_url = _direct_bing_url(self._url)
                if direct_url:
                    self.results.append(SearchResult(title, direct_url, snippet))
            self._active = False
            self._in_heading = False
            self._in_title_link = False
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._title_parts.append(data)
        elif self._in_snippet:
            self._snippet_parts.append(data)


def _direct_bing_url(url: str) -> str:
    """Return a validated target, decoding Bing's ``u=a1<base64>`` redirect."""
    try:
        parsed = urlsplit(url)
        encoded = parse_qs(parsed.query).get("u", [""])[0]
        is_bing = bool(
            parsed.hostname
            and (parsed.hostname == "bing.com" or parsed.hostname.endswith(".bing.com"))
        )
        if is_bing and encoded.startswith("a1"):
            payload = encoded[2:]
            payload += "=" * (-len(payload) % 4)
            url = base64.urlsafe_b64decode(payload).decode("utf-8")
        _validate_url(url)
        return url
    except (ValueError, UnicodeError, WebFetchError):
        # Search-page markup is untrusted input; never publish malformed,
        # relative, or non-HTTP result links to the model.
        return ""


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

    # DuckDuckGo's no-JavaScript endpoint and Bing have independent outage and
    # bot-blocking patterns.  Trying both gives the research tool useful
    # redundancy, while a shared deadline ensures fallback never doubles the
    # caller's advertised timeout.
    deadline = time.monotonic() + timeout_seconds
    encoded = quote_plus(query.strip())
    backends: tuple[tuple[str, str, type[HTMLParser]], ...] = (
        ("DuckDuckGo", _with_query(_SEARCH_ENDPOINT, "q=" + encoded), _DuckDuckGoResults),
        (
            "Bing",
            _with_query(_BING_SEARCH_ENDPOINT, "q=" + encoded + "&setlang=en-US&cc=US"),
            _BingResults,
        ),
    )
    failures: list[str] = []
    for name, url, parser_type in backends:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            failures.append(f"{name}: shared timeout exhausted")
            break
        try:
            decoded = _fetch_search_page(url, remaining)
            parser = parser_type()
            parser.feed(decoded)
            parser.close()
            results = getattr(parser, "results", [])
            if results:
                return list(results[:max_results])
            failures.append(f"{name}: no recognizable results")
        except WebFetchError as exc:
            failures.append(f"{name}: {exc}")
        except Exception as exc:
            failures.append(f"{name}: could not parse results: {exc}")

    raise WebFetchError("all search backends failed (" + "; ".join(failures) + ")")


def _with_query(endpoint: str, query: str) -> str:
    """Append an encoded query to a configurable search endpoint."""
    return endpoint + ("&" if "?" in endpoint else "?") + query


def _fetch_search_page(url: str, timeout_seconds: float) -> str:
    """Retrieve one bounded HTML search page within the shared deadline."""
    _validate_url(url)
    redirects = _Redirects()
    request = Request(url, headers={
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.8",
    })
    try:
        with build_opener(redirects).open(request, timeout=max(0.001, timeout_seconds)) as response:
            content_type = response.headers.get_content_type().lower()
            declared = response.headers.get("Content-Length")
            if declared:
                try:
                    if int(declared) > _MAX_DOWNLOAD_BYTES:
                        raise WebFetchError("search response is larger than the download limit")
                except ValueError:
                    pass
            data = response.read(_MAX_DOWNLOAD_BYTES + 1)
            if len(data) > _MAX_DOWNLOAD_BYTES:
                raise WebFetchError("search response exceeded the download limit")
            if not _is_html(content_type, data):
                raise WebFetchError("backend returned a non-HTML response")
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                return data.decode(charset, errors="replace")
            except LookupError:
                return data.decode("utf-8", errors="replace")
    except WebFetchError:
        raise
    except HTTPError as exc:
        raise WebFetchError(f"HTTP {exc.code}: {exc.reason}") from exc
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise WebFetchError(f"could not reach backend: {reason}") from exc
