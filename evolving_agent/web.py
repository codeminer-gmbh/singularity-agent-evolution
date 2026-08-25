"""Bounded retrieval of public text resources for model research.

This deliberately uses the standard library.  The container's network policy is
the authority on what can be reached; this module makes individual requests
predictable in time and size and turns HTML into model-friendly text.
"""

from __future__ import annotations

import base64
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_MAX_DOWNLOAD_BYTES = 2_000_000
_DEFAULT_CHARACTERS = 20_000
_MAX_REDIRECTS = 5
_USER_AGENT = "EvolvingAgent/1.0 (bounded text fetcher)"
# A named endpoint also makes the parser testable against a local HTTP server.
_SEARCH_ENDPOINT = "https://www.bing.com/search"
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

    This also provides a useful fallback for compatible search frontends.  The
    title and snippet need not share a container, so a new title commits the
    previous pending result.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._in_title = False
        self._in_snippet = False
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []
        self._url = ""

    def _commit(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
        snippet = re.sub(r"\s+", " ", "".join(self._snippet_parts)).strip()
        if title and self._url:
            direct = _direct_duckduckgo_url(self._url)
            try:
                _validate_url(direct)
            except WebFetchError:
                pass
            else:
                self.results.append(SearchResult(title, direct, snippet))
        self._title_parts = []
        self._snippet_parts = []
        self._url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._commit()
            self._url = values.get("href") or ""
            self._in_title = True
        elif tag in {"a", "div"} and "result__snippet" in classes and self._url:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        if tag in {"a", "div"} and self._in_snippet:
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        elif self._in_snippet:
            self._snippet_parts.append(data)

    def close(self) -> None:
        super().close()
        self._commit()


def _direct_duckduckgo_url(url: str) -> str:
    """Return a direct URL from DuckDuckGo's ``uddg`` redirect parameter."""
    try:
        parsed = urlsplit(url if not url.startswith("//") else "https:" + url)
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            _validate_url(target)
            return target
    except (ValueError, WebFetchError):
        pass
    return url if not url.startswith("//") else "https:" + url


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


def web_search(
    query: str,
    *,
    max_results: int = 8,
    timeout_seconds: int = 20,
) -> tuple[SearchResult, ...]:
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

    separator = "&" if "?" in _SEARCH_ENDPOINT else "?"
    url = _SEARCH_ENDPOINT + separator + "q=" + quote_plus(query.strip()) + "&setlang=en-US&cc=US"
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
                raise WebFetchError("search response exceeded the download limit")
            if not _is_html(content_type, data):
                raise WebFetchError("search backend returned a non-HTML response")
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                decoded = data.decode(charset, errors="replace")
            except LookupError:
                decoded = data.decode("utf-8", errors="replace")
    except WebFetchError:
        raise
    except HTTPError as exc:
        raise WebFetchError(f"search backend returned HTTP {exc.code}: {exc.reason}") from exc
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise WebFetchError(f"could not reach search backend: {reason}") from exc

    # Backends occasionally change between their desktop and lightweight HTML
    # layouts.  Parse both known semantic layouts rather than coupling discovery
    # to a single set of CSS classes.
    candidates: list[SearchResult] = []
    try:
        for parser in (_BingResults(), _DuckDuckGoResults()):
            parser.feed(decoded)
            parser.close()
            candidates.extend(parser.results)
    except Exception as exc:
        raise WebFetchError(f"could not parse search results: {exc}") from exc

    results: list[SearchResult] = []
    seen: set[str] = set()
    for result in candidates:
        try:
            _validate_url(result.url)
        except WebFetchError:
            continue
        if result.url not in seen:
            seen.add(result.url)
            results.append(result)
    if not results:
        raise WebFetchError(
            "search backend returned no recognizable results (it may be blocking automated traffic)"
        )
    return tuple(results[:max_results])
