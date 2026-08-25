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
# Keep the primary endpoint as a named constant: besides making backend changes
# explicit, this is a useful seam for deterministic local tests.
_SEARCH_ENDPOINT = "https://www.bing.com/search"
_FALLBACK_SEARCH_ENDPOINTS = ("https://html.duckduckgo.com/html/",)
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
    """Extract results from DuckDuckGo's deliberately non-JavaScript page.

    The result title and snippet are siblings in today's markup, so a parser
    must retain the pending title until the next result starts.  Some mirrors
    use ``div`` and some use ``a`` for snippets; matching by class rather than
    by element makes this tolerant of both.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._title_depth = 0
        self._snippet_depth = 0
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []
        self._url = ""

    def _finish(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
        snippet = re.sub(r"\s+", " ", "".join(self._snippet_parts)).strip()
        url = _direct_duckduckgo_url(self._url)
        if title and _safe_result_url(url):
            self.results.append(SearchResult(title, url, snippet))
        self._title_parts = []
        self._snippet_parts = []
        self._url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        if "result__a" in classes:
            if self._url or self._title_parts:
                self._finish()
            self._url = values.get("href") or ""
            self._title_depth = 1
        elif self._title_depth:
            self._title_depth += 1
        if "result__snippet" in classes:
            self._snippet_depth = 1
        elif self._snippet_depth:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        del tag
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
        if self._url or self._title_parts:
            self._finish()


def _direct_duckduckgo_url(url: str) -> str:
    """Return the destination carried by a DuckDuckGo result redirect."""
    if url.startswith("//"):
        url = "https:" + url
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
            direct = parse_qs(parsed.query).get("uddg", [""])[0]
            if direct:
                _validate_url(direct)
                return direct
    except (ValueError, UnicodeError):
        pass
    return url


def _safe_result_url(url: str) -> bool:
    try:
        _validate_url(url)
        return True
    except WebFetchError:
        return False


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


def _search_url(endpoint: str, query: str) -> str:
    separator = "&" if "?" in endpoint else "?"
    url = endpoint + separator + "q=" + quote_plus(query)
    if urlsplit(endpoint).hostname == "www.bing.com":
        url += "&setlang=en-US&cc=US"
    return url


def _download_search(endpoint: str, query: str, timeout_seconds: float) -> str:
    """Download one backend response within the caller's shared deadline."""
    request = Request(_search_url(endpoint, query), headers={
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.8",
    })
    try:
        with build_opener(_Redirects()).open(request, timeout=max(0.1, timeout_seconds)) as response:
            content_type = response.headers.get_content_type().lower()
            data = response.read(_MAX_DOWNLOAD_BYTES + 1)
            if len(data) > _MAX_DOWNLOAD_BYTES:
                raise WebFetchError("response exceeded the download limit")
            if not _is_html(content_type, data):
                raise WebFetchError("returned a non-HTML response")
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
        raise WebFetchError(str(getattr(exc, "reason", exc))) from exc


def _parse_search_html(document: str) -> list[SearchResult]:
    """Try the supported layouts, returning normalized unique public URLs."""
    parsed: list[SearchResult] = []
    for parser_type in (_BingResults, _DuckDuckGoResults):
        parser = parser_type()
        try:
            parser.feed(document)
            parser.close()
        except Exception as exc:
            raise WebFetchError(f"could not parse search results: {exc}") from exc
        parsed.extend(parser.results)

    unique: list[SearchResult] = []
    seen: set[str] = set()
    for result in parsed:
        if result.url in seen or not _safe_result_url(result.url):
            continue
        seen.add(result.url)
        unique.append(result)
    return unique


def web_search(
    query: str,
    *,
    max_results: int = 8,
    timeout_seconds: int = 20,
) -> list[SearchResult]:
    """Search public backends for bounded titles, direct URLs, and snippets.

    Discovery and reading are separate operations, so callers can fetch only
    promising results. Public HTML search services sometimes rate-limit or
    challenge automated clients. A second independent backend is therefore
    tried when the primary fails or changes layout, but all attempts share one
    timeout rather than multiplying the tool's advertised bound.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise WebFetchError("query must be a non-blank string no longer than 500 characters")
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= 10:
        raise WebFetchError("max_results must be an integer between 1 and 10")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 1 <= timeout_seconds <= 60:
        raise WebFetchError("timeout_seconds must be an integer between 1 and 60")

    # A replaced primary is assumed to be a deterministic/custom endpoint and
    # is not followed by public network calls. This also keeps the constant a
    # clean embedding and test seam.
    endpoints = (_SEARCH_ENDPOINT,)
    if _SEARCH_ENDPOINT == "https://www.bing.com/search":
        endpoints += _FALLBACK_SEARCH_ENDPOINTS
    deadline = time.monotonic() + timeout_seconds
    failures: list[str] = []
    for index, endpoint in enumerate(endpoints):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            failures.append("shared timeout expired")
            break
        # Do not let a hanging primary consume the fallback's entire chance to
        # answer. Divide what remains evenly among this and later backends;
        # unused time naturally carries into the next attempt.
        attempt_timeout = remaining / (len(endpoints) - index)
        host = urlsplit(endpoint).hostname or "search backend"
        try:
            results = _parse_search_html(
                _download_search(endpoint, query.strip(), attempt_timeout)
            )
            if results:
                return results[:max_results]
            failures.append(f"{host}: no recognizable results")
        except WebFetchError as exc:
            failures.append(f"{host}: {exc}")
    detail = "; ".join(failures)
    raise WebFetchError(
        "search backends returned no usable results (they may be blocking automated traffic)"
        + (f": {detail}" if detail else "")
    )
