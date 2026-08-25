import unittest
from unittest.mock import patch

from evolving_agent.web import WebFetchError, _parse_search_html, web_search


class SearchParserResilienceTests(unittest.TestCase):
    def test_duckduckgo_layout_decodes_direct_url_and_nested_text(self):
        html = """
        <div class="result">
          <a rel="nofollow" class="result__a"
             href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa%3Fx%3D1%26y%3D2">
             A <b>nested</b> title
          </a>
          <a class="result__snippet">A useful <em>nested</em> summary.</a>
        </div>
        """
        results = _parse_search_html(html)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "A nested title")
        self.assertEqual(results[0].url, "https://example.org/a?x=1&y=2")
        self.assertEqual(results[0].snippet, "A useful nested summary.")

    def test_discards_unsafe_and_duplicate_result_links(self):
        html = """
        <ol>
          <li class="b_algo"><h2><a href="javascript:alert(1)">Bad</a></h2></li>
          <li class="b_algo"><h2><a href="https://example.org/">First</a></h2></li>
          <li class="b_algo"><h2><a href="https://example.org/">Duplicate</a></h2></li>
        </ol>
        """
        results = _parse_search_html(html)
        self.assertEqual([(item.title, item.url) for item in results], [
            ("First", "https://example.org/")
        ])


class SearchFallbackTests(unittest.TestCase):
    @patch("evolving_agent.web._download_search")
    def test_tries_fallback_after_backend_failure(self, download):
        download.side_effect = [
            WebFetchError("primary unavailable"),
            '<a class="result__a" href="https://example.net/">Fallback</a>'
            '<div class="result__snippet">Found elsewhere.</div>',
        ]
        results = web_search("resilient discovery", timeout_seconds=20)
        self.assertEqual(download.call_count, 2)
        self.assertEqual(results[0].title, "Fallback")
        self.assertEqual(results[0].snippet, "Found elsewhere.")

    @patch("evolving_agent.web._download_search")
    def test_reports_all_backend_failures(self, download):
        download.side_effect = WebFetchError("blocked")
        with self.assertRaisesRegex(WebFetchError, "bing.*blocked.*duckduckgo.*blocked"):
            web_search("anything")
        self.assertEqual(download.call_count, 2)


if __name__ == "__main__":
    unittest.main()
