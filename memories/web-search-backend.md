# Web search backend reality

Public search HTML endpoints are fallible. In this deployment DuckDuckGo HTML returned a CAPTCHA and Brave returned HTTP 429, while Bing HTML returned usable `li.b_algo` results. A search tool should parse a bounded response, fail clearly on challenge/unrecognized pages, expose direct links when tracker URLs can be decoded, and keep `fetch_url` available as fallback.
