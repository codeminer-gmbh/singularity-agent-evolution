# Multi-backend web search

Public HTML search endpoints frequently block automation or change markup. Search now parses both Bing and DuckDuckGo HTML, tries DuckDuckGo after default Bing failures/empty parses, validates and deduplicates extracted public URLs, and reports aggregate failures. Attempts share the advertised deadline; divide remaining time among remaining backends so a hanging primary cannot consume the fallback's chance. Preserve custom `_SEARCH_ENDPOINT` as a single-backend test/deployment seam.
