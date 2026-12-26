"""Scrape a documentation site into `Document`s: a small, polite crawler plus main-text extraction.

    uv run python -m nanolm.data.scrape https://www.wireshark.org/docs/man-pages/ --name wireshark_man
    uv run python -m nanolm.data.scrape https://site/docs/ --name foo --include https://site/docs/ --max-pages 500

The crawl starts from seed URLs and follows only links that start with one of the `include` prefixes,
so pointing it at `.../docs/` scrapes the docs and nothing else. It is polite:
- it obeys robots.txt (including `Crawl-delay`);
- it waits between requests;
- it caches every page under `data/raw/downloads/scrape/<host>/`, so re-runs never re-download, and an
  interrupted crawl resumes where it stopped.

Text extraction uses trafilatura, the extractor FineWeb uses. It drops navigation, footers and
banners, and keeps paragraphs, lists, code and tables (as `| a | b |` rows) in plain text.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
import urllib.error
import urllib.robotparser
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

from nanolm.data.document import Document, write_jsonl
from nanolm.data.fetch import DATA_DIR, DOWNLOAD_DIR, fetch

USER_AGENT = "nanolm-data/0.1"
SKIP_EXTENSIONS = re.compile(r"\.(pdf|zip|gz|tgz|bz2|xz|epub|png|jpe?g|gif|svg|ico|css|js|pcapng?|cap|mp4|webm)$", re.I)


class _LinkParser(HTMLParser):
    """Collect the `href` of every `<a>` tag."""

    def __init__(self) -> None:
        """Start with no links."""
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record `<a href=...>` targets."""
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def normalize_url(url: str) -> str:
    """Drop the `#fragment` and `?query` so each page has one canonical URL.

    Documentation sites rarely put content in query strings; keeping them would let tracking
    parameters and sort orders turn one page into many.
    """
    parts = urlsplit(urldefrag(url)[0])
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", "", ""))


def page_links(html: str, base_url: str) -> list[str]:
    """Return the absolute, normalised URLs of the links on a page, in order, without duplicates."""
    parser = _LinkParser()
    parser.feed(html)
    links = (normalize_url(urljoin(base_url, href)) for href in parser.links)
    return list(dict.fromkeys(u for u in links if u.startswith(("http://", "https://"))))


def in_scope(url: str, include: Iterable[str], exclude: Iterable[str] = ()) -> bool:
    """True if `url` starts with an `include` prefix, matches no `exclude` regex and is not a binary file."""
    return (
        any(url.startswith(p) for p in include)
        and not any(re.search(x, url) for x in exclude)
        and not SKIP_EXTENSIONS.search(urlsplit(url).path)
    )


def _host(url: str) -> str:
    """`scheme://host` of a URL: the unit robots.txt applies to."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _cache_name(url: str) -> str:
    """Cache file for a page, relative to the download dir: one file per URL, grouped by host."""
    return f"scrape/{urlsplit(url).netloc}/{hashlib.sha1(url.encode()).hexdigest()}.html"


def _download(url: str) -> str | None:
    """Return the page's text from the cache or the network; None if it cannot be fetched (logged)."""
    try:
        path = fetch(url, _cache_name(url), quiet=True, timeout=60)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f"  skip {url}: {e}", flush=True)
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def _robots(host_url: str) -> urllib.robotparser.RobotFileParser:
    """Parse the host's robots.txt (cached like any page).

    Following RFC 9309: a 4xx answer means there are no rules, so everything is allowed. Any other
    failure (5xx, network down) raises: we cannot know the rules, so we must not crawl.
    """
    url = f"{host_url}/robots.txt"
    try:
        lines = fetch(url, _cache_name(url), quiet=True, timeout=60).read_text(errors="replace").splitlines()
    except urllib.error.HTTPError as e:
        if not 400 <= e.code < 500:
            raise
        lines = []
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(lines)
    return rp


def crawl(
    seeds: list[str],
    include: list[str],
    exclude: Iterable[str] = (),
    max_pages: int = 1000,
    workers: int = 4,
    delay: float = 1.0,
) -> Iterator[tuple[str, str]]:
    """Yield `(url, html)` for up to `max_pages` in-scope pages, breadth-first from `seeds`.

    Each BFS level is fetched by `workers` threads (I/O-bound, so threads suffice). `pool.map` keeps
    page order, which makes the output deterministic. Every network request is followed by
    `delay` seconds, or the robots.txt `Crawl-delay` if that is larger, per worker. With the
    defaults that is at most ~4 requests/s.
    """
    seeds = [normalize_url(s) for s in seeds]
    robots = {}

    def allowed(url: str) -> bool:
        """robots.txt check, parsing each host's file once."""
        host = _host(url)
        if host not in robots:
            robots[host] = _robots(host)
        return robots[host].can_fetch(USER_AGENT, url)

    def get(url: str) -> str | None:
        """Download one page, then pause if it came from the network."""
        cached = (DOWNLOAD_DIR / _cache_name(url)).exists()  # cached pages need no politeness delay
        html = _download(url)
        if not cached:
            time.sleep(max(delay, robots[_host(url)].crawl_delay(USER_AGENT) or 0))
        return html

    seen = set(seeds)
    level = [u for u in seeds if allowed(u)]
    count = 0
    with ThreadPoolExecutor(workers) as pool:
        while level and count < max_pages:
            level = level[: max_pages - count]
            next_level = []
            for url, html in zip(level, pool.map(get, level)):
                if html is None:
                    continue
                yield url, html
                count += 1
                for link in page_links(html, url):
                    if link not in seen and in_scope(link, include, exclude) and allowed(link):
                        seen.add(link)
                        next_level.append(link)
            level = next_level
    if count == 0:  # e.g. network down: fail, so `collect` writes no empty file it would later skip
        raise RuntimeError(f"no pages fetched from {seeds}")


def extract(html: str, url: str = "") -> tuple[str, str]:
    """Return `(title, main text)`; the text is "" when the page has no main content.

    Plain text, not Markdown: trafilatura's Markdown output backslash-escapes `_`, `[` and `<`, which
    would corrupt identifiers and command syntax. Tables still come out as `| a | b |` rows.
    """
    import trafilatura  # lazy: only the scraper needs it

    doc = trafilatura.bare_extraction(
        html,
        url=url or None,
        output_format="python",
        include_tables=True,
        include_comments=False,
        include_formatting=False,  # Markdown mode escapes `_` and `[`: field names like tcp.flags_ack would break
        with_metadata=True,
    )
    if doc is None:
        return "", ""
    return doc.title or "", (doc.text or "").strip()


def scrape_site(
    name: str,
    seeds: list[str],
    include: list[str],
    license: str,
    exclude: Iterable[str] = (),
    max_pages: int = 1000,
) -> Iterator[Document]:
    """Crawl a site and yield one `Document` per page that has main text."""
    crawled = date.today().isoformat()
    for i, (url, html) in enumerate(crawl(seeds, include, exclude, max_pages), 1):
        title, text = extract(html, url)
        if text:
            yield Document(name, text, url, license, {"title": title, "crawled": crawled})
        if i % 100 == 0:
            print(f"  [{name}] {i:,} pages", flush=True)


def main() -> None:
    """CLI: scrape any URL (and everything under its directory) into `data/raw/<name>.jsonl.gz`."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="seed URL")
    parser.add_argument("--name", required=True, help="source name: output is data/raw/<name>.jsonl.gz")
    parser.add_argument("--include", action="append", help="URL prefix to stay within (default: seed's directory)")
    parser.add_argument("--exclude", action="append", default=[], help="regex of URLs to skip (repeatable)")
    parser.add_argument("--max-pages", type=int, default=1000)
    parser.add_argument("--license", default="unknown: check before training")
    args = parser.parse_args()

    include = args.include or [args.url.rsplit("/", 1)[0] + "/"]
    out = DATA_DIR / "raw" / f"{args.name}.jsonl.gz"
    start = time.time()
    docs = scrape_site(args.name, [args.url], include, args.license, args.exclude, args.max_pages)
    n = write_jsonl(docs, out)
    print(f"[{args.name}] {n:,} documents in {time.time() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
