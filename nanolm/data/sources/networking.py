"""Networking text: Internet protocols (RFCs), DNS (Cloudflare's docs) and packet analysis (Wireshark).

These are held out of the current training mix (see `EXTRA_SOURCES` in `__init__.py`). They are
collected now so the later data-mixing experiments can add them and measure the effect.

- RFCs: every published RFC as plain text, mirrored with rsync (the RFC Editor's recommended bulk
  method), with metadata from `rfc-index.xml`. They cover Internet routing too: BGP (RFC 4271),
  RPKI (6480/6811), BGPsec.
- Cloudflare DNS docs: the `dns` and `1.1.1.1` sections of the cloudflare/cloudflare-docs repo.
  cloudflare.com/learning answers scripts with a bot challenge, and we don't work around challenges.
  Only those files are fetched (~0.7 MB), not the 1.5 GB repo zip.
- Wireshark docs: User's and Developer's Guides, the display-filter reference (protocol field names
  like `tcp.flags.syn`), man pages and FAQ, crawled with `nanolm.data.scrape`.
"""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanolm.data.document import Document
from nanolm.data.fetch import DOWNLOAD_DIR, fetch
from nanolm.data.scrape import scrape_site

RFC_RSYNC = "rsync.rfc-editor.org::rfcs-text-only/"
RFC_INDEX = "https://www.rfc-editor.org/rfc/rfc-index.xml"
CLOUDFLARE_DOCS_COMMIT = "f49b5fc508f04a2397764b2a5e27b3d723f01464"  # 2026-12-26
CLOUDFLARE_DOCS_SECTIONS = ("src/content/docs/dns/", "src/content/docs/1.1.1.1/")
WIRESHARK_DOCS = [
    "https://www.wireshark.org/docs/wsug_html_chunked/",
    "https://www.wireshark.org/docs/wsdg_html_chunked/",
    "https://www.wireshark.org/docs/dfref/",
    "https://www.wireshark.org/docs/man-pages/",
    "https://www.wireshark.org/faq",
]

# Page footer: "Postel        [Page 3]", or on even pages of some early RFCs "[Page 2]        Postel".
_RFC_FOOTER = re.compile(r"^(?:.*\[Page \d+\]|[ \t]*\[Page \d+\].*)[ \t]*$", re.M)
# Page header: "RFC 9293    TCP    August 2022", or in early RFCs "September 1981" + a title line.
_RFC_HEADER = re.compile(r"\A\s*(?:RFC[ -]?\d+\b.*\b(?:19|20)\d\d|[A-Z][a-z]+ (?:19|20)\d\d[ \t]*\n.*\S)[ \t]*\n")
_BLANK_RUNS = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")


def strip_pagination(text: str) -> str:
    """Remove the printed-page furniture of a plain-text RFC: form feeds, page footers and headers.

    Text RFCs are laid out as 58-line pages: each ends with an `Author  [Page N]` footer and a form
    feed, and the next starts with an `RFC N  Title  Month Year` header (early RFCs: a `Month Year`
    line, then the title). Left in, these repeat
    thousands of times and teach the model nothing.
    """
    pages = text.lstrip("\ufeff").split("\f")  # RFCs since 8650 start with a BOM and have no pages
    pages = pages[:1] + [_RFC_HEADER.sub("", page, count=1) for page in pages[1:]]
    text = _RFC_FOOTER.sub("", "\n".join(pages))
    return _BLANK_RUNS.sub("\n\n", text).strip()


def _rfc_index() -> dict[int, dict]:
    """Map RFC number to `{title, date, status, obsoleted_by, keywords}` from `rfc-index.xml`."""
    root = ET.parse(fetch(RFC_INDEX, "rfc/rfc-index.xml")).getroot()
    ns = {"r": root.tag.split("}")[0].strip("{")}
    index = {}
    for entry in root.findall("r:rfc-entry", ns):
        number = int(entry.findtext("r:doc-id", "", ns)[3:])
        index[number] = {
            "title": entry.findtext("r:title", "", ns),
            "date": f"{entry.findtext('r:date/r:month', '', ns)} {entry.findtext('r:date/r:year', '', ns)}",
            "status": entry.findtext("r:current-status", "", ns),
            "obsoleted_by": [d.text for d in entry.findall("r:obsoleted-by/r:doc-id", ns)],
            "keywords": [k.text for k in entry.findall("r:keywords/r:kw", ns)],
        }
    return index


def rfc() -> Iterator[Document]:
    """Yield one document per RFC, in number order; obsoleted RFCs are kept but flagged in meta."""
    directory = DOWNLOAD_DIR / "rfc"
    directory.mkdir(parents=True, exist_ok=True)
    print(f"  rsync {RFC_RSYNC} (incremental)", flush=True)
    subprocess.run(
        ["rsync", "-a", "--include=rfc[0-9]*.txt", "--exclude=*", RFC_RSYNC, f"{directory}/"],
        check=True,
    )
    index = _rfc_index()
    files = {int(m[1]): path for path in directory.iterdir() if (m := re.fullmatch(r"rfc(\d+)\.txt", path.name))}
    for number in sorted(files):
        text = strip_pagination(files[number].read_text(encoding="utf-8", errors="replace"))
        meta = {"rfc": number, **index.get(number, {})}
        url = f"https://www.rfc-editor.org/rfc/rfc{number}"
        yield Document("rfc", text, url, "IETF Trust (BCP 78); code components BSD", meta)


_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
_TITLE = re.compile(r"^title:\s*(.+)$", re.M)
_IMPORTS = re.compile(r"^import .*$\n?", re.M)
_JSX_COMMENT = re.compile(r"\{/\*.*?\*/\}", re.S)
_JSX_TAG = re.compile(r"</?[A-Z][\w.]*(?:\s[^>]*)?/?>")  # <Plan type="all" />, <Details header="...">, </Details>


def strip_mdx(text: str) -> tuple[str, str]:
    """Turn an MDX page into Markdown: return `(title, text)`.

    MDX is Markdown plus front-matter, `import` lines and JSX components (`<Plan type="all" />`). The
    components are site widgets: their tags go, the prose between them stays. Code blocks pass
    through unchanged.
    """
    front = _FRONT_MATTER.match(text)
    title = ""
    if front:
        if m := _TITLE.search(front[0]):
            title = m[1].strip().strip("\"'")
        text = text[front.end() :]
    text = _JSX_TAG.sub("", _JSX_COMMENT.sub("", _IMPORTS.sub("", text)))
    return title, _BLANK_RUNS.sub("\n\n", text).strip()


def cloudflare_dns() -> Iterator[Document]:
    """Yield one document per page of Cloudflare's DNS and 1.1.1.1 docs, pinned to a commit."""
    repo = "cloudflare/cloudflare-docs"
    tree_url = f"https://api.github.com/repos/{repo}/git/trees/{CLOUDFLARE_DOCS_COMMIT}?recursive=1"
    tree = json.loads(fetch(tree_url, f"cloudflare-docs/tree-{CLOUDFLARE_DOCS_COMMIT[:12]}.json").read_text())
    paths = sorted(
        item["path"]
        for item in tree["tree"]
        if item["path"].startswith(CLOUDFLARE_DOCS_SECTIONS) and item["path"].endswith((".md", ".mdx"))
    )

    def download(path: str) -> Path:
        """Fetch one file at the pinned commit into the cache."""
        raw = f"https://raw.githubusercontent.com/{repo}/{CLOUDFLARE_DOCS_COMMIT}/{path}"
        return fetch(raw, f"cloudflare-docs/{CLOUDFLARE_DOCS_COMMIT[:12]}/{path}", quiet=True)

    with ThreadPoolExecutor(8) as pool:
        for path, file in zip(paths, pool.map(download, paths)):
            title, text = strip_mdx(file.read_text(encoding="utf-8"))
            page = re.sub(r"(/index)?\.mdx?$", "/", path.removeprefix("src/content/docs/"))
            meta = {"path": path, "title": title}
            yield Document("cloudflare_dns", text, f"https://developers.cloudflare.com/{page}", "CC BY 4.0", meta)


def wireshark() -> Iterator[Document]:
    """Yield the Wireshark documentation pages (guides, display-filter reference, man pages, FAQ)."""
    yield from scrape_site("wireshark", WIRESHARK_DOCS, WIRESHARK_DOCS, "GPL-2.0", max_pages=5000)
