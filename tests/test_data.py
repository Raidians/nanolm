"""Data pipeline tests: record format, cleaning rules and rendering (no network)."""

import urllib.robotparser
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from nanolm.data import scrape
from nanolm.data.clean import keep, normalize, split_of
from nanolm.data.document import Document, read_jsonl, text_id, write_jsonl
from nanolm.data.shard import encode_batch
from nanolm.data.sources.cve import render
from nanolm.data.sources.mitre import _tidy, clean_markup, xml_text
from nanolm.data.sources.networking import strip_mdx, strip_pagination
from nanolm.tokenizers.bpe import NUM_SPECIAL_TOKENS, BPETokenizer


def test_document_jsonl_roundtrip(tmp_path):
    """Documents survive a write/read cycle unchanged, with ids derived from text."""
    docs = [
        Document("cve", "CVE-2024-0001 text ü", "https://x", "lic", {"id": "CVE-2024-0001"}),
        Document("sigma", "title: x"),
    ]
    path = tmp_path / "docs.jsonl.gz"
    assert write_jsonl(docs, path) == 2
    assert list(read_jsonl(path)) == docs
    assert docs[0].id == text_id(docs[0].text)


def test_jsonl_write_is_atomic(tmp_path):
    """A write that fails midway leaves neither the target nor a temp file behind."""
    path = tmp_path / "docs.jsonl.gz"

    def failing():
        yield Document("cve", "first")
        raise RuntimeError("network dropped")

    with pytest.raises(RuntimeError):
        write_jsonl(failing(), path)
    assert list(tmp_path.iterdir()) == []


def test_normalize_keeps_indentation():
    """Normalisation fixes line endings, trailing spaces and blank runs but keeps indentation."""
    assert normalize("a  \r\n\n\n\n    b\t\r\n") == "a\n\n    b"


def test_normalize_caps_punctuation_runs():
    """Runs of one punctuation char are capped at 16; letters, whitespace and short runs are untouched."""
    assert normalize("Intro " + "." * 80 + " 3") == "Intro " + "." * 16 + " 3"
    assert normalize("_" * 40 + "•" * 20) == "_" * 16 + "•" * 16
    assert normalize("|" + "-" * 16 + "|") == "|" + "-" * 16 + "|"
    assert normalize("A" * 64 + "\n" + " " * 32 + "x") == "A" * 64 + "\n" + " " * 32 + "x"


def test_keep_filters():
    """Quality filter rejects short, non-letter and repetitive texts and accepts normal prose."""
    assert keep("Adversaries may use PowerShell to execute commands on remote systems quietly.")
    assert not keep("too short")
    assert not keep("0x7ffe 0x0041 1234 5678 " * 10)
    assert not keep("\n".join(["Home | About | Contact"] * 10 + ["real content goes here, finally."]))
    assert keep("\n".join(["if (x) {", "    run();", "}"] * 10), web=False)  # code repeats lines legitimately


def test_split_is_deterministic():
    """The split depends only on the content id, and roughly 0.5% goes to validation."""
    ids = [text_id(str(i)) for i in range(20000)]
    val = sum(split_of(i) == "val" for i in ids)
    assert 50 < val < 150
    assert split_of(ids[0]) == split_of(ids[0])


def test_clean_markup():
    """ATT&CK/CAPEC markup: citations dropped, links reduced to text, tags removed."""
    text = "Use [Mimikatz](https://attack.mitre.org/software/S0002) to dump.(Citation: Foo 2020)<code>x</code>"
    assert clean_markup(text) == "Use Mimikatz to dump.x"
    assert clean_markup("<xhtml:p>  a   b </xhtml:p><xhtml:p>c</xhtml:p>") == "a b\n\nc"


def test_xml_text_keeps_code_layout():
    """CWE XHTML code blocks become indented lines."""
    xml = (
        '<Example_Code xmlns:xhtml="http://www.w3.org/1999/xhtml"><xhtml:div>if (x) {'
        '<xhtml:div style="margin-left:1em">run();</xhtml:div>}</xhtml:div></Example_Code>'
    )
    lines = [line for line in _tidy(xml_text(ET.fromstring(xml))).splitlines() if line.strip()]
    assert lines == ["if (x) {", "    run();", "}"]


def test_cve_render():
    """Published CVEs render with id, product, weakness and CVSS; rejected ones are skipped."""
    record = {
        "cveMetadata": {
            "cveId": "CVE-2024-0001",
            "state": "PUBLISHED",
            "datePublished": "2024-01-02T00:00:00Z",
        },
        "containers": {
            "cna": {
                "descriptions": [{"lang": "en", "value": "Buffer overflow in foo."}],
                "affected": [{"vendor": "Acme", "product": "Foo"}],
                "problemTypes": [
                    {
                        "descriptions": [
                            {
                                "cweId": "CWE-120",
                                "description": "CWE-120 Classic Buffer Overflow",
                            }
                        ]
                    }
                ],
                "metrics": [
                    {
                        "cvssV3_1": {
                            "version": "3.1",
                            "baseScore": 9.8,
                            "baseSeverity": "CRITICAL",
                            "vectorString": "CVSS:3.1/AV:N",
                        }
                    }
                ],
            }
        },
    }
    text = render(record)
    assert text.startswith("# CVE-2024-0001\nPublished: 2024-01-02\nAffected: Acme Foo")
    assert "Weakness: CWE-120 Classic Buffer Overflow" in text and "CVSS 3.1: 9.8 CRITICAL" in text
    assert text.endswith("Buffer overflow in foo.")
    record["cveMetadata"]["state"] = "REJECTED"
    assert render(record) is None


def test_shard_encoding_roundtrip():
    """Shard tokens are bos-prefixed documents that decode back to the original texts."""
    texts = ["first document about CVEs", "second one: T1059.001"]
    tok = BPETokenizer.train(texts * 5, 256 + NUM_SPECIAL_TOKENS + 30)
    tokens = encode_batch(tok.to_tiktoken(), tok.bos_id, texts)
    assert tokens.dtype == np.uint16 and tokens[0] == tok.bos_id
    docs = [tok.decode(part) for part in np.split(tokens, np.where(tokens == tok.bos_id)[0])[1:] if len(part)]
    assert [d.removeprefix("<|bos|>") for d in docs] == texts


def test_page_links_and_scope():
    """Links become absolute and canonical (no fragment/query); scope keeps prefix matches, drops binaries."""
    html = (
        '<a href="b.html#s2">B</a> <a href="/docs/c.html?x=1">C</a> <a href="b.html">dup</a> <a href="mailto:x@y">m</a>'
    )
    links = scrape.page_links(html, "https://ex.org/docs/a.html")
    assert links == ["https://ex.org/docs/b.html", "https://ex.org/docs/c.html"]
    include = ["https://ex.org/docs/"]
    assert scrape.in_scope("https://ex.org/docs/b.html", include)
    assert not scrape.in_scope("https://ex.org/blog/b.html", include)
    assert not scrape.in_scope("https://ex.org/docs/guide.pdf", include)
    assert not scrape.in_scope("https://ex.org/docs/old/b.html", include, exclude=[r"/old/"])


def test_crawl_obeys_robots_scope_and_limits(monkeypatch):
    """The crawl visits each in-scope page once, skips robots-disallowed and out-of-scope pages, stops at max."""
    site = {
        "https://ex.org/docs/": '<a href="a.html">a</a> <a href="private/p.html">p</a> <a href="/blog/x">x</a>',
        "https://ex.org/docs/a.html": '<a href="/docs/">home</a> <a href="b.html">b</a>',
        "https://ex.org/docs/b.html": "<p>b</p>",
        "https://ex.org/docs/private/p.html": "<p>secret</p>",
    }
    requested = []

    def fake_download(url):
        requested.append(url)
        return site.get(url)

    def fake_robots(host):
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(["User-agent: *", "Disallow: /docs/private/"])
        return rp

    monkeypatch.setattr(scrape, "_download", fake_download)
    monkeypatch.setattr(scrape, "_robots", fake_robots)
    pages = [url for url, _ in scrape.crawl(["https://ex.org/docs/"], ["https://ex.org/docs/"], delay=0)]
    assert pages == ["https://ex.org/docs/", "https://ex.org/docs/a.html", "https://ex.org/docs/b.html"]
    assert len(requested) == len(set(requested))  # nothing fetched twice
    assert len(list(scrape.crawl(["https://ex.org/docs/"], ["https://ex.org/docs/"], max_pages=2, delay=0))) == 2

    monkeypatch.setattr(scrape, "_download", lambda url: None)  # network down: fail loudly, write nothing
    with pytest.raises(RuntimeError):
        list(scrape.crawl(["https://ex.org/docs/"], ["https://ex.org/docs/"], delay=0))


def test_strip_pagination_removes_rfc_page_furniture():
    """Footers, form feeds and headers (modern and early styles) go; the body text stays."""
    modern = (
        "Abstract\n\n   BGP is a routing protocol.\n\n\n\nRekhter, et al.   Standards Track   [Page 1]\n"
        "\f\nRFC 4271                         BGP-4                     January 2006\n\n\n"
        "1.  Introduction\n"
    )
    assert strip_pagination(modern) == "Abstract\n\n   BGP is a routing protocol.\n\n1.  Introduction"
    early = (
        "Body one.\n\n[Page 2]                                   Postel\n"
        "\fSeptember 1981\n         Internet Protocol\n\nBody two."
    )
    assert strip_pagination(early) == "Body one.\n\nBody two."
    assert strip_pagination("\ufeffNo pages here.") == "No pages here."


def test_strip_mdx_keeps_prose_drops_components():
    """Front-matter gives the title; imports, JSX tags and comments go; prose and code stay."""
    mdx = (
        '---\ntitle: "DNS records"\nsidebar:\n  order: 2\n---\n\n'
        'import { Plan, Details } from "~/components";\n\n<Plan type="all" />\n\n'
        "{/* internal note */}\nA record maps a name to an IPv4 address.\n\n"
        '<Details header="Example">\n\n```txt\nexample.com. 300 IN A 192.0.2.1\n```\n\n</Details>\n'
    )
    title, text = strip_mdx(mdx)
    assert title == "DNS records"
    assert text == "A record maps a name to an IPv4 address.\n\n```txt\nexample.com. 300 IN A 192.0.2.1\n```"
