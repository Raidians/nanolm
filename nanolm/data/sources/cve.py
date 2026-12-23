"""CVE records from the official CVE List (CVEProject/cvelistV5, JSON 5.x format).

Each published CVE becomes a short document: id, title, affected products, weakness (CWE), CVSS
and the English description. Rejected/reserved records are skipped.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterator

from nanolm.data.document import Document
from nanolm.data.fetch import DOWNLOAD_DIR, fetch

CVE_RELEASE = "cve_2026-12-22_0300Z"  # pin a release so the corpus is reproducible
CVE_URL = (
    "https://github.com/CVEProject/cvelistV5/releases/download/"
    f"{CVE_RELEASE}/{CVE_RELEASE[4:14]}_all_CVEs_at_midnight.zip.zip"
)
CVE_LICENSE = "CVE Terms of Use (free to use with attribution)"
MAX_AFFECTED = 5  # long product lists add tokens but no meaning


def _inner_zip() -> zipfile.ZipFile:
    """Open `cves.zip`, which the release nests inside another zip; extract it once so reads are fast."""
    inner = DOWNLOAD_DIR / "cves.zip"
    if not inner.exists():
        with zipfile.ZipFile(fetch(CVE_URL, "cvelistV5_all.zip")) as outer:
            outer.extract("cves.zip", DOWNLOAD_DIR)
    return zipfile.ZipFile(inner)


def render(record: dict) -> str | None:
    """Render one CVE JSON 5.x record as text, or None if it is not published or has no English text."""
    meta = record["cveMetadata"]
    cna = record.get("containers", {}).get("cna", {})
    if meta.get("state") != "PUBLISHED":
        return None
    descriptions = [d["value"] for d in cna.get("descriptions", []) if d.get("lang", "").startswith("en")]
    if not descriptions:
        return None

    title = f": {cna['title']}" if cna.get("title") else ""
    lines = [f"# {meta['cveId']}{title}"]
    if meta.get("datePublished"):
        lines.append(f"Published: {meta['datePublished'][:10]}")
    products = []
    for a in cna.get("affected", []):
        name = " ".join(x for x in (a.get("vendor"), a.get("product")) if x and x != "n/a")
        if name and name not in products:
            products.append(name)
    if products:
        more = f" (+{len(products) - MAX_AFFECTED} more)" if len(products) > MAX_AFFECTED else ""
        lines.append(f"Affected: {', '.join(products[:MAX_AFFECTED])}{more}")
    cwes = [
        d.get("description", "")
        for p in cna.get("problemTypes", [])
        for d in p.get("descriptions", [])
        if d.get("cweId")
    ]
    if cwes:
        lines.append(f"Weakness: {'; '.join(dict.fromkeys(cwes))}")
    for metric in cna.get("metrics", []):
        cvss = next(
            (metric[k] for k in ("cvssV4_0", "cvssV3_1", "cvssV3_0") if k in metric),
            None,
        )
        if cvss:
            lines.append(f"CVSS {cvss['version']}: {cvss['baseScore']} {cvss['baseSeverity']} ({cvss['vectorString']})")
            break
    lines += ["", "\n".join(d.replace("\r\n", "\n").strip() for d in descriptions)]
    return "\n".join(lines)


def cve() -> Iterator[Document]:
    """Yield one document per published CVE."""
    with _inner_zip() as zf:
        for name in zf.namelist():
            if not name.endswith(".json") or "/CVE-" not in name:
                continue
            text = render(json.loads(zf.read(name)))
            if text:
                cve_id = name.rsplit("/", 1)[-1][:-5]
                url = f"https://www.cve.org/CVERecord?id={cve_id}"
                yield Document("cve", text, url, CVE_LICENSE, {"id": cve_id})
