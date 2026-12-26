"""MITRE knowledge bases: ATT&CK (adversary behaviour), CAPEC (attack patterns), CWE (weaknesses).

These are the most curated security text available: each entry is rendered as a small markdown
document (title, id, key fields, description, and for ATT&CK techniques the procedure examples,
mitigations and detection analytics linked to it).
"""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from collections.abc import Iterator

from nanolm.data.document import Document
from nanolm.data.fetch import fetch

ATTACK_URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/{0}/{0}.json"
ATTACK_DOMAINS = ["enterprise-attack", "mobile-attack", "ics-attack"]
ATTACK_LICENSE = "MITRE ATT&CK Terms of Use (royalty-free, attribution)"
CAPEC_URL = "https://raw.githubusercontent.com/mitre/cti/master/capec/2.1/stix-capec.json"
CWE_URL = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"
CAPEC_CWE_LICENSE = "MITRE CAPEC/CWE Terms of Use (royalty-free, attribution)"

# Which STIX object types become ATT&CK documents, and what to call them.
ATTACK_TYPES = {
    "attack-pattern": "Technique",
    "intrusion-set": "Group",
    "malware": "Malware",
    "tool": "Tool",
    "campaign": "Campaign",
    "course-of-action": "Mitigation",
    "x-mitre-data-component": "Data component",
}
_PROSE_FIELDS = {
    "Intro_Text",
    "Body_Text",
    "Description",
}  # CWE fields rendered without a label
_BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "ul",
    "ol",
    "br",
    "tr",
    "table",
    "h1",
    "h2",
    "h3",
    "h4",
    "pre",
}


def clean_markup(text: str) -> str:
    """Turn ATT&CK/CAPEC markup into plain markdown-ish text.

    Drops `(Citation: ...)` markers and HTML tags (block tags become line breaks), keeps the text
    of markdown links, unescapes entities and squashes the whitespace left by pretty-printed XML.
    """
    text = re.sub(r"\(Citation:[^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(
        r"</?(?:xhtml:)?(\w+)[^>]*>",
        lambda m: "\n" if m[1] in _BLOCK_TAGS else "",
        text,
    )
    text = html.unescape(text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _external_id(obj: dict) -> tuple[str, str]:
    """Return (id, url) from the first external reference, e.g. ("T1059.001", "https://...")."""
    for ref in obj.get("external_references", []):
        if "external_id" in ref:
            return ref["external_id"], ref.get("url", "")
    return "", ""


def _is_active(obj: dict) -> bool:
    """True unless the STIX object is revoked or deprecated."""
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def attack() -> Iterator[Document]:
    """Yield one document per active ATT&CK object across the enterprise, mobile and ICS matrices."""
    for domain in ATTACK_DOMAINS:
        path = fetch(ATTACK_URL.format(domain), f"{domain}.json")
        objects = json.loads(path.read_text())["objects"]
        by_id = {o["id"]: o for o in objects}

        # Text attached to techniques through relationships and detection strategies.
        procedures, mitigations, detections = (
            defaultdict(list),
            defaultdict(list),
            defaultdict(list),
        )
        for rel in objects:
            if rel["type"] != "relationship" or not _is_active(rel):
                continue
            src, dst = by_id.get(rel["source_ref"]), by_id.get(rel["target_ref"])
            if not src or not dst or not _is_active(src):
                continue
            kind, desc = (
                rel["relationship_type"],
                clean_markup(rel.get("description", "")),
            )
            if kind == "uses" and desc:
                procedures[dst["id"]].append(f"- {src['name']}: {desc}")
            elif kind == "mitigates":
                mitigations[dst["id"]].append(f"- {src['name']}: {desc}" if desc else f"- {src['name']}")
            elif kind == "detects" and src["type"] == "x-mitre-detection-strategy":
                for ref in src.get("x_mitre_analytic_refs", []):
                    analytic = by_id.get(ref)
                    if analytic and analytic.get("description"):
                        platforms = ", ".join(analytic.get("x_mitre_platforms", []))
                        detections[dst["id"]].append(f"- ({platforms}) {clean_markup(analytic['description'])}")

        for obj in objects:
            kind = ATTACK_TYPES.get(obj["type"])
            if not kind or not _is_active(obj) or not obj.get("description"):
                continue
            ext_id, url = _external_id(obj)
            lines = [f"# {obj['name']} ({ext_id})", "", f"Type: {kind}"]
            if obj.get("aliases"):
                lines.append(f"Aliases: {', '.join(obj['aliases'])}")
            if obj.get("kill_chain_phases"):
                tactics = ", ".join(p["phase_name"].replace("-", " ").title() for p in obj["kill_chain_phases"])
                lines.append(f"Tactics: {tactics}")
            if obj.get("x_mitre_platforms"):
                lines.append(f"Platforms: {', '.join(obj['x_mitre_platforms'])}")
            lines += ["", clean_markup(obj["description"])]
            for title, items in [
                ("Procedure examples", procedures[obj["id"]]),
                ("Mitigations", mitigations[obj["id"]]),
                ("Detection", detections[obj["id"]]),
            ]:
                if items:
                    lines += ["", f"## {title}", *items]
            yield Document(
                "attack",
                "\n".join(lines),
                url,
                ATTACK_LICENSE,
                {"id": ext_id, "domain": domain},
            )


def capec() -> Iterator[Document]:
    """Yield one document per active CAPEC attack pattern."""
    objects = json.loads(fetch(CAPEC_URL, "stix-capec.json").read_text())["objects"]
    for obj in objects:
        if obj["type"] != "attack-pattern" or not _is_active(obj) or obj.get("x_capec_status") == "Deprecated":
            continue
        ext_id, url = _external_id(obj)
        cwes = [r["external_id"] for r in obj.get("external_references", []) if r.get("source_name") == "cwe"]
        lines = [f"# {obj['name']} ({ext_id})", ""]
        for label, key in [
            ("Likelihood", "x_capec_likelihood_of_attack"),
            ("Severity", "x_capec_typical_severity"),
        ]:
            if obj.get(key):
                lines.append(f"{label}: {obj[key]}")
        if cwes:
            lines.append(f"Related weaknesses: {', '.join(cwes)}")
        lines += ["", clean_markup(obj.get("description", ""))]
        if obj.get("x_capec_extended_description"):
            lines += ["", clean_markup(obj["x_capec_extended_description"])]
        for title, key in [
            ("Prerequisites", "x_capec_prerequisites"),
            ("Resources required", "x_capec_resources_required"),
            ("Example instances", "x_capec_example_instances"),
        ]:
            if obj.get(key):
                lines += [
                    "",
                    f"## {title}",
                    *(f"- {clean_markup(item)}" for item in obj[key]),
                ]
        if obj.get("x_capec_execution_flow"):
            lines += ["", clean_markup(obj["x_capec_execution_flow"])]
        yield Document("capec", "\n".join(lines), url, CAPEC_CWE_LICENSE, {"id": ext_id})


def _local(tag: str) -> str:
    """Strip the XML namespace: '{http://...}Description' -> 'Description'."""
    return tag.rsplit("}", 1)[-1]


def xml_text(el: ET.Element, depth: int = 0) -> str:
    """Render a CWE XML element (which may hold XHTML) as text, keeping code layout.

    CWE encodes code indentation as nested `<div style="margin-left:...">` and line breaks as
    `<br/>`, so block elements become newlines and each margin-left level adds 4 spaces.
    CWE's own fields (capitalised tags) start a new line; leaf fields render as `Scope: Integrity`.
    Whitespace inside text nodes is only XML pretty-printing, so it is squashed.
    """
    out = [" ".join((el.text or "").split())]
    for child in el:
        tag = _local(child.tag)
        if tag == "br":
            out.append("\n" + "    " * depth)
        elif tag[0].isupper() and len(child) == 0:  # a CWE leaf field -> "Scope: Integrity"
            label = "" if tag in _PROSE_FIELDS else f"{tag.replace('_', ' ')}: "
            out.append("\n" + "    " * depth + label + " ".join((child.text or "").split()))
        elif tag in _BLOCK_TAGS or tag[0].isupper():  # XHTML blocks and CWE's container fields
            level = depth + ("margin-left" in child.get("style", ""))
            out.append("\n" + "    " * level + xml_text(child, level) + "\n")
        else:
            out.append(" " + xml_text(child, depth))
        if child.tail and child.tail.strip():
            out.append(" " + " ".join(child.tail.split()))
    return "".join(out)


def _tidy(text: str) -> str:
    """Strip trailing spaces, keep 4-space indentation levels and collapse blank-line runs."""
    lines = []
    for line in text.splitlines():
        content = line.strip()
        indent = (len(line) - len(line.lstrip(" "))) // 4 * 4
        lines.append(" " * indent + content if content else "")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def cwe() -> Iterator[Document]:
    """Yield one document per non-deprecated CWE weakness, including its code examples."""
    with zipfile.ZipFile(fetch(CWE_URL, "cwec_latest.xml.zip")) as zf:
        root = ET.parse(zf.open(zf.namelist()[0])).getroot()
    for weakness in root.find("{*}Weaknesses"):
        if weakness.get("Status") == "Deprecated":
            continue
        cwe_id = f"CWE-{weakness.get('ID')}"
        lines = [
            f"# {weakness.get('Name')} ({cwe_id})",
            "",
            f"Abstraction: {weakness.get('Abstraction')}",
            "",
        ]
        sections = {_local(c.tag): c for c in weakness}
        for key in ["Description", "Extended_Description", "Background_Details"]:
            if key in sections:
                lines += [xml_text(sections[key]), ""]
        for key, title in [
            ("Common_Consequences", "Common consequences"),
            ("Detection_Methods", "Detection methods"),
            ("Potential_Mitigations", "Potential mitigations"),
            ("Demonstrative_Examples", "Demonstrative examples"),
            ("Observed_Examples", "Observed examples"),
        ]:
            if key in sections:
                lines += [f"## {title}", ""]
                for item in sections[key]:
                    lines += [xml_text(item), ""]
        url = f"https://cwe.mitre.org/data/definitions/{weakness.get('ID')}.html"
        yield Document("cwe", _tidy("\n".join(lines)), url, CAPEC_CWE_LICENSE, {"id": cwe_id})
