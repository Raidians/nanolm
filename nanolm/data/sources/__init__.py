"""Source collectors. Each is a generator of `Document`s, registered here by name.

Order matters: `clean.py` dedups in this order, so curated sources keep their copy of any text
that also appears on the web.

`SOURCES` is the current training mix: clean, tokenizer training and sharding read only these.
`EXTRA_SOURCES` are collected (`collect --sources extra`) but held out of that mix, so the data-mixing
experiments can add them later and measure what each one changes.
"""

from nanolm.data.sources.cve import cve
from nanolm.data.sources.github_docs import crypto_notes, owasp, sigma
from nanolm.data.sources.mitre import attack, capec, cwe
from nanolm.data.sources.networking import cloudflare_dns, rfc, wireshark
from nanolm.data.sources.web import fineweb_edu, primus

SOURCES = {
    "attack": attack,
    "capec": capec,
    "cwe": cwe,
    "owasp": owasp,
    "sigma": sigma,
    "crypto_notes": crypto_notes,
    "cve": cve,
    "primus": primus,
    "fineweb_edu": fineweb_edu,
}
EXTRA_SOURCES = {
    "rfc": rfc,
    "cloudflare_dns": cloudflare_dns,
    "wireshark": wireshark,
}
WEB_SOURCES = {"primus", "fineweb_edu"}  # accept a `max_bytes` argument
