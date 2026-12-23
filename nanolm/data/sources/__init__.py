"""Source collectors. Each is a generator of `Document`s, registered here by name.

Order matters: `clean.py` dedups in this order, so curated sources keep their copy of any text
that also appears on the web.
"""

from nanolm.data.sources.cve import cve
from nanolm.data.sources.github_docs import crypto_notes, owasp, sigma
from nanolm.data.sources.mitre import attack, capec, cwe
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
WEB_SOURCES = {"primus", "fineweb_edu"}  # accept a `max_bytes` argument
