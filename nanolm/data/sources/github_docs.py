"""Security documents published as files in GitHub repositories.

- OWASP Cheat Sheet Series: practical defensive guidance (markdown, with code).
- SigmaHQ rules: detection rules in YAML, the lingua franca of SOC detection engineering.
- Anthropic crypto-notes: cryptography research notes (post-quantum signatures and KEMs, elliptic
  curves, protocols). Markdown only; the repo's Lean proofs, code and benchmark data are skipped.
  It brings current post-quantum vocabulary (ML-KEM, ML-DSA, SLH-DSA) that the older web crawl
  lacks. The notes are model-written ("By Claude"), and the repo is still growing, so it is pinned to
  a commit.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Iterator

from nanolm.data.document import Document
from nanolm.data.fetch import fetch

OWASP_ZIP = "https://codeload.github.com/OWASP/CheatSheetSeries/zip/refs/heads/master"
SIGMA_ZIP = "https://codeload.github.com/SigmaHQ/sigma/zip/refs/heads/master"
CRYPTO_NOTES_COMMIT = "a9d52cd52f439085d5bcb306a8c318cd258878e9"  # 2026-12-22
CRYPTO_NOTES_ZIP = f"https://codeload.github.com/anthropics/crypto-notes/zip/{CRYPTO_NOTES_COMMIT}"


def _repo_files(url: str, filename: str, pattern: str) -> Iterator[tuple[str, str]]:
    """Yield (path inside repo, text) for files in a GitHub repo zip whose path matches `pattern`."""
    with zipfile.ZipFile(fetch(url, filename)) as zf:
        for name in zf.namelist():
            path = name.split("/", 1)[-1]  # drop the "<repo>-<branch>/" prefix
            if re.search(pattern, path):
                yield path, zf.read(name).decode("utf-8", errors="replace")


def owasp() -> Iterator[Document]:
    """Yield one document per OWASP cheat sheet."""
    for path, text in _repo_files(OWASP_ZIP, "owasp-cheatsheets.zip", r"^cheatsheets/.+\.md$"):
        url = f"https://cheatsheetseries.owasp.org/{path.replace('.md', '.html')}"
        yield Document("owasp", text.strip(), url, "CC BY-SA 4.0", {"path": path})


def sigma() -> Iterator[Document]:
    """Yield one document per Sigma detection rule (YAML kept as-is: structure is the content)."""
    for path, text in _repo_files(SIGMA_ZIP, "sigma.zip", r"^rules[^/]*/.+\.ya?ml$"):
        url = f"https://github.com/SigmaHQ/sigma/blob/master/{path}"
        yield Document(
            "sigma",
            text.strip(),
            url,
            "Detection Rule License (DRL) 1.1",
            {"path": path},
        )


def crypto_notes() -> Iterator[Document]:
    """Yield one document per markdown file of the anthropics/crypto-notes research notes."""
    for path, text in _repo_files(CRYPTO_NOTES_ZIP, "crypto-notes.zip", r"^notes/.+\.md$"):
        url = f"https://github.com/anthropics/crypto-notes/blob/{CRYPTO_NOTES_COMMIT}/{path}"
        yield Document(
            "crypto_notes",
            text.strip(),
            url,
            "MIT or CC0 1.0",
            {"path": path, "note": path.split("/")[1]},
        )
