# Nanolm

Nanolm is an experimental language model for exploring the performance and learning dynamics under different modeling techniques and settings.

It is built from scratch, one stage at a time, as a toy **cybersecurity** model: every component (data
pipeline, tokenizer, model, training loop) is small enough to read and understand end to end.

| phase | status |
|---|---|
| 1. Data collection + BPE tokenizer | done: 13.1 GB clean text, 2.69B training tokens, final tokenizer |
| 2. Model training, evaluation, testing | planned |

To understand how it works, start with [docs/how-it-works.md](docs/how-it-works.md). The roadmap is
[docs/plan.md](docs/plan.md), and every engineering decision and problem is logged in
[docs/build-log.md](docs/build-log.md).

## Project structure

```
nanolm/
├── nanolm/                     # the Python package
│   ├── Makefile                # every command: `make -C nanolm help`
│   ├── parallel.py             # ordered, memory-bounded process-pool map used by every heavy step
│   ├── data/                   # corpus pipeline
│   │   ├── document.py         # Document record ↔ gzipped JSONL (the standard format)
│   │   ├── fetch.py            # cached downloads into data/raw/downloads/
│   │   ├── scrape.py           # polite crawler + main-text extraction for any docs site (CLI)
│   │   ├── sources/            # one collector per source, registered in sources/__init__.py
│   │   │   ├── mitre.py        #   ATT&CK, CAPEC, CWE
│   │   │   ├── cve.py          #   CVE List (cvelistV5)
│   │   │   ├── github_docs.py  #   OWASP Cheat Sheets, Sigma rules, Anthropic crypto-notes
│   │   │   ├── web.py          #   Primus-FineWeb (security web), FineWeb-Edu (general English)
│   │   │   └── networking.py   #   held out: RFCs, Cloudflare DNS docs, Wireshark docs
│   │   ├── collect.py          # step 1: sources → data/raw/
│   │   ├── clean.py            # step 2: normalise, filter, dedup, train/val split → data/clean/
│   │   └── shard.py            # step 5: tokenize → data/tokens/*.bin (uint16)
│   ├── tokenizers/
│   │   ├── bpe.py              # byte-level BPE: training, encoding, tiktoken export, save/load
│   │   ├── train.py            # step 3: train the 32,768-token tokenizer → artifacts/tokenizer/
│   │   └── evaluate.py         # step 4: compare with GPT-2 / GPT-4o → reports/tokenizer_eval.md
│   └── models/                 # phase 2 (model architecture)
├── tests/                      # pytest suite (no network needed)
├── artifacts/tokenizer/        # trained tokenizer (ranks.tiktoken, config.json) 
└── data/                       # downloaded and derived corpora (git-ignored, ~22 GB with Primus)
```

## Run it locally

### Requirements
- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- `make` (preinstalled on macOS and most Linux distributions)
- ~4 GB free disk space without Primus-FineWeb, ~22 GB with it (raw 10 GB incl. download caches, clean 5.4 GB, shards 5.2 GB)
- Every heavy step uses all CPU cores; times below are from a 12-core M2 Pro.
- Developed on an Apple M2 Pro (16 GB). Phase 1 runs on CPU; Phase 2 will use PyTorch MPS or CUDA.

### Setup
```bash
git clone <this repo> && cd nanolm
make -C nanolm install   # uv sync --locked --dev
make -C nanolm check     # lint + tests; should pass before anything else
```

### Build the corpus and tokenizer
Run the whole pipeline with one command:
```bash
make -C nanolm phase1
```
or step by step:
```bash
make -C nanolm collect           # 1. download + render sources into data/raw/      (~5 min without Primus)
make -C nanolm clean-data        # 2. clean, dedup, split → data/clean/             (~3.5 min)
make -C nanolm train-tokenizer   # 3. train BPE → artifacts/tokenizer/              (~1.5 min)
make -C nanolm eval-tokenizer    # 4. evaluation report → reports/tokenizer_eval.md
make -C nanolm shard             # 5. token shards → data/tokens/                  (~4 min)
```
Downloads are cached, and a source that has already been collected is skipped, so re-running is cheap.

Useful options:
```bash
make -C nanolm collect SOURCES=attack,cwe,sigma     # only some sources
make -C nanolm collect SOURCES=fineweb_edu MAX_MB=50 # small web sample for a quick try
```
Sources: `attack`, `capec`, `cwe`, `owasp`, `sigma`, `crypto_notes`, `cve`, `primus`, `fineweb_edu`.

### Held-out networking sources and scraping any site
Networking text is collected but kept **out of the current training mix**, so later experiments can
add it and measure the effect of data mixing:
```bash
make -C nanolm collect-extra   # RFCs (rsync), Cloudflare DNS docs, Wireshark docs → data/raw/
```
`clean-data`, `train-tokenizer` and `shard` ignore these until they are moved into `SOURCES`.

To scrape any documentation site into the same record format:
```bash
make -C nanolm scrape URL=https://www.wireshark.org/docs/man-pages/ NAME=wireshark_man MAX_PAGES=200
```
The crawler stays under the seed URL's directory, obeys robots.txt and waits between requests. It caches
every page in `data/raw/downloads/scrape/`, so a re-run never downloads a page twice. Set the licence
with `python -m nanolm.data.scrape ... --license "..."` and check the site's terms before training on it.

### Gated dataset: Primus-FineWeb
The security web text (Primus-FineWeb) needs a Hugging Face account:
1. Accept the terms on the [dataset page](https://huggingface.co/datasets/trendmicro-ailab/Primus-FineWeb).
2. Create a read token (fine-grained tokens need "read access to public gated repos") and put it in
   `.env.dev` at the repo root: `HF_TOKEN=hf_...`. The Makefile loads this file, and git ignores it.
   Alternatively, run `uv run hf auth login`.
3. `make -C nanolm collect-primus` downloads all of it (1,599 files, 4.4 GB compressed). The download
   resumes if interrupted. Then re-run `clean-data`, `tokenizer` and `shard`.

Without it, the pipeline still runs on the other sources (`collect` reports the failure and continues).

### Use the tokenizer
```python
from nanolm.tokenizers.bpe import BPETokenizer

tok = BPETokenizer.load("artifacts/tokenizer")
enc = tok.to_tiktoken()                        # fast Rust encoder, identical ids
ids = enc.encode_ordinary("Invoke-WebRequest -Uri http://10.0.0.5/a.ps1")
print(len(ids), tok.decode(ids))
```

### Read the token shards
```python
import numpy as np

tokens = np.memmap("data/tokens/train_000.bin", dtype=np.uint16, mode="r")  # documents start with <|bos|>
```

## Data sources and licences
| source | licence |
|---|---|
| MITRE ATT&CK, CAPEC, CWE | MITRE terms of use (royalty-free, attribution) |
| CVE List | CVE terms of use (attribution) |
| OWASP Cheat Sheet Series | CC BY-SA 4.0 |
| SigmaHQ rules | Detection Rule License 1.1 |
| Anthropic crypto-notes (Markdown, pinned commit) | MIT or CC0 1.0 |
| Primus-FineWeb, FineWeb-Edu | ODC-By 1.0 |
| *Held out:* RFCs | IETF Trust (BCP 78); code components BSD |
| *Held out:* Cloudflare docs (`dns`, `1.1.1.1`, pinned commit) | CC BY 4.0 |
| *Held out:* Wireshark documentation | GPL-2.0 |

Each document keeps its source URL and licence in the corpus. Per-source counts are in [reports/data_stats.md](reports/data_stats.md).

## License
[MIT](LICENSE)
