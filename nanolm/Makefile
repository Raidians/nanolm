# nanolm commands. Run from the repo root with `make -C nanolm <target>`, or from inside nanolm/ with `make <target>`.
# Every recipe runs from the repo root, because the pipeline reads and writes data/, artifacts/ and reports/ there.

SELF := $(abspath $(lastword $(MAKEFILE_LIST)))  # this file; read before any -include changes the list
ROOT := $(abspath $(dir $(SELF))/..)
RUN  := cd $(ROOT) && uv run
unexport VIRTUAL_ENV  # silence uv's warning when another virtualenv (e.g. pyenv) is active

# Optional local secrets, e.g. HF_TOKEN=hf_... for the gated Primus-FineWeb dataset (git-ignored).
-include $(ROOT)/.env.dev
ifdef HF_TOKEN
export HF_TOKEN
endif

SOURCES ?= all   # e.g. make collect SOURCES=cve,sigma
MAX_MB  ?=       # text budget per web source, e.g. make collect SOURCES=fineweb_edu MAX_MB=50

.PHONY: help install test lint format check collect collect-extra scrape collect-primus clean-data train-tokenizer \
        eval-tokenizer shard tokenizer phase1 clean-tokens

help:  ## list targets
	@grep -E '^[a-z0-9-]+:.*## ' $(SELF) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

# --- development -------------------------------------------------------------
install:  ## install dependencies (incl. dev) from uv.lock
	cd $(ROOT) && uv sync --locked --dev

test:  ## run the test suite
	$(RUN) pytest tests -q

lint:  ## ruff lint + format check (what CI runs)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:  ## auto-format and fix lint
	$(RUN) ruff format .
	$(RUN) ruff check . --fix

check: lint test  ## lint + tests

# --- phase 1 pipeline (run in this order) --------------------------------------
collect:  ## 1. download + render sources into data/raw/ (SOURCES=..., MAX_MB=...)
	$(RUN) python -u -m nanolm.data.collect --sources $(strip $(SOURCES)) $(if $(strip $(MAX_MB)),--max-mb $(strip $(MAX_MB)))

collect-extra:  ## collect the held-out networking sources (RFCs, Cloudflare DNS docs, Wireshark docs)
	$(RUN) python -u -m nanolm.data.collect --sources extra

scrape:  ## scrape any site into data/raw/NAME.jsonl.gz (URL=... NAME=... [MAX_PAGES=1000])
	$(RUN) python -u -m nanolm.data.scrape $(URL) --name $(NAME) --max-pages $(or $(MAX_PAGES),1000)

collect-primus:  ## collect all of the gated Primus-FineWeb set (needs HF_TOKEN in .env.dev + accepted terms)
	$(RUN) python -u -m nanolm.data.collect --sources primus

clean-data:  ## 2. normalise, filter, dedup, split into data/clean/ + reports/data_stats.md
	$(RUN) python -u -m nanolm.data.clean

train-tokenizer:  ## 3. train the 32,768-token BPE into artifacts/tokenizer/
	$(RUN) python -u -m nanolm.tokenizers.train

eval-tokenizer:  ## 4. write reports/tokenizer_eval.md
	$(RUN) python -u -m nanolm.tokenizers.evaluate

shard:  ## 5. tokenize the clean corpus into data/tokens/*.bin
	$(RUN) python -u -m nanolm.data.shard

tokenizer: train-tokenizer eval-tokenizer  ## retrain + re-evaluate the tokenizer

phase1: collect clean-data tokenizer shard  ## the whole phase 1 pipeline, end to end

# --- housekeeping --------------------------------------------------------------
clean-tokens:  ## delete token shards (regenerate with `make shard`)
	rm -rf $(ROOT)/data/tokens
