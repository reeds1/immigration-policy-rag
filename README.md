# Immigration Policy RAG

A retrieval-augmented system that answers U.S. immigration policy questions for
international students and foreign workers, cites the latest official source,
and flags claims that are outdated — e.g. *"Is it true H-1B petitions now carry
a new fee?"*

Unlike generic RAG, it reasons about **policy status and time**: a Proposed Rule
is not law, a final Rule is; when sources disagree the most recent effective
document wins; superseded documents are kept and linked to what replaced them.

All data comes from free official U.S. government sources (no API keys).

## Status

| Stage | State |
|---|---|
| Ingestion (Federal Register, Public Inspection, eCFR Title 8) | done |
| Structured status index (SQLite) | done |
| Chunking | done |
| BM25 index (SQLite FTS5) | done |
| Vector index (bge-m3 + Qdrant) | done |
| Hybrid retrieval + rerank + status expansion | done |
| Answer generation (LLM, cited + status-aware) | done |
| Web UI (Streamlit) + Docker + GCP GPU deployment | done |
| Evaluation set | 37 cases: 10 dev (tuned on) + 27 held-out test, `eval/` |

## Pipeline

```
ingest/    Federal Register API (8 CFR + keyword queries), Public Inspection, eCFR Title 8
  │
process/   build_structure.py  status per document: current / proposed / pending /
  │                            superseded / withdrawn, RIN timelines, CFR links,
  │                            eCFR sections "possibly amended" by newer rules
  │        chunk.py            structure-aware chunks (~300 words): FR header / preamble /
  │                            regtext / analysis, eCFR by paragraph with citations
  │
index/     build_bm25.py       SQLite FTS5 + canonical legal terms (H-1B, § 214.2(f)(5), RIN)
  │        build_vectors.py    bge-m3 embeddings -> Qdrant
  │
rag/       retrieve.py         query expansion -> BM25 + vectors -> RRF -> cross-encoder
  │                            rerank -> structured expansion (superseded_by, corrections,
  │                            eCFR amendments, RIN timeline) -> labelled LLM context
  │        answer.py           status-aware prompt -> LLM -> answer with [n] citations,
  │                            citation check (cites only sources that exist)
  │        llm.py              client for any OpenAI-compatible server (Ollama by default)
  │
app.py     Streamlit chat UI
```

Each block handed to the LLM carries a status label, e.g.
`[Proposed Rule · published 2026-08-25 · NOT IN FORCE (proposal) · FR doc 2026-17324]`.

## Quick start (Docker)

```bash
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build   # GPU machine, Ollama in a container
docker compose up -d --build                    # laptop without GPU: point LLM_BASE_URL in .env at an API or host Ollama
```

On start the app container downloads the data snapshot from the GitHub Release
if `data/` is empty and verifies its checksums (`scripts/fetch_data.py`), loads
the vectors into Qdrant if needed (`scripts/ensure_qdrant.py`) and serves the
Streamlit UI at `http://localhost:${APP_PORT}`. The GPU overlay adds an Ollama
container that pulls `qwen2.5:7b` on first start.

Without Docker (data in `data/`, Qdrant running, Ollama or another LLM reachable):

```bash
python -m scripts.fetch_data          # or download + unzip by hand, see below
python -m rag.answer "Is it true H-1B petitions now carry a new fee?"
streamlit run app.py
```

## Deploy on a GCP GPU VM

```bash
sh deploy/gcp.sh create      # static IP, firewall rule (tcp:80), Spot VM with a T4 (GPU=l4 for an L4)
sh deploy/gcp.sh ssh
# on the VM:
curl -fsSL https://raw.githubusercontent.com/reeds1/immigration-policy-rag/main/deploy/vm_setup.sh -o vm_setup.sh
sh vm_setup.sh               # driver (reboots; run again) -> Docker + NVIDIA toolkit -> .env -> compose up
```

The endpoint is `http://$(sh deploy/gcp.sh ip)/`. `sh deploy/gcp.sh stop` stops GPU
billing (disk and the static IP are still billed); after `start` the containers
come back by themselves. Spot VMs are ~60-70% cheaper but Google may stop them;
use `SPOT=0` for an on-demand VM during grading if needed. GPU quota must be
requested first (IAM & Admin -> Quotas).

## Get the data by hand (no re-ingesting or re-embedding)

`data/` is not in git. A prebuilt snapshot — status index, BM25 index, chunks and
bge-m3 vectors from one consistent build — is attached to the
[Releases](https://github.com/reeds1/immigration-policy-rag/releases) page as
`data_snapshot_<date>.zip` (~215 MB).

```bash
git clone git@github.com:reeds1/immigration-policy-rag.git && cd immigration-policy-rag
pip install -r requirements.txt
unzip data_snapshot_2026-12-02.zip                 # creates data/ in the repo root
shasum -a 256 -c data/SNAPSHOT_SHA256SUMS          # all lines should say OK
docker compose up -d qdrant
export QDRANT_URL=http://localhost:6333
python -m index.build_vectors --stage load         # ~30 s, loads the vectors into Qdrant
python -m rag.retrieve "Can my wife work if I'm on H-1B?" --show-prompt
```

The first query downloads bge-m3 (~2.3 GB, to embed the question) and the
MiniLM reranker. `data/SNAPSHOT.json` records the data dates and the code commit
the snapshot was built with.

Use the snapshot as is: vectors are matched to chunks by `chunk_id`, so re-running
`process.chunk` locally makes them unusable until they are re-embedded.
Maintainers build a new snapshot with `python -m scripts.make_data_bundle`
(-> `dist/`), which refuses to package mismatched files.

## Setup (rebuild everything from source)

Python 3.11+.

```bash
pip install -r requirements.txt
```

### 1. Ingest (~15 min, mostly polite full-text downloads)

```bash
python -m ingest.fetch_ecfr
python -m ingest.fetch_federal_register          # metadata + text + XML
python -m ingest.fetch_public_inspection
```

Incremental update: `python -m ingest.fetch_federal_register --since YYYY-MM-DD`.

### 2. Structure and chunks (seconds)

```bash
python -m process.build_structure      # -> data/structure.db
python -m process.chunk                # -> data/processed/chunks.jsonl
```

### 3. Indexes

```bash
python -m index.build_bm25             # -> data/index/bm25.db
```

Embedding 65k chunks with bge-m3 takes ~3.5 h on an Apple M3 but minutes on a GPU.
`colab/embed_bge_m3.ipynb` runs the embedding stage on Colab; or on any CUDA machine:

```bash
python -m index.build_vectors --stage embed --device cuda --batch-size 64
```

Then load into Qdrant (Docker recommended; local file mode works but is slow above ~20k points):

```bash
docker compose up -d qdrant
export QDRANT_URL=http://localhost:6333
python -m index.build_vectors --stage load
```

### 4. Retrieve and answer

```bash
python -m rag.retrieve "Do I have to leave the country right away if I get laid off from my H-1B job?"
python -m rag.retrieve "Is it true H-1B petitions now carry a new fee?" --show-prompt
python -m rag.retrieve "Can my wife work if I'm on H-1B?" --method bm25   # bm25 | vector | hybrid | hybrid_rerank
```

```bash
python -m rag.answer "Can my wife work if I'm on H-1B?"                     # needs an LLM (LLM_BASE_URL)
```

Set `RERANKER=BAAI/bge-reranker-v2-m3` on a GPU for a stronger reranker
(default: `cross-encoder/ms-marco-MiniLM-L-6-v2`, small enough for a laptop).

Query rewriting: `QUERY_REWRITE=both` (default: rule table on the question + the LLM rewrite
into regulatory English, searched as a second query and fused by RRF; 8/10 expected sources on
the eval cases vs 6/10 for `llm` alone), `llm` (LLM rewrite only), `rules` (hand-written table in `rag/query_expansion.py`) or `none`.
`CANDIDATES_PER_DOC` (default 10) caps chunks per document before reranking.

Claim verdicts ("Is it true ...?") are decided in code from the status of the sources the
LLM says the claim is about (`rag/answer.py: verdict_from_evidence`), not by the LLM.

### 5. Check statuses, run tests and the eval

```bash
python -m scripts.audit_status          # statuses to review after a data refresh
python -m pytest -q tests               # unit tests (no LLM, no data needed)
python -m eval.run_eval                 # retrieval + status checks (eval/cases.jsonl)
python -m eval.run_eval --llm           # + verdicts and answers (needs an LLM)
python -m eval.run_eval --split test    # held-out cases only (dev | test | all)
python -m eval.compare_models qwen2.5:7b gemma3:12b   # same sources, several LLMs
```

`eval/cases.jsonl` has two splits. `dev` holds the cases the code was tuned on. `test` is held out: report it, and do not change code to fix a single test case. Each case has a `category` (current_rule, fee, claim, chinese, citation), and the run prints ok/fail per split and category.

Hand-curated statuses that no Federal Register metadata records (e.g. a rule enjoined by a
court) go in `process/status_overrides.csv`, with a source.
`python -m scripts.apply_status_overrides` applies the CSV to a downloaded snapshot without
rebuilding it (the container does this on every start), so a status fix ships with the code.

A rule a court vacated gets `status=vacated`, `decided_on`, and in `cfr_paragraphs` the 8 CFR
paragraphs it amended (from its amendment instructions, e.g. `214.2(f)(5) 214.2(j)`). The eCFR
keeps showing that text until the agency publishes a rule restoring it, so those paragraphs are
labelled `CONTAINS TEXT FROM VACATED RULE …` and count as vacated for the claim verdict
(`VACATED BY A COURT`). Court rulings are not fetched automatically: check for rulings on recent
rules and add them here by hand, with the order as the source.

## Data sources

- [Federal Register API](https://www.federalregister.gov/developers/documentation/api/v1) — Rules, Proposed Rules, Notices, Presidential Documents (1994–present), Public Inspection documents
- [eCFR API](https://www.ecfr.gov/developers/documentation/api/v1) — current text of 8 CFR (Aliens and Nationality)

Not covered: court rulings (except vacaturs added by hand to `process/status_overrides.csv`) and the USCIS Policy Manual.

## Repository layout

```
ingest/      data download scripts
process/     status index + chunking
index/       BM25, vector index, canonical legal terms
rag/         hybrid retrieval, query expansion, answer generation, LLM client
app.py       Streamlit UI
deploy/      GCP VM creation and setup
colab/       notebook for GPU embedding
scripts/     data snapshot packaging/download, Qdrant loading, container entrypoint
data/        generated, not in git (see "Get the data")
```

This project provides information from official sources; it is not legal advice.
