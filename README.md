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
| Answer generation (LLM) | not started |
| Evaluation set | not started |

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
                               rerank -> structured expansion (superseded_by, corrections,
                               eCFR amendments, RIN timeline) -> labelled LLM context
```

Each block handed to the LLM carries a status label, e.g.
`[Proposed Rule · published 2026-08-25 · NOT IN FORCE (proposal) · FR doc 2026-17324]`.

## Setup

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

### 4. Retrieve

```bash
python -m rag.retrieve "Do I have to leave the country right away if I get laid off from my H-1B job?"
python -m rag.retrieve "Is it true H-1B petitions now carry a new fee?" --show-prompt
python -m rag.retrieve "Can my wife work if I'm on H-1B?" --method bm25   # bm25 | vector | hybrid | hybrid_rerank
```

Set `RERANKER=BAAI/bge-reranker-v2-m3` on a GPU for a stronger reranker
(default: `cross-encoder/ms-marco-MiniLM-L-6-v2`, small enough for a laptop).

## Data sources

- [Federal Register API](https://www.federalregister.gov/developers/documentation/api/v1) — Rules, Proposed Rules, Notices, Presidential Documents (1994–present), Public Inspection documents
- [eCFR API](https://www.ecfr.gov/developers/documentation/api/v1) — current text of 8 CFR (Aliens and Nationality)

Not covered: court rulings and the USCIS Policy Manual.

## Repository layout

```
ingest/      data download scripts
process/     status index + chunking
index/       BM25, vector index, canonical legal terms
rag/         hybrid retrieval, query expansion
colab/       notebook for GPU embedding
data/        generated, not in git
```

This project provides information from official sources; it is not legal advice.
