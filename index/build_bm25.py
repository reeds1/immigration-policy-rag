"""Build the BM25 keyword index (SQLite FTS5) from data/processed/chunks.jsonl.

Output: data/index/bm25.db
  chunks      one row per chunk: filter fields (status, doc_type, source,
              chunk_kind, relevance, dates, CFR parts/sections) + text
  chunks_fts  FTS5 external-content index over chunks with four columns:
                title    document title / eCFR section heading
                heading  heading path + eCFR citation
                body     chunk text
                terms    canonical tokens (visa_h1b, sec_214_2_h, part_214, rin_...)
              tokenizer: porter + unicode61, '_' kept inside tokens

Status lives in `chunks.status` and can be updated in place (UPDATE chunks
SET status=...) without touching the FTS index, because status is not indexed
text.

Usage:
  python -m index.build_bm25
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from ingest.common import PROJECT_ROOT
from .terms import extract_terms, payload_terms

CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DB_PATH = PROJECT_ROOT / "data" / "index" / "bm25.db"

SCHEMA = """
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS chunks;
CREATE TABLE chunks (
  rowid            INTEGER PRIMARY KEY,
  chunk_id         TEXT UNIQUE NOT NULL,
  doc_id           TEXT NOT NULL,
  source           TEXT,
  chunk_kind       TEXT,
  doc_type         TEXT,
  status           TEXT,
  relevance        TEXT,
  publication_date TEXT,
  effective_date   TEXT,
  cfr_parts        TEXT,   -- JSON list
  cfr_sections     TEXT,   -- JSON list
  cfr_citation     TEXT,
  line_cites       TEXT,   -- JSON list: citation of each line of body (eCFR only)
  starts_mid_para  INTEGER, -- eCFR chunk begins inside a paragraph split for length
  url              TEXT,
  title            TEXT,
  heading          TEXT,
  body             TEXT,
  terms            TEXT
);
CREATE INDEX idx_chunks_doc ON chunks(doc_id);
CREATE INDEX idx_chunks_status ON chunks(status);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
  title, heading, body, terms,
  content='chunks', content_rowid='rowid',
  tokenize = "porter unicode61 remove_diacritics 2 tokenchars '_'"
);
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default=str(CHUNKS))
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args()

    t0 = time.time()
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(args.db)
    con.executescript(SCHEMA)

    rows = []
    n_terms = 0
    with open(args.chunks, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            heading = " › ".join(c.get("heading_path") or [])
            if c.get("cfr_citation"):
                heading = (heading + " › " if heading else "") + c["cfr_citation"]
            terms = list(dict.fromkeys(payload_terms(c) + extract_terms(c["title"] or "") + extract_terms(heading)
                                       + extract_terms(c["text"])))
            n_terms += len(terms)
            rows.append((
                c["chunk_id"], c["doc_id"], c["source"], c["chunk_kind"], c["doc_type"], c["status"],
                c.get("relevance", "normal"), c.get("publication_date"), c.get("effective_date"),
                json.dumps(c.get("cfr_parts") or []), json.dumps(c.get("cfr_sections") or []),
                c.get("cfr_citation"), json.dumps(c["line_cites"]) if c.get("line_cites") else None,
                int(bool(c.get("starts_mid_para"))), c.get("url"), c["title"], heading, c["text"], " ".join(terms),
            ))
    con.executemany(
        """INSERT INTO chunks (chunk_id, doc_id, source, chunk_kind, doc_type, status, relevance,
             publication_date, effective_date, cfr_parts, cfr_sections, cfr_citation, line_cites,
             starts_mid_para, url, title, heading, body, terms)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )
    con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    con.commit()
    con.execute("VACUUM")
    con.close()
    size = Path(args.db).stat().st_size / 1e6
    print(f"indexed {len(rows)} chunks ({n_terms / max(len(rows), 1):.1f} canonical terms/chunk) "
          f"-> {args.db} ({size:.0f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
