"""BM25 keyword search over data/index/bm25.db with metadata filters.

    from index.bm25 import BM25Index
    idx = BM25Index()
    hits = idx.search("Is there a new fee for H-1B petitions?", k=50,
                      statuses=["current", "proposed", "pending"])

Query handling
  * words are lower-cased, stop words and 1-char fragments dropped, and the
    rest OR-ed together (natural questions rarely contain every word);
  * canonical terms (visa_h1b, sec_214_2_f_5, rin_...) from index.terms are
    added and matched against the `terms` column, which carries the highest
    column weight, so exact identifiers dominate when present.

Scoring: score = -bm25() (higher is better) with column weights
title 2.0 / heading 1.5 / body 1.0 / terms 3.0, then multiplied by
0.5 for relevance=low chunks and 0.8 for regulatory-analysis chunks, and
1.3 for eCFR chunks that contain the paragraph the query cites (identity
token at_sec_..., not a mere mention).

CLI:
  python -m index.bm25 "H-1B petition fee" --status current proposed pending
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from ingest.common import PROJECT_ROOT
from .terms import extract_terms

DB_PATH = PROJECT_ROOT / "data" / "index" / "bm25.db"

COLUMN_WEIGHTS = (2.0, 1.5, 1.0, 3.0)  # title, heading, body, terms
LOW_RELEVANCE_FACTOR = 0.5
ANALYSIS_FACTOR = 0.8
EXACT_CITATION_FACTOR = 1.3  # eCFR chunk that contains the paragraph the query cites

STOPWORDS = set("""
a an and are as at be been being but by can could did do does doing for from had has have having how i if in into is
it its just me my no nor not now of on or our out over so some such than that the their them then there these they
this those to too under up very was we were what when where which while who whom why will with would you your
true really still yet any also about after before again new
""".split())


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    raw_bm25: float
    chunk_kind: str
    doc_type: str
    status: str
    relevance: str
    publication_date: str | None
    title: str
    heading: str
    cfr_citation: str | None
    url: str | None
    text: str = field(repr=False)
    line_cites: list[str] | None = field(default=None, repr=False)  # eCFR: citation per line of text
    starts_mid_para: bool = False


def line_cite_fields(r) -> tuple[list[str] | None, bool]:
    """(line_cites, starts_mid_para) from a chunks row; tolerates an index built before these columns."""
    keys = r.keys()
    lc = json.loads(r["line_cites"]) if "line_cites" in keys and r["line_cites"] else None
    return lc, bool(r["starts_mid_para"]) if "starts_mid_para" in keys else False


def build_match(query: str) -> tuple[str, list[str], list[str]]:
    """FTS5 MATCH expression for a natural-language query."""
    terms = extract_terms(query)
    words = []
    for w in re.findall(r"[A-Za-z0-9]+", query.lower()):
        if len(w) < 2 or w in STOPWORDS or w.isdigit() and len(w) < 3:
            continue
        if w not in words:
            words.append(w)
    parts = [f'"{w}"' for w in words] + [f"terms:{t}" for t in terms]
    # identity tokens: chunks that ARE the cited provision, not just mention it
    parts += [f"terms:at_{t}" for t in terms if t.startswith("sec_")]
    return " OR ".join(parts), words, terms


class BM25Index:
    def __init__(self, db: str | Path = DB_PATH):
        self.con = sqlite3.connect(str(db))
        self.con.row_factory = sqlite3.Row

    def search(
        self,
        query: str,
        k: int = 50,
        statuses: list[str] | None = None,
        sources: list[str] | None = None,
        doc_types: list[str] | None = None,
        kinds: list[str] | None = None,
        exclude_low: bool = False,
        published_after: str | None = None,
        max_per_doc: int | None = None,
    ) -> list[Hit]:
        match, _words, terms = build_match(query)
        if not match:
            return []
        # most specific section the query cites, e.g. sec_214_2_f_5 for "8 CFR 214.2(f)(5)"
        cited = max((t for t in terms if t.startswith("sec_")), key=lambda t: t.count("_"), default=None)
        where, params = ["chunks_fts MATCH ?"], [match]
        for col, vals in (("status", statuses), ("source", sources), ("doc_type", doc_types), ("chunk_kind", kinds)):
            if vals:
                where.append(f"c.{col} IN ({','.join('?' * len(vals))})")
                params.extend(vals)
        if exclude_low:
            where.append("c.relevance != 'low'")
        if published_after:
            where.append("c.publication_date >= ?")
            params.append(published_after)
        w = ", ".join(str(x) for x in COLUMN_WEIGHTS)
        sql = f"""
            SELECT c.*, bm25(chunks_fts, {w}) AS s
            FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE {' AND '.join(where)}
            ORDER BY s LIMIT ?"""
        params.append(k * 4)  # over-fetch, then re-weight and cap per doc
        rows = list(self.con.execute(sql, params))
        if cited:
            # Citation queries: also pull the eCFR chunks under the cited paragraph
            # directly, since long neighbours can outrank them on raw BM25.
            # Same expression AND the citation term, so bm25 scores stay comparable.
            sql2 = sql.replace("chunks_fts MATCH ?", "chunks_fts MATCH ? AND c.source = 'ecfr'", 1)
            p2 = [f"({match}) AND terms:at_{cited}"] + params[1:-1] + [20]
            seen = {r["chunk_id"] for r in rows}
            rows += [r for r in self.con.execute(sql2, p2) if r["chunk_id"] not in seen]
        hits = []
        for r in rows:
            score = -r["s"]
            if r["relevance"] == "low":
                score *= LOW_RELEVANCE_FACTOR
            if r["chunk_kind"] == "analysis":
                score *= ANALYSIS_FACTOR
            if cited and r["source"] == "ecfr" and f"at_{cited}" in (r["terms"] or "").split():
                score *= EXACT_CITATION_FACTOR  # this eCFR chunk contains the cited paragraph
            hits.append(Hit(r["chunk_id"], r["doc_id"], score, r["s"], r["chunk_kind"], r["doc_type"], r["status"],
                            r["relevance"], r["publication_date"], r["title"], r["heading"], r["cfr_citation"],
                            r["url"], r["body"], *line_cite_fields(r)))
        hits.sort(key=lambda h: h.score, reverse=True)
        if max_per_doc:
            per: dict[str, int] = {}
            capped = []
            for h in hits:
                if per.get(h.doc_id, 0) < max_per_doc:
                    capped.append(h)
                    per[h.doc_id] = per.get(h.doc_id, 0) + 1
            hits = capped
        return hits[:k]

    def update_status(self, doc_id: str, status: str) -> int:
        """Status is a plain column, so changing it never needs re-indexing."""
        cur = self.con.execute("UPDATE chunks SET status=? WHERE doc_id=?", (status, doc_id))
        self.con.commit()
        return cur.rowcount


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--status", nargs="*")
    ap.add_argument("--source", nargs="*")
    ap.add_argument("--kind", nargs="*")
    ap.add_argument("--exclude-low", action="store_true")
    ap.add_argument("--max-per-doc", type=int, default=3)
    args = ap.parse_args()

    match, words, terms = build_match(args.query)
    print(f"words={words} terms={terms}\nMATCH {match}\n")
    idx = BM25Index()
    for i, h in enumerate(idx.search(args.query, k=args.k, statuses=args.status, sources=args.source,
                                     kinds=args.kind, exclude_low=args.exclude_low,
                                     max_per_doc=args.max_per_doc), 1):
        where = h.cfr_citation or h.heading[:60]
        print(f"{i:2}. {h.score:6.2f} [{h.status:10}] {h.doc_type:14} {h.publication_date} {h.chunk_id}")
        print(f"      {h.title[:80]}  ·  {where}")
        print(f"      {h.text[:160].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
