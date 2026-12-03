"""Dense (bge-m3) search over the local Qdrant collection, with the same
filter arguments as index.bm25.BM25Index.search.

    from index.vectors import VectorIndex
    vidx = VectorIndex()
    hits = vidx.search("Can I stay in the US after my F-1 program ends?", k=50,
                       statuses=["current", "proposed", "pending"])

Text is not stored in Qdrant; hits are joined back to data/index/bm25.db
(`chunks` table) by chunk_id for the text, so both indexes return the same
Hit objects and can be fused directly.

CLI:
  python -m index.vectors "Can I stay after graduation on F-1?" --status current proposed
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from ingest.common import PROJECT_ROOT
from .bm25 import line_cite_fields, ANALYSIS_FACTOR, DB_PATH as BM25_DB, LOW_RELEVANCE_FACTOR, Hit
from .build_vectors import COLLECTION, QDRANT_PATH, load_model, make_client, pick_device


class VectorIndex:
    def __init__(self, path: str | Path = QDRANT_PATH, bm25_db: str | Path = BM25_DB, device: str | None = None,
                 url: str | None = None):
        # url (or $QDRANT_URL) -> Qdrant server; otherwise local file mode at `path`
        self.client = make_client(url, path)
        self.model = load_model(pick_device(device))
        self.db = sqlite3.connect(str(bm25_db))
        self.db.row_factory = sqlite3.Row

    def embed_query(self, query: str):
        return self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype("float32")

    @staticmethod
    def _filter(statuses, sources, doc_types, kinds, exclude_low, doc_ids=None):
        from qdrant_client import models
        must, must_not = [], []
        for key, vals in (("status", statuses), ("source", sources), ("doc_type", doc_types),
                          ("chunk_kind", kinds), ("doc_id", doc_ids)):
            if vals:
                must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(vals))))
        if exclude_low:
            must_not.append(models.FieldCondition(key="relevance", match=models.MatchValue(value="low")))
        if not must and not must_not:
            return None
        return models.Filter(must=must or None, must_not=must_not or None)

    def search(
        self,
        query: str,
        k: int = 50,
        statuses: list[str] | None = None,
        sources: list[str] | None = None,
        doc_types: list[str] | None = None,
        kinds: list[str] | None = None,
        exclude_low: bool = False,
        max_per_doc: int | None = None,
        vector=None,
    ) -> list[Hit]:
        """`vector`: a precomputed query embedding, to search several times
        with different filters without re-encoding the query."""
        vec = self.embed_query(query) if vector is None else vector
        res = self.client.query_points(
            COLLECTION, query=vec.tolist(), limit=k * 3,
            query_filter=self._filter(statuses, sources, doc_types, kinds, exclude_low),
            with_payload=True,
        ).points
        if not res:
            return []
        ids = [p.payload["chunk_id"] for p in res]
        rows = {r["chunk_id"]: r for r in self.db.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(ids))})", ids)}
        hits = []
        for p in res:
            pl = p.payload
            score = float(p.score)  # cosine similarity
            if pl.get("relevance") == "low":
                score *= LOW_RELEVANCE_FACTOR
            if pl.get("chunk_kind") == "analysis":
                score *= ANALYSIS_FACTOR
            r = rows.get(pl["chunk_id"])
            hits.append(Hit(pl["chunk_id"], pl["doc_id"], score, float(p.score), pl["chunk_kind"], pl["doc_type"],
                            pl["status"], pl.get("relevance") or "normal", pl.get("publication_date"),
                            pl.get("title") or "", r["heading"] if r else "", pl.get("cfr_citation"), pl.get("url"),
                            r["body"] if r else "", *(line_cite_fields(r) if r else (None, False))))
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

    def close(self) -> None:
        """Close Qdrant explicitly (avoids a noisy error at interpreter exit in local mode)."""
        try:
            self.client.close()
        except Exception:
            pass

    def update_status(self, doc_id: str, status: str) -> None:
        """Change a document's status without re-embedding."""
        from qdrant_client import models
        self.client.set_payload(COLLECTION, payload={"status": status},
                                points=models.Filter(must=[models.FieldCondition(
                                    key="doc_id", match=models.MatchValue(value=doc_id))]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--status", nargs="*")
    ap.add_argument("--source", nargs="*")
    ap.add_argument("--kind", nargs="*")
    ap.add_argument("--exclude-low", action="store_true")
    ap.add_argument("--max-per-doc", type=int, default=3)
    ap.add_argument("--path", default=str(QDRANT_PATH))
    ap.add_argument("--url", help="Qdrant server URL (default: $QDRANT_URL, else local files at --path)")
    args = ap.parse_args()

    idx = VectorIndex(path=args.path, url=args.url)
    for i, h in enumerate(idx.search(args.query, k=args.k, statuses=args.status, sources=args.source,
                                     kinds=args.kind, exclude_low=args.exclude_low,
                                     max_per_doc=args.max_per_doc), 1):
        where = h.cfr_citation or h.heading[:60]
        print(f"{i:2}. {h.score:.3f} [{h.status:10}] {h.doc_type:14} {h.publication_date} {h.chunk_id}")
        print(f"      {h.title[:80]}  ·  {where}")
        print(f"      {h.text[:160].replace(chr(10), ' ')}")
    idx.close()


if __name__ == "__main__":
    main()
