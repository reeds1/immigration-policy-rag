"""Hybrid retrieval: BM25 + dense vectors -> RRF -> cross-encoder rerank ->
structured-index expansion -> labelled context for the LLM.

    from rag.retrieve import Retriever
    r = Retriever()
    res = r.retrieve("Is it true H-1B petitions now carry a new fee?")
    print(res.to_prompt_context())

Pipeline
  0. Query expansion (rag/query_expansion.py): everyday wording -> legal
     terms ("laid off" -> "cessation of employment ... grace period").
  1. Filters: by default only chunks whose status is current / proposed /
     pending / pending_publication. Superseded and withdrawn material is not
     retrieved directly; it comes back in step 5 when a retrieved document's
     history needs explaining (include_superseded=True retrieves it too).
  2. BM25 top-N and vector top-N with the same filters (N=50, <=5 per doc).
  3. Reciprocal Rank Fusion: score = sum_i w_i / (60 + rank_i).
     Plus an eCFR-only channel (top-10 per retriever) so the current
     regulation text always reaches the reranker.
  4. Cross-encoder rerank of the fused top-N, small penalties for
     low-relevance and regulatory-analysis chunks, then top-K (K=8) with at
     most 3 chunks per document so newer/conflicting documents get a slot;
     up to 2 slots reserved for eCFR chunks the reranker finds relevant.
  5. Expansion from data/structure.db for every document in the top-K:
       superseded_by -> add the replacing document's header (+ best chunk)
       correction_of -> add the corrected document's header
       eCFR possibly_amended -> add the amending final rule's header
       RIN timeline  -> one line per document sharing the RIN
  6. Every block carries a status label the LLM must repeat, e.g.
       [Proposed Rule · published 2026-08-25 · NOT IN FORCE · 91 FR 54817]

method="bm25" | "vector" | "hybrid" | "hybrid_rerank" (default) is exposed
for the evaluation ablation.

CLI:
  python -m rag.retrieve "Can my wife work if I'm on H-1B?"
  python -m rag.retrieve "..." --method hybrid --show-prompt
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sqlite3
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ingest.common import PROJECT_ROOT, RAW_DIR
from index.bm25 import BM25Index, Hit, line_cite_fields
from .query_expansion import expand_query

log = logging.getLogger(__name__)

STRUCTURE_DB = PROJECT_ROOT / "data" / "structure.db"
# "vacated" stays in the main pool: a rule a court set aside is exactly what a user asking about
# that rule needs to see (otherwise only the eCFR text it amended would answer).
DEFAULT_STATUSES = ["current", "proposed", "pending", "pending_publication", "vacated"]
OVERRIDES_CSV = PROJECT_ROOT / "process" / "status_overrides.csv"
RRF_K = 60
DEFAULT_RERANKER = os.environ.get("RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# On the L4: RERANKER=BAAI/bge-reranker-v2-m3 (multilingual, stronger, ~2.3 GB)
LOW_RELEVANCE_PENALTY = 2.0   # subtracted from the reranker logit
ANALYSIS_PENALTY = 0.75
MAX_PER_DOC_FINAL = 3
# Candidates per document before reranking. 5 was too few for very long rules: the 2024 fee
# rule has 711 chunks, 60 of them about H-1B fees; its 5 slots went to discussion paragraphs
# and the one with the actual amounts ($780, BM25 rank 20) never reached the reranker.
# The final answer still gets at most MAX_PER_DOC_FINAL chunks per document.
CANDIDATES_PER_DOC = int(os.environ.get("CANDIDATES_PER_DOC", "10"))
ECFR_CHANNEL_K = 10        # extra eCFR-only candidates per retriever
MIN_ECFR_BLOCKS = 2        # reserved eCFR slots in the final top-k ...
ECFR_MIN_RERANK = -5.0     # ... only if the reranker logit is at least this


# ============================================================ data classes

@dataclass
class Block:
    """One piece of context handed to the LLM."""
    chunk_id: str
    doc_id: str
    label: str
    title: str
    heading: str
    text: str
    url: str | None
    status: str
    role: str = "retrieved"          # retrieved | replaces | corrects | amends_ecfr | corrected_original
    because_of: str | None = None    # doc_id whose status triggered this expansion
    scores: dict = field(default_factory=dict)
    cites: list = field(default_factory=list)   # eCFR: every paragraph citation in text, in order


@dataclass
class RetrievalResult:
    query: str
    method: str
    blocks: list[Block]
    timelines: list[str]
    data_as_of: dict
    timings_ms: dict
    expanded_terms: list = field(default_factory=list)

    def to_prompt_context(self) -> str:
        """Context section for the generation prompt."""
        lines = [
            f"DATA AS OF: Federal Register checked {self.data_as_of.get('federal_register')}; "
            f"eCFR text as of {self.data_as_of.get('ecfr')}. Court rulings and the USCIS Policy Manual are not covered.",
            "",
        ]
        for i, b in enumerate(self.blocks, 1):
            role = ("" if b.role == "retrieved" else
                    " (history: an older rule, for context only)" if b.role == "history" else
                    f" ({ROLE_TEXT.get(b.role, b.role)} {b.because_of})")
            lines.append(f"[{i}] {b.label}{role}")
            lines.append(f"    {b.title}" + (f" › {b.heading}" if b.heading else ""))
            if b.url:
                lines.append(f"    {b.url}")
            lines.append(b.text.strip())
            lines.append("")
        if self.timelines:
            lines.append("RULEMAKING TIMELINES (same RIN, oldest first):")
            lines.extend(self.timelines)
        return "\n".join(lines)


ROLE_TEXT = {
    "replaces": "added because it supersedes",
    "corrects": "added because it corrects",
    "corrected_original": "original document corrected by",
    "amends_ecfr": "added because it may amend the eCFR text in",
}


# ============================================================ structure helpers

class Structure:
    def __init__(self, db: Path = STRUCTURE_DB):
        self.con = sqlite3.connect(str(db))
        self.con.row_factory = sqlite3.Row

    def doc(self, doc_id: str) -> dict | None:
        r = self.con.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return dict(r) if r else None

    def rins(self, doc_id: str) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT rin FROM doc_rin WHERE doc_id=?", (doc_id,))]

    def timeline(self, rin: str) -> list[dict]:
        return [dict(r) for r in self.con.execute(
            """SELECT d.doc_id, d.doc_type, d.action, d.publication_date, d.effective_date, d.status, d.title
               FROM doc_rin r JOIN documents d USING(doc_id) WHERE r.rin=? ORDER BY d.publication_date, d.doc_id""",
            (rin,))]

    def ecfr_amended_by(self, section: str) -> list[str]:
        r = self.con.execute("SELECT amended_by FROM ecfr_sections WHERE section=? AND possibly_amended=1",
                             (section,)).fetchone()
        return [x for x in (r[0] or "").split(",") if x] if r else []


def _cfr_tokens(cite: str) -> tuple[str, list[str]]:
    """'8 CFR 214.2(h)(8)(iii)(D)(2)' -> ('8 CFR 214.2', ['h', '8', 'iii', 'D', '2'])"""
    head = cite.split("(", 1)[0]
    return head, re.findall(r"\(([^()]+)\)", cite[len(head):])


def cite_range(cites: list[str]) -> str | None:
    """'8 CFR 214.2(h)(8)(iii)(D)(2)' .. '(D)(3)' -> '8 CFR 214.2(h)(8)(iii)(D)(2) to (D)(3)'.

    The first citation stays first and unbroken (answer.py parses the label up to the first space).
    """
    if not cites:
        return None
    first, last = cites[0], cites[-1]
    if first == last:
        return first
    h1, t1 = _cfr_tokens(first)
    h2, t2 = _cfr_tokens(last)
    if h1 != h2:
        return f"{first} to {last}"
    if len(t1) != len(t2):  # different depths: a shortened end would be ambiguous
        return f"{first} to {h2.replace('8 CFR ', '')}" + "".join(f"({t})" for t in t2)
    i = 0
    while i < len(t1) - 1 and t1[i] == t2[i]:
        i += 1
    return f"{first} to " + "".join(f"({t})" for t in t2[i:])


def annotate_lines(text: str, line_cites: list[str], starts_mid: bool = False) -> tuple[str, list[str]]:
    """Prefix each eCFR paragraph with its full citation so the LLM can cite the exact paragraph.

    Display only: the embedded text is unchanged. Lines that continue the previous
    paragraph get no prefix. Falls back to the plain text if lines and citations disagree.
    """
    lines = text.split("\n")
    if len(lines) != len(line_cites):
        log.debug("annotate_lines: %d lines but %d citations, showing plain text", len(lines), len(line_cites))
        return text, list(dict.fromkeys(line_cites))
    out, prev = [], None
    for i, (line, cite) in enumerate(zip(lines, line_cites)):
        short = cite.replace("8 CFR ", "§")
        if i == 0 and starts_mid:
            out.append(f"{short} (continued): {line}")
        elif cite != prev:
            out.append(f"{short}: {line}")
        else:
            out.append(line)
        prev = cite
    return "\n".join(out), list(dict.fromkeys(line_cites))


def kept_cites(text: str, cites: list[str]) -> list[str]:
    """Citations whose paragraph prefix ("§214.2(h)(8): ") is still in an annotated, possibly trimmed text."""
    return [c for i, c in enumerate(cites)
            if (i == 0) or f"{c.replace('8 CFR ', '§')}:" in text or f"{c.replace('8 CFR ', '§')} (continued):" in text]


COURT_REVIEW_RE = re.compile(r"Court-order notice ([\w-]+) \(")
PARTLY_REPLACED_RE = re.compile(r"were later replaced by ([\w\-, ]+?)\.(?:\s|$)")


@lru_cache(maxsize=1)
def vacated_rules(path: Path = OVERRIDES_CSV) -> dict[str, dict]:
    """Rules a court vacated (process/status_overrides.csv, status=vacated):
    {doc_id: {"decided_on", "took_effect", "paragraphs": [(section, [tokens]), ...]}}.

    cfr_paragraphs lists the 8 CFR paragraphs the rule amended (from its AMDPAR instructions).
    The eCFR keeps showing that text until the agency publishes a rule restoring it, so those
    paragraphs get a warning in their source label.
    """
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip() != "vacated":
                continue
            paras = [_cfr_tokens("8 CFR " + p) for p in (row.get("cfr_paragraphs") or "").split()]
            out[row["doc_id"]] = {"decided_on": (row.get("decided_on") or "").strip() or None,
                                  "took_effect": (row.get("took_effect") or "").strip().lower(),
                                  "paragraphs": paras}
    return out


def vacated_text_in(cites: list[str]) -> list[str]:
    """doc_ids of vacated rules that amended any of these eCFR paragraph citations."""
    hits = []
    for doc_id, v in vacated_rules().items():
        for head, toks in v["paragraphs"]:
            if any(h == head and t[:len(toks)] == toks for h, t in map(_cfr_tokens, cites)):
                hits.append(doc_id)
                break
    return hits


def vacated_label(doc_id: str) -> str:
    v = vacated_rules().get(doc_id, {})
    when = f" on {v['decided_on']}" if v.get("decided_on") else ""
    never = ", never took effect" if v.get("took_effect") == "no" else ""
    return f"VACATED BY A COURT{when} (NOT IN FORCE{never})"


def status_label(d: dict, citation: str | None = None, cites: list[str] | None = None) -> str:
    """Short, unambiguous status label repeated to the LLM for every block."""
    if d["source"] == "ecfr":
        base = f"eCFR {citation or d['doc_id'].replace('ecfr:', '8 CFR ')} · current regulation text"
        reason = d.get("status_reason") or ""
        if "Possibly amended by" in reason:
            base += " · POSSIBLY AMENDED by a newer rule"
        for doc_id in vacated_text_in(cites or ([citation.split(" to ")[0]] if citation else [])):
            base += (f" · CONTAINS TEXT FROM VACATED RULE {doc_id}"
                     f" ({vacated_label(doc_id).split(' (')[0].lower()}; the earlier text still applies)")
        return base
    st = d["status"]
    status_txt = {
        "current": ("COURT-ORDER NOTICE" if "Court-order notice (" in (d.get("status_reason") or "")
                    else "IN EFFECT" if d["doc_type"] == "Rule" else "current"),
        "proposed": "NOT IN FORCE (proposal)",
        "pending": f"PUBLISHED, NOT YET EFFECTIVE (effective {d.get('effective_date')})",
        "superseded": f"SUPERSEDED by {d.get('superseded_by')}",
        "withdrawn": f"WITHDRAWN (see {d.get('superseded_by')})",
        "vacated": vacated_label(d["doc_id"]),
        "pending_publication": "NOT YET OFFICIALLY PUBLISHED (public inspection)",
    }.get(st, st)
    bits = [d["doc_type"] or "Document", f"published {d.get('publication_date')}"]
    if d.get("effective_date") and st in ("current", "pending"):
        bits.append(f"effective {d['effective_date']}")
    bits.append(status_txt)
    court = COURT_REVIEW_RE.search(d.get("status_reason") or "") if st == "current" else None
    if court:
        bits.append(f"COURT ORDER reported in {court.group(1)}")
    partly = PARTLY_REPLACED_RE.search(d.get("status_reason") or "") if st == "current" else None
    if partly:
        bits.append(f"PARTLY REPLACED by {partly.group(1)}")
    if d.get("correction_of"):
        bits.append(f"correction of {d['correction_of']}")
    bits.append(f"FR doc {d['doc_id']}")
    return " · ".join(bits)


def data_as_of() -> dict:
    out = {}
    try:
        m = json.loads((RAW_DIR / "federal_register" / "manifest.json").read_text())
        out["federal_register"] = f"{m['fetched_at'][:10]} (newest matching document {m['latest_publication_date']})"
    except Exception:
        out["federal_register"] = None
    try:
        out["ecfr"] = json.loads((RAW_DIR / "ecfr" / "manifest.json").read_text())["as_of_date"]
    except Exception:
        out["ecfr"] = None
    return out


# ============================================================ retriever

class Retriever:
    def __init__(self, reranker: str | None = DEFAULT_RERANKER, qdrant_url: str | None = None,
                 device: str | None = None, load_vectors: bool = True):
        self.bm25 = BM25Index()
        self.structure = Structure()
        self.vectors = None
        if load_vectors:
            from index.vectors import VectorIndex
            self.vectors = VectorIndex(url=qdrant_url, device=device)
        self.reranker_name = reranker
        self._reranker = None
        self.device = device
        # query -> (search query, added terms); None = the rule table in query_expansion.
        # Answerer sets an LLM rewriter (rag/query_rewrite.py) when an LLM is available.
        self.rewriter = None

    # ---------------------------------------------------------------- pieces
    def reranker(self):
        if self._reranker is None and self.reranker_name:
            from index.build_vectors import pick_device
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.reranker_name, device=pick_device(self.device), max_length=512)
        return self._reranker

    @staticmethod
    def rrf(lists: list[tuple[list[Hit], float]], k: int = RRF_K) -> list[tuple[Hit, float, dict]]:
        fused: dict[str, list] = {}
        for name_idx, (hits, w) in enumerate(lists):
            for rank, h in enumerate(hits, 1):
                e = fused.setdefault(h.chunk_id, [h, 0.0, {}])
                e[1] += w / (k + rank)
                e[2][f"rank_{name_idx}"] = rank
        return sorted((tuple(v) for v in fused.values()), key=lambda x: x[1], reverse=True)

    def rerank(self, query: str, cands: list[Hit]) -> list[tuple[Hit, float]]:
        model = self.reranker()
        pairs = [(query, f"{h.title} | {h.heading}\n{h.text}") for h in cands]
        logits = model.predict(pairs, batch_size=32, show_progress_bar=False)
        out = []
        for h, s in zip(cands, logits):
            s = float(s)
            if h.relevance == "low":
                s -= LOW_RELEVANCE_PENALTY
            if h.chunk_kind == "analysis":
                s -= ANALYSIS_PENALTY
            out.append((h, s))
        return sorted(out, key=lambda x: x[1], reverse=True)

    @staticmethod
    def diversify(hits: list, k: int, max_per_doc: int = MAX_PER_DOC_FINAL) -> list:
        per: dict[str, int] = {}
        out = []
        for item in hits:
            h = item[0] if isinstance(item, tuple) else item
            if per.get(h.doc_id, 0) >= max_per_doc:
                continue
            per[h.doc_id] = per.get(h.doc_id, 0) + 1
            out.append(item)
            if len(out) >= k:
                break
        return out

    def best_chunk_of(self, doc_id: str, query: str) -> Hit | None:
        """Most query-relevant chunk of a specific document (BM25 within the doc)."""
        from index.bm25 import build_match
        match, _, _ = build_match(query)
        if not match:
            return None
        r = self.bm25.con.execute(
            """SELECT c.*, bm25(chunks_fts, 2.0, 1.5, 1.0, 3.0) AS s FROM chunks_fts
               JOIN chunks c ON c.rowid = chunks_fts.rowid
               WHERE chunks_fts MATCH ? AND c.doc_id = ? AND c.chunk_kind != 'header'
               ORDER BY s LIMIT 1""", (match, doc_id)).fetchone()
        return self._row_to_hit(r) if r else None

    def header_of(self, doc_id: str) -> Hit | None:
        r = self.bm25.con.execute(
            "SELECT *, 0.0 AS s FROM chunks WHERE doc_id=? ORDER BY chunk_kind != 'header', rowid LIMIT 1",
            (doc_id,)).fetchone()
        return self._row_to_hit(r) if r else None

    @staticmethod
    def _row_to_hit(r) -> Hit:
        return Hit(r["chunk_id"], r["doc_id"], 0.0, r["s"], r["chunk_kind"], r["doc_type"], r["status"],
                   r["relevance"], r["publication_date"], r["title"], r["heading"], r["cfr_citation"], r["url"],
                   r["body"], *line_cite_fields(r))

    def block(self, h: Hit, role: str = "retrieved", because_of: str | None = None, **scores) -> Block:
        d = self.structure.doc(h.doc_id) or {"source": "?", "doc_type": h.doc_type, "status": h.status,
                                              "doc_id": h.doc_id, "publication_date": h.publication_date}
        heading = h.heading or ""
        if h.title and heading.startswith(h.title):  # eCFR heading paths repeat the section title
            heading = heading[len(h.title):].lstrip(" ›")
        text, cites, citation = h.text, [], h.cfr_citation
        if h.line_cites:
            text, cites = annotate_lines(h.text, h.line_cites, h.starts_mid_para)
            citation = cite_range(cites) or citation
        return Block(h.chunk_id, h.doc_id, status_label(d, citation, cites), h.title, heading, text, h.url,
                     d["status"], role, because_of, scores, cites)

    # ---------------------------------------------------------------- main
    def retrieve(self, query: str, k: int = 8, n_candidates: int = 50, method: str = "hybrid_rerank",
                 statuses: list[str] | None = None, include_superseded: bool = False,
                 expand: bool = True, expand_terms: bool = True, ecfr_channel: bool = True,
                 min_ecfr: int = MIN_ECFR_BLOCKS) -> RetrievalResult:
        t = {"start": time.time()}
        statuses = statuses or (DEFAULT_STATUSES + (["superseded", "withdrawn"] if include_superseded else []))
        filt = dict(statuses=statuses, max_per_doc=CANDIDATES_PER_DOC)
        q_exp, added = (self.rewriter or expand_query)(query) if expand_terms else (query, [])
        t["rewrite"] = time.time()

        # Rewriters with `separate = True` (the LLM rewriter) are searched as a second query and
        # fused by RRF, so the original question keeps its own ranking and a rewrite that drifts
        # cannot push out what the user asked about. The rule table is appended to the query.
        rewrite_q = " ".join(added) if added and getattr(self.rewriter, "separate", False) else None
        base_q = getattr(self.rewriter, "base", None)
        queries = [base_q(query) if base_q else query, rewrite_q] if rewrite_q else [q_exp]
        bms, ecfr_bms, vecs, ecfr_vecs = [], [], [], []
        for q in queries:
            if method != "vector":
                bms.append(self.bm25.search(q, k=n_candidates, **filt))
                if ecfr_channel:
                    ecfr_bms.append(self.bm25.search(q, k=ECFR_CHANNEL_K, sources=["ecfr"], statuses=statuses))
        t["bm25"] = time.time()
        use_vec = method != "bm25" and self.vectors
        for q in queries if use_vec else []:
            qv = self.vectors.embed_query(q)
            vecs.append(self.vectors.search(q, k=n_candidates, vector=qv, **filt))
            if ecfr_channel:
                ecfr_vecs.append(self.vectors.search(q, k=ECFR_CHANNEL_K, sources=["ecfr"], statuses=statuses,
                                                     vector=qv))
        t["vector"] = time.time()

        if len(queries) == 1 and method in ("bm25", "vector"):
            one = bms[0] if method == "bm25" else vecs[0]
            ecfr_one = (ecfr_bms or ecfr_vecs or [[]])[0]
            ranked = [(h, h.score, {}) for h in one]
            ecfr_ranked = [(h, h.score, {}) for h in ecfr_one]
        else:
            ranked = self.rrf([(l, 1.0) for l in bms + vecs])
            ecfr_ranked = self.rrf([(l, 1.0) for l in ecfr_bms + ecfr_vecs])
        t["fuse"] = time.time()

        if method == "hybrid_rerank" and self.reranker_name:
            # candidates = fused top-N plus the eCFR channel, so the current
            # regulation text is always considered by the reranker
            cand_map = {h.chunk_id: h for h, _, _ in ranked[:n_candidates]}
            for h, _, _ in ecfr_ranked:
                cand_map.setdefault(h.chunk_id, h)
            fused_score = {h.chunk_id: (s, ranks) for h, s, ranks in ranked + ecfr_ranked}
            rr = self.rerank(q_exp, list(cand_map.values()))
            cited = self.cited_ecfr(query, list(cand_map.values()))
            if cited:
                # "8 CFR 214.2(f)(5)": the cited provision itself goes first, whatever the reranker says
                pinned = [(h, s) for h, s in rr if h.chunk_id in cited][:3]
                pinned_ids = {h.chunk_id for h, _ in pinned}
                top = pinned + self.diversify([x for x in rr if x[0].chunk_id not in pinned_ids], k - len(pinned))
            else:
                top = self.diversify(rr, k)
                top = self.reserve_ecfr(top, rr, k, min_ecfr, [h.chunk_id for h, _, _ in ecfr_ranked])
            blocks = [self.block(h, rerank=round(s, 3), rrf=round(fused_score[h.chunk_id][0], 4),
                                 **fused_score[h.chunk_id][1]) for h, s in top]
        else:
            top = self.diversify(ranked, k)
            blocks = [self.block(h, score=round(s, 4), **ranks) for h, s, ranks in top]
        t["rerank"] = time.time()

        timelines = self.expand(blocks, query) if expand else []
        t["expand"] = time.time()
        keys = ["rewrite", "bm25", "vector", "fuse", "rerank", "expand"]
        prev, timings = t["start"], {}
        for kk in keys:
            timings[kk] = round((t[kk] - prev) * 1000)
            prev = t[kk]
        timings["total"] = round((t["expand"] - t["start"]) * 1000)
        res = RetrievalResult(query, method, blocks, timelines, data_as_of(), timings)
        res.expanded_terms = added
        return res

    def cited_ecfr(self, query: str, cands: list[Hit]) -> set[str]:
        """eCFR candidate chunks that contain the paragraph the query cites."""
        from index.terms import extract_terms
        secs = [t for t in extract_terms(query) if t.startswith("sec_")]
        if not secs:
            return set()
        deepest = max(secs, key=lambda t: t.count("_"))
        ids = [h.chunk_id for h in cands if h.doc_id.startswith("ecfr:")]
        if not ids:
            return set()
        rows = self.bm25.con.execute(
            f"SELECT chunk_id, terms FROM chunks WHERE chunk_id IN ({','.join('?' * len(ids))})", ids)
        return {cid for cid, terms in rows if f"at_{deepest}" in (terms or "").split()}

    @staticmethod
    def reserve_ecfr(top: list, ranked_all: list, k: int, min_ecfr: int, channel_order: list[str]) -> list:
        """Guarantee up to `min_ecfr` eCFR blocks (current regulation text) in the
        final top-k.

        Reserved slots follow the eCFR channel's own fused BM25+vector order,
        using the reranker only as a floor: the MS MARCO cross-encoder scores
        dense legal text poorly (8 CFR 214.1(l) got -3.7 for a layoff question
        while off-target 214.2(h) paragraphs got -1.8).
        """
        have = sum(h.doc_id.startswith("ecfr:") for h, _ in top)
        if have >= min_ecfr:
            return top
        chosen = {h.chunk_id for h, _ in top}
        rr = {h.chunk_id: (h, s) for h, s in ranked_all}
        extra = [rr[cid] for cid in channel_order
                 if cid in rr and cid not in chosen and rr[cid][1] >= ECFR_MIN_RERANK]
        extra = extra[: min_ecfr - have]
        if not extra:
            return top
        # drop the lowest-scoring non-eCFR blocks to make room
        keep = sorted(top, key=lambda x: x[1], reverse=True)
        non_ecfr = [x for x in keep if not x[0].doc_id.startswith("ecfr:")]
        while len(keep) + len(extra) > k and non_ecfr:
            keep.remove(non_ecfr.pop())
        return keep + extra  # reserved eCFR blocks go last; order is not a relevance claim

    def expand(self, blocks: list[Block], query: str) -> list[str]:
        """Append blocks explaining status changes; return RIN timeline lines."""
        seen_docs = {b.doc_id for b in blocks}
        seen_chunks = {b.chunk_id for b in blocks}
        extra: list[Block] = []

        def add(doc_id: str, role: str, because: str, with_best: bool = True):
            if not doc_id or doc_id in seen_docs:
                return
            for h in filter(None, [self.header_of(doc_id), self.best_chunk_of(doc_id, query) if with_best else None]):
                if h.chunk_id not in seen_chunks:
                    extra.append(self.block(h, role=role, because_of=because))
                    seen_chunks.add(h.chunk_id)
            seen_docs.add(doc_id)

        for b in list(blocks):
            d = self.structure.doc(b.doc_id)
            if not d:
                continue
            if d["status"] in ("superseded", "withdrawn") and d.get("superseded_by"):
                add(d["superseded_by"], "replaces", b.doc_id)
            if d.get("correction_of"):
                add(d["correction_of"], "corrected_original", b.doc_id, with_best=False)
            if d["source"] == "ecfr":
                for rule in self.structure.ecfr_amended_by(b.doc_id.replace("ecfr:", "")):
                    add(rule, "amends_ecfr", b.doc_id)
        blocks.extend(extra)

        timelines, done = [], set()
        for b in blocks:
            for rin in self.structure.rins(b.doc_id):
                if rin in done:
                    continue
                done.add(rin)
                tl = self.structure.timeline(rin)
                if len(tl) < 2:
                    continue  # a single document is not a timeline
                steps = "; ".join(
                    f"{x['publication_date']} {x['doc_type']} {x['doc_id']} [{x['status']}]"
                    + (f" eff. {x['effective_date']}" if x.get("effective_date") and x["doc_type"] == "Rule" else "")
                    for x in tl[-8:])
                timelines.append(f"- RIN {rin} — {tl[-1]['title'][:80]}: {steps}")
        return timelines

    def close(self):
        if self.vectors:
            self.vectors.close()


# ============================================================ CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--method", default="hybrid_rerank", choices=["bm25", "vector", "hybrid", "hybrid_rerank"])
    ap.add_argument("--include-superseded", action="store_true")
    ap.add_argument("--reranker", default=DEFAULT_RERANKER)
    ap.add_argument("--show-prompt", action="store_true", help="print the full LLM context instead of a summary")
    args = ap.parse_args()

    r = Retriever(reranker=args.reranker)
    res = r.retrieve(args.query, k=args.k, method=args.method, include_superseded=args.include_superseded)
    if args.show_prompt:
        print(res.to_prompt_context())
    else:
        print(f"{args.method}  timings(ms): {res.timings_ms}")
        print(f"expanded with: {res.expanded_terms}\n")
        for i, b in enumerate(res.blocks, 1):
            tag = "" if b.role == "retrieved" else f"  <- {b.role} {b.because_of}"
            sc = " ".join(f"{k}={v}" for k, v in b.scores.items())
            print(f"{i:2}. [{b.label}]{tag}")
            print(f"    {b.title[:85]} › {b.heading[:60]}   {sc}")
        if res.timelines:
            print("\nTimelines:")
            print("\n".join(res.timelines))
    r.close()


if __name__ == "__main__":
    main()
