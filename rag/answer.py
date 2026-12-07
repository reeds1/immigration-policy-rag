"""Answer generation: retrieval -> status-aware prompt -> LLM -> cited answer.

    from rag.answer import Answerer
    a = Answerer()
    out = a.answer("Is it true H-1B petitions now carry a new fee?")
    print(out.answer)          # text with [n] citations
    print(out.sources)         # the numbered sources the [n] refer to

The numbered blocks come from RetrievalResult.to_prompt_context(), so [n] in
the answer is exactly blocks[n-1]. Every block carries its status label
("IN EFFECT", "NOT IN FORCE (proposal)", "SUPERSEDED by ...") and the system
prompt tells the model how each label changes what it may claim.

CLI:
  python -m rag.answer "Can my wife work if I'm on H-1B?"
  python -m rag.answer "..." --method bm25 --show-prompt
  LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b python -m rag.answer "..."
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Iterator

from .llm import LLM
from .query_rewrite import make_rewriter
from .retrieve import RetrievalResult, Retriever, cite_range, kept_cites

MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", "36000"))   # ~9k tokens, fits a 16k-context model
MAX_ANSWER_TOKENS = int(os.environ.get("MAX_ANSWER_TOKENS", "1024"))

SYSTEM_PROMPT = """\
You answer questions about U.S. immigration policy for international students and foreign workers.
Today is {today}. Use ONLY the numbered SOURCES in the user message (Federal Register documents and 8 CFR text from the eCFR).

How to cite
- After each fact, put the number of the source it comes from in square brackets: <fact> [n]. Several: [n][m].
- Square brackets are ONLY for source numbers. Write FR document numbers and CFR sections as plain text.
- Cite every source you rely on, not just one.

How to treat the status label of each source
- IN EFFECT, or current regulation text: this is the law now.
- NOT IN FORCE (proposal): only proposed. Say it is not law yet and may change.
- PUBLISHED, NOT YET EFFECTIVE (effective DATE): final, but applies only from DATE.
- NOT YET OFFICIALLY PUBLISHED: on public inspection only, not yet in the Federal Register.
- SUPERSEDED or WITHDRAWN: historical only. Say what replaced it; never present it as current.
- POSSIBLY AMENDED by a newer rule: the eCFR text may be out of date; check the amending rule.
- COURT-ORDER NOTICE / COURT ORDER reported in X: a court blocked or vacated (part of) the rule; do not
  present the blocked provisions as in force.
- VACATED BY A COURT: a court set the whole rule aside; it is not law. Say so, and say the earlier rules apply.
- CONTAINS TEXT FROM VACATED RULE X: this eCFR text still shows rule X, which a court vacated. Do not state
  its periods, limits or requirements as current law; say rule X was vacated and the earlier rule applies.
- PARTLY REPLACED by X: some of its regulation text was later replaced by X; for those provisions use X
  and the current eCFR text.
If sources disagree, the most recent document that is in effect wins.

How to answer
- Read the SOURCE STATUS list first. A rule marked NOT IN FORCE is not law, even if it is the most relevant source.
- First sentence: the direct answer to the question, saying whether the rule it rests on is in effect now or
  only proposed / not yet effective. Never answer "yes" to "is it true" or "now" when the only source for it
  is NOT IN FORCE or NOT YET EFFECTIVE.
- Then 2-5 short bullet points: the rule, its conditions and exceptions, and key dates.
- Do not say the user mentioned or referred to a document. Do not use outside knowledge.
- Do not label the answer TRUE/FALSE or similar; just answer.
- If the sources do not answer the question, say so and suggest USCIS, the school's DSO, or an immigration attorney.
- Answer in the language of the question.
- Last line: "General information from official sources, not legal advice."
"""

USER_TEMPLATE = "SOURCE STATUS\n{overview}\n\nSOURCES\n\n{context}\n\nQUESTION: {question}"

VERDICTS = ["TRUE", "PARTLY TRUE", "NOT YET IN EFFECT", "OUTDATED", "VACATED BY A COURT", "FALSE",
            "NOT COVERED BY THESE SOURCES"]
# Only claim-check questions get a verdict. It is a separate, short classification call after the answer:
# asked to pick one label while writing, 7B models listed all six labels or copied them verbatim.
CLAIM_RE = re.compile(r"\b(is it (really )?(true|correct|right|accurate)|is (this|that) (true|correct|right)|true that|"
                      r"i (heard|read|saw)|heard that|rumou?r|myth|claim)\b|是真的|听说|真的吗", re.I)
# The LLM only picks evidence; the label is computed from the evidence's status in code
# (verdict_from_evidence), so a model that reads a proposal as law cannot turn it into "TRUE".
EVIDENCE_SYSTEM = ("You check which numbered sources bear on a claim about U.S. immigration rules. "
                   "Reply with exactly two lines and nothing else.")
EVIDENCE_TEMPLATE = """CLAIM (as asked by the user): {question}

SOURCES (status, title, start of text)
{sources}

1. ABOUT: which sources ARE the rule, fee or change that the claim refers to? Whatever their status:
   a proposal, an old superseded rule and a rule in effect can all be what a claim is about. If the claim names
   a year or a specific rule, pick that rule only, not other sources on the same topic.
2. CONTRADICTS: which sources say the claim is wrong (e.g. a different number, a condition the claim leaves out)?
Reply in exactly this format, with source numbers or the word none:
ABOUT: <numbers>
CONTRADICTS: <numbers>"""
EVIDENCE_SNIPPET_CHARS = 500

IN_FORCE = {"current"}
NOT_YET = {"proposed", "pending", "pending_publication"}
OUTDATED_STATUSES = {"superseded", "withdrawn"}
VACATED = {"vacated"}
VACATED_TEXT_MARK = "CONTAINS TEXT FROM VACATED RULE"


def verdict_status(b) -> str:
    """Status a block counts as for the verdict. eCFR paragraphs still showing text from a
    rule a court vacated count as vacated, not in force (the eCFR lags the court)."""
    return "vacated" if VACATED_TEXT_MARK in b.label else b.status

VERDICT_LINE_RE = re.compile(r"\A\W*(" + "|".join(VERDICTS) + r")(\W+(" + "|".join(VERDICTS) + r"))*\W*$\n*",
                             re.M)

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
BRACKET_RE = re.compile(r"\[([^\[\]\n]{3,80})\]")


HISTORY_SLOTS = 2
YEAR_RE = re.compile(r"\b(19[89]\d|20\d\d)\b")
CLAIM_STOPWORDS = set("""is it true that this the a an and or of for to in on at by with now new really correct right
    heard i my me we our you your are was were be been do does can will would should there their they them about
    rule rules""".split())


def claim_years(question: str) -> set[str]:
    return set(YEAR_RE.findall(question))


def title_overlap(question: str, title: str) -> int:
    """Content words shared by the claim and a document title ("H-1B", "petitions", "fee")."""
    def words(t):
        return {w.rstrip("s") for w in re.findall(r"[a-z0-9][a-z0-9-]+", t.lower())} - CLAIM_STOPWORDS
    return len(words(question) & words(title))
HISTORY_RE = re.compile(r"\b(?:19|20)\d\d\b|\bstill\b|\banymore\b|\bused to\b|\bprevious|\bformer|\bold (?:rule|fee|policy)|"
                        r"\boutdated\b|\breplaced\b|还有效|以前|旧的", re.I)


def is_claim_check(question: str) -> bool:
    return bool(CLAIM_RE.search(question))


def status_overview(res: RetrievalResult) -> str:
    """One line per source: number, status label, title - so the status is hard to miss."""
    return "\n".join(f"[{i}] {b.label} — {b.title[:90]}" for i, b in enumerate(res.blocks, 1))


def parse_evidence(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """'SUPPORTS: 2, 3\nCONTRADICTS: none' -> ([2, 3], []); numbers outside 1..n are dropped."""
    def nums(tag: str) -> list[int]:
        m = re.search(tag + r"\W*:?\s*([^\n]*)", text, re.I)
        found = [int(x) for x in re.findall(r"\d{1,2}", m.group(1))] if m else []
        return sorted({n for n in found if 1 <= n <= n_sources})
    sup, con = nums("(?:ABOUT|SUPPORTS?)"), nums("CONTRADICTS?")
    return sup, [n for n in con if n not in sup]


def verdict_from_evidence(statuses: list[str], supports: list[int], contradicts: list[int]) -> tuple[str, str]:
    """Label from the status of the sources the claim is about (`supports`) and those contradicting it.

    1-based source numbers. Returns (label, reason). The newest in-force rule wins, so an
    old superseded rule next to the rule in effect does not make a claim OUTDATED.
    """
    def kinds(ns):
        return {("in_force" if statuses[n - 1] in IN_FORCE else "not_yet" if statuses[n - 1] in NOT_YET
                 else "outdated" if statuses[n - 1] in OUTDATED_STATUSES
                 else "vacated" if statuses[n - 1] in VACATED else "other") for n in ns}
    s, c = kinds(supports), kinds(contradicts)
    if "in_force" in s:
        if "not_yet" in s:
            return "PARTLY TRUE", "part of it is in effect, part is only proposed or not yet effective"
        if "in_force" in c:
            return "PARTLY TRUE", "sources in effect both support and contradict it"
        return "TRUE", "supported by sources in effect"
    if "not_yet" in s:
        return "NOT YET IN EFFECT", "only proposed or not yet effective sources support it"
    if "vacated" in s:
        return "VACATED BY A COURT", "only a rule a court vacated (or eCFR text from it) supports it"
    if "outdated" in s:
        return "OUTDATED", "only superseded or withdrawn sources support it"
    if "in_force" in c:
        return "FALSE", "contradicted by sources in effect"
    return "NOT COVERED BY THESE SOURCES", "no source addresses it"


AFFIRMATIVE_RE = re.compile(r"^\W*(yes\b|true\b|correct\b|that'?s (true|right)|是的|是真的|对)", re.I)
NOT_YET_NOTE = ("**Status check:** the change asked about is only proposed or not yet effective "
                "({cites}); it is not law yet.")
OUTDATED_NOTE = "**Status check:** the rule asked about was superseded or withdrawn ({cites}); it is no longer current."
VACATED_NOTE = "**Status check:** a court vacated the rule asked about ({cites}); it is not in force."


PENDING_NOTE = "**Status check:** part of this is only proposed or not yet effective ({cites}); that part is not law yet."


def status_check(text: str, verdict: str | None, supports: list[int], pending: list[int] = ()) -> str | None:
    """A code-written correction when the answer opens with "yes" but the evidence is not (all) in force."""
    if not AFFIRMATIVE_RE.match(text):
        return None
    if verdict == "PARTLY TRUE" and pending:
        return PENDING_NOTE.format(cites="".join(f"[{n}]" for n in pending))
    note = {"NOT YET IN EFFECT": NOT_YET_NOTE, "OUTDATED": OUTDATED_NOTE, "VACATED BY A COURT": VACATED_NOTE}.get(verdict)
    if not note:
        return None
    return note.format(cites="".join(f"[{n}]" for n in supports))


@dataclass
class Answer:
    query: str
    answer: str
    sources: list[dict]
    cited: list[int]
    invalid_citations: list[int]
    verdict: str | None
    verdict_basis: dict | None
    warnings: list
    model: str
    method: str
    timings_ms: dict
    data_as_of: dict
    expanded_terms: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def group_by_document(res: RetrievalResult) -> RetrievalResult:
    """One source per Federal Register document: chunks of the same document are merged.

    The retriever returns up to 3 chunks per document, which showed up as
    duplicate sources ([1] and [2] = the same rule). eCFR chunks are kept apart
    because each one carries its own paragraph citation.
    """
    out, where = [], {}
    for b in res.blocks:
        key = (b.doc_id, b.role)
        if b.doc_id.startswith("ecfr:") or key not in where:
            where[key] = len(out)
            out.append(b)
            continue
        i = where[key]
        g = out[i]
        heading = g.heading if not b.heading or b.heading in g.heading else f"{g.heading} | {b.heading}"
        out[i] = dataclasses.replace(g, heading=heading, text=f"{g.text.rstrip()}\n[…]\n{b.text.strip()}")
    return dataclasses.replace(res, blocks=out)


SIMPLE_WORD_RE = re.compile(r"^[A-Za-z0-9]+$")


def text_fragment(text: str, min_words: int = 6, max_words: int = 10) -> str | None:
    """A '#:~:text=' fragment for the first run of plain words in a passage.

    Browsers (Chrome, Edge, Safari) scroll to and highlight that text on the page. Only
    letters/digits words are used, so the phrase needs no escaping and matches the page
    text even where punctuation or footnote marks differ.
    """
    for line in text.split("\n"):
        if "·" in line:                   # header chunks: metadata line, not page text
            continue
        run: list[str] = []
        for w in line.split():
            if SIMPLE_WORD_RE.match(w):
                run.append(w)
                if len(run) == max_words:
                    break
            elif len(run) >= min_words:
                break
            else:
                run = []
        if len(run) >= min_words:
            return "%20".join(run)
    return None


def passage_url(b) -> str | None:
    """Link to the cited passage, not just the document.

    eCFR: the paragraph anchor of the first paragraph in the chunk (#p-214.2(f)(9)(i)).
    Federal Register: a text fragment from the passage (no stable paragraph ids there).
    """
    if not b.url:
        return None
    if "ecfr.gov" in b.url:
        para = next((c for c in b.cites if "(" in c), None)
        if para:
            anchor = para.replace("8 CFR", "").strip().replace("(", "%28").replace(")", "%29")
            return f"{b.url}#p-{anchor}"
        return b.url
    frag = text_fragment(b.text)
    return f"{b.url}#:~:text={frag}" if frag else b.url


def source_dicts(res: RetrievalResult) -> list[dict]:
    return [{"n": i, "doc_id": b.doc_id, "chunk_id": b.chunk_id, "label": b.label, "status": b.status,
             "title": b.title, "heading": b.heading, "url": b.url, "passage_url": passage_url(b),
             "cites": list(b.cites), "role": b.role, "because_of": b.because_of, "text": b.text}
            for i, b in enumerate(res.blocks, 1)]


def fit_context(res: RetrievalResult, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Prompt context, with block texts trimmed evenly (longest first) if it is too long.

    Block numbering is unchanged, so [n] still maps to res.blocks[n-1].
    """
    ctx = res.to_prompt_context()
    if len(ctx) <= max_chars:
        return ctx
    lengths = [len(b.text) for b in res.blocks]
    budget = max(max_chars - (len(ctx) - sum(lengths)), 200 * len(lengths))
    # water-filling: find the per-block cap so that sum(min(len, cap)) <= budget
    cap = max(lengths)
    lo, hi = 0, cap
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in lengths) <= budget:
            lo = mid
        else:
            hi = mid - 1
    cap = lo
    blocks = [b if len(b.text) <= cap else _trim_block(b, cap) for b in res.blocks]
    return dataclasses.replace(res, blocks=blocks).to_prompt_context()


def _trim_block(b, cap: int):
    """Cut a block's text to `cap` chars; for eCFR, shrink the citation range in the label to what is left."""
    text = b.text[:cap].rsplit(" ", 1)[0] + " […]"
    label = b.label
    if b.cites and len(b.cites) > 1:
        left = kept_cites(text, b.cites)
        old, new = cite_range(b.cites), cite_range(left)
        if old and new and old != new:
            label = label.replace(old, new, 1)
    return dataclasses.replace(b, text=text, label=label)


def build_messages(question: str, res: RetrievalResult, today: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(today=today or date.today().isoformat())},
        {"role": "user", "content": USER_TEMPLATE.format(overview=status_overview(res), context=fit_context(res),
                                                         question=question.strip())},
    ]


def _cfr_key(s: str) -> str:
    """'8 CFR § 214.2(f)(11)' / '§ 214.2 (f)(11)' -> '214.2(f)(11)'"""
    return re.sub(r"\s+", "", s.replace("§", "").replace("8 CFR", "").replace("eCFR", ""))


def _source_keys(res: RetrievalResult) -> list[tuple[int, str, str]]:
    """(n, kind, key): FR sources by document number, eCFR sources by CFR paragraph."""
    keys = []
    for i, b in enumerate(res.blocks, 1):
        if b.doc_id.startswith("ecfr:"):
            m = re.match(r"eCFR 8 CFR ([^ ·]+)", b.label)
            keys.append((i, "cfr", _cfr_key(m.group(1) if m else b.doc_id[5:])))
            # every paragraph inside the block, so "[8 CFR 214.2(h)(8)(iii)(D)(3)]" maps to it too
            keys.extend((i, "cfr", _cfr_key(c)) for c in getattr(b, "cites", [])[1:])
        else:
            keys.append((i, "fr", b.doc_id))
    return keys


def _match_source(inner: str, keys: list[tuple[int, str, str]]) -> int | None:
    for n, kind, key in keys:                       # FR document number anywhere in the bracket
        if kind == "fr" and key in inner:
            return n
    if "CFR" not in inner and "§" not in inner and not re.match(r"\d+\.\d+", inner):
        return None
    cited = _cfr_parse(inner)
    if cited is None:
        return None
    sec, toks = cited
    best: tuple[int, int] | None = None   # (rank, n); lower rank wins
    for n, kind, key in keys:
        if kind != "cfr":
            continue
        k = _cfr_parse(key)
        if k is None or k[0] != sec:          # same section exactly: 214.1 never matches 214.11
            continue
        ktoks = k[1]
        if ktoks == toks:
            rank = 0                                        # exact paragraph
        elif toks[:len(ktoks)] == ktoks:
            rank = 100 - len(ktoks)                         # block holds an ancestor: deepest wins
        elif ktoks[:len(toks)] == toks:
            rank = 200 + len(ktoks)                         # block holds a sub-paragraph: shallowest wins
        else:
            continue
        if best is None or rank < best[0]:
            best = (rank, n)
    return best[1] if best else None


CFR_CITE_RE = re.compile(r"(\d{1,4}[a-z]?\.\d{1,4}[a-z]?)((?:\s*\([0-9A-Za-z]{1,6}\))*)")


def _cfr_parse(s: str) -> tuple[str, list[str]] | None:
    """'8 CFR § 214.2(h)(8)(iii)' / '214.2 (h)(8)' -> ('214.2', ['h', '8', 'iii']); first citation in s."""
    m = CFR_CITE_RE.search(s.replace("8 CFR", " "))
    return (m.group(1), re.findall(r"\(([0-9A-Za-z]{1,6})\)", m.group(2))) if m else None


def normalize_answer(text: str, question: str, res: RetrievalResult) -> str:
    """Repair two habits of small models with this prompt.

    1. "[2026-14439]" / "[8 CFR 214.2(f)(11)(i)(C)]": a citation by document or
       CFR number instead of source number -> keep the text, add "[n]".
    2. A verdict line at the top ("TRUE / FALSE / ...") -> drop it; the verdict is a separate step.
    """
    keys = _source_keys(res)

    def fix(m: re.Match) -> str:
        inner = m.group(1).strip()
        if inner.isdigit():
            return m.group(0)
        n = _match_source(inner, keys)
        return m.group(0) if n is None else f"{inner} [{n}]"

    text = BRACKET_RE.sub(fix, text)
    return VERDICT_LINE_RE.sub("", text.lstrip(), count=1)


def check_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    nums = [int(m) for m in CITATION_RE.findall(text)]
    cited = sorted({n for n in nums if 1 <= n <= n_sources})
    invalid = sorted({n for n in nums if not 1 <= n <= n_sources})
    return cited, invalid


class Answerer:
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None, rewrite: str | None = None):
        """rewrite: 'both' | 'llm' | 'rules' | 'none' query rewriting (default: QUERY_REWRITE env, else 'both')."""
        self.retriever = retriever or Retriever()
        self.llm = llm or LLM()
        if rewrite is not None or self.retriever.rewriter is None:
            self.retriever.rewriter = make_rewriter(rewrite, self.llm if hasattr(self.llm, "chat") else None)

    def retrieve(self, question: str, method: str = "hybrid_rerank", k: int = 8,
                 history: bool | None = None) -> RetrievalResult:
        """Claim checks and questions about past rules get a small history channel.

        The main retrieval stays current-only (superseded docs in the main pool crowded out
        current ones, e.g. old fee proposals pushed out the 2026 H-1B fee proposal). The
        history channel adds up to HISTORY_SLOTS superseded/withdrawn *final rules*, so an
        OUTDATED verdict is possible. Their labels say they are not current.
        """
        res = self.retriever.retrieve(question, k=k, method=method)
        if history is None:
            history = is_claim_check(question) or bool(HISTORY_RE.search(question))
        if history:
            have = {b.doc_id for b in res.blocks}
            old = self.retriever.retrieve(question, k=HISTORY_SLOTS * 5, method=method,
                                          statuses=["superseded", "withdrawn"], expand=False, ecfr_channel=False)
            extra = [dataclasses.replace(b, role="history") for b in old.blocks
                     if b.doc_id not in have and not b.doc_id.startswith("ecfr:")
                     and self._doc(b.doc_id).get("doc_type") == "Rule"]
            extra = list({b.doc_id: b for b in extra}.values())
            years = claim_years(question)   # "the 2020 fee rule" -> rules published in 2020 first
            extra.sort(key=lambda b: (self._doc(b.doc_id).get("publication_date") or "")[:4] not in years)
            extra = extra[:HISTORY_SLOTS]
            res = dataclasses.replace(res, blocks=res.blocks + extra)
        return group_by_document(res)

    def _doc(self, doc_id: str) -> dict:
        return self.retriever.structure.doc(doc_id) or {}

    def verdict(self, question: str, res: RetrievalResult) -> tuple[str | None, dict | None]:
        """Claim-check questions only: a short LLM call picks the evidence, code picks the label.

        The generated answer is deliberately not shown to this call, so a wrong first
        sentence in the answer cannot carry over into the verdict.
        """
        if not is_claim_check(question):
            return None, None
        sources = "\n\n".join(f"[{i}] {b.label} — {b.title[:90]}\n{b.text[:EVIDENCE_SNIPPET_CHARS].strip()}"
                               for i, b in enumerate(res.blocks, 1))
        msgs = [{"role": "system", "content": EVIDENCE_SYSTEM},
                {"role": "user", "content": EVIDENCE_TEMPLATE.format(question=question.strip(), sources=sources)}]
        raw = self.llm.chat(msgs, temperature=0.0, max_tokens=40)
        supports, contradicts = parse_evidence(raw, len(res.blocks))
        picked = list(supports)
        # A claim that names a year is about that year's rule, not every source on the topic.
        years = claim_years(question)
        if years:
            same_year = [n for n in supports if (self._doc(res.blocks[n - 1].doc_id).get("publication_date") or "")[:4] in years
                         and not res.blocks[n - 1].doc_id.startswith("ecfr:")]
            if not same_year:   # the LLM missed it: that year's source whose title matches the claim
                same_year = [n for n, b in enumerate(res.blocks, 1)
                             if not b.doc_id.startswith("ecfr:")
                             and (self._doc(b.doc_id).get("publication_date") or "")[:4] in years
                             and title_overlap(question, b.title) >= 2]
            supports = same_year or supports
        statuses = [verdict_status(b) for b in res.blocks]
        label, reason = verdict_from_evidence(statuses, supports, contradicts)
        # A proposal whose title matches the claim is a pending change the claim may mean ("a new fee").
        pending = [n for n, b in enumerate(res.blocks, 1)
                   if b.status in NOT_YET and n not in supports and title_overlap(question, b.title) >= 2]
        if label == "TRUE" and pending:
            label = "PARTLY TRUE"
            reason += f"; a further change is only proposed or not yet effective: {pending}"
        return label, {"supports": supports, "picked_by_llm": picked, "contradicts": contradicts,
                       "pending": pending, "reason": reason, "raw": raw.strip()}

    def _finish(self, question: str, res: RetrievalResult, text: str, t0: float) -> Answer:
        text = normalize_answer(text, question, res).strip()
        verdict, basis = self.verdict(question, res)
        warnings = []
        note = status_check(text, verdict, basis["supports"] if basis else [], basis["pending"] if basis else [])
        if note:
            text = f"{note}\n\n{text}"
            warnings.append(f"answer opened with yes but the verdict is {verdict}; status note added")
        cited, invalid = check_citations(text, len(res.blocks))
        timings = dict(res.timings_ms)
        timings["llm"] = round((time.time() - t0) * 1000)
        timings["total"] = res.timings_ms.get("total", 0) + timings["llm"]
        return Answer(question, text, source_dicts(res), cited, invalid, verdict, basis, warnings, self.llm.model,
                      res.method,
                      timings, res.data_as_of, res.expanded_terms)

    def answer(self, question: str, method: str = "hybrid_rerank", k: int = 8,
               res: RetrievalResult | None = None) -> Answer:
        res = res or self.retrieve(question, method, k)
        t0 = time.time()
        text = self.llm.chat(build_messages(question, res), max_tokens=MAX_ANSWER_TOKENS)
        return self._finish(question, res, text, t0)

    def answer_stream(self, question: str, res: RetrievalResult) -> Iterator[dict]:
        """Events: {"type": "token", "text": ...}* then {"type": "done", "answer": Answer-dict}."""
        t0 = time.time()
        parts = []
        for delta in self.llm.stream(build_messages(question, res), max_tokens=MAX_ANSWER_TOKENS):
            parts.append(delta)
            yield {"type": "token", "text": delta}
        out = self._finish(question, res, "".join(parts), t0)
        yield {"type": "done", "answer": out.to_dict()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--method", default="hybrid_rerank", choices=["bm25", "vector", "hybrid", "hybrid_rerank"])
    ap.add_argument("--show-prompt", action="store_true", help="print the messages sent to the LLM")
    ap.add_argument("--rewrite", choices=["llm", "both", "rules", "none"], help="query rewriting (default: QUERY_REWRITE or both)")
    args = ap.parse_args()

    a = Answerer(Retriever(load_vectors=args.method != "bm25"), rewrite=args.rewrite)
    res = a.retrieve(args.question, args.method, args.k)
    if args.show_prompt:
        for m in build_messages(args.question, res):
            print(f"===== {m['role']} =====\n{m['content']}\n")
    for ev in a.answer_stream(args.question, res):
        if ev["type"] == "token":
            sys.stdout.write(ev["text"])
            sys.stdout.flush()
        else:
            out = ev["answer"]
    if out["verdict"]:
        b = out["verdict_basis"]
        print(f"\n\nVERDICT: {out['verdict']}  ({b['reason']}; supports {b['supports']}, contradicts {b['contradicts']})")
    for w in out["warnings"]:
        print(f"WARNING: {w}")
    print("\n\nSources:")
    for s in out["sources"]:
        mark = "*" if s["n"] in out["cited"] else " "
        print(f" {mark}[{s['n']}] {s['label']}\n      {s['title'][:90]}  {s['url'] or ''}")
    if out["invalid_citations"]:
        print(f"WARNING: answer cites sources that do not exist: {out['invalid_citations']}")
    print(f"\nmodel={out['model']}  timings(ms)={out['timings_ms']}")
    a.retriever.close()


if __name__ == "__main__":
    main()
