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
from .retrieve import RetrievalResult, Retriever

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
If sources disagree, the most recent document that is in effect wins.

How to answer
- Read the SOURCE STATUS list first. A rule marked NOT IN FORCE is not law, even if it is the most relevant source.
- First sentence: the direct answer to the question.
- Then 2-5 short bullet points: the rule, its conditions and exceptions, and key dates.
- Do not say the user mentioned or referred to a document. Do not use outside knowledge.
- Do not label the answer TRUE/FALSE or similar; just answer.
- If the sources do not answer the question, say so and suggest USCIS, the school's DSO, or an immigration attorney.
- Answer in the language of the question.
- Last line: "General information from official sources, not legal advice."
"""

USER_TEMPLATE = "SOURCE STATUS\n{overview}\n\nSOURCES\n\n{context}\n\nQUESTION: {question}"

VERDICTS = ["TRUE", "PARTLY TRUE", "NOT YET IN EFFECT", "OUTDATED", "FALSE", "NOT COVERED BY THESE SOURCES"]
# Only claim-check questions get a verdict. It is a separate, short classification call after the answer:
# asked to pick one label while writing, 7B models listed all six labels or copied them verbatim.
CLAIM_RE = re.compile(r"\b(is it (really )?(true|correct|right|accurate)|is (this|that) (true|correct|right)|true that|"
                      r"i (heard|read|saw)|heard that|rumou?r|myth|claim)\b|是真的|听说|真的吗", re.I)
VERDICT_SYSTEM = "You classify a claim about U.S. immigration rules. Reply with one label from the list and nothing else."
VERDICT_TEMPLATE = """CLAIM (as asked by the user): {question}

SOURCE STATUS
{overview}

ANSWER WRITTEN FROM THESE SOURCES
{answer}

Labels
TRUE - correct under rules that are in effect now
PARTLY TRUE - correct only in part or only with conditions
NOT YET IN EFFECT - the change is only proposed (NOT IN FORCE), or final but its effective date is in the future
OUTDATED - it used to be true but was changed, superseded or withdrawn
FALSE - the sources contradict it
NOT COVERED BY THESE SOURCES - the sources do not address it

Label:"""
VERDICT_LINE_RE = re.compile(r"\A\W*(" + "|".join(VERDICTS) + r")(\W+(" + "|".join(VERDICTS) + r"))*\W*$\n*",
                             re.M)

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
BRACKET_RE = re.compile(r"\[([^\[\]\n]{3,80})\]")


def is_claim_check(question: str) -> bool:
    return bool(CLAIM_RE.search(question))


def status_overview(res: RetrievalResult) -> str:
    """One line per source: number, status label, title - so the status is hard to miss."""
    return "\n".join(f"[{i}] {b.label} — {b.title[:90]}" for i, b in enumerate(res.blocks, 1))


def parse_verdict(text: str) -> str | None:
    t = text.upper()
    for v in sorted(VERDICTS, key=len, reverse=True):   # "PARTLY TRUE" before "TRUE"
        if v in t or (v.startswith("NOT COVERED") and "NOT COVERED" in t):
            return v
    return None


@dataclass
class Answer:
    query: str
    answer: str
    sources: list[dict]
    cited: list[int]
    invalid_citations: list[int]
    verdict: str | None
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


def source_dicts(res: RetrievalResult) -> list[dict]:
    return [{"n": i, "doc_id": b.doc_id, "chunk_id": b.chunk_id, "label": b.label, "status": b.status,
             "title": b.title, "heading": b.heading, "url": b.url, "role": b.role, "because_of": b.because_of,
             "text": b.text}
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
    blocks = [b if len(b.text) <= cap else dataclasses.replace(b, text=b.text[:cap].rsplit(" ", 1)[0] + " […]")
              for b in res.blocks]
    return dataclasses.replace(res, blocks=blocks).to_prompt_context()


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
        else:
            keys.append((i, "fr", b.doc_id))
    return keys


def _match_source(inner: str, keys: list[tuple[int, str, str]]) -> int | None:
    for n, kind, key in keys:                       # FR document number anywhere in the bracket
        if kind == "fr" and key in inner:
            return n
    if "CFR" not in inner and "§" not in inner and not re.match(r"\d+\.\d+", inner):
        return None
    c = _cfr_key(inner)
    exact = [n for n, kind, key in keys if kind == "cfr" and key == c]
    nested = [n for n, kind, key in keys if kind == "cfr" and (c.startswith(key) or key.startswith(c))]
    return (exact or nested or [None])[0]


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
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or LLM()

    def retrieve(self, question: str, method: str = "hybrid_rerank", k: int = 8) -> RetrievalResult:
        return group_by_document(self.retriever.retrieve(question, k=k, method=method))

    def verdict(self, question: str, res: RetrievalResult, answer_text: str) -> str | None:
        """Second, short LLM call for claim-check questions: one label, or None."""
        if not is_claim_check(question):
            return None
        msgs = [{"role": "system", "content": VERDICT_SYSTEM},
                {"role": "user", "content": VERDICT_TEMPLATE.format(question=question.strip(),
                                                                    overview=status_overview(res),
                                                                    answer=answer_text[:4000])}]
        return parse_verdict(self.llm.chat(msgs, temperature=0.0, max_tokens=12))

    def _finish(self, question: str, res: RetrievalResult, text: str, t0: float) -> Answer:
        text = normalize_answer(text, question, res).strip()
        cited, invalid = check_citations(text, len(res.blocks))
        verdict = self.verdict(question, res, text)
        timings = dict(res.timings_ms)
        timings["llm"] = round((time.time() - t0) * 1000)
        timings["total"] = res.timings_ms.get("total", 0) + timings["llm"]
        return Answer(question, text, source_dicts(res), cited, invalid, verdict, self.llm.model, res.method,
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
    args = ap.parse_args()

    a = Answerer(Retriever(load_vectors=args.method != "bm25"))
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
        print(f"\n\nVERDICT: {out['verdict']}")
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
