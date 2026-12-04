"""LLM query rewriting: everyday (or non-English) questions -> the terms regulations use.

Replaces the hand-written table in query_expansion.py as the default. The original
question is always kept: the search query is "original + rewrite", so a rewrite that
drops or bends a detail cannot remove what the user actually said.

    rw = LLMRewriter(LLM())
    rw("我是H-1B，被裁员了需要马上离开美国吗？")
    -> ("我是H-1B，被裁员了需要马上离开美国吗？ H-1B cessation of employment grace period ...",
        ["H-1B", "cessation of employment", "grace period", ...])

Guards, because a wrong rewrite would steer retrieval:
- CFR section numbers the model adds are dropped unless the question contains them
  (an invented "§ 214.2(h)(13)" would pin the wrong eCFR paragraph);
- the model is told not to answer, judge status, or add years / amounts;
- on any LLM error the rule table (query_expansion.expand_query) is used instead.

QUERY_REWRITE=both (default: rule table on the question + LLM rewrite as a second query) | llm | rules | none.
On eval/cases.jsonl 'both' finds 8/10 expected sources vs 6/10 for 'llm' alone.  REWRITE_MODEL overrides the model.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache

from .llm import LLM, LLMError
from .query_expansion import expand_query

log = logging.getLogger(__name__)

REWRITE_SYSTEM = ("You turn questions about U.S. immigration into search queries for the Federal Register "
                  "and 8 CFR. You never answer the question.")
REWRITE_TEMPLATE = """Question: {question}

Write an English search query that uses the words U.S. immigration regulations use for this situation
(e.g. "green card holder" -> "lawful permanent resident", "change jobs" -> "change of employer
portability new petition", "stayed past my visa" -> "unlawful presence period of authorized stay").
Keep every visa class, form number, year and amount that is in the question. Do not add years, amounts
or CFR section numbers. Do not say whether a rule is proposed or in effect.

Reply with exactly two lines:
SEARCH: <one English search query, at most 25 words>
TERMS: <3 to 8 regulatory terms, comma-separated>"""

CFR_SEC_RE = re.compile(r"(?:§+\s*|\b8 CFR\s*)?\b\d{1,4}[a-z]?\.\d{1,4}[a-z]?(?:\s*\([0-9A-Za-z]{1,6}\))*")
MAX_ADDED_CHARS = 400


def clean(text: str, question: str) -> str:
    """Drop CFR citations the question does not contain; collapse whitespace."""
    def keep(m: re.Match) -> str:
        return m.group(0) if m.group(0).strip("§ ").replace("8 CFR", "").strip() in question else ""
    return " ".join(CFR_SEC_RE.sub(keep, text).split())


def parse(raw: str, question: str) -> tuple[str, list[str]]:
    search = re.search(r"SEARCH\s*:\s*(.+)", raw, re.I)
    terms = re.search(r"TERMS\s*:\s*(.+)", raw, re.I)
    s = clean(search.group(1), question) if search else ""
    t = [clean(x, question) for x in re.split(r"[,;]", terms.group(1))] if terms else []
    return s, [x for x in t if x]


class LLMRewriter:
    """Callable with the same contract as expand_query: query -> (search query, added terms).

    separate = True: the retriever searches the rewrite as its own query and fuses it with
    the original by RRF (instead of appending it), so the rewrite cannot outweigh the question.
    Prompt examples are deliberately NOT taken from eval/cases.jsonl (no test leakage).
    """

    separate = True

    def __init__(self, llm: LLM | None = None):
        model = os.environ.get("REWRITE_MODEL")
        self.llm = llm if llm is not None and not model else LLM(model=model) if model else LLM()
        self._cached = lru_cache(maxsize=512)(self._rewrite)
        self.last_error: str | None = None

    def _rewrite(self, query: str) -> tuple[str, tuple[str, ...]]:
        msgs = [{"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": REWRITE_TEMPLATE.format(question=query.strip())}]
        raw = self.llm.chat(msgs, temperature=0.0, max_tokens=120)
        search, terms = parse(raw, query)
        if not search and not terms:
            raise LLMError(f"unparseable rewrite: {raw[:200]!r}")
        added = " ".join([search] + terms)[:MAX_ADDED_CHARS]
        return f"{query} {added}", tuple([search] + terms if search else terms)

    def __call__(self, query: str) -> tuple[str, list[str]]:
        try:
            q, added = self._cached(query)
            self.last_error = None
            return q, list(added)
        except Exception as e:   # LLM down, no LLM, or odd output -> the rule table
            self.last_error = str(e)
            log.warning("query rewrite failed, using rule-based expansion: %s", e)
            return expand_query(query)


CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def is_cjk(query: str) -> bool:
    """Chinese / Japanese / Korean question: BM25, the rule table and the English reranker see nothing in it."""
    return len(CJK_RE.findall(query)) >= 2


class CombinedRewriter(LLMRewriter):
    """Rule table on the original question (query 1) + the LLM rewrite as a separate query 2.

    A Chinese/Japanese/Korean question is translated first: query 1 and the reranker query are
    built from the LLM's English rewrite (with the rule table applied to it), since the index,
    the rule table and the reranker are English. The answer is still written in the question's
    language (rag/answer.py prompt).
    """

    def _english(self, query: str) -> str | None:
        if not is_cjk(query):
            return None
        try:
            _, added = self._cached(query)
        except Exception:   # rewrite failed: fall back to the original question
            return None
        return " ".join(added) or None

    def base(self, query: str) -> str:
        return expand_query(self._english(query) or query)[0]

    def __call__(self, query: str) -> tuple[str, list[str]]:
        q_exp, added = super().__call__(query)
        english = self._english(query)
        return (expand_query(english)[0] if english else q_exp), added


def make_rewriter(mode: str | None = None, llm: LLM | None = None):
    """'llm' | 'both' | 'rules' | 'none' (default: QUERY_REWRITE env, else 'both')."""
    mode = (mode or os.environ.get("QUERY_REWRITE") or "both").lower()
    if mode == "both":
        return CombinedRewriter(llm)
    if mode == "none":
        return lambda q: (q, [])
    if mode == "rules":
        return expand_query
    return LLMRewriter(llm)
