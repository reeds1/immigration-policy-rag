"""Guards on the LLM query rewrite (no LLM needed: a fake one is used)."""

from rag.llm import LLMError
from rag.query_rewrite import LLMRewriter, clean, make_rewriter, parse


class FakeLLM:
    def __init__(self, reply=None, error=False):
        self.reply, self.error, self.calls = reply, error, 0

    def chat(self, msgs, **kw):
        self.calls += 1
        if self.error:
            raise LLMError("down")
        return self.reply


def test_invented_cfr_sections_are_dropped_but_quoted_ones_kept():
    assert clean("grace period 8 CFR 214.1(l)(2) cessation", "laid off?") == "grace period cessation"
    assert "214.2(f)(5)" in clean("duration of status § 214.2(f)(5)", "what does 214.2(f)(5) say?")


def test_parse_two_lines():
    s, t = parse("SEARCH: H-1B cessation of employment grace period\nTERMS: grace period, 60 days", "q")
    assert s == "H-1B cessation of employment grace period" and t == ["grace period", "60 days"]


def test_rewrite_keeps_original_and_is_cached():
    llm = FakeLLM("SEARCH: H-1B cessation of employment\nTERMS: grace period")
    rw = LLMRewriter(llm)
    q, added = rw("被裁员了怎么办？")
    assert q.startswith("被裁员了怎么办？") and added == ["H-1B cessation of employment", "grace period"]
    rw("被裁员了怎么办？")
    assert llm.calls == 1


def test_falls_back_to_rules_when_llm_fails_or_rambles():
    q, added = LLMRewriter(FakeLLM(error=True))("Can my wife work if I'm on H-1B?")
    assert "H-4" in q                                  # rule table kicked in
    q, _ = LLMRewriter(FakeLLM("Sure! Here is an answer."))("I got laid off")
    assert "cessation of employment" in q


def test_modes():
    assert make_rewriter("none")("x") == ("x", [])
    assert not getattr(make_rewriter("rules"), "separate", False)
    assert make_rewriter("llm", FakeLLM("SEARCH: a\nTERMS: b")).separate
