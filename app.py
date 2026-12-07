"""Streamlit chat UI for the Immigration Policy RAG.

    streamlit run app.py

Each question goes through hybrid retrieval (rag/retrieve.py), then the LLM
writes an answer that cites the numbered sources and respects their status
(in effect / proposed / superseded). The LLM is any OpenAI-compatible server;
on the GPU VM that is Ollama (LLM_BASE_URL=http://ollama:11434/v1).
"""

from __future__ import annotations

import html
import re
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from rag.answer import Answerer
from rag.llm import LLM, LLMError
from rag.retrieve import Retriever, cite_range, data_as_of

st.set_page_config(page_title="Immigration Policy RAG", page_icon="🗽")

METHODS = {"hybrid + rerank": "hybrid_rerank", "hybrid (RRF)": "hybrid", "vector only": "vector", "BM25 only": "bm25"}
STATUS_BADGE = {
    "current": ":green-badge[in effect]",
    "proposed": ":orange-badge[proposed · not law]",
    "pending": ":blue-badge[not yet effective]",
    "pending_publication": ":blue-badge[not yet published]",
    "superseded": ":gray-badge[superseded]",
    "withdrawn": ":gray-badge[withdrawn]",
    "vacated": ":red-badge[vacated by a court]",
}
VERDICT_BADGE = {
    "TRUE": ":green-badge[TRUE]",
    "PARTLY TRUE": ":orange-badge[PARTLY TRUE]",
    "NOT YET IN EFFECT": ":orange-badge[NOT YET IN EFFECT]",
    "OUTDATED": ":gray-badge[OUTDATED]",
    "VACATED BY A COURT": ":red-badge[VACATED BY A COURT]",
    "FALSE": ":red-badge[FALSE]",
    "NOT COVERED BY THESE SOURCES": ":gray-badge[NOT COVERED BY THESE SOURCES]",
}
EXAMPLES = [
    "Is it true H-1B petitions now carry a new fee?",
    "Do I have to leave the US right away if I'm laid off from my H-1B job?",
    "Can my wife work if I'm on H-1B?",
    "How many hours per week can an F-1 student work on campus?",
]


@st.cache_resource(show_spinner="Loading indexes and models (first start takes a minute)…")
def load() -> tuple[Answerer, ThreadPoolExecutor]:
    # The retriever holds SQLite connections and GPU models that must stay on the
    # thread that created them, so all retrieval runs on one dedicated thread.
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrieval")

    def make():
        r = Retriever()
        r.reranker()  # load the cross-encoder now, not on the first question
        return Answerer(r, LLM())

    return pool.submit(make).result(), pool


CITE_RE = re.compile(r"(?<!\[)\[(\d{1,2})\](?![(\]])")


def link_citations(text: str, sources: list[dict]) -> str:
    """Make each [n] in the answer a link to the passage it cites."""
    urls = {s["n"]: s.get("passage_url") or s.get("url") for s in sources}
    return CITE_RE.sub(lambda m: f"[[{m.group(1)}]]({urls[int(m.group(1))]})" if urls.get(int(m.group(1)))
                       else m.group(0), text)


def passage_name(s: dict) -> str:
    heading = (s.get("heading") or "").split(" › ")[-1]
    return cite_range(s.get("cites") or []) or (heading[:80] + ("…" if len(heading) > 80 else "")) or "passage"


def show_sources(sources: list[dict], cited: list[int]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(cited)} cited of {len(sources)} retrieved)"):
        for s in sources:
            star = "**" if s["n"] in cited else ""
            title = f"[{s['title']}]({s['url']})" if s.get("url") else s["title"]
            badge = STATUS_BADGE.get(s["status"], f":gray-badge[{s['status']}]")
            if "CONTAINS TEXT FROM VACATED RULE" in s["label"]:
                badge = ":red-badge[text from a vacated rule]"
            extra = ("" if s["role"] == "retrieved" else " · added: older rule, for context" if s["role"] == "history"
                     else f" · added: {s['role'].replace('_', ' ')} {s['because_of']}")
            st.markdown(f"{star}[{s['n']}]{star} {title} {badge}")
            st.caption(s["label"] + extra)
            if s.get("passage_url"):
                st.markdown(f"↳ [Open the cited passage: {passage_name(s)}]({s['passage_url']})")
            if s.get("text"):
                body = html.escape(s["text"].strip()).replace("\n", "<br>")
                st.markdown(f"<details><summary>Show passage text</summary>"
                            f"<div style='font-size:0.9em;opacity:0.85;padding:0.4em 0 0.8em'>{body}</div>"
                            f"</details>", unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    method = METHODS[st.selectbox("Retrieval", list(METHODS))]
    k = st.slider("Sources per answer", 4, 12, 8)
    if st.button("Clear chat"):
        st.session_state.pop("messages", None)
    # The examples sit under the greeting while the chat is empty and here once it has started,
    # so they stay clickable.
    example = None
    if len(st.session_state.get("messages", [])) > 1:
        st.caption("Examples")
        for i, ex in enumerate(EXAMPLES):
            if st.button(ex, key=f"example-side-{i}", use_container_width=True):
                example = ex
    st.divider()
    st.caption("Sources: Federal Register (rules, proposed rules, notices, public inspection) and 8 CFR via eCFR. "
               "Court rulings and the USCIS Policy Manual are not covered.")
    "[View the source code](https://github.com/reeds1/immigration-policy-rag)"

st.title("🗽 Immigration Policy Assistant")
st.caption("Answers U.S. immigration questions for students and workers from official sources, "
           "and says whether each rule is in effect, proposed, or superseded. Not legal advice.")

answerer, pool = load()
llm_ok = answerer.llm.ready()
with st.sidebar:
    st.divider()
    st.caption(f"LLM: {answerer.llm._model or 'not reachable'} · {'🟢' if llm_ok else '🔴'}")
    asof = data_as_of()
    if asof.get("federal_register"):
        st.caption(f"Federal Register checked {asof['federal_register']}")

# ---------------------------------------------------------------- chat
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "Ask me about visas, work permits, "
                                     "status rules or recent policy changes. I'll cite the official source."}]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"], msg.get("cited", []))
        if msg.get("meta"):
            st.caption(msg["meta"])

prompt = st.chat_input("e.g. Is it true H-1B petitions now carry a new fee?") or example
if len(st.session_state.messages) == 1:
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"example-main-{i}", use_container_width=True):
            prompt = ex

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the Federal Register and 8 CFR…"):
            res = pool.submit(answerer.retrieve, prompt, method, k).result()

        final: dict = {}

        def tokens():
            for ev in answerer.answer_stream(prompt, res):
                if ev["type"] == "token":
                    yield ev["text"]
                else:
                    final.update(ev["answer"])

        box = st.empty()
        try:
            box.write_stream(tokens())
        except LLMError as e:
            st.error(f"The language model is not available: {e}")
            st.stop()
        box.markdown(link_citations(final["answer"], final["sources"]))  # cleaned version: citations repaired, stray verdict line removed
        if final.get("verdict"):
            st.markdown(f"**Verdict:** {VERDICT_BADGE.get(final['verdict'], final['verdict'])}")
            st.caption(f"Decided in code from the status of sources {final['verdict_basis']['supports']}: "
                       f"{final['verdict_basis']['reason']}.")

        show_sources(final["sources"], final["cited"])
        t = final["timings_ms"]
        meta = f"{final['model']} · retrieval {t['total'] - t['llm']} ms · generation {t['llm']} ms · {final['method']}"
        if final["invalid_citations"]:
            meta += f" · ⚠️ cites missing sources {final['invalid_citations']}"
        if final.get("expanded_terms"):
            meta += f" · searched also for: {', '.join(final['expanded_terms'][:6])}"
        st.caption(meta)

    content = link_citations(final["answer"], final["sources"])
    if final.get("verdict"):
        content += f"\n\n**Verdict:** {VERDICT_BADGE.get(final['verdict'], final['verdict'])}"
    st.session_state.messages.append({"role": "assistant", "content": content, "sources": final["sources"],
                                      "cited": final["cited"], "meta": meta})
    # Redraw from the history so the page shows the layout for a started chat. Otherwise the
    # example buttons drawn before the answer stay on screen, and a click on one is lost.
    st.rerun()
