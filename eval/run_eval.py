"""Regression cases for status-aware answers (eval/cases.jsonl).

Per case:
  expect_status          {doc_id: status}: if the doc is among the sources, it must carry this status
  expect_docs            doc_ids that must be among the sources (retrieval recall)
  expect_text            strings that must appear in the prompt context (e.g. "$780")
  verdict_in             allowed verdicts (claim questions; needs --llm)
  answer_must_not_start  forbidden first words of the answer (needs --llm)
  split                  dev (cases we tuned on) | test (held out: report, do not tune on them)
  category               current_rule | fee | claim | chinese | citation

A case with no check that applies (e.g. a verdict-only case without --llm) is counted as skipped.

    python -m eval.run_eval                # retrieval + status only (no LLM)
    python -m eval.run_eval --llm          # also generate answers and check verdicts
    python -m eval.run_eval --rewrite rules   # query rewriting: both (default) | llm | rules | none
    python -m eval.run_eval --split test      # dev | test | all (default)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

CASES = Path(__file__).with_name("cases.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--only", help="run one case id")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--rewrite", choices=["llm", "both", "rules", "none"], default=None,
                    help="default: QUERY_REWRITE env, else both")
    args = ap.parse_args()

    from rag.answer import Answerer
    from rag.retrieve import Retriever
    retriever = Retriever()
    llm = None
    if args.llm:
        from rag.llm import LLM
        llm = LLM()
    a = Answerer(retriever, llm or object(), rewrite=args.rewrite)
    from rag.answer import fit_context

    cases = [json.loads(l) for l in CASES.open(encoding="utf-8") if l.strip()]
    tally = defaultdict(lambda: [0, 0, 0])   # (split|category) -> [ok, fail, skipped]
    failed = 0
    for c in cases:
        if args.only and c["id"] != args.only:
            continue
        if args.split != "all" and c.get("split", "dev") != args.split:
            continue
        checks = [k for k in ("expect_status", "expect_docs", "expect_text") if c.get(k)]
        if llm:
            checks += [k for k in ("verdict_in", "answer_must_not_start") if c.get(k)]
        if not checks:
            print(f"skip  {c['id']:<26} (verdict-only case, needs --llm)")
            for key in (c.get("split", "dev"), c.get("category", "-")):
                tally[key][2] += 1
            continue
        res = a.retrieve(c["question"])
        got = {b.doc_id: b.status for b in res.blocks}
        problems = [f"{d} is {got[d]}, expected {s}" for d, s in c.get("expect_status", {}).items()
                    if d in got and got[d] != s]
        missing = [d for d in c.get("expect_status", {}) if d not in got]
        ctx = fit_context(res)
        problems += [f"expected doc {d} not retrieved" for d in c.get("expect_docs", []) if d not in got]
        problems += [f"expected text {t!r} not in sources" for t in c.get("expect_text", []) if t not in ctx]
        if llm:
            out = a.answer(c["question"], res=res)
            if c.get("verdict_in") and out.verdict not in c["verdict_in"]:
                problems.append(f"verdict {out.verdict}, expected one of {c['verdict_in']}")
            body = out.answer
            if body.startswith("**Status check:**"):
                body = body.split("\n\n", 1)[-1]
            first = body.strip().split()[0].strip(",.!").lower() if body.strip() else ""
            if first in c.get("answer_must_not_start", []):
                if out.warnings:   # the code-written status note corrected it: pass, but report it
                    print(f"        note: model opened with '{first}', status check corrected it")
                else:
                    problems.append(f"answer starts with '{first}' and no status note was added")
        failed += bool(problems)
        for key in (c.get("split", "dev"), c.get("category", "-")):
            tally[key][1 if problems else 0] += 1
        print(f"{'FAIL' if problems else 'ok  '}  {c['id']:<26} sources={len(res.blocks)} "
              f"rewrite={res.timings_ms.get('rewrite', 0)}ms"
              + (f"  not retrieved: {missing}" if missing else ""))
        for p in problems:
            print(f"        - {p}")
    retriever.close()
    print("\n          ok  fail  skip")
    for key in sorted(tally, key=lambda k: (k not in ("dev", "test"), k)):
        ok, fail, skip = tally[key]
        print(f"  {key:<14}{ok:>3} {fail:>5} {skip:>5}")
    print(f"\n{failed} failing case(s)")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
