"""Run the eval cases with several LLMs on the same retrieved sources and compare.

Retrieval runs once per case, so the models see identical sources. Per model and case:
verdict, whether it is allowed, the verdict the LLM's own evidence pick would give without
the code rules (year rule, pending-proposal rule), whether a status note had to be added,
the first sentence of the answer, and generation time.

    python -m eval.compare_models qwen2.5:7b gemma3:12b
    python -m eval.compare_models qwen2.5:7b gemma3:12b --json eval/results.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .run_eval import CASES


def first_sentence(text: str) -> str:
    body = text.split("\n\n", 1)[-1] if text.startswith("**Status check:**") else text
    return re.split(r"(?<=[.!?。])\s", body.strip(), maxsplit=1)[0][:110]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--json", help="write all results to this file")
    args = ap.parse_args()

    from rag.answer import Answerer, verdict_from_evidence, verdict_status
    from rag.llm import LLM
    from rag.retrieve import Retriever

    retriever = Retriever()
    cases = [json.loads(l) for l in CASES.open(encoding="utf-8") if l.strip()]
    retrieved = {c["id"]: Answerer(retriever, object()).retrieve(c["question"]) for c in cases}

    rows = []
    for model in args.models:
        a = Answerer(retriever, LLM(model=model))
        for c in cases:
            res = retrieved[c["id"]]
            t0 = time.time()
            out = a.answer(c["question"], res=res)
            secs = time.time() - t0
            b = out.verdict_basis or {}
            raw_verdict = (verdict_from_evidence([verdict_status(x) for x in res.blocks], b.get("picked_by_llm", []),
                                                 b.get("contradicts", []))[0] if b else None)
            allowed = c.get("verdict_in")
            rows.append({
                "model": model, "case": c["id"], "verdict": out.verdict,
                "ok": (out.verdict in allowed) if allowed else None,
                "llm_only_verdict": raw_verdict,
                "llm_only_ok": (raw_verdict in allowed) if allowed else None,
                "picked": b.get("picked_by_llm"), "status_note": bool(out.warnings),
                "cited": out.cited, "invalid": out.invalid_citations,
                "first": first_sentence(out.answer), "secs": round(secs, 1), "answer": out.answer,
            })
            r = rows[-1]
            print(f"{model:<12} {c['id']:<18} verdict={str(r['verdict']):<18} ok={str(r['ok']):<5} "
                  f"llm-only={str(r['llm_only_verdict']):<18} note={'Y' if r['status_note'] else '-'} "
                  f"cited={r['cited']} {r['secs']}s\n{'':<31}» {r['first']}", flush=True)

    print("\nsummary")
    for model in args.models:
        rs = [r for r in rows if r["model"] == model]
        claim = [r for r in rs if r["ok"] is not None]
        print(f"  {model:<12} verdict ok {sum(r['ok'] for r in claim)}/{len(claim)} · "
              f"without code rules {sum(bool(r['llm_only_ok']) for r in claim)}/{len(claim)} · "
              f"status notes {sum(r['status_note'] for r in rs)} · "
              f"invalid citations {sum(bool(r['invalid']) for r in rs)} · "
              f"mean {sum(r['secs'] for r in rs) / len(rs):.0f}s/answer")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    retriever.close()


if __name__ == "__main__":
    main()
