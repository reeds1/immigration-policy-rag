"""Rules a court vacated (status_overrides.csv, status=vacated) and the eCFR text they left behind."""

import csv
from types import SimpleNamespace

import rag.retrieve as R
from rag.answer import status_check, verdict_from_evidence, verdict_status


def write_overrides(tmp_path):
    p = tmp_path / "overrides.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "status", "superseded_by", "took_effect", "reason", "source",
                                          "decided_on", "cfr_paragraphs"])
        w.writeheader()
        w.writerow({"doc_id": "2026-14439", "status": "vacated", "took_effect": "no", "reason": "r", "source": "s",
                    "decided_on": "2026-11-16", "cfr_paragraphs": "214.2(f)(5) 214.2(j) 274a.12(c)(3)(iii)"})
        w.writerow({"doc_id": "2020-16389", "status": "superseded", "superseded_by": "2024-01427", "took_effect": "no",
                    "reason": "r", "source": "s", "decided_on": "", "cfr_paragraphs": ""})
    return p


def use_overrides(monkeypatch, tmp_path):
    p = write_overrides(tmp_path)
    load = R.vacated_rules.__wrapped__
    monkeypatch.setattr(R, "vacated_rules", lambda path=p: load(path))


def test_only_vacated_rows_are_loaded(monkeypatch, tmp_path):
    use_overrides(monkeypatch, tmp_path)
    assert list(R.vacated_rules()) == ["2026-14439"]


def test_amended_paragraphs_match_by_structure_not_string(monkeypatch, tmp_path):
    use_overrides(monkeypatch, tmp_path)
    assert R.vacated_text_in(["8 CFR 214.2(f)(5)(i)"]) == ["2026-14439"]
    assert R.vacated_text_in(["8 CFR 214.2(j)(1)(ii)"]) == ["2026-14439"]
    assert R.vacated_text_in(["8 CFR 274a.12(c)(3)(iii)(C)"]) == ["2026-14439"]
    assert R.vacated_text_in(["8 CFR 214.2(f)(9)(i)"]) == []       # F-1 on-campus work: not amended
    assert R.vacated_text_in(["8 CFR 214.2(h)(13)(i)"]) == []      # H-1B: not amended
    assert R.vacated_text_in(["8 CFR 214.21(f)(5)"]) == []         # another section
    assert R.vacated_text_in(["8 CFR 214.2"]) == []                # section-level citation: no warning


def test_labels(monkeypatch, tmp_path):
    use_overrides(monkeypatch, tmp_path)
    rule = R.status_label({"source": "federal_register", "doc_id": "2026-14439", "status": "vacated",
                           "doc_type": "Rule", "publication_date": "2026-07-17"})
    assert "VACATED BY A COURT on 2026-11-16 (NOT IN FORCE, never took effect)" in rule
    ecfr = R.status_label({"source": "ecfr", "doc_id": "ecfr:214.2"}, "8 CFR 214.2(f)(5)(i) to (v)",
                          ["8 CFR 214.2(f)(5)(i)", "8 CFR 214.2(f)(5)(v)"])
    assert "CONTAINS TEXT FROM VACATED RULE 2026-14439" in ecfr
    plain = R.status_label({"source": "ecfr", "doc_id": "ecfr:214.2"}, "8 CFR 214.2(h)(13)(i)", ["8 CFR 214.2(h)(13)(i)"])
    assert "VACATED" not in plain
    # without line citations the label's first citation is used
    assert "VACATED" in R.status_label({"source": "ecfr", "doc_id": "ecfr:214.2"}, "8 CFR 214.2(f)(5)(ii) to (iii)")


def test_vacated_is_in_the_main_pool():
    assert "vacated" in R.DEFAULT_STATUSES


def test_verdict():
    st = ["current", "vacated", "superseded"]
    assert verdict_from_evidence(st, [2], [])[0] == "VACATED BY A COURT"
    assert verdict_from_evidence(st, [1, 2], [])[0] == "TRUE"          # a rule in effect wins
    assert verdict_from_evidence(st, [2, 3], [])[0] == "VACATED BY A COURT"
    assert status_check("Yes, F-1 students are no longer admitted for D/S [2].", "VACATED BY A COURT", [2]) \
        .startswith("**Status check:** a court vacated")


def test_ecfr_text_from_vacated_rule_counts_as_vacated():
    flagged = SimpleNamespace(status="current", label="eCFR 8 CFR 214.2(f)(5)(i) · current regulation text · "
                                                       "CONTAINS TEXT FROM VACATED RULE 2026-14439 (...)")
    plain = SimpleNamespace(status="current", label="eCFR 8 CFR 214.2(f)(9)(i) · current regulation text")
    assert verdict_status(flagged) == "vacated"
    assert verdict_status(plain) == "current"


def test_repo_overrides_row_parses():
    v = R.vacated_rules.__wrapped__(R.OVERRIDES_CSV)["2026-14439"]
    assert v["decided_on"] == "2026-11-16" and v["took_effect"] == "no"
    assert ("8 CFR 214.2", ["f", "5"]) in v["paragraphs"]
