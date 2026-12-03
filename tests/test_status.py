"""Status rules across rulemakings: CFR-text replacement and manual overrides."""

from pathlib import Path

from process.build_structure import REPLACE_PATTERNS, assign_statuses


def replaced(text: str) -> set:
    return {(k, m.group(1)) for k, rx in REPLACE_PATTERNS for m in rx.finditer(text)}


def test_replace_patterns():
    assert replaced("7. Part 106 is revised and republished to read as follows:") == {("part", "106")}
    assert replaced("6. Section 212.6 is revised to read as follows:") == {("section", "212.6")}
    assert replaced("2. Revise § 3.43 to read as follows:") == {("section", "3.43")}
    assert replaced("Remove and reserve § 214.15.") == {("section", "214.15")}


def test_partial_and_authority_changes_are_not_replacements():
    assert replaced("1. The authority citation for part 214 is revised to read as follows:") == set()
    assert replaced("4. Section 208.1(a) is revised to read as follows:") == set()
    assert replaced("Section 214.2 is amended by revising paragraph (h)(19).") == set()


def rule(num, pub, rin, eff=None):
    return {"document_number": num, "type": "Rule", "action": "Final rule.", "publication_date": pub,
            "effective_on": eff or pub, "regulation_id_numbers": [rin]}


DOCS = {"A": rule("A", "2020-08-03", "RIN-1"), "B": rule("B", "2024-01-31", "RIN-2"),
        "C": rule("C", "2021-01-01", "RIN-3")}
RINS = {k: v["regulation_id_numbers"] for k, v in DOCS.items()}


def statuses(footprints, replaces, overrides=None):
    return assign_statuses(DOCS, RINS, "2026-12-01", footprints, replaces, overrides=overrides)


def test_whole_part_replacement_supersedes_across_rins():
    st = statuses({"A": {("section", "106.2"), ("part", "106")}, "B": {("part", "106")}},
                  {"B": {("part", "106")}})
    assert st["A"]["status"] == "superseded" and st["A"]["superseded_by"] == "B"
    assert st["B"]["status"] == "current"


def test_partial_replacement_keeps_rule_in_effect_with_note():
    st = statuses({"A": {("section", "106.2"), ("section", "214.2")}}, {"B": {("part", "106")}})
    assert st["A"]["status"] == "current"
    assert "were later replaced by B" in st["A"]["status_reason"]


def test_never_effective_rule_replaces_nothing(tmp_path: Path):
    csv = tmp_path / "o.csv"
    csv.write_text("doc_id,status,superseded_by,took_effect,reason,source\n"
                   "C,superseded,B,no,Enjoined.,test\n")
    st = statuses({"A": {("section", "106.2")}}, {"C": {("section", "106.2")}}, overrides=csv)
    assert st["A"]["status"] == "current"                  # C never took effect
    assert st["C"]["status"] == "superseded" and "manual status" in st["C"]["status_reason"]


def test_court_notice_is_not_a_rule_change():
    docs = {"A": rule("A", "2020-08-03", "RIN-1"),
            "N": {**rule("N", "2021-01-29", "RIN-1"), "action": "Notification of preliminary injunction."}}
    st = assign_statuses(docs, {k: v["regulation_id_numbers"] for k, v in docs.items()}, "2026-12-01",
                         {}, {}, overrides=None)
    assert st["N"]["status_reason"].startswith("Court-order notice")
    assert "Court-order notice N" in st["A"]["status_reason"] and st["A"]["status"] == "current"
