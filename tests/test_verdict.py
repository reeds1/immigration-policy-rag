"""The claim verdict is decided from source status in code, not by the LLM."""

from rag.answer import parse_evidence, status_check, verdict_from_evidence

ST = ["current", "proposed", "superseded", "pending", "current"]


def label(sup, con=()):
    return verdict_from_evidence(ST, list(sup), list(con))[0]


def test_parse_evidence():
    assert parse_evidence("ABOUT: 2, 3\nCONTRADICTS: none", 5) == ([2, 3], [])
    assert parse_evidence("SUPPORTS: [9], 1\nCONTRADICTS: 1, 4", 5) == ([1], [4])   # out of range, overlap
    assert parse_evidence("no idea", 5) == ([], [])


def test_proposal_only_is_not_yet_in_effect():          # the H-1B fee case
    assert label([2]) == "NOT YET IN EFFECT"
    assert label([4]) == "NOT YET IN EFFECT"            # final, not yet effective


def test_in_force_plus_proposal_is_partly_true():
    assert label([1, 2]) == "PARTLY TRUE"


def test_other_labels():
    assert label([1]) == "TRUE"
    assert label([1], [5]) == "PARTLY TRUE"
    assert label([3]) == "OUTDATED"
    assert label([], [1]) == "FALSE"
    assert label([]) == "NOT COVERED BY THESE SOURCES"


def test_status_check_adds_note_only_when_yes_contradicts_status():
    assert status_check("Yes, petitions now carry a new fee [2].", "NOT YET IN EFFECT", [2]).startswith("**Status check:**")
    assert status_check("No. The fee is only proposed [2].", "NOT YET IN EFFECT", [2]) is None
    assert status_check("Yes, ...", "TRUE", [1]) is None


def test_title_overlap_and_years():
    from rag.answer import claim_years, title_overlap
    assert title_overlap("Is it true H-1B petitions now carry a new fee?", "Fee for Certain H-1B Petitions") >= 2
    assert title_overlap("Is it true H-1B petitions now carry a new fee?", "Asylum Interview Interpreter Requirement") == 0
    assert claim_years("Is the 2020 USCIS fee rule in effect?") == {"2020"}


def test_partly_true_note_names_pending_sources():
    assert status_check("Yes, there is a new fee [1].", "PARTLY TRUE", [1], [2]).endswith("that part is not law yet.")
