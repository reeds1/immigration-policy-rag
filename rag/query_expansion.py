"""Map everyday wording to the terms regulations actually use.

Users ask "I got laid off", the CFR says "cessation of the employment"; users
say "work permit", the CFR says "employment authorization document". Neither
BM25 (no shared words) nor bge-m3 (cosine 0.57 vs 0.66 for the top hits)
bridges that reliably, so a small hand-written table appends the legal terms
to the query. Deterministic and inspectable, which also makes it easy to
ablate in the evaluation (expand=False).

    expand_query("Can my wife work if I'm on H-1B?")
    -> ("Can my wife work if I'm on H-1B? spouse dependent H-4 employment authorization",
        ["spouse", ...])
"""

from __future__ import annotations

import re

# (pattern on the user's question, legal terms to add)
RULES: list[tuple[str, str]] = [
    # employment ending
    (r"\b(laid off|lay ?off|layoffs?|fired|terminated|lost? (my |his |her )?job|job loss|lose (my |his |her )?job|"
     r"unemployed|quit (my |his |her )?job|resign)\b",
     "cessation of employment grace period 60 consecutive days maintain nonimmigrant status"),
    (r"\b(leave the (country|us|u\.s\.)|depart|how long can i stay|stay in the (us|u\.s\.|country))\b",
     "period of stay admission period depart grace period"),
    # school
    (r"\b(graduat\w*|finish(ed|ing)? (my |the )?(program|degree|studies|school)|after (my )?(program|degree|studies))\b",
     "completion of studies program end date duration of status"),
    (r"\b(student visa|international students?)\b", "F-1 student nonimmigrant"),
    (r"\b(work after (graduation|school)|post-?graduation work)\b", "optional practical training OPT post-completion"),
    (r"\bstem\b", "STEM OPT extension"),
    (r"\b(transfer schools?|change schools?)\b", "school transfer SEVIS"),
    # family
    (r"\b(wife|husband|spouse|partner|married)\b", "spouse dependent"),
    (r"\b(kids?|child|children|son|daughter)\b", "child dependent minor children"),
    (r"\b(wife|husband|spouse)\b.*\bh-?1b\b|\bh-?1b\b.*\b(wife|husband|spouse)\b", "H-4 dependent spouse employment authorization"),
    # documents / benefits
    (r"\b(work permit|work card|ead)\b", "employment authorization document EAD"),
    (r"\bgreen card\b", "lawful permanent resident adjustment of status immigrant visa"),
    (r"\b(citizenship|become a citizen|naturali[sz]e)\b", "naturalization"),
    (r"\b(renew(al)?|extend|extension)\b", "extension of stay renewal"),
    (r"\b(automatic(ally)? extend\w*|auto-?extension)\b", "automatic extension"),
    (r"\b(change (my )?status|switch (my )?visa|switch to)\b", "change of nonimmigrant status"),
    (r"\b(travel|re-?enter|reentry|leave and come back)\b", "travel abroad reentry advance parole admission"),
    (r"\b(lottery|cap selection|registration)\b", "H-1B registration selection numerical limitation cap"),
    (r"\b(new )?(fees?|cost|price|pay)\b", "fee schedule filing fee"),
    # the base fee sits in 8 CFR 106.2(a)(3) under the form name, in a chunk that opens with
    # unrelated forms; without these words the reranker prefers the statutory H-1B fees in 106.2(c)
    # (amount questions only: "is it true there is a new H-1B fee" must still reach the proposed rule)
    (r"\b(how much|filing fee|cost)\b.*\bh-?1b\b|\bh-?1b\b.*\b(how much|filing fee|cost)\b",
     "Form I-129 Petition for H-1B Nonimmigrant Worker"),
    (r"\b(change (jobs?|employers?)|new employer|switch (jobs?|employers?))\b", "change of employer portability new petition"),
    (r"\b(asylum)\b", "asylum application withholding of removal"),
    (r"\b(deport\w*|removal|kicked out)\b", "removal proceedings"),
    (r"\b(overstay\w*|out of status|lose status)\b", "unlawful presence failure to maintain status"),
]
COMPILED = [(re.compile(p, re.I), terms) for p, terms in RULES]


def expand_query(query: str) -> tuple[str, list[str]]:
    """Return (expanded query, list of added term groups)."""
    added: list[str] = []
    for rx, terms in COMPILED:
        if rx.search(query) and terms not in added:
            added.append(terms)
    if not added:
        return query, []
    return query + " " + " ".join(added), added


if __name__ == "__main__":
    for q in ["Do I have to leave the country right away if I get laid off from my H-1B job?",
              "Can my wife work if I'm on H-1B?", "How long can I stay in the US after I graduate on a student visa?",
              "Is it true H-1B petitions now carry a new fee?", "8 CFR 214.2(f)(5)"]:
        print(q, "\n   +", expand_query(q)[1])
