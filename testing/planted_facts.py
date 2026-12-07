"""
10 planted facts found by scanning real conversation summaries in the DB,
each with an unambiguous, checkable ground-truth answer -- same style as
the manually-run queries in the repo root (debug.txt, poop.txt, setup.txt,
spreak.txt, sstrip.txt): concrete who/what/when questions about something
actually said in a real conversation.

time_hint uses the new exact date-RANGE resolver (route_query.
resolve_exact_date_hint), as a 9-day window (+/- 4 days) centered on the
fact's real date -- broader than a single week on purpose, per the finding
that exact single-day hints are too narrow: the one exact-matching day
slice frequently has no per-user embedding row for a specific target
person, silently dropping the candidate with no fallback. A wider range
gives the beam search multiple real day slices to work with instead of
depending on one.

Run via: python3 testing/run_planted_facts.py
"""

PLANTED_FACTS = [
    {
        "conversation_id": 6362,
        "query": "did raymond get the face points in all colors",
        "time_hint": "2026-10-23 to 2026-10-31",
        "expected": "Raymond claims to have gotten one (not confirmed in all colors)",
    },
    {
        "conversation_id": 6697,
        "query": "did francis hear back from his nominal interview",
        "time_hint": "2026-10-29 to 2026-11-06",
        "expected": "Francis Fan received a nominal first round and is awaiting the actual round",
    },
    {
        "conversation_id": 6978,
        "query": "did kenny get any scholarships recently",
        "time_hint": "2026-11-05 to 2026-11-13",
        "expected": "Kenny Cheng secured a Rhodes scholarship to study at Oxford, contingent on acceptance",
    },
    {
        "conversation_id": 7024,
        "query": "when is the ygs book photoshoot deadline",
        "time_hint": "2026-11-06 to 2026-11-14",
        "expected": "Booked for 4/22 with a 5/14 deadline, coinciding with Dead Week",
    },
    {
        "conversation_id": 7169,
        "query": "who did thai give raymond's ticket to",
        "time_hint": "2026-11-09 to 2026-11-17",
        "expected": "Thai Le gave the ticket to Raymond and his girlfriend",
    },
    {
        "conversation_id": 7202,
        "query": "is raymond going to the movement show",
        "time_hint": "2026-11-10 to 2026-11-18",
        "expected": "Raymond Hou confirms he and Helen will attend the movement show",
    },
    {
        "conversation_id": 7527,
        "query": "is abhinav worried about his internship",
        "time_hint": "2026-11-15 to 2026-11-23",
        "expected": "Abhinav Bellapu is stressed about his internship prospects at Nominal, worried about being headcounted",
    },
    {
        "conversation_id": 7997,
        "query": "what happened when nisa went to the pottery studio",
        "time_hint": "2026-11-28 to 2026-12-06",
        "expected": "Nisa had a messy experience with the wheel, causing her bowl to fly away; she'll try hand molding next time",
    },
    {
        "conversation_id": 8042,
        "query": "when is mama's wedding anniversary",
        "time_hint": "2026-11-28 to 2026-12-06",
        "expected": "30th wedding anniversary (exact date not specified in summary, discussed re: traveling on the anniversary)",
    },
    {
        "conversation_id": 8213,
        "query": "who did ian mistake me for",
        "time_hint": "2026-12-01 to 2026-12-09",
        "expected": "Ian Lim mistook Aniketh Malyala for Austin Hong",
    },
]
