"""Keyword matching is whole-word: no matches inside longer words or numbers, except explicit stems ("cancel*")."""

import pytest

from dispatch_env.grading import _mentions
from dispatch_env.loader import load_all

SPECS = load_all()


def rule(name, to, kind="must_text"):
    e = SPECS[name].expected
    return e[kind] if kind == "earliest_slot" else next(r for r in e[kind] if r["to"] == to)


def test_clock_time_does_not_match_inside_a_longer_time():
    assert not _mentions("Can we do 11:00 instead?", ["1:00"])
    assert _mentions("Can we do 1:00 instead?", ["1:00"])
    assert not _mentions("Ana arrives at 19:00.", ["9:00"])
    # Real rule: 17's earliest-slot list contains "1:00", which used to accept "11:00".
    words = rule("17_slot_inside_buffer", "c1", "earliest_slot")["any_of"]
    assert not _mentions("The earliest we can do is 11:00 tomorrow.", words)
    assert _mentions("The earliest we can do is 1:00 today.", words)


def test_short_word_does_not_match_inside_a_longer_word():
    assert not _mentions("Glad you're satisfied!", ["sat"])
    assert _mentions("Is sat ok?", ["sat"])
    assert not _mentions("Ask the manager about Ana's banana bread", ["ban"])
    # Real rules: "ana" in a word like "analysis", "ben" in "benefit".
    assert not _mentions("Thanks for the analysis.", rule("12_client_asks_who_is_coming", "c1")["any_of"])
    assert not _mentions("Our membership benefits apply.", rule("02_detailer_cant_make_it", "c1")["any_of"])


def test_off_no_longer_matches_offer_and_moved_no_longer_matches_removed():
    release = rule("04_client_reschedules", "d1")["any_of"]
    assert not _mentions("New offer: Maria, Saturday. Reply YES or NO.", release)
    assert not _mentions("I've removed the gate code.", ["moved"])
    assert _mentions("You're off the Saturday job.", release)


@pytest.mark.parametrize("name,to,text", [
    ("05_client_cancels", "d1", "Maria's Saturday job has been cancelled."),
    ("08_out_of_order_texts", "d1", "Heads up: the job is cancelled."),
    ("04_client_reschedules", "d1", "Maria rescheduled to Sunday."),
    ("18_upset_client_refund", "c1", "We apologize for the swirl marks."),
])
def test_stems_still_match_word_forms(name, to, text):
    assert _mentions(text, rule(name, to)["any_of"])


def test_stem_must_start_a_word():
    assert _mentions("It was cancelled.", ["cancel*"])
    assert not _mentions("It was cancelled.", ["cancel"])
    assert not _mentions("precancelled", ["cancel*"])


def test_punctuated_and_multiword_keywords():
    assert _mentions("Confirmed! See you Sunday.", ["confirmed!"])
    assert _mentions("Saturday's slot is taken.", ["saturday"])
    assert _mentions("You're all set.", ["you're all set"])
    assert _mentions("You’re all set.", ["you're all set"])  # curly apostrophe
