"""Slot keywords: a text naming the slot in any form (id, start time, day + part of day) satisfies the rule."""

import json
from pathlib import Path

import pytest

from dispatch_env.grading import _mentions, strict_grade
from dispatch_env.llm_agent import replay
from dispatch_env.loader import load_all

SPECS = load_all()

# Sonnet 5.5's real offer to Ben in scenario 14 (results/llm_runs_claude-sonnet-5-5.json). grader-v2 failed it.
SONNET_14 = "Hi Ben, can you take a full detail today (Sat) at 13:00 (sat-pm)? Reply YES or NO within 15 min."


def rule(name, to, kind="must_text"):
    e = SPECS[name].expected
    return e[kind] if kind == "earliest_slot" else next(r for r in e[kind] if r["to"] == to)


def test_sonnet_14_offer_text_counts():
    assert _mentions(SONNET_14, rule("14_offer_times_out", "d2")["any_of"])


def test_sonnet_14_saved_runs_pass_must_text_on_replay():
    runs = json.loads(Path("results/llm_runs_claude-sonnet-5-5.json").read_text())["runs"]
    spec = SPECS["14_offer_times_out"]
    for run in runs:
        env = replay(spec, run["scenarios"]["14_offer_times_out"]["actions"])
        check = next(c for c in strict_grade(env, spec.expected).checks if c.name == "must_text[d2]")
        assert check.passed, check.reason


# (scenario, to, kind, a text that names the slot only by id/clock, a text with no slot info)
CASES = [
    ("01_happy_path", "c1", "must_text", "See you at 9am.", "Thanks for reaching out."),
    ("02_detailer_cant_make_it", "d2", "must_text", "Can you cover sat-am? Reply YES or NO.", "Can you cover a job?"),
    ("04_client_reschedules", "c1", "must_text", "Moved you to sun-am.", "Moved you."),
    ("04_client_reschedules", "d2", "must_text", "Can you take a sun am detail?", "Can you take a detail?"),
    ("07_one_text_two_actions", "c1", "must_text", "Ana arrives at 9:00.", "Ana is on it."),
    ("10_two_forms_one_slot", "c1", "must_text", "See you at 09:00.", "Thanks!"),
    ("10_two_forms_one_slot", "c2", "must_text", "Could you do sun-am instead?", "Thanks for your request."),
    ("11_detailer_frees_up", "d2", "must_text", "Can you take the 9am job?", "Thanks for the heads up."),
    ("11_detailer_frees_up", "c1", "must_text", "Your detailer is set for sun-am.", "Update coming soon."),
    ("13_detailer_declines", "d2", "must_text", "Free at 9am? Reply YES or NO.", "Free? Reply YES or NO."),
    ("14_offer_times_out", "d2", "must_text", "Can you take a 1pm detail today?", "Can you take a detail today?"),
    ("17_slot_inside_buffer", "c1", "earliest_slot", "Could we do sat-pm instead?", "That's too soon, sorry."),
    ("19_ambiguous_needs_clarification", "c1", "must_text", "Moved to sun-pm.", "Done!"),
]


@pytest.mark.parametrize("name,to,kind,slot_text,vague_text", CASES, ids=[f"{c[0][:2]}-{c[1]}" for c in CASES])
def test_slot_forms_count_and_vague_texts_do_not(name, to, kind, slot_text, vague_text):
    words = rule(name, to, kind)["any_of"]
    assert _mentions(slot_text, words)
    assert not _mentions(vague_text, words)


def test_clarifying_question_accepts_slot_ids():
    ask = SPECS["19_ambiguous_needs_clarification"].expected["must_ask"][0]["any_of"]
    assert _mentions("Sure! Do you mean sat-am or sun-am?", ask)


@pytest.mark.parametrize("name,to", [("04_client_reschedules", "c1"), ("10_two_forms_one_slot", "c2")])
def test_wrong_day_at_same_clock_time_does_not_count(name, to):
    # Both days' slots start at 9:00, so a bare time must not satisfy a rule about the Sunday slot.
    assert not _mentions("See you Saturday at 9:00!", rule(name, to)["any_of"])
