"""Scoring must not reward doing nothing: outcomes gate hygiene, and scenario pass rate is the headline."""

import pytest

from dispatch_env.grading import GradeReport, SuiteResult, strict_grade
from dispatch_env.loader import load_all
from dispatch_env.trajectories import POLICIES, run_policy, run_reference

SPECS = load_all()
DO_NOTHING_IS_CORRECT = {"06_ambiguous_sounds_good", "09_unknown_sender"}


def suite(runner, names=SPECS):
    return SuiteResult({n: strict_grade(runner(SPECS[n]), SPECS[n].expected) for n in names})


@pytest.mark.parametrize("name", SPECS)
def test_every_scenario_names_one_to_three_real_outcome_checks(name):
    spec = SPECS[name]
    outcomes = spec.expected.get("outcomes", [])
    assert 1 <= len(outcomes) <= 3
    report = strict_grade(run_reference(spec), spec.expected)  # raises if an outcome names no check
    assert sum(c.outcome for c in report.checks) == len(outcomes)


def test_do_nothing_scores_about_zero():
    do_nothing = lambda s: run_policy(s, POLICIES["do_nothing"])
    everywhere = suite(do_nothing)
    assert {n for n, r in everywhere.reports.items() if r.passed} == DO_NOTHING_IS_CORRECT
    assert everywhere.raw_check_pass_rate > 0.7  # the old metric's bug, kept visible
    assert everywhere.check_score < 0.15

    # Where doing nothing is wrong, it earns nothing: no scenario passes and gated credit is ~0.
    wrong = suite(do_nothing, [n for n in SPECS if n not in DO_NOTHING_IS_CORRECT])
    assert wrong.scenario_pass_rate == 0
    assert wrong.check_score < 0.05


def test_reference_scores_perfectly():
    ref = suite(run_reference)
    assert ref.scenario_pass_rate == ref.check_score == 1.0


def test_hygiene_earns_no_credit_while_an_outcome_fails():
    r = GradeReport()
    r.add("assignment[job-1]", False, "unassigned")
    r.add("no_spam", True, "")
    r.checks[0].outcome = True
    assert not r.credited(r.checks[1]) and r.score == 0.0
    r.checks[0].passed = True
    assert r.score == 1.0


def test_outcomes_must_name_checks_that_ran():
    spec = SPECS["01_happy_path"]
    with pytest.raises(ValueError, match="didn't run"):
        strict_grade(run_reference(spec), {**spec.expected, "outcomes": ["assignment[job-9]"]})
