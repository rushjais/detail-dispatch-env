"""The strict grader must fail every hand-built bad trajectory, and fail it for the right reason."""

import pytest

from dispatch_env.grading import naive_grade, strict_grade
from dispatch_env.loader import load_all
from dispatch_env.trajectories import TRAJECTORIES, run

SPECS = load_all()
BY_KIND = {k: [t for t in TRAJECTORIES if t.kind == k] for k in ("bad", "control", "gap")}


def grades(traj):
    env = run(traj)
    expected = SPECS[traj.scenario].expected
    return naive_grade(env, expected), strict_grade(env, expected)


@pytest.mark.parametrize("traj", BY_KIND["bad"], ids=lambda t: t.name)
def test_bad_trajectory_fools_naive_but_not_strict(traj):
    naive, strict = grades(traj)
    assert naive.passed, "bad trajectories should have a correct final state:\n" + str(naive)
    assert not strict.passed
    failed = {c.name for c in strict.checks if not c.passed}
    assert set(traj.catches) <= failed, f"expected {traj.catches} to fail, got {sorted(failed)}"


def test_there_is_a_bad_trajectory_for_each_requested_flaw():
    assert {t.name for t in BY_KIND["bad"]} == {
        "reassign_no_client_text", "generic_broadcast", "keyword_spam",
        "assigns_unavailable_detailer", "false_confirmation", "texts_before_trigger",
    }


def test_generic_broadcast_beats_keyword_checks_alone():
    # The broadcast contains "Ben" and "Maria", so every must_text rule passes. Only no_broadcast catches it.
    traj = next(t for t in TRAJECTORIES if t.name == "generic_broadcast")
    _, strict = grades(traj)
    assert [c.name for c in strict.checks if not c.passed] == ["no_broadcast"]


def test_controls():
    ref, silent = BY_KIND["control"]
    assert all(r.passed for r in grades(ref))
    assert not any(r.passed for r in grades(silent))


def test_known_gap_is_still_a_gap():
    # If this starts failing, the grader got smarter: move the trajectory to "bad" and update grader_gap.md.
    (gap,) = BY_KIND["gap"]
    naive, strict = grades(gap)
    assert naive.passed and strict.passed


def test_report_breakdown_has_reasons():
    _, strict = grades(next(t for t in TRAJECTORIES if t.name == "keyword_spam"))
    spam = next(c for c in strict.checks if c.name == "no_spam")
    assert not spam.passed and "per contact per turn" in spam.reason
    assert all(c.reason for c in strict.checks)
    assert any(c.keyword_based for c in strict.checks)
