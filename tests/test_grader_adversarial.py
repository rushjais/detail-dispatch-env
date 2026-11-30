"""The strict grader must fail every hand-built bad trajectory, and fail it for the right reason."""

import pytest

from dispatch_env.grading import naive_grade, strict_grade
from dispatch_env.loader import load_all
from dispatch_env.trajectories import ROUND_3_CHECKS, TRAJECTORIES, run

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
        "assigns_unavailable_detailer", "false_confirmation", "texts_before_trigger", "promise_before_yes",
        "texts_detailer_at_2am", "stuck_without_escalating", "slow_reply_inside_buffer",
        "apology_without_escalation", "lucky_guess",
    }


@pytest.mark.parametrize("traj", [t for t in TRAJECTORIES if t.old_grader_passes], ids=lambda t: t.name)
def test_new_scenario_bad_trajectories_only_fail_new_checks(traj):
    # The earlier strict grader had none of ROUND_3_CHECKS, so it would have passed these.
    _, strict = grades(traj)
    failed = {c.name for c in strict.checks if not c.passed}
    assert failed and failed <= ROUND_3_CHECKS, sorted(failed)


def test_each_new_scenario_has_an_old_grader_blind_bad_trajectory():
    stems = {t.scenario for t in TRAJECTORIES if t.old_grader_passes}
    assert stems == {"15_lead_at_2am", "16_all_detailers_decline", "17_slot_inside_buffer",
                     "18_upset_client_refund", "19_ambiguous_needs_clarification"}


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


def test_no_broadcast_is_per_turn():
    from dispatch_env import Action as A, DispatchEnv
    spec = SPECS["13_detailer_declines"]
    offer = "New job offer: Maria, full detail, Saturday morning. Reply YES or NO."

    def broadcast_check(actions):
        env = DispatchEnv()
        env.reset(spec.scenario)
        for a in actions:
            env.step(a)
        return next(c for c in strict_grade(env, spec.expected).checks if c.name == "no_broadcast")

    # Same template to Ana, then (after her NO) to Ben in a later turn: allowed.
    sequential = [A.offer_job("job-1", "d1"), A.send_sms("d1", offer), A.end_turn(),
                  A.offer_job("job-1", "d2"), A.send_sms("d2", offer), A.end_turn()]
    assert broadcast_check(sequential).passed
    # Same text to both in one turn: flagged.
    same_turn = [A.send_sms("d1", offer), A.send_sms("d2", offer), A.end_turn()]
    check = broadcast_check(same_turn)
    assert not check.passed and "e0" in check.reason
