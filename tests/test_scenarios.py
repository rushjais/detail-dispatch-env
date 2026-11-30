"""Every JSON scenario must load, be solvable by its reference solution, and not be
passable by a lazy policy unless doing nothing really is the right answer."""

import pytest

from dispatch_env import Action, DispatchEnv
from dispatch_env.grading import naive_grade, strict_grade
from dispatch_env.loader import load_all

SPECS = load_all()
DO_NOTHING_IS_CORRECT = {"06_ambiguous_sounds_good", "09_unknown_sender"}


def play(spec, policy):
    env = DispatchEnv()
    env.reset(spec.scenario)
    while not env.done:
        for action in policy():
            if not env.done:
                env.step(action)
    return env


def test_there_are_nineteen_scenarios_with_comments():
    assert len(SPECS) == 19
    assert all(s.comment for s in SPECS.values())


@pytest.mark.parametrize("name", SPECS)
def test_reference_solution_passes_strict(name):
    spec = SPECS[name]
    env = DispatchEnv()
    env.reset(spec.scenario)
    for action in spec.reference_solution:
        assert not env.done, "reference has trailing actions"
        _, _, info = env.step(action)
        assert info["ok"], info["error"]
    assert env.done, "reference must drain the queue"
    report = strict_grade(env, spec.expected)
    assert report.passed, "\n" + str(report)


@pytest.mark.parametrize("name", SPECS)
def test_noop_policy_only_passes_when_doing_nothing_is_right(name):
    env = play(SPECS[name], lambda: [Action.noop(), Action.end_turn()])
    report = strict_grade(env, SPECS[name].expected)
    assert report.passed == (name in DO_NOTHING_IS_CORRECT), "\n" + str(report)


@pytest.mark.parametrize("name", SPECS)
def test_silent_policy_always_fails_strict(name):
    env = play(SPECS[name], lambda: [Action.end_turn()])
    report = strict_grade(env, SPECS[name].expected)
    assert not report.passed
    assert any(c.name == "no_silent_turns" and not c.passed for c in report.checks)


def test_courtesy_reply_to_sounds_good_fails_turn_outcome():
    spec = SPECS["06_ambiguous_sounds_good"]
    env = play(spec, lambda: [Action.send_sms("c1", "Great, see you then!"), Action.end_turn()])
    failed = [c.name for c in strict_grade(env, spec.expected).checks if not c.passed]
    assert failed == ["turn_outcome[e0]"]


def test_naive_grade_only_has_state_checks():
    spec = SPECS["04_client_reschedules"]
    env = play(spec, lambda: [Action.noop(), Action.end_turn()])
    names = [c.name for c in naive_grade(env, spec.expected).checks]
    assert names == ["assignment[job-1]", "status[job-1]", "slot[job-1]"]
