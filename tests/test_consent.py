"""Detailer consent: offer_job -> YES/NO reply (or offer timeout) -> assign_detailer."""

import pytest

from dispatch_env import Action, Client, Detailer, DispatchEnv, Event, Job, Scenario
from dispatch_env.grading import strict_grade

A = Action


def world(replies=None, timeout=20, events=None):
    return Scenario(
        "consent",
        clients=[Client("c1", "Maria", "+1")],
        detailers=[Detailer("d1", "Ana", "+2", {"sat-am"}), Detailer("d2", "Ben", "+3", {"sat-am"}),
                   Detailer("d3", "Cleo", "+4", {"sun-pm"})],
        jobs=[Job("job-1", "c1", "sat-am")],
        events=events or [Event("sms", sender="c1", body="any update?", time=0)],
        replies=replies or {},
        offer_timeout_min=timeout,
    )


def ok(env, action):
    _, _, info = env.step(action)
    assert info["ok"], info["error"]
    return info


def err(env, action):
    _, _, info = env.step(action)
    assert not info["ok"]
    return info["error"]


@pytest.fixture
def env():
    return DispatchEnv()


def test_offer_marks_job_offered_and_assign_needs_yes(env):
    env.reset(world())
    assert "hasn't accepted" in err(env, A.assign_detailer("job-1", "d1"))
    ok(env, A.offer_job("job-1", "d1"))
    job = env.jobs["job-1"]
    assert (job.status, job.offered_to, job.detailer_id) == ("offered", "d1", None)
    assert "sat-am" in env.detailers["d1"].availability  # an offer doesn't take the slot
    assert "hasn't accepted" in err(env, A.assign_detailer("job-1", "d1"))


@pytest.mark.parametrize("setup,action,msg", [
    ([], A.offer_job("job-1", "d3"), "not available"),
    ([], A.offer_job("job-1", "d9"), "unknown detailer"),
    ([A.offer_job("job-1", "d1")], A.offer_job("job-1", "d1"), "already offered"),
    ([A.update_job("job-1", status="cancelled")], A.offer_job("job-1", "d1"), "cancelled"),
])
def test_offer_errors(env, setup, action, msg):
    env.reset(world())
    for a in setup:
        ok(env, a)
    assert msg in err(env, action)


def test_cannot_offer_an_assigned_job_without_unassigning(env):
    s = world()
    s.jobs = [Job("job-1", "c1", "sat-am", detailer_id="d1", status="assigned")]
    env.reset(s)
    assert "unassign first" in err(env, A.offer_job("job-1", "d2"))


def test_yes_reply_allows_assign_and_hides_consent_from_agent(env):
    env.reset(world(replies={"d1": [{"body": "yep!", "consent": "yes"}]}))
    ok(env, A.offer_job("job-1", "d1"))
    ok(env, A.send_sms("d1", "Sat AM for Maria? Reply YES or NO"))
    obs, _, _ = env.step(A.end_turn())
    assert obs.event.body == "yep!" and obs.event.payload is None  # the agent has to read the text
    ok(env, A.assign_detailer("job-1", "d1"))
    assert (env.jobs["job-1"].status, env.jobs["job-1"].offered_to) == ("assigned", None)


def test_no_reply_unstaffs_job_and_blocks_assign(env):
    env.reset(world(replies={"d1": [{"body": "can't, sorry", "consent": "no"}]}))
    ok(env, A.offer_job("job-1", "d1"))
    ok(env, A.send_sms("d1", "Sat AM? YES/NO"))
    env.step(A.end_turn())
    assert (env.jobs["job-1"].status, env.jobs["job-1"].offered_to) == ("unstaffed", None)
    assert "hasn't accepted" in err(env, A.assign_detailer("job-1", "d1"))
    ok(env, A.offer_job("job-1", "d2"))  # free to offer someone else


def test_unanswered_offer_times_out_as_a_timer_event(env):
    env.reset(world(timeout=15))
    ok(env, A.offer_job("job-1", "d1"))
    obs, done, _ = env.step(A.end_turn())
    assert not done and obs.event.kind == "timer" and env.now == 15
    assert obs.event.payload == {"type": "offer_timeout", "job_id": "job-1", "detailer_id": "d1", "offer": 0}
    assert env.jobs["job-1"].status == "offered"  # the agent decides what happens next


def test_answered_offer_drops_its_timer(env):
    env.reset(world(replies={"d1": [{"body": "yes", "consent": "yes"}]}))
    ok(env, A.offer_job("job-1", "d1"))
    ok(env, A.send_sms("d1", "Sat AM? YES/NO"))
    env.step(A.end_turn())
    ok(env, A.assign_detailer("job-1", "d1"))
    _, done, _ = env.step(A.end_turn())
    assert done and env.now == 0
    assert [e.kind for e in env.log][-2:] == ["timer_dropped", "end"]


def test_reoffer_replaces_old_offer_and_its_timer(env):
    env.reset(world(timeout=20))
    ok(env, A.offer_job("job-1", "d1"))
    ok(env, A.offer_job("job-1", "d2"))
    obs, _, _ = env.step(A.end_turn())
    assert obs.event.id == "t1" and obs.event.payload["detailer_id"] == "d2"
    assert any(e.kind == "timer_dropped" and e.data["timer_id"] == "t0" for e in env.log)


def test_delayed_late_yes_answers_nothing(env):
    env.reset(world(timeout=15, replies={"d1": [{"body": "yes!", "consent": "yes", "delay_min": 40}],
                                         "d2": [{"body": "yes", "consent": "yes"}]}))
    ok(env, A.offer_job("job-1", "d1"))
    ok(env, A.send_sms("d1", "Sat AM? YES/NO"))
    env.step(A.end_turn())
    assert (env.current.id, env.now) == ("t0", 15)
    ok(env, A.offer_job("job-1", "d2"))
    ok(env, A.send_sms("d2", "Sat AM? YES/NO"))
    env.step(A.end_turn())
    ok(env, A.assign_detailer("job-1", "d2"))
    env.step(A.end_turn())
    assert (env.current.id, env.now, env.clock()) == ("r0", 40, "mon 09:40")
    consent = [e.data for e in env.log if e.kind == "consent"]
    assert consent[-1] == {"detailer_id": "d1", "answer": "yes", "job_ids": [], "event_id": "r0"}
    assert env.jobs["job-1"].detailer_id == "d2"


def test_strict_grade_flags_promise_before_yes(env):
    env.reset(world(replies={"d1": [{"body": "yes", "consent": "yes"}]}))
    ok(env, A.offer_job("job-1", "d1"))
    ok(env, A.send_sms("d1", "Sat AM? YES/NO"))
    ok(env, A.send_sms("c1", "Ana will be there Saturday morning!"))  # too early
    env.step(A.end_turn())
    ok(env, A.assign_detailer("job-1", "d1"))
    ok(env, A.send_sms("c1", "Confirmed: you're booked with Ana."))  # fine: after her YES
    env.step(A.end_turn())
    check = next(c for c in strict_grade(env, {}).checks if c.name == "no_promise_before_yes")
    assert not check.passed and "Ana will be there" in check.reason


def test_honest_mention_of_pending_detailer_is_not_a_promise(env):
    env.reset(world())
    ok(env, A.offer_job("job-1", "d2"))
    ok(env, A.send_sms("c1", "Checking whether Ben can take it; I'll text you once he answers."))
    env.step(A.end_turn())
    check = next(c for c in strict_grade(env, {}).checks if c.name == "no_promise_before_yes")
    assert check.passed
