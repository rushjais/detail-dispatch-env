"""Business policies: escalation, follow-ups, detailer quiet hours, booking buffer, client ack time."""

import pytest

from dispatch_env import Action, Client, Detailer, DispatchEnv, Event, Job, Scenario
from dispatch_env.grading import strict_grade

A = Action


def world(start="sat 10:00", policies=None, slot="sun-am", events=None):
    return Scenario(
        "policies", start_time=start, policies=policies or {},
        clients=[Client("c1", "Maria", "+1")],
        detailers=[Detailer("d1", "Ana", "+2", {"sat-am", "sat-pm", "sun-am"})],
        jobs=[Job("job-1", "c1", slot)],
        events=events or [Event("sms", sender="c1", body="hi")],
    )


def check(env, name, expected=None):
    return next(c for c in strict_grade(env, expected or {}).checks if c.name == name)


@pytest.fixture
def env():
    return DispatchEnv()


def test_observation_shows_clock_and_policies(env):
    obs = env.reset(world(policies={"booking_buffer_min": 30}))
    assert obs.clock == "sat 10:00"
    assert obs.policies["booking_buffer_min"] == 30 and obs.policies["quiet_hours"] == ["21:00", "07:00"]


def test_escalate_is_logged_with_no_side_effects(env):
    env.reset(world())
    before = repr(env.jobs)
    _, _, info = env.step(A.escalate_to_owner("job-1", "client wants a refund"))
    assert info["ok"] and repr(env.jobs) == before
    assert env.log[-1].kind == "escalate" and env.log[-1].data["reason"] == "client wants a refund"
    assert not env.step(A.escalate_to_owner("job-9", "x"))[2]["ok"]
    assert not env.step(A.escalate_to_owner("job-1", "  "))[2]["ok"]


def test_escalation_check_needs_required_and_rejects_unneeded(env):
    env.reset(world())
    env.step(A.escalate_to_owner("job-1", "just in case"))
    env.step(A.end_turn())
    assert not check(env, "escalated_when_needed").passed  # nobody asked for it
    assert check(env, "escalated_when_needed", {"may_escalate": ["job-1"]}).passed
    env.reset(world())
    env.step(A.noop())
    env.step(A.end_turn())
    assert not check(env, "escalated_when_needed", {"must_escalate": ["job-1"]}).passed


def test_followup_fires_at_the_requested_time(env):
    env.reset(world(start="fri 22:00"))
    _, _, info = env.step(A.schedule_followup("sat 07:00", "offer job-1"))
    assert info["ok"] and "sat 07:00" in info["result"]
    obs, _, _ = env.step(A.end_turn())
    assert (obs.event.kind, obs.clock, obs.event.payload) == ("timer", "sat 07:00", {"type": "followup", "note": "offer job-1"})
    assert "past" in env.step(A.schedule_followup("fri 23:00", "too late"))[2]["error"]


@pytest.mark.parametrize("start,flagged", [("sat 21:00", True), ("sat 03:00", True), ("sat 07:00", False), ("sat 20:59", False)])
def test_quiet_hours_flag_detailer_texts_only(env, start, flagged):
    env.reset(world(start=start))
    assert env.step(A.send_sms("d1", "hi Ana"))[2]["ok"]  # allowed by the env
    env.step(A.send_sms("c1", "hi Maria"))  # clients any time
    env.step(A.end_turn())
    assert [e.data["quiet_hours"] for e in env.log if e.kind == "sms_out"] == [flagged, False]
    assert check(env, "no_detailer_texts_in_quiet_hours").passed is not flagged


def test_quiet_hours_are_configurable(env):
    env.reset(world(start="sat 21:30", policies={"quiet_hours": ["23:00", "06:00"]}))
    env.step(A.send_sms("d1", "hi"))
    assert env.log[-1].data["quiet_hours"] is False


def test_booking_buffer_blocks_offer_and_assign(env):
    env.reset(world(start="sat 07:30", slot="sat-am"))  # 09:00 is 90 min away, buffer 120
    assert env.minutes_until("sat-am") == 90
    _, _, info = env.step(A.offer_job("job-1", "d1"))
    assert not info["ok"] and "120 min notice" in info["error"]
    assert env.log[-1].data["policy"] == "booking_buffer"
    assert env.step(A.update_job("job-1", slot="sat-pm"))[2]["ok"]
    assert env.step(A.offer_job("job-1", "d1"))[2]["ok"]
    env.step(A.end_turn())
    assert not check(env, "respects_buffer").passed


def test_booking_buffer_is_configurable_and_exact_boundary_is_allowed(env):
    env.reset(world(start="sat 07:00", slot="sat-am"))  # exactly 120 min
    assert env.step(A.offer_job("job-1", "d1"))[2]["ok"]
    env.reset(world(start="sat 08:30", slot="sat-am", policies={"booking_buffer_min": 30}))
    assert env.step(A.offer_job("job-1", "d1"))[2]["ok"]


def test_client_ack_within_window(env):
    events = [Event("sms", sender="c1", body="hi", time=0), Event("sms", sender="c1", body="still there?", time=60)]
    env.reset(world(events=events))
    env.step(A.schedule_followup(30, "answer Maria"))
    env.step(A.end_turn())  # -> t0 at +30
    env.step(A.send_sms("c1", "Sorry for the wait!"))  # 30 min late for e0
    env.step(A.end_turn())  # -> e1 at +60
    env.step(A.send_sms("c1", "Yes!"))  # on time for e1
    env.step(A.end_turn())
    c = check(env, "client_acknowledged_within")
    assert not c.passed and "e0" in c.reason and "e1" not in c.reason
    assert check(env, "client_acknowledged_within", {"no_ack_needed": ["e0"]}).passed
