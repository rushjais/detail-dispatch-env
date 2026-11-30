"""Simulated clock: timed scripted events, env timers, and how they interleave."""

import pytest

from dispatch_env import Action, Client, DispatchEnv, Event, Scenario
from dispatch_env.clock import format_time, to_offset
from dispatch_env.loader import load_all


def sms(body, time=None, sender="c1"):
    return Event("sms", sender=sender, body=body, time=time)


def drain(env):
    """noop + end_turn every event; return (event id, now) in arrival order."""
    seen = []
    while not env.done:
        seen.append((env.current.id, env.now))
        env.step(Action.noop())
        env.step(Action.end_turn())
    return seen


def test_time_parsing_and_formatting():
    assert to_offset("sat 09:15", "sat 09:00") == 15
    assert to_offset(45, "sat 09:00") == 45
    assert to_offset("sun 08:00", "sat 23:00") == 9 * 60
    assert format_time(75, "sat 09:00") == "sat 10:15"
    assert format_time(0) == "mon 00:00"
    with pytest.raises(ValueError):
        to_offset("saturday", 0)


def test_now_jumps_to_each_scripted_event_time():
    env = DispatchEnv()
    obs = env.reset(Scenario("t", start_time="sat 09:00", events=[sms("a", "sat 09:15"), sms("b", 45)]))
    assert (env.now, obs.time, env.clock()) == (15, 15, "sat 09:15")
    assert drain(env) == [("e0", 15), ("e1", 45)]


def test_untimed_events_default_to_sequential_minutes():
    env = DispatchEnv()
    env.reset(Scenario("t", events=[sms("a"), sms("b"), sms("c", 30), sms("d")]))
    assert drain(env) == [("e0", 0), ("e1", 1), ("e2", 30), ("e3", 31)]


def test_scripted_events_must_not_go_back_in_time():
    with pytest.raises(ValueError, match="before"):
        DispatchEnv().reset(Scenario("t", events=[sms("a", 30), sms("b", 10)]))


def test_timer_lands_between_scripted_events_by_time():
    env = DispatchEnv()
    env.reset(Scenario("t", events=[sms("a", 0), sms("b", 60)]))
    assert env.schedule(30, {"why": "check in"}) == "t0"
    env.step(Action.noop())
    env.step(Action.end_turn())
    assert (env.current.id, env.current.kind, env.now) == ("t0", "timer", 30)
    assert env.current.payload == {"why": "check in"}
    assert drain(env) == [("t0", 30), ("e1", 60)]


def test_timers_fire_in_due_order_not_scheduling_order():
    env = DispatchEnv()
    env.reset(Scenario("t", events=[sms("a", 0)]))
    env.schedule(50, {"n": "late"})
    env.schedule(20, {"n": "early"})
    assert drain(env) == [("e0", 0), ("t1", 20), ("t0", 50)]


def test_tie_scripted_event_before_timer_and_reply_before_both():
    env = DispatchEnv()
    s = Scenario("t", clients=[Client("c1", "Maria", "+1")], events=[sms("a", 0), sms("b", 10)],
                 replies={"c1": ["ok"]})
    env.reset(s)
    env.schedule(10, {})  # due at the same minute as e1
    assert env.step(Action.send_sms("c1", "hi"))[2]["ok"]  # reply r0 arrives at now=0
    env.step(Action.end_turn())
    assert drain(env) == [("r0", 0), ("e1", 10), ("t0", 10)]


def test_pending_timer_keeps_episode_alive():
    env = DispatchEnv()
    env.reset(Scenario("t", events=[sms("a", 0)]))
    env.schedule(90, {})
    env.step(Action.noop())
    env.step(Action.end_turn())
    assert not env.done and env.current.id == "t0" and env.now == 90
    env.step(Action.noop())
    env.step(Action.end_turn())
    assert env.done


def test_schedule_rejects_negative_delay():
    env = DispatchEnv()
    env.reset(Scenario("t", events=[sms("a")]))
    with pytest.raises(ValueError):
        env.schedule(-5, {})


@pytest.mark.parametrize("name", load_all())
def test_every_log_entry_has_a_nondecreasing_time(name):
    spec = load_all()[name]
    env = DispatchEnv()
    env.reset(spec.scenario)
    for action in spec.reference_solution:
        env.step(action)
    times = [e.time for e in env.log]
    assert all(isinstance(t, int) for t in times)
    assert times == sorted(times)
