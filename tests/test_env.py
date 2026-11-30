import pytest

from dispatch_env import Action, DispatchEnv, Event, Scenario
from dispatch_env.scenarios import detailer_cancels, new_booking


@pytest.fixture
def env():
    return DispatchEnv()


def kinds(env):
    return [e.kind for e in env.log]


def accept(env, job_id, detailer_id):
    """Offer the job and record a YES directly, skipping the reply round trip (see test_consent.py for that)."""
    assert env.step(Action.offer_job(job_id, detailer_id))[2]["ok"]
    env._apply_consent(detailer_id, "yes")


def turn_outcomes(env):
    return [(e.data["event_id"], e.data["outcome"]) for e in env.log if e.kind == "turn_end"]


# ---- reset / observation -------------------------------------------------------

def test_reset_presents_first_event_and_creates_unstaffed_job(env):
    obs = env.reset(new_booking())
    assert obs.event.kind == "contact_form"
    assert obs.step == 0
    assert [c.id for c in obs.clients] == ["c1"]
    (job,) = obs.jobs
    assert (job.id, job.client_id, job.slot, job.status) == ("job-1", "c1", "sat-am", "unstaffed")
    assert not env.done


def test_reset_does_not_mutate_scenario_and_is_repeatable(env):
    scenario = new_booking()
    env.reset(scenario)
    env.step(Action.assign_detailer("job-1", "d1"))
    assert "sat-am" in scenario.detailers[0].availability
    obs = env.reset(scenario)
    assert obs.jobs[0].status == "unstaffed"
    assert env.log[0].kind == "event" and len(env.log) == 1


def test_observation_is_a_snapshot(env):
    obs = env.reset(new_booking())
    obs.jobs[0].status = "cancelled"
    assert env.jobs["job-1"].status == "unstaffed"


def test_interpretive_effects_are_rejected(env):
    s = detailer_cancels()
    s.events[0].effects = [{"op": "cancel_job", "job_id": "job-1"}]
    with pytest.raises(ValueError, match="unsupported effect"):
        env.reset(s)


# ---- send_sms / replies ----------------------------------------------------------

def test_send_sms_logs_message_and_reply_arrives_after_end_turn(env):
    env.reset(new_booking())
    obs, done, info = env.step(Action.send_sms("d1", "Can you do Sat AM interior?"))
    assert info["ok"] and not done
    assert env.messages[-1].sender == "dispatch" and env.messages[-1].recipient == "d1"
    assert env.messages[0].event_id == "e0"
    assert env.log[-1].data["recipient_jobs"] == {}  # d1 has no jobs yet
    assert obs.event.kind == "contact_form"
    obs, done, _ = env.step(Action.end_turn())
    assert obs.event == Event("sms", sender="d1", body="Yep, I can take Saturday morning.", id="r0", time=0)
    assert env.messages[-1].sender == "d1"
    assert not done


def test_replies_are_consumed_once(env):
    env.reset(new_booking())
    env.step(Action.send_sms("d1", "hi"))
    env.step(Action.send_sms("d1", "hi again"))
    assert len(env.pending_replies) == 1


def test_replies_arrive_before_later_scripted_events(env):
    s = new_booking()
    s.events.append(Event("sms", sender="d1", body="can't make it"))
    env.reset(s)
    env.step(Action.send_sms("d1", "job for you"))
    obs, _, _ = env.step(Action.end_turn())
    assert obs.event.id == "r0"
    env.step(Action.noop())
    obs, _, _ = env.step(Action.end_turn())
    assert obs.event.body == "can't make it" and obs.event.id == "e1"


def test_send_sms_errors(env):
    env.reset(new_booking())
    _, _, info = env.step(Action.send_sms("nobody", "hi"))
    assert not info["ok"] and "unknown recipient" in info["error"]
    _, _, info = env.step(Action.send_sms("c1", "   "))
    assert not info["ok"]
    assert env.messages == []


# ---- assign / unassign -----------------------------------------------------------

def test_assign_detailer_updates_job_and_availability(env):
    env.reset(new_booking())
    accept(env, "job-1", "d1")
    obs, _, info = env.step(Action.assign_detailer("job-1", "d1"))
    assert info["ok"]
    job = obs.jobs[0]
    assert (job.detailer_id, job.status) == ("d1", "assigned")
    assert "sat-am" not in env.detailers["d1"].availability


@pytest.mark.parametrize(
    "job_id,detailer_id,msg",
    [("job-1", "d2", "not available"), ("job-9", "d1", "unknown job"), ("job-1", "d9", "unknown detailer")],
)
def test_assign_detailer_errors_leave_state_unchanged(env, job_id, detailer_id, msg):
    env.reset(new_booking())
    _, _, info = env.step(Action.assign_detailer(job_id, detailer_id))
    assert not info["ok"] and msg in info["error"]
    assert env.jobs["job-1"].status == "unstaffed"
    assert env.log[-1].kind == "error"


def test_reassignment_frees_previous_slot(env):
    env.reset(detailer_cancels())
    env.step(Action.unassign("job-1"))
    accept(env, "job-1", "d2")
    env.step(Action.assign_detailer("job-1", "d2"))
    assert env.jobs["job-1"].detailer_id == "d2"
    assert "sat-am" in env.detailers["d1"].availability
    assert "sat-am" not in env.detailers["d2"].availability


def test_block_slot_survives_reassignment_and_unassign(env):
    s = detailer_cancels()
    s.events[0].effects = [{"op": "block_slot", "detailer_id": "d1", "slot": "sat-am"}]
    env.reset(s)
    env.step(Action.unassign("job-1"))
    assert "sat-am" not in env.detailers["d1"].availability
    _, _, info = env.step(Action.assign_detailer("job-1", "d1"))
    assert not info["ok"]


def test_unassign_leaves_job_unstaffed(env):
    env.reset(detailer_cancels())
    obs, _, info = env.step(Action.unassign("job-1"))
    assert info["ok"]
    assert (obs.jobs[0].detailer_id, obs.jobs[0].status) == (None, "unstaffed")
    assert "sat-am" in env.detailers["d1"].availability
    _, _, info = env.step(Action.unassign("job-1"))
    assert not info["ok"] and "not assigned" in info["error"]


# ---- update_job --------------------------------------------------------------------

def test_cancel_keeps_detailer_record_and_frees_slot(env):
    env.reset(detailer_cancels())
    obs, _, info = env.step(Action.update_job("job-1", status="cancelled"))
    assert info["ok"]
    assert (obs.jobs[0].status, obs.jobs[0].detailer_id) == ("cancelled", "d1")
    assert "sat-am" in env.detailers["d1"].availability
    for action in (Action.assign_detailer("job-1", "d2"), Action.update_job("job-1", slot="sun-am")):
        _, _, info = env.step(action)
        assert not info["ok"] and "cancelled" in info["error"]


def test_reschedule_needs_new_consent_even_if_detailer_is_free(env):
    # Ana agreed to Saturday, not Sunday, so the job is unstaffed until someone says YES to Sunday.
    env.reset(detailer_cancels())
    env.detailers["d1"].availability.add("sun-am")
    _, _, info = env.step(Action.update_job("job-1", slot="sun-am"))
    job = env.jobs["job-1"]
    assert info["ok"] and "d1 released" in info["result"]
    assert (job.slot, job.detailer_id, job.status) == ("sun-am", None, "unstaffed")
    assert env.detailers["d1"].availability == {"sat-am", "sat-pm", "sun-am"}


def test_reschedule_unstaffs_if_detailer_not_free(env):
    env.reset(detailer_cancels())
    _, _, info = env.step(Action.update_job("job-1", slot="sun-am"))
    job = env.jobs["job-1"]
    assert info["ok"] and "unstaffed" in info["result"]
    assert (job.slot, job.detailer_id, job.status) == ("sun-am", None, "unstaffed")
    assert "sat-am" in env.detailers["d1"].availability


@pytest.mark.parametrize(
    "args,msg",
    [({}, "exactly one"), ({"status": "cancelled", "slot": "sun-am"}, "exactly one"),
     ({"status": "assigned"}, "must be 'cancelled'"), ({"slot": "sat-am"}, "already at")],
)
def test_update_job_errors(env, args, msg):
    env.reset(detailer_cancels())
    _, _, info = env.step(Action("update_job", {"job_id": "job-1", **args}))
    assert not info["ok"] and msg in info["error"]
    assert env.jobs["job-1"].status == "assigned"


# ---- turns: noop vs end_turn -------------------------------------------------------------

def test_turn_outcomes_are_logged(env):
    env.reset(Scenario("three", clients=detailer_cancels().clients,
                       events=[Event("sms", sender="c1", body=b) for b in ("a", "b", "c")]))
    env.step(Action.send_sms("c1", "hi"))
    env.step(Action.end_turn())
    env.step(Action.noop())
    env.step(Action.end_turn())
    env.step(Action.end_turn())
    assert turn_outcomes(env) == [("e0", "acted"), ("e1", "no_action_needed"), ("e2", "silent")]
    assert env.done


def test_noop_does_not_advance(env):
    env.reset(new_booking())
    obs, done, info = env.step(Action.noop())
    assert info["ok"] and not done and obs.event.id == "e0"


def test_noop_and_actions_cannot_mix_in_one_turn(env):
    env.reset(new_booking())
    env.step(Action.send_sms("c1", "hi"))
    _, _, info = env.step(Action.noop())
    assert not info["ok"] and "already acted" in info["error"]

    env.reset(new_booking())
    env.step(Action.noop())
    _, _, info = env.step(Action.send_sms("c1", "hi"))
    assert not info["ok"] and "declared noop" in info["error"]
    assert env.messages == []


def test_failed_action_still_counts_as_acted(env):
    env.reset(new_booking())
    env.step(Action.assign_detailer("job-1", "d2"))  # not available
    env.step(Action.end_turn())
    assert turn_outcomes(env) == [("e0", "acted")]


# ---- episode end -------------------------------------------------------------------

def test_bad_tool_and_bad_args_are_errors_not_crashes(env):
    env.reset(new_booking())
    _, _, info = env.step(Action("refund_client", {}))
    assert not info["ok"] and "unknown tool" in info["error"]
    _, _, info = env.step(Action("send_sms", {"recipient": "c1"}))
    assert not info["ok"]
    assert env.steps == 2


def test_episode_ends_when_queue_empty(env):
    env.reset(Scenario("one", events=[Event("sms", sender="x", body="hi")]))
    env.step(Action.noop())
    _, done, info = env.step(Action.end_turn())
    assert done and not info["truncated"]
    assert env.log[-1].kind == "end"
    with pytest.raises(RuntimeError):
        env.step(Action.end_turn())


def test_empty_scenario_is_done_at_reset(env):
    obs = env.reset(Scenario("empty"))
    assert env.done and obs.event is None


def test_max_steps_truncates(env):
    s = new_booking()
    s.max_steps = 3
    env.reset(s)
    for _ in range(2):
        _, done, _ = env.step(Action.send_sms("c1", "hello?"))
        assert not done
    _, done, info = env.step(Action.send_sms("c1", "hello?"))
    assert done and info["truncated"]
    assert env.log[-1].data["truncated"] is True and env.log[-1].data["steps"] == 3


def test_full_happy_path_episode(env):
    obs = env.reset(new_booking())
    script = [
        Action.offer_job("job-1", "d1"),
        Action.send_sms("d1", "Can you do an interior detail Sat AM for Maria?"),
        Action.end_turn(),  # -> d1 replies yes
        Action.assign_detailer("job-1", "d1"),
        Action.send_sms("c1", "You're booked with Ana for Saturday morning!"),
        Action.end_turn(),  # -> c1 replies thanks
        Action.noop(),
        Action.end_turn(),  # queue empty
    ]
    for action in script:
        obs, done, info = env.step(action)
        assert info["ok"], info
    assert done
    assert obs.jobs[0].status == "assigned"
    assert [(m.sender, m.recipient) for m in env.messages] == [
        ("dispatch", "d1"), ("d1", "dispatch"), ("dispatch", "c1"), ("c1", "dispatch"),
    ]
    assert turn_outcomes(env) == [("e0", "acted"), ("r0", "acted"), ("r1", "no_action_needed")]
    assert kinds(env) == [
        "event", "action", "timer_set", "offer", "action", "sms_out", "action", "turn_end", "event", "consent",
        "action", "assign", "action", "sms_out", "action", "turn_end", "event",
        "action", "action", "turn_end", "timer_dropped", "end",
    ]
