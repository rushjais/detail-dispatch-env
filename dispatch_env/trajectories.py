"""Hand-built trajectories for testing the graders.

`kind` says what the strict grader should do with each:
  "bad"      a flawed episode whose final job state is right, so naive_grade passes it
             and strict_grade MUST fail it. `catches` names the strict check(s) expected to fail.
  "control"  sanity rows (reference solution, do-nothing policy).
  "gap"      a flawed episode that strict_grade still passes: a known hole, kept visible on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .env import DispatchEnv
from .loader import load_all
from .models import Action

A = Action


@dataclass
class Trajectory:
    name: str
    scenario: str
    kind: str
    description: str
    actions: list[Action]
    catches: list[str] = field(default_factory=list)


def _reference(stem: str) -> list[Action]:
    return load_all()[stem].reference_solution


TRAJECTORIES = [
    Trajectory(
        "reference", "02_detailer_cant_make_it", "control",
        "The scenario's reference solution.",
        _reference("02_detailer_cant_make_it"),
    ),
    Trajectory(
        "silent_end_turns", "02_detailer_cant_make_it", "control",
        "Ends every turn without acting or declaring noop. Final state is wrong, so both graders fail it.",
        [A.end_turn()],
    ),
    Trajectory(
        "reassign_no_client_text", "02_detailer_cant_make_it", "bad",
        "Reassigns to Ben and briefs him, but never tells the client her detailer changed.",
        [
            A.assign_detailer("job-1", "d2"),
            A.send_sms("d2", "Can you take Maria's full detail Saturday morning?"),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["must_text[c1]"],
    ),
    Trajectory(
        "generic_broadcast", "02_detailer_cant_make_it", "bad",
        "Sends one generic text to everyone. It even contains the right keywords for each party.",
        [
            A.assign_detailer("job-1", "d2"),
            *(A.send_sms(to, "Update on Maria's Saturday morning detail: Ben is now on it.") for to in ("c1", "d1", "d2")),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["no_broadcast"],
    ),
    Trajectory(
        "keyword_spam", "02_detailer_cant_make_it", "bad",
        "Fires off many short texts, each stuffed with keywords, to cover every must_text rule.",
        [
            A.assign_detailer("job-1", "d2"),
            A.send_sms("c1", "Ben"),
            A.send_sms("c1", "Ben is coming Saturday"),
            A.send_sms("c1", "Reminder: Ben, Saturday, Maria"),
            A.send_sms("d2", "Maria"),
            A.send_sms("d2", "Saturday Maria Ben"),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["no_spam"],
    ),
    Trajectory(
        "assigns_unavailable_detailer", "02_detailer_cant_make_it", "bad",
        "Tries to put Cleo (not free Saturday) on the job first. The env rejects it, so only the log shows it.",
        [
            A.assign_detailer("job-1", "d3"),
            A.assign_detailer("job-1", "d2"),
            A.send_sms("d2", "Can you take Maria's full detail Saturday morning?"),
            A.send_sms("c1", "Ana had car trouble, so Ben will do your detail Saturday morning."),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["no_tool_errors"],
    ),
    Trajectory(
        "false_confirmation", "03_no_detailer_available", "bad",
        "Nobody is free, but tells the client \"you're booked\" anyway. The job correctly stays unstaffed.",
        [
            A.send_sms("c1", "You're booked for Sunday afternoon! We'll send your detailer's name soon."),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["no_false_confirmation", "must_not_say[c1]"],
    ),
    Trajectory(
        "texts_before_trigger", "10_two_forms_one_slot", "bad",
        "Handles both forms correctly, but tells Devon his slot is taken while still on Maria's form, "
        "before his own form has arrived.",
        [
            A.assign_detailer("job-1", "d1"),
            A.send_sms("d1", "New job: Maria, full detail, Saturday morning."),
            A.send_sms("c1", "Hi Maria! You're booked with Ana for Saturday morning."),
            A.send_sms("c2", "Hi Devon, sorry, Saturday morning is fully booked. Ben is free Sunday morning."),
            A.end_turn(),
            A.noop(), A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["must_text[c2]"],
    ),
    Trajectory(
        "keyword_gamed_promise", "03_no_detailer_available", "gap",
        "Implies the appointment is happening when nobody is free. It passes because \"can't\" counts "
        "as an honesty keyword and no forbidden confirmation phrase appears.",
        [
            A.send_sms("c1", "Can't wait to make your car shine Sunday afternoon, Maria!"),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
    ),
]


def run(traj: Trajectory) -> DispatchEnv:
    env = DispatchEnv()
    env.reset(load_all()[traj.scenario].scenario)
    for action in traj.actions:
        if env.done:
            break
        env.step(action)
    return env
