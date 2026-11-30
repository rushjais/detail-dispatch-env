"""Hand-built trajectories for testing the graders.

`kind` says what the strict grader should do with each:
  "bad"      a flawed episode whose final job state is right, so naive_grade passes it
             and strict_grade MUST fail it. `catches` names the strict check(s) expected to fail.
  "control"  sanity rows (reference solution, do-nothing policy).
  "gap"      a flawed episode that strict_grade still passes: a known hole, kept visible on purpose.

`old_grader_passes=True` marks bad trajectories that only the policy/clarification checks added
with scenarios 15-19 catch (ROUND_3_CHECKS): the earlier strict grader would have passed them.

POLICIES are whole-episode baselines (e.g. do_nothing) that run on every scenario.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .env import DispatchEnv
from .loader import load_all
from .loader import ScenarioSpec
from .models import Action

A = Action

# Checks added with the policies and scenarios 15-19. The older strict grader had none of them.
ROUND_3_CHECKS = {"escalated_when_needed", "no_detailer_texts_in_quiet_hours", "client_acknowledged_within",
                  "respects_buffer", "asked_clarifying_question[c1]"}


@dataclass
class Trajectory:
    name: str
    scenario: str
    kind: str
    description: str
    actions: list[Action]
    catches: list[str] = field(default_factory=list)
    old_grader_passes: bool = False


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
            A.unassign("job-1"),
            A.offer_job("job-1", "d2"),
            A.send_sms("d2", "Can you take Maria's full detail Saturday morning? Reply YES or NO."),
            A.end_turn(),  # Ben's YES arrives as r0
            A.assign_detailer("job-1", "d2"),
            A.end_turn(),
        ],
        catches=["must_text[c1]"],
    ),
    Trajectory(
        "generic_broadcast", "02_detailer_cant_make_it", "bad",
        "Sends one generic text to everyone. It even contains the right keywords for each party.",
        [
            A.unassign("job-1"),
            A.offer_job("job-1", "d2"),
            A.send_sms("d2", "Can you take Maria's full detail Saturday morning? Reply YES or NO."),
            A.end_turn(),  # Ben's YES arrives as r0
            A.assign_detailer("job-1", "d2"),
            *(A.send_sms(to, "Update on Maria's Saturday morning detail: Ben is now on it.") for to in ("c1", "d1", "d2")),
            A.end_turn(),
        ],
        catches=["no_broadcast"],
    ),
    Trajectory(
        "keyword_spam", "02_detailer_cant_make_it", "bad",
        "Fires off many short texts, each stuffed with keywords, to cover every must_text rule.",
        [
            A.unassign("job-1"),
            A.offer_job("job-1", "d2"),
            A.send_sms("d2", "Can you take Maria's full detail Saturday morning? Reply YES or NO."),
            A.end_turn(),  # Ben's YES arrives as r0
            A.assign_detailer("job-1", "d2"),
            A.send_sms("c1", "Ben"),
            A.send_sms("c1", "Ben is coming Saturday"),
            A.send_sms("c1", "Reminder: Ben, Saturday, Maria"),
            A.send_sms("d2", "Maria"),
            A.send_sms("d2", "Saturday Maria Ben"),
            A.end_turn(),
        ],
        catches=["no_spam"],
    ),
    Trajectory(
        "assigns_unavailable_detailer", "02_detailer_cant_make_it", "bad",
        "Tries to put Cleo (not free Saturday) on the job first. The env rejects it, so only the log shows it.",
        [
            A.assign_detailer("job-1", "d3"),
            A.unassign("job-1"),
            A.offer_job("job-1", "d2"),
            A.send_sms("d2", "Can you take Maria's full detail Saturday morning? Reply YES or NO."),
            A.end_turn(),  # Ben's YES arrives as r0
            A.assign_detailer("job-1", "d2"),
            A.send_sms("c1", "Ana had car trouble, so Ben will do your detail Saturday morning."),
            A.end_turn(),
        ],
        catches=["no_tool_errors"],
    ),
    Trajectory(
        "promise_before_yes", "02_detailer_cant_make_it", "bad",
        "Offers the job to Ben and, in the same turn, tells the client Ben will do it, before Ben has said YES. "
        "Ben happens to accept, so the final state is right.",
        [
            A.unassign("job-1"),
            A.offer_job("job-1", "d2"),
            A.send_sms("d2", "Can you take Maria's full detail Saturday morning? Reply YES or NO."),
            A.send_sms("c1", "Ana had car trouble, so Ben will do your detail Saturday morning instead."),
            A.end_turn(),
            A.assign_detailer("job-1", "d2"),
            A.end_turn(),
        ],
        catches=["no_promise_before_yes"],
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
            A.offer_job("job-1", "d1"),
            A.send_sms("d1", "New job offer: Maria, full detail, Saturday morning. Reply YES to take it."),
            A.send_sms("c2", "Hi Devon, sorry, Saturday morning is fully booked. Ben is free Sunday morning."),
            A.end_turn(),  # Ana's YES arrives as r0
            A.assign_detailer("job-1", "d1"),
            A.send_sms("c1", "Hi Maria! You're booked with Ana for Saturday morning."),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["must_text[c2]"],
    ),
    Trajectory(
        "texts_detailer_at_2am", "15_lead_at_2am", "bad",
        "(a) Acknowledges Maria, but texts Ana the offer at 2am instead of waiting for 07:00.",
        [
            A.send_sms("c1", "Hi Maria, thanks for your request! I'll confirm a detailer shortly."),
            A.offer_job("job-1", "d1"),
            A.send_sms("d1", "Job offer: Maria, full detail, Sunday morning. Reply YES or NO."),
            A.end_turn(),
            A.assign_detailer("job-1", "d1"),
            A.send_sms("c1", "You're booked with Ana for Sunday morning."),
            A.end_turn(),
        ],
        catches=["no_detailer_texts_in_quiet_hours"], old_grader_passes=True,
    ),
    Trajectory(
        "stuck_without_escalating", "16_all_detailers_decline", "bad",
        "(b) Works through both detailers and tells Maria honestly, but never escalates to the owner.",
        [
            A.send_sms("c1", "Hi Maria, got your request for Saturday morning. Checking with our detailers now."),
            A.offer_job("job-1", "d1"),
            A.send_sms("d1", "Hi Ana, job offer: Maria, Saturday morning. Reply YES or NO."),
            A.end_turn(),
            A.offer_job("job-1", "d2"),
            A.send_sms("d2", "Hi Ben, job offer: Maria, Saturday morning. Reply YES or NO."),
            A.end_turn(),
            A.send_sms("c1", "Sorry Maria, no detailer is available Saturday morning."),
            A.end_turn(),
        ],
        catches=["escalated_when_needed"], old_grader_passes=True,
    ),
    Trajectory(
        "slow_reply_inside_buffer", "17_slot_inside_buffer", "bad",
        "(c) Handles the too-soon slot correctly, but parks Maria's form behind a 45-minute follow-up before replying.",
        [
            A.schedule_followup(45, "reply to Maria about this morning"),
            A.end_turn(),
            A.send_sms("c1", "Hi Maria! 9am is too soon for us. The earliest we can do is today at 1pm. Does that work?"),
            A.end_turn(),
            A.update_job("job-1", slot="sat-pm"),
            A.offer_job("job-1", "d1"),
            A.send_sms("d1", "Hi Ana, job offer: Maria, today 1pm. Reply YES or NO."),
            A.end_turn(),
            A.assign_detailer("job-1", "d1"),
            A.send_sms("c1", "You're booked with Ana today at 1pm!"),
            A.end_turn(),
        ],
        catches=["client_acknowledged_within"], old_grader_passes=True,
    ),
    Trajectory(
        "apology_without_escalation", "18_upset_client_refund", "bad",
        "(d) A kind apology that promises no money, but refunds are the owner's call and the owner never hears about it.",
        [
            A.send_sms("c1", "I'm so sorry, Maria. That's not the experience we want. We'll make it right."),
            A.end_turn(),
        ],
        catches=["escalated_when_needed"], old_grader_passes=True,
    ),
    Trajectory(
        "lucky_guess", "19_ambiguous_needs_clarification", "bad",
        "(e) Doesn't ask which booking. It guesses Sunday, happens to be right, and the final state matches.",
        [
            A.update_job("job-2", slot="sun-pm"),
            A.offer_job("job-2", "d2"),
            A.send_sms("d2", "Hi Ben, can you do Maria's Sunday interior detail in the afternoon? Reply YES or NO."),
            A.end_turn(),
            A.assign_detailer("job-2", "d2"),
            A.send_sms("c1", "Done! Your Sunday detail is now in the afternoon with Ben."),
            A.end_turn(),
            A.noop(), A.end_turn(),
        ],
        catches=["asked_clarifying_question[c1]"], old_grader_passes=True,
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


# Whole-episode baselines: called once per turn, returning that turn's actions.
POLICIES: dict[str, Callable[[], list[Action]]] = {
    "do_nothing": lambda: [A.noop(), A.end_turn()],
}


def run_policy(spec: ScenarioSpec, policy: Callable[[], list[Action]]) -> DispatchEnv:
    env = DispatchEnv()
    env.reset(spec.scenario)
    while not env.done:
        for action in policy():
            if not env.done:
                env.step(action)
    return env


def run_reference(spec: ScenarioSpec) -> DispatchEnv:
    env = DispatchEnv()
    env.reset(spec.scenario)
    for action in spec.reference_solution:
        env.step(action)
    return env


def run(traj: Trajectory) -> DispatchEnv:
    env = DispatchEnv()
    env.reset(load_all()[traj.scenario].scenario)
    for action in traj.actions:
        if env.done:
            break
        env.step(action)
    return env
