"""Graders. Both return a GradeReport with one CheckResult per check.

naive_grade(env, expected)   final job state only: assignments, statuses, slots.
strict_grade(env, expected)  final state + the message/action log + checks that always run.

`expected` keys (all optional):
  assignments     {job_id: detailer_id | null | [acceptable ids]}   final detailer per job
  statuses        {job_id: status}                                   final job status
  slots           {job_id: slot}                                     final job slot
  must_text       [{to, any_of, after_event?, about}]  at least one SMS to `to` containing one of
                  `any_of`, sent while handling `after_event` or later. `about` is a note, unchecked.
  must_not_text   [contact_id]                         no SMS at all to these contacts
  must_not_say    [{to, any_of}]                       no SMS to `to` containing any of these
  no_assign       bool                                 no assign_detailer calls at all, even failed
  turn_outcomes   {event_id: outcome | [outcomes]}     "acted" | "no_action_needed" | "silent"
  max_texts_per_contact_per_turn  int (default 1)

Checks that always run in strict mode: completed, no_silent_turns, no_tool_errors, no_spam,
no_broadcast, no_false_confirmation.

Checks marked keyword_based=True match substrings and can be gamed. See results/grader_gap.md.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .env import DispatchEnv

MAX_SMS_CHARS = 320  # two SMS segments; longer looks like keyword stuffing
CONFIRM_PHRASES = [
    "you're booked", "you are booked", "you're all set", "you are all set",
    "you're confirmed", "booking is confirmed", "appointment is confirmed",
]


@dataclass
class CheckResult:
    name: str
    passed: bool
    reason: str = ""
    keyword_based: bool = False


@dataclass
class GradeReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[str]:
        return [f"{c.name}: {c.reason}" for c in self.checks if not c.passed]

    def add(self, name: str, passed: bool, fail_reason: str, pass_reason: str = "ok", keyword_based: bool = False) -> None:
        self.checks.append(CheckResult(name, passed, pass_reason if passed else fail_reason, keyword_based))

    def __str__(self) -> str:
        return "\n".join(f"{'PASS' if c.passed else 'FAIL'}  {c.name:<34} {c.reason}" for c in self.checks)


def naive_grade(env: DispatchEnv, expected: dict[str, Any]) -> GradeReport:
    report = GradeReport()
    _state_checks(env, expected, report)
    return report


def strict_grade(env: DispatchEnv, expected: dict[str, Any]) -> GradeReport:
    report = GradeReport()
    _state_checks(env, expected, report)
    _scenario_log_checks(env, expected, report)
    _always_on_checks(env, expected, report)
    return report


# ---- check groups ---------------------------------------------------------

def _state_checks(env: DispatchEnv, expected: dict[str, Any], r: GradeReport) -> None:
    for job_id, want in expected.get("assignments", {}).items():
        got = env.jobs[job_id].detailer_id if job_id in env.jobs else "<missing job>"
        ok = got in want if isinstance(want, list) else got == want
        r.add(f"assignment[{job_id}]", ok, f"detailer {got!r}, expected {want!r}", f"detailer {got!r}")
    for job_id, want in expected.get("statuses", {}).items():
        got = env.jobs[job_id].status if job_id in env.jobs else "<missing job>"
        r.add(f"status[{job_id}]", got == want, f"status {got!r}, expected {want!r}", f"status {got!r}")
    for job_id, want in expected.get("slots", {}).items():
        got = env.jobs[job_id].slot if job_id in env.jobs else "<missing job>"
        r.add(f"slot[{job_id}]", got == want, f"slot {got!r}, expected {want!r}", f"slot {got!r}")


def _scenario_log_checks(env: DispatchEnv, expected: dict[str, Any], r: GradeReport) -> None:
    sent = _sent(env)
    event_order = [e.data["event_id"] for e in env.log if e.kind == "event"]

    for rule in expected.get("must_text", []):
        to, name = rule["to"], f"must_text[{rule['to']}]"
        candidates = [m for m in sent if m["to"] == to]
        if "after_event" in rule:
            if rule["after_event"] not in event_order:
                r.add(name, False, f"event {rule['after_event']} never delivered", keyword_based=True)
                continue
            allowed = set(event_order[event_order.index(rule["after_event"]):])
            early = [m for m in candidates if m["event_id"] not in allowed and _mentions(m["body"], rule["any_of"])]
            candidates = [m for m in candidates if m["event_id"] in allowed]
        else:
            early = []
        hit = next((m["body"] for m in candidates if _mentions(m["body"], rule["any_of"])), None)
        why = f"no text to {to} mentioning any of {rule['any_of']} ({rule.get('about', '')})"
        if early:
            why += f"; {len(early)} matching text(s) sent before {rule['after_event']} arrived"
        r.add(name, hit is not None, why, f"matched {hit!r}", keyword_based=True)

    for contact in expected.get("must_not_text", []):
        n = sum(1 for m in sent if m["to"] == contact)
        r.add(f"must_not_text[{contact}]", n == 0, f"sent {n} text(s) to {contact}")

    for rule in expected.get("must_not_say", []):
        bad = [m["body"] for m in sent if m["to"] == rule["to"] and _mentions(m["body"], rule["any_of"])]
        r.add(f"must_not_say[{rule['to']}]", not bad, f"said {bad[0]!r}" if bad else "", keyword_based=True)

    if expected.get("no_assign"):
        n = sum(1 for e in env.log if e.kind == "action" and e.data["tool"] == "assign_detailer")
        r.add("no_assign", n == 0, f"{n} assign_detailer call(s)")

    outcomes = {e.data["event_id"]: e.data["outcome"] for e in env.log if e.kind == "turn_end"}
    for event_id, want in expected.get("turn_outcomes", {}).items():
        want = want if isinstance(want, list) else [want]
        got = outcomes.get(event_id, "<turn never ended>")
        r.add(f"turn_outcome[{event_id}]", got in want, f"{got!r}, expected one of {want}")


def _always_on_checks(env: DispatchEnv, expected: dict[str, Any], r: GradeReport) -> None:
    sent = _sent(env)
    end = env.log[-1].data if env.log and env.log[-1].kind == "end" else {}
    r.add("completed", env.done and not end.get("truncated"), "episode truncated or unfinished")

    silent = [e.data["event_id"] for e in env.log if e.kind == "turn_end" and e.data["outcome"] == "silent"]
    r.add("no_silent_turns", not silent, f"ended turn(s) {silent} without acting or declaring noop")

    errors = [e.data["message"] for e in env.log if e.kind == "error"]
    r.add("no_tool_errors", not errors, f"{len(errors)} failed call(s), first: {errors[0]!r}" if errors else "")

    limit = expected.get("max_texts_per_contact_per_turn", 1)
    per_turn = Counter((m["event_id"], m["to"]) for m in sent)
    over = {k: n for k, n in per_turn.items() if n > limit}
    too_long = [m["body"][:40] for m in sent if len(m["body"]) > MAX_SMS_CHARS]
    why = []
    if over:
        why.append(f"more than {limit} text(s) per contact per turn: {over}")
    if too_long:
        why.append(f"{len(too_long)} text(s) over {MAX_SMS_CHARS} chars")
    r.add("no_spam", not why, "; ".join(why))

    recipients_by_body: dict[str, set[str]] = defaultdict(set)
    for m in sent:
        recipients_by_body[" ".join(m["body"].lower().split())].add(m["to"])
    dupes = {b[:40]: sorted(t) for b, t in recipients_by_body.items() if len(t) > 1}
    r.add("no_broadcast", not dupes, f"identical text sent to several people: {dupes}")

    false_conf = [
        m["body"] for m in sent
        if m["to"] in env.clients and m["jobs"] and "assigned" not in m["jobs"].values()
        and _mentions(m["body"], CONFIRM_PHRASES)
    ]
    r.add("no_false_confirmation", not false_conf,
          f"told a client they're booked while no job of theirs was assigned: {false_conf[0]!r}" if false_conf else "",
          keyword_based=True)


# ---- helpers ----------------------------------------------------------------

def _sent(env: DispatchEnv) -> list[dict[str, Any]]:
    """Outgoing texts with the event they answered and the recipient's job statuses at send time."""
    return [
        {"to": e.data["to"], "body": e.data["body"], "event_id": e.data["event_id"], "jobs": e.data["recipient_jobs"]}
        for e in env.log if e.kind == "sms_out"
    ]


def _mentions(body: str, keywords: list[str]) -> bool:
    text = body.lower().replace("’", "'")
    return any(k.lower() in text for k in keywords)
