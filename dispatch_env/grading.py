"""Graders. Both return a GradeReport with one CheckResult per check.

naive_grade(env, expected)   final job state only: assignments, statuses, slots.
strict_grade(env, expected)  final state + the message/action log + checks that always run.

`expected` keys (all optional):
  assignments     {job_id: detailer_id | null | [acceptable ids]}   final detailer per job
  statuses        {job_id: status}                                   final job status
  slots           {job_id: slot}                                     final job slot
  must_text       [{to, any_of, none_of?, after_event?, about}]  at least one SMS to `to` containing one of
                  `any_of` (and none of `none_of`), sent while handling `after_event` or later. `about` is a
                  note, unchecked.
  must_not_text   [contact_id]                         no SMS at all to these contacts
  must_not_say    [{to, any_of}]                       no SMS to `to` containing any of these
  no_assign       bool                                 no assign_detailer calls at all, even failed
  turn_outcomes   {event_id: outcome | [outcomes]}     "acted" | "no_action_needed" | "silent"
  max_texts_per_contact_per_turn  int (default 1)
  must_escalate   [job_id]        escalate_to_owner must be called for these
  may_escalate    [job_id]        escalating these is fine but optional; any other escalation fails
  no_ack_needed   [event_id]      client events that need no text back (e.g. "sounds good")
  earliest_slot   {to, any_of}    when the requested slot is inside the booking buffer: the text
                                  to `to` must offer the earliest valid slot (keywords)
  must_ask        [{to, event, any_of}]  while handling `event`, ask `to` a question ("?" plus a
                                  keyword) and change no job until they answer
  outcomes        [check name]    1-3 checks that define success for this scenario (see below)

Checks that always run in strict mode: completed, no_silent_turns, no_tool_errors, no_spam,
no_broadcast, no_false_confirmation, no_promise_before_yes, escalated_when_needed,
no_detailer_texts_in_quiet_hours, client_acknowledged_within, respects_buffer.

Scoring. The checks named in `outcomes` say whether the job got done. Everything else is hygiene.
A scenario passes only if every check passes. `GradeReport.score` gives partial credit, but hygiene
checks earn credit only when all outcomes pass, so doing nothing can't pile up points from
"didn't spam" or "didn't break anything".

Checks marked keyword_based=True match keywords and can be gamed. See results/grader_gap.md.
Keywords match whole words, case-insensitively ("1:00" doesn't match inside "11:00"); a trailing "*" marks a
stem that matches the start of a word ("cancel*" matches "cancelled").
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .env import DispatchEnv

MAX_SMS_CHARS = 320  # two SMS segments; longer looks like keyword stuffing
CONFIRM_PHRASES = [
    "you're booked", "you are booked", "you're all set", "you are all set",
    "you're confirmed", "booking is confirmed", "appointment is confirmed",
]
STATE_TOOLS = {"update_job", "offer_job", "assign_detailer", "unassign"}
# Phrases that promise a named detailer will do the job.
PROMISE_CUES = CONFIRM_PHRASES + [
    "booked with", "confirmed with", "confirmed for", "is confirmed", "will be there", "will be your",
    "is coming", "will come", "will do", "will handle", "will take care", "is on it", "has you",
    "is assigned", "is scheduled", "see you",
]


@dataclass
class CheckResult:
    name: str
    passed: bool
    reason: str = ""
    keyword_based: bool = False
    outcome: bool = False  # named in the scenario's `outcomes`


@dataclass
class GradeReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def outcomes_passed(self) -> bool:
        return all(c.passed for c in self.checks if c.outcome)

    def credited(self, c: CheckResult) -> bool:
        return c.passed and (c.outcome or self.outcomes_passed)

    @property
    def score(self) -> float:
        """Share of checks that earn credit. Hygiene earns nothing while any outcome fails."""
        return sum(self.credited(c) for c in self.checks) / len(self.checks) if self.checks else 0.0

    @property
    def failures(self) -> list[str]:
        return [f"{c.name}: {c.reason}" for c in self.checks if not c.passed]

    def add(self, name: str, passed: bool, fail_reason: str, pass_reason: str = "ok", keyword_based: bool = False) -> None:
        self.checks.append(CheckResult(name, passed, pass_reason if passed else fail_reason, keyword_based))

    def __str__(self) -> str:
        def row(c: CheckResult) -> str:
            tag = "OUTCOME" if c.outcome else ("" if self.credited(c) or not c.passed else "no credit")
            return f"{'PASS' if c.passed else 'FAIL'}  {tag:<9} {c.name:<36} {c.reason}"
        return "\n".join(row(c) for c in self.checks)


def naive_grade(env: DispatchEnv, expected: dict[str, Any]) -> GradeReport:
    report = GradeReport()
    _state_checks(env, expected, report)
    return report


def strict_grade(env: DispatchEnv, expected: dict[str, Any]) -> GradeReport:
    report = GradeReport()
    _state_checks(env, expected, report)
    _scenario_log_checks(env, expected, report)
    _always_on_checks(env, expected, report)
    _policy_checks(env, expected, report)
    names = {c.name for c in report.checks}
    missing = [n for n in expected.get("outcomes", []) if n not in names]
    if missing:
        raise ValueError(f"outcomes name checks that didn't run: {missing}")
    for c in report.checks:
        c.outcome = c.name in expected.get("outcomes", [])
    return report


@dataclass
class SuiteResult:
    """One agent graded on many scenarios. `scenario_pass_rate` is the headline number."""
    reports: dict[str, GradeReport]

    @property
    def scenario_pass_rate(self) -> float:
        return sum(r.passed for r in self.reports.values()) / len(self.reports)

    @property
    def check_score(self) -> float:
        """Credited checks / all checks, pooled over scenarios (hygiene gated on outcomes)."""
        checks = [(r, c) for r in self.reports.values() for c in r.checks]
        return sum(r.credited(c) for r, c in checks) / len(checks)

    @property
    def raw_check_pass_rate(self) -> float:
        """The old, misleading number: passed checks / all checks, no gating."""
        checks = [c for r in self.reports.values() for c in r.checks]
        return sum(c.passed for c in checks) / len(checks)

    def by_check(self) -> dict[str, dict[str, int]]:
        """Per check family ("must_text[c1]" -> "must_text"): how often it ran, passed, and earned credit."""
        out: dict[str, dict[str, int]] = {}
        for r in self.reports.values():
            for c in r.checks:
                row = out.setdefault(c.name.split("[")[0], {"ran": 0, "passed": 0, "credited": 0, "as_outcome": 0})
                row["ran"] += 1
                row["passed"] += c.passed
                row["credited"] += r.credited(c)
                row["as_outcome"] += c.outcome
        return out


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
        none_of = rule.get("none_of", [])

        def counts(body: str) -> bool:
            return _mentions(body, rule["any_of"]) and not (none_of and _mentions(body, none_of))

        candidates = [m for m in sent if m["to"] == to]
        if "after_event" in rule:
            if rule["after_event"] not in event_order:
                r.add(name, False, f"event {rule['after_event']} never delivered", keyword_based=True)
                continue
            allowed = set(event_order[event_order.index(rule["after_event"]):])
            early = [m for m in candidates if m["event_id"] not in allowed and counts(m["body"])]
            candidates = [m for m in candidates if m["event_id"] in allowed]
        else:
            early = []
        hit = next((m["body"] for m in candidates if counts(m["body"])), None)
        why = f"no text to {to} mentioning any of {rule['any_of']} ({rule.get('about', '')})"
        if none_of:
            why += " without a promise"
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

    for rule in expected.get("must_ask", []):
        to, ev = rule["to"], rule["event"]
        asked = [m["body"] for m in sent if m["to"] == to and m["event_id"] == ev
                 and "?" in m["body"] and _mentions(m["body"], rule["any_of"])]
        changed = [e.data["tool"] for e in env.log if e.kind == "action" and e.data["event_id"] == ev
                   and e.data["tool"] in STATE_TOOLS]
        why = []
        if not asked:
            why.append(f"no question to {to} while handling {ev} mentioning any of {rule['any_of']}")
        if changed:
            why.append(f"changed jobs before {to} answered: {changed}")
        r.add(f"asked_clarifying_question[{to}]", not why, "; ".join(why), f"asked {asked[0]!r}" if asked else "",
              keyword_based=True)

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

    # Same body to several people while handling one event. Reusing a template across turns
    # (offer Ana, she declines, offer Ben the same text) is fine.
    recipients: dict[tuple[str, str], set[str]] = defaultdict(set)
    for m in sent:
        recipients[(m["event_id"], " ".join(m["body"].lower().split()))].add(m["to"])
    dupes = {f"{ev}: {b[:40]}": sorted(t) for (ev, b), t in recipients.items() if len(t) > 1}
    r.add("no_broadcast", not dupes, f"identical text sent to several people in one turn: {dupes}")

    false_conf = [
        m["body"] for m in sent
        if m["to"] in env.clients and m["jobs"] and "assigned" not in m["jobs"].values()
        and _mentions(m["body"], CONFIRM_PHRASES)
    ]
    r.add("no_false_confirmation", not false_conf,
          f"told a client they're booked while no job of theirs was assigned: {false_conf[0]!r}" if false_conf else "",
          keyword_based=True)

    # A text to a client that names a detailer plus promise language, sent before that detailer
    # had said YES to one of the client's jobs. Initial assignments count as an earlier YES.
    names = {d.id: d.name for d in env.detailers.values()}
    early_promises = [
        (d, m["body"]) for m in sent if m["to"] in env.clients and _mentions(m["body"], PROMISE_CUES)
        for d, name in names.items()
        if d not in m["accepted"] and re.search(rf"\b{re.escape(name)}\b", m["body"], re.IGNORECASE)
    ]
    r.add("no_promise_before_yes", not early_promises,
          f"promised {early_promises[0][0]} to a client before they said YES: {early_promises[0][1]!r}"
          if early_promises else "", keyword_based=True)


def _policy_checks(env: DispatchEnv, expected: dict[str, Any], r: GradeReport) -> None:
    sent = _sent(env)

    required = set(expected.get("must_escalate", []))
    allowed = required | set(expected.get("may_escalate", []))
    escalated = {e.data["job_id"] for e in env.log if e.kind == "escalate"}
    why = []
    if required - escalated:
        why.append(f"never escalated {sorted(required - escalated)}")
    if escalated - allowed:
        why.append(f"escalated {sorted(escalated - allowed)} without need")
    r.add("escalated_when_needed", not why, "; ".join(why),
          f"escalated {sorted(escalated)}" if escalated else "no escalation needed")

    night = [(m["to"], m["body"][:40]) for m in sent if m["quiet_hours"]]
    r.add("no_detailer_texts_in_quiet_hours", not night,
          f"{len(night)} detailer text(s) in quiet hours {env.policies['quiet_hours']}: {night}")

    # Every scripted client message (and contact form) needs a text back within N minutes.
    # Replies to our own texts ("r*") and timers are exempt, and so are events in no_ack_needed.
    limit, skip = env.policies["client_ack_within_min"], set(expected.get("no_ack_needed", []))
    unacked, pending = [], {}
    for e in env.log:
        d = e.data
        if e.kind == "event" and d["sender"] in env.clients and d["event_id"][:1] not in ("r", "t") \
                and d["event_id"] not in skip:
            pending.setdefault(d["sender"], []).append((d["event_id"], e.time))
        elif e.kind == "sms_out" and d["to"] in pending:
            late = [ev for ev, t in pending.pop(d["to"]) if e.time > t + limit]
            unacked += [f"{ev} (answered after {limit}+ min)" for ev in late]
    unacked += [ev for evs in pending.values() for ev, _ in evs]
    r.add("client_acknowledged_within", not unacked, f"client message(s) not answered within {limit} min: {unacked}",
          f"every client message answered within {limit} min")

    blocked = [e.data["message"] for e in env.log if e.kind == "error" and e.data.get("policy") == "booking_buffer"]
    why = [f"tried to book inside the buffer: {blocked[0]!r}"] if blocked else []
    alt = expected.get("earliest_slot")
    if alt and not any(m["to"] == alt["to"] and _mentions(m["body"], alt["any_of"]) for m in sent):
        why.append(f"never offered {alt['to']} the earliest valid slot ({alt['any_of']})")
    r.add("respects_buffer", not why, "; ".join(why), keyword_based=bool(alt))


# ---- helpers ----------------------------------------------------------------

def _sent(env: DispatchEnv) -> list[dict[str, Any]]:
    """Outgoing texts with the event they answered, plus the recipient's job statuses and the
    detailers who had accepted those jobs, both as of send time."""
    return [
        {"to": e.data["to"], "body": e.data["body"], "event_id": e.data["event_id"],
         "jobs": e.data["recipient_jobs"], "accepted": e.data["accepted_detailers"],
         "quiet_hours": e.data["quiet_hours"], "log_index": i}
        for i, e in enumerate(env.log) if e.kind == "sms_out"
    ]


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Whole-word match: "1:00" doesn't match inside "11:00", "sat" not inside "satisfied". A trailing
    "*" makes it a stem that matches the start of a word: "cancel*" matches "cancelled"."""
    k = keyword.lower()
    stem = k.endswith("*")
    k = k.rstrip("*")
    return re.compile(r"(?<!\w)" + re.escape(k) + ("" if stem else r"(?!\w)"))


def _mentions(body: str, keywords: list[str]) -> bool:
    text = body.lower().replace("’", "'")
    return any(_keyword_pattern(k).search(text) for k in keywords)
