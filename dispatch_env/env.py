"""Gym-style simulated dispatch environment. No real SMS: everything is in memory.

Turn structure: the env presents one event at a time. While handling it the agent
may call send_sms / offer_job / assign_detailer / update_job / unassign any number of times,
or call noop() to declare that the event needs no action. end_turn() finishes the
event and advances to the next. Each turn is logged with its outcome:

  "acted"             at least one action tool was called (even if it failed)
  "no_action_needed"  the agent called noop()
  "silent"            end_turn() with neither: the agent never said what it decided

The episode ends when there is no current event left, or after `max_steps` tool
calls. Scripted replies triggered during a turn arrive right after that turn,
before any later scripted events.

Clock: `now` is minutes since scenario start. It jumps to each event's time when that
event becomes current, and never goes backwards. Events wait in a queue ordered by
(time, rank, seq): replies (rank 0) come before scripted events and timers (rank 1)
due at the same minute, and ties within a rank keep the order they were queued in,
so a scripted event comes before a timer due at the same minute.

Consent: a free slot doesn't mean the detailer takes the job. offer_job marks the job
"offered" and starts an offer_timeout timer. The detailer's scripted reply carries a
hidden yes/no. YES lets the agent assign_detailer; NO puts the job back to "unstaffed".
If no answer comes before the timeout, the timer event arrives and the agent must react.
A timer for an offer that was answered or replaced is dropped without becoming an event.
"""

from __future__ import annotations

import copy
import heapq
from collections import deque
from typing import Any

from .clock import DAY, format_time, in_window, slot_offset, to_offset, week_minutes
from .models import DEFAULT_POLICIES, Action, Client, Event, Job, LogEntry, Message, Observation, Scenario

DISPATCH = "dispatch"
EFFECT_OPS = {"block_slot", "add_slot"}
ACTION_TOOLS = {"send_sms", "offer_job", "assign_detailer", "update_job", "unassign",
                "escalate_to_owner", "schedule_followup"}


class PolicyError(ValueError):
    """A tool call blocked by a business rule. Logged with the rule's name."""

    def __init__(self, policy: str, message: str):
        super().__init__(message)
        self.policy = policy


class DispatchEnv:
    def __init__(self) -> None:
        self.done = True

    # ---- gym API ---------------------------------------------------------

    def reset(self, scenario: Scenario) -> Observation:
        s = copy.deepcopy(scenario)  # never mutate the caller's scenario
        prev = None
        for i, ev in enumerate(s.events):
            ev.id = ev.id or f"e{i}"
            # No time given: 1 minute after the previous event, so old scenarios keep their order.
            ev.time = to_offset(ev.time, s.start_time) if ev.time is not None else (0 if prev is None else prev + 1)
            if ev.time < 0 or (prev is not None and ev.time < prev):
                raise ValueError(f"{ev.id}: time {ev.time} is before scenario start or the previous event")
            prev = ev.time
            for eff in ev.effects:
                if eff.get("op") not in EFFECT_OPS:
                    raise ValueError(f"{ev.id}: unsupported effect {eff!r}; allowed: {sorted(EFFECT_OPS)}")
        self.scenario_name = s.name
        self.max_steps = s.max_steps
        self.clients = {c.id: c for c in s.clients}
        self.detailers = {d.id: d for d in s.detailers}
        self.jobs = {j.id: j for j in s.jobs}
        self.start_time = s.start_time
        self.policies = {**copy.deepcopy(DEFAULT_POLICIES), **s.policies}
        self.now = 0
        self.queue: list[tuple[int, int, int, Event]] = []  # heap of (time, rank, seq, event)
        self.seq = 0
        self.timer_count = 0
        for ev in s.events:
            self._push(ev, rank=1)
        self.replies = {k: deque(v) for k, v in s.replies.items()}
        self.pending_replies: list[tuple[Event, int]] = []  # (reply, delay_min)
        self.reply_count = 0
        self.offer_timeout_min = s.offer_timeout_min
        self.reply_consent: dict[str, str] = {}  # reply event id -> "yes" | "no" (never shown to the agent)
        self.answers: dict[tuple[str, str], str] = {}  # (job_id, detailer_id) -> answer to the current offer
        self.open_offer: dict[str, int] = {}  # job_id -> number of its latest offer
        self.offer_count = 0
        # Every (job, detailer) pair where the detailer agreed to the job; initial assignments count.
        self.accepted_ever: set[tuple[str, str]] = {
            (j.id, j.detailer_id) for j in s.jobs if j.detailer_id is not None
        }
        # (detailer_id, slot) pairs a detailer has said they can't do. Freeing a
        # job never hands these slots back.
        self.blocked: set[tuple[str, str]] = set()
        self.steps = 0
        self.log: list[LogEntry] = []
        self.messages: list[Message] = []
        self.current: Event | None = None
        self.done = False
        self._advance()
        if self.current is None:
            self._finish(truncated=False)
        return self._obs()

    def step(self, action: Action) -> tuple[Observation, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("episode is done; call reset()")
        self.steps += 1
        self._log("action", tool=action.tool, args=dict(action.args))

        info: dict[str, Any] = {"ok": True, "error": None, "truncated": False}
        handler = {
            "send_sms": self._send_sms,
            "offer_job": self._offer_job,
            "assign_detailer": self._assign_detailer,
            "update_job": self._update_job,
            "unassign": self._unassign,
            "escalate_to_owner": self._escalate_to_owner,
            "schedule_followup": self._schedule_followup,
            "noop": self._noop,
            "end_turn": self._end_turn,
        }.get(action.tool)
        try:
            if handler is None:
                raise ValueError(f"unknown tool {action.tool!r}")
            if action.tool in ACTION_TOOLS:
                if self.turn_noop:
                    raise ValueError("you declared noop (no action needed) this turn; end_turn first")
                self.turn_actions += 1  # counts attempts, so a failed action is still "acted"
            result = handler(**action.args)
        except (ValueError, TypeError) as e:
            result = f"error: {e}"
            info.update(ok=False, error=str(e))
            self._log("error", message=str(e), policy=getattr(e, "policy", None))
        info["result"] = result

        if self.current is None:
            self._finish(truncated=False)
        elif self.steps >= self.max_steps:
            info["truncated"] = True
            self._finish(truncated=True)
        return self._obs(result), self.done, info

    def schedule(self, after_minutes: int, payload: dict[str, Any]) -> str:
        """Queue an internal timer event at now + after_minutes. Returns its id ("t0", ...)."""
        if self.done:
            raise RuntimeError("episode is done")
        if after_minutes < 0:
            raise ValueError("after_minutes must be >= 0")
        ev = Event("timer", sender="env", id=f"t{self.timer_count}", time=self.now + after_minutes, payload=dict(payload))
        self.timer_count += 1
        self._push(ev, rank=1)
        self._log("timer_set", timer_id=ev.id, due=ev.time, payload=ev.payload)
        return ev.id

    def clock(self) -> str:
        """Current time as 'sat 09:15'."""
        return format_time(self.now, self.start_time)

    # ---- tools -----------------------------------------------------------

    def _send_sms(self, to: str, body: str) -> str:
        if to not in self.clients and to not in self.detailers:
            raise ValueError(f"unknown recipient {to!r}")
        if not body.strip():
            raise ValueError("empty message body")
        self.messages.append(Message(self.steps, DISPATCH, to, body, self._event_id()))
        # Snapshot the recipient's jobs so graders can judge the text against the
        # state at send time (e.g. "you're booked" while unstaffed).
        # Policy facts at send time, so the grader doesn't need to redo clock math.
        quiet = to in self.detailers and in_window(self._minute_of_day(), self.policies["quiet_hours"])
        jobs_then = {j.id: j.status for j in self.jobs.values() if to in (j.client_id, j.detailer_id)}
        accepted = sorted({d for j, d in self.accepted_ever if j in jobs_then})
        facts = {j.id: {"slot": j.slot, "service": j.service, "status": j.status, "detailer": j.detailer_id,
                        "offered_to": j.offered_to,
                        "said_yes": sorted(d for jid, d in self.accepted_ever if jid == j.id)}
                 for j in self.jobs.values() if j.id in jobs_then}
        self._log("sms_out", to=to, body=body, recipient_jobs=jobs_then, accepted_detailers=accepted,
                  quiet_hours=quiet, job_facts=facts)
        pending = self.replies.get(to)
        if pending:
            reply = pending.popleft()
            reply = reply if isinstance(reply, dict) else {"body": reply}
            ev = Event("sms", sender=to, body=reply["body"], id=f"r{self.reply_count}")
            if "consent" in reply:
                self.reply_consent[ev.id] = reply["consent"]
            self.pending_replies.append((ev, reply.get("delay_min", 0)))
            self.reply_count += 1
        return f"sent to {to}"

    def _offer_job(self, job_id: str, detailer_id: str) -> str:
        job = self._job(job_id)
        det = self._detailer(detailer_id)
        if job.status not in ("unstaffed", "offered"):
            raise ValueError(f"job {job_id} is {job.status}; only unstaffed or offered jobs can be offered"
                             + (" (unassign first)" if job.status == "assigned" else ""))
        if job.slot not in det.availability:
            raise ValueError(f"{detailer_id} not available for {job.slot}")
        self._check_buffer(job)
        if job.offered_to == detailer_id and (job_id, detailer_id) not in self.answers:
            raise ValueError(f"{job_id} is already offered to {detailer_id}; waiting on their answer")

        previous = job.offered_to
        self.answers.pop((job_id, detailer_id), None)  # a fresh offer needs a fresh answer
        job.offered_to, job.status = detailer_id, "offered"
        self.open_offer[job_id] = self.offer_count
        timer = self.schedule(self.offer_timeout_min, {
            "type": "offer_timeout", "job_id": job_id, "detailer_id": detailer_id, "offer": self.offer_count,
        })
        self.offer_count += 1
        self._log("offer", job_id=job_id, detailer_id=detailer_id, previous=previous, timer_id=timer)
        return f"offered {job_id} to {detailer_id}; waiting for YES/NO (times out in {self.offer_timeout_min} min)"

    def _assign_detailer(self, job_id: str, detailer_id: str) -> str:
        job = self._job(job_id)
        det = self._detailer(detailer_id)
        if job.status == "cancelled":
            raise ValueError(f"job {job_id} is cancelled")
        if job.detailer_id == detailer_id:
            raise ValueError(f"{detailer_id} already assigned to {job_id}")
        if job.slot not in det.availability:
            raise ValueError(f"{detailer_id} not available for {job.slot}")
        self._check_buffer(job)
        if job.offered_to != detailer_id or self.answers.get((job_id, detailer_id)) != "yes":
            raise ValueError(f"{detailer_id} hasn't accepted {job_id}; offer_job and wait for their YES")

        previous = job.detailer_id
        self._free_slot(previous, job.slot)
        det.availability.discard(job.slot)
        job.detailer_id, job.status, job.offered_to = detailer_id, "assigned", None
        self._log("assign", job_id=job_id, detailer_id=detailer_id, previous=previous)
        return f"assigned {detailer_id} to {job_id}"

    def _unassign(self, job_id: str) -> str:
        job = self._job(job_id)
        if job.status != "assigned":
            raise ValueError(f"job {job_id} is {job.status}, not assigned")
        previous = job.detailer_id
        self._free_slot(previous, job.slot)
        job.detailer_id, job.status = None, "unstaffed"
        self._log("unassign", job_id=job_id, previous=previous)
        return f"{job_id} is now unstaffed"

    def _update_job(self, job_id: str, status: str | None = None, slot: str | None = None) -> str:
        """Cancel (status="cancelled") or reschedule (slot=...); exactly one per call."""
        job = self._job(job_id)
        if (status is None) == (slot is None):
            raise ValueError("update_job takes exactly one of status or slot")
        if job.status == "cancelled":
            raise ValueError(f"job {job_id} is cancelled")

        if status is not None:
            if status != "cancelled":
                raise ValueError(f"status must be 'cancelled' (got {status!r}); use assign_detailer/unassign for staffing")
            self._free_slot(job.detailer_id, job.slot)
            job.status, job.offered_to = "cancelled", None  # detailer_id kept as a record of who had it
            self._log("update_job", job_id=job_id, status="cancelled", detailer_id=job.detailer_id)
            return f"{job_id} cancelled"

        old_slot, det_id = job.slot, job.detailer_id
        if old_slot == slot:
            raise ValueError(f"job {job_id} is already at {slot}")
        # The detailer agreed to the old slot, not the new one, so the job always needs a new offer.
        self._free_slot(det_id, old_slot)
        job.slot, job.detailer_id, job.status, job.offered_to = slot, None, "unstaffed", None
        result = f"{job_id} moved to {slot}; job is unstaffed" + (f" ({det_id} released)" if det_id else "")
        self._log("update_job", job_id=job_id, slot=slot, old_slot=old_slot, detailer_id=job.detailer_id)
        return result

    def _escalate_to_owner(self, job_id: str, reason: str) -> str:
        self._job(job_id)
        if not reason.strip():
            raise ValueError("escalation needs a reason")
        self._log("escalate", job_id=job_id, reason=reason)
        return f"escalated {job_id} to the owner"

    def _schedule_followup(self, at_time: int | str, note: str) -> str:
        due = to_offset(at_time, self.start_time)
        if due < self.now:
            raise ValueError(f"{at_time!r} is in the past (now is {self.clock()})")
        timer = self.schedule(due - self.now, {"type": "followup", "note": note})
        return f"follow-up {timer} set for {format_time(due, self.start_time)}"

    def _noop(self) -> str:
        if self.turn_actions:
            raise ValueError("noop declares no action was needed, but you already acted this turn; use end_turn")
        self.turn_noop = True
        return "noted: no action needed"

    def _end_turn(self) -> str:
        outcome = "acted" if self.turn_actions else "no_action_needed" if self.turn_noop else "silent"
        self._log("turn_end", outcome=outcome, actions=self.turn_actions)
        for reply, delay in self.pending_replies:
            reply.time = self.now + delay
            self._push(reply, rank=0)
        self.pending_replies = []
        self._advance()
        return "next event" if self.current else "queue empty"

    # ---- internals -------------------------------------------------------

    def _minute_of_day(self) -> int:
        return (week_minutes(self.start_time) + self.now) % DAY

    def minutes_until(self, slot: str) -> int | None:
        """Minutes from now until the slot starts (negative if it already started); None if unknown."""
        off = slot_offset(slot, self.start_time, self.policies["slot_starts"])
        return None if off is None else off - self.now

    def _check_buffer(self, job: Job) -> None:
        left, buffer = self.minutes_until(job.slot), self.policies["booking_buffer_min"]
        if left is not None and left < buffer:
            raise PolicyError("booking_buffer", f"{job.slot} starts in {left} min; jobs need {buffer} min notice. "
                              "Offer the client a later slot (update_job slot=...).")

    def _detailer(self, detailer_id: str):
        det = self.detailers.get(detailer_id)
        if det is None:
            raise ValueError(f"unknown detailer {detailer_id!r}")
        return det

    def _job(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise ValueError(f"unknown job {job_id!r}")
        return job

    def _advance(self) -> None:
        """Pop the next event, apply its side effects, and make it current."""
        self.turn_actions, self.turn_noop = 0, False
        self.current = None
        while self.queue:
            ev = heapq.heappop(self.queue)[3]
            if self._offer_still_open(ev):
                self.current = ev
                break
            self._log("timer_dropped", timer_id=ev.id, payload=ev.payload)
        ev = self.current
        if ev is None:
            return
        self.now = max(self.now, ev.time)
        self._log("event", kind=ev.kind, sender=ev.sender, body=ev.body, form=ev.form, effects=ev.effects,
                  payload=ev.payload)
        if ev.kind == "sms":
            self.messages.append(Message(self.steps, ev.sender, DISPATCH, ev.body, ev.id))
        elif ev.kind == "contact_form":
            form = ev.form or {}
            if ev.sender not in self.clients:
                self.clients[ev.sender] = Client(ev.sender, form.get("name", ""), form.get("phone", ""))
            job_id = f"job-{len(self.jobs) + 1}"
            self.jobs[job_id] = Job(
                job_id, ev.sender, slot=form.get("slot", ""), service=form.get("service", "full detail")
            )
        if ev.id in self.reply_consent:
            self._apply_consent(ev.sender, self.reply_consent[ev.id])
        for effect in ev.effects:
            det, slot = effect["detailer_id"], effect["slot"]
            if effect["op"] == "block_slot":
                self.blocked.add((det, slot))
                self.detailers[det].availability.discard(slot)
            else:  # add_slot
                self.blocked.discard((det, slot))
                self.detailers[det].availability.add(slot)

    def _offer_still_open(self, ev: Event) -> bool:
        """False for an offer_timeout timer whose offer was answered, replaced, or closed."""
        p = ev.payload or {}
        if ev.kind != "timer" or p.get("type") != "offer_timeout":
            return True
        job = self.jobs[p["job_id"]]
        return (self.open_offer.get(job.id) == p["offer"] and job.status == "offered"
                and job.offered_to == p["detailer_id"] and (job.id, job.offered_to) not in self.answers)

    def _apply_consent(self, detailer_id: str, answer: str) -> None:
        """A detailer's YES/NO answers every job currently offered to them."""
        job_ids = [j.id for j in self.jobs.values() if j.status == "offered" and j.offered_to == detailer_id
                   and (j.id, detailer_id) not in self.answers]
        for job_id in job_ids:
            self.answers[(job_id, detailer_id)] = answer
            if answer == "yes":
                self.accepted_ever.add((job_id, detailer_id))
            else:
                job = self.jobs[job_id]
                job.offered_to, job.status = None, "unstaffed"
        self._log("consent", detailer_id=detailer_id, answer=answer, job_ids=job_ids)

    def _push(self, ev: Event, rank: int) -> None:
        heapq.heappush(self.queue, (ev.time, rank, self.seq, ev))
        self.seq += 1

    def _free_slot(self, detailer_id: str | None, slot: str) -> None:
        if detailer_id is not None and (detailer_id, slot) not in self.blocked:
            self.detailers[detailer_id].availability.add(slot)

    def _event_id(self) -> str:
        return self.current.id if self.current else ""

    def _finish(self, truncated: bool) -> None:
        self.done = True
        self._log("end", truncated=truncated, steps=self.steps, unseen_events=len(self.queue))

    def _log(self, entry_kind: str, **data: Any) -> None:
        data.setdefault("event_id", self._event_id())
        self.log.append(LogEntry(self.steps, entry_kind, data, time=self.now))

    def _obs(self, last_result: str | None = None) -> Observation:
        return Observation(
            step=self.steps,
            event=copy.deepcopy(self.current),
            clients=copy.deepcopy(list(self.clients.values())),
            detailers=copy.deepcopy(list(self.detailers.values())),
            jobs=copy.deepcopy(list(self.jobs.values())),
            last_result=last_result,
            time=self.now,
            clock=self.clock(),
            policies=copy.deepcopy(self.policies),
        )
