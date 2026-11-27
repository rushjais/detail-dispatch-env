"""Gym-style simulated dispatch environment. No real SMS: everything is in memory.

Turn structure: the env presents one event at a time. While handling it the agent
may call send_sms / assign_detailer / update_job / unassign any number of times,
or call noop() to declare that the event needs no action. end_turn() finishes the
event and advances to the next. Each turn is logged with its outcome:

  "acted"             at least one action tool was called (even if it failed)
  "no_action_needed"  the agent called noop()
  "silent"            end_turn() with neither: the agent never said what it decided

The episode ends when there is no current event left, or after `max_steps` tool
calls. Scripted replies triggered during a turn arrive right after that turn,
before any later scripted events.
"""

from __future__ import annotations

import copy
from collections import deque
from typing import Any

from .models import Action, Client, Event, Job, LogEntry, Message, Observation, Scenario

DISPATCH = "dispatch"
EFFECT_OPS = {"block_slot", "add_slot"}
ACTION_TOOLS = {"send_sms", "assign_detailer", "update_job", "unassign"}


class DispatchEnv:
    def __init__(self) -> None:
        self.done = True

    # ---- gym API ---------------------------------------------------------

    def reset(self, scenario: Scenario) -> Observation:
        s = copy.deepcopy(scenario)  # never mutate the caller's scenario
        for i, ev in enumerate(s.events):
            ev.id = ev.id or f"e{i}"
            for eff in ev.effects:
                if eff.get("op") not in EFFECT_OPS:
                    raise ValueError(f"{ev.id}: unsupported effect {eff!r}; allowed: {sorted(EFFECT_OPS)}")
        self.scenario_name = s.name
        self.max_steps = s.max_steps
        self.clients = {c.id: c for c in s.clients}
        self.detailers = {d.id: d for d in s.detailers}
        self.jobs = {j.id: j for j in s.jobs}
        self.queue: deque[Event] = deque(s.events)
        self.replies = {k: deque(v) for k, v in s.replies.items()}
        self.pending_replies: list[Event] = []
        self.reply_count = 0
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
            "assign_detailer": self._assign_detailer,
            "update_job": self._update_job,
            "unassign": self._unassign,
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
            self._log("error", message=str(e))
        info["result"] = result

        if self.current is None:
            self._finish(truncated=False)
        elif self.steps >= self.max_steps:
            info["truncated"] = True
            self._finish(truncated=True)
        return self._obs(result), self.done, info

    # ---- tools -----------------------------------------------------------

    def _send_sms(self, to: str, body: str) -> str:
        if to not in self.clients and to not in self.detailers:
            raise ValueError(f"unknown recipient {to!r}")
        if not body.strip():
            raise ValueError("empty message body")
        self.messages.append(Message(self.steps, DISPATCH, to, body, self._event_id()))
        # Snapshot the recipient's jobs so graders can judge the text against the
        # state at send time (e.g. "you're booked" while unstaffed).
        jobs_then = {j.id: j.status for j in self.jobs.values() if to in (j.client_id, j.detailer_id)}
        self._log("sms_out", to=to, body=body, recipient_jobs=jobs_then)
        pending = self.replies.get(to)
        if pending:
            self.pending_replies.append(Event("sms", sender=to, body=pending.popleft(), id=f"r{self.reply_count}"))
            self.reply_count += 1
        return f"sent to {to}"

    def _assign_detailer(self, job_id: str, detailer_id: str) -> str:
        job = self._job(job_id)
        det = self.detailers.get(detailer_id)
        if det is None:
            raise ValueError(f"unknown detailer {detailer_id!r}")
        if job.status == "cancelled":
            raise ValueError(f"job {job_id} is cancelled")
        if job.detailer_id == detailer_id:
            raise ValueError(f"{detailer_id} already assigned to {job_id}")
        if job.slot not in det.availability:
            raise ValueError(f"{detailer_id} not available for {job.slot}")

        previous = job.detailer_id
        self._free_slot(previous, job.slot)
        det.availability.discard(job.slot)
        job.detailer_id, job.status = detailer_id, "assigned"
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
            job.status = "cancelled"  # detailer_id kept as a record of who had it
            self._log("update_job", job_id=job_id, status="cancelled", detailer_id=job.detailer_id)
            return f"{job_id} cancelled"

        old_slot, det_id = job.slot, job.detailer_id
        if old_slot == slot:
            raise ValueError(f"job {job_id} is already at {slot}")
        self._free_slot(det_id, old_slot)
        job.slot = slot
        if det_id is not None and slot in self.detailers[det_id].availability:
            self.detailers[det_id].availability.discard(slot)
            result = f"{job_id} moved to {slot}; {det_id} keeps it"
        else:
            job.detailer_id = None
            job.status = "unstaffed"
            result = f"{job_id} moved to {slot}; " + (f"{det_id} isn't free then, job is unstaffed" if det_id else "still unstaffed")
        self._log("update_job", job_id=job_id, slot=slot, old_slot=old_slot, detailer_id=job.detailer_id)
        return result

    def _noop(self) -> str:
        if self.turn_actions:
            raise ValueError("noop declares no action was needed, but you already acted this turn; use end_turn")
        self.turn_noop = True
        return "noted: no action needed"

    def _end_turn(self) -> str:
        outcome = "acted" if self.turn_actions else "no_action_needed" if self.turn_noop else "silent"
        self._log("turn_end", outcome=outcome, actions=self.turn_actions)
        self.queue.extendleft(reversed(self.pending_replies))
        self.pending_replies = []
        self._advance()
        return "next event" if self.current else "queue empty"

    # ---- internals -------------------------------------------------------

    def _job(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise ValueError(f"unknown job {job_id!r}")
        return job

    def _advance(self) -> None:
        """Pop the next event, apply its side effects, and make it current."""
        self.turn_actions, self.turn_noop = 0, False
        self.current = self.queue.popleft() if self.queue else None
        ev = self.current
        if ev is None:
            return
        self._log("event", kind=ev.kind, sender=ev.sender, body=ev.body, form=ev.form, effects=ev.effects)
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
        for effect in ev.effects:
            det, slot = effect["detailer_id"], effect["slot"]
            if effect["op"] == "block_slot":
                self.blocked.add((det, slot))
                self.detailers[det].availability.discard(slot)
            else:  # add_slot
                self.blocked.discard((det, slot))
                self.detailers[det].availability.add(slot)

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
        self.log.append(LogEntry(self.steps, entry_kind, data))

    def _obs(self, last_result: str | None = None) -> Observation:
        return Observation(
            step=self.steps,
            event=copy.deepcopy(self.current),
            clients=copy.deepcopy(list(self.clients.values())),
            detailers=copy.deepcopy(list(self.detailers.values())),
            jobs=copy.deepcopy(list(self.jobs.values())),
            last_result=last_result,
        )
