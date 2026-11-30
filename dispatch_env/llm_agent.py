"""Claude as the dispatch agent: each env tool is a Claude tool, observations go in as text.

Used by examples/run_llm_agent.py. The anthropic SDK is imported lazily, so the rest of the
package (and the test suite) works without it or without a key.

Key handling: ANTHROPIC_API_KEY, else ~/.config/detail-dispatch/anthropic_key. The key is passed
straight to the client and never printed, logged, or written to results.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .env import DispatchEnv
from .grading import SuiteResult, _mentions, _sent, strict_grade
from .loader import ScenarioSpec
from .models import Action, Observation

KEY_FILE = Path.home() / ".config" / "detail-dispatch" / "anthropic_key"

# $ per million tokens: (input, output, cache read). Cache writes (5-min TTL) cost 1.25x input.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}


def load_api_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    try:
        return KEY_FILE.read_text().strip() or None
    except OSError:
        return None


# ---- tools -------------------------------------------------------------------------

def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


S = {"type": "string"}
TOOLS: list[dict[str, Any]] = [
    {"name": "send_sms", "description": "Text a client or detailer by id. Keep it short and specific to them.",
     "input_schema": _obj({"to": S, "body": S}, ["to", "body"])},
    {"name": "offer_job", "description": "Mark a job as offered to a detailer who is free for its slot. "
     "Doesn't text them: send the offer with send_sms. Their YES/NO arrives later as a text.",
     "input_schema": _obj({"job_id": S, "detailer_id": S}, ["job_id", "detailer_id"])},
    {"name": "assign_detailer", "description": "Assign a detailer who has replied YES to your offer for this job.",
     "input_schema": _obj({"job_id": S, "detailer_id": S}, ["job_id", "detailer_id"])},
    {"name": "update_job", "description": "Cancel a job (status='cancelled') or move it to another slot "
     "(slot='sun-pm'). Pass exactly one. Moving always unstaffs the job.",
     "input_schema": _obj({"job_id": S, "status": {"type": "string", "enum": ["cancelled"]}, "slot": S}, ["job_id"])},
    {"name": "unassign", "description": "Remove the assigned detailer; the job becomes unstaffed.",
     "input_schema": _obj({"job_id": S}, ["job_id"])},
    {"name": "escalate_to_owner", "description": "Flag a job for the business owner (refunds, complaints, "
     "damage, or when no detailer can be found). Changes nothing else.",
     "input_schema": _obj({"job_id": S, "reason": S}, ["job_id", "reason"])},
    {"name": "schedule_followup", "description": "Get woken up later: a timer event arrives at at_time "
     "('sat 07:00', or minutes since the shift started).",
     "input_schema": _obj({"at_time": {"type": ["string", "integer"]}, "note": S}, ["at_time", "note"])},
    {"name": "noop", "description": "Declare that the current event needs no action. Then call end_turn.",
     "input_schema": _obj({}, [])},
    {"name": "end_turn", "description": "Finish handling the current event and move to the next one.",
     "input_schema": _obj({}, [])},
]

SYSTEM_INTRO = """You are the dispatcher for a mobile car-detailing business. You handle one event at a time \
(a contact form, a text from a client or detailer, or a timer) using the tools, then call end_turn.

How the business runs:
- Read every text yourself; nothing happens unless you call a tool.
"""
# The five business rules the --no-rules ablation removes. The policies' values still reach the agent in
# every observation; only these instructions go.
BUSINESS_RULES = """- Staffing needs consent: offer_job + text the detailer the offer, wait for their YES, then assign_detailer. \
A free slot is not a yes. If they say no or don't answer in time, offer someone else.
- Never tell a client a detailer is booked or coming until that detailer said YES.
- Answer every client message promptly. Clients can be texted any time.
- Don't text detailers during quiet hours; schedule a follow-up for when they end.
- Don't offer or assign a slot that starts inside the booking buffer; offer the client the earliest valid slot.
- Escalate to the owner for refunds, damage or complaints, and when no detailer can take a job. \
Don't promise refunds yourself. Don't escalate routine work.
"""
SYSTEM_OUTRO = """- If a client's request is ambiguous, ask one clarifying question and change nothing until they answer.
- If an event needs nothing (e.g. 'sounds good', a wrong number), call noop then end_turn.
- At most one text per person per event. Be honest and brief.
Slots look like 'sat-am' / 'sun-pm'."""
SYSTEM = SYSTEM_INTRO + BUSINESS_RULES + SYSTEM_OUTRO
SYSTEM_NO_RULES = SYSTEM_INTRO + SYSTEM_OUTRO


# Same tools with the rule hints taken out of the descriptions (mechanics only).
_NEUTRAL = {
    "assign_detailer": "Assign a detailer to a job.",
    "escalate_to_owner": "Flag a job for the business owner. Changes nothing else.",
}
TOOLS_NO_RULES = [{**t, "description": _NEUTRAL.get(t["name"], t["description"])} for t in TOOLS]


# ---- observation text ------------------------------------------------------------------

def render_event(obs: Observation) -> str:
    ev = obs.event
    if ev is None:
        return "No event: the shift is over."
    if ev.kind == "sms":
        what = f"text from {ev.sender}: {ev.body!r}"
    elif ev.kind == "contact_form":
        what = f"contact form from {ev.sender}: {json.dumps(ev.form, sort_keys=True)}"
    else:
        what = f"timer: {json.dumps(ev.payload, sort_keys=True)}"
    return f"Event {ev.id} at {obs.clock}: {what}"


def render_state(obs: Observation) -> str:
    lines = [f"Now: {obs.clock}", render_event(obs), "Clients:"]
    lines += [f"  {c.id} {c.name}" for c in obs.clients] or ["  (none)"]
    lines.append("Detailers:")
    lines += [f"  {d.id} {d.name}, free: {', '.join(sorted(d.availability)) or 'none'}" for d in obs.detailers]
    lines.append("Jobs:")
    lines += [f"  {j.id}: client {j.client_id}, {j.service}, slot {j.slot}, status {j.status}"
              + (f", detailer {j.detailer_id}" if j.detailer_id else "")
              + (f", offered to {j.offered_to}" if j.offered_to else "") for j in obs.jobs] or ["  (none)"]
    return "\n".join(lines)


def render_policies(obs: Observation, offer_timeout_min: int) -> str:
    p = obs.policies
    return (f"Policies: quiet hours {p['quiet_hours'][0]}-{p['quiet_hours'][1]}; booking buffer "
            f"{p['booking_buffer_min']} min; reply to clients within {p['client_ack_within_min']} min; "
            f"offers time out after {offer_timeout_min} min; slot start times {json.dumps(p['slot_starts'])}.")


# ---- run one scenario -----------------------------------------------------------------

@dataclass
class Usage:
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    calls: int = 0

    def add(self, u: Any) -> None:
        self.input += u.input_tokens or 0
        self.output += u.output_tokens or 0
        self.cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
        self.cache_write += getattr(u, "cache_creation_input_tokens", 0) or 0
        self.calls += 1

    def cost(self, model: str) -> float:
        pin, pout, pread = PRICES[model]
        return (self.input * pin + self.cache_write * pin * 1.25 + self.cache_read * pread + self.output * pout) / 1e6

    def merge(self, other: "Usage") -> None:
        for f in ("input", "output", "cache_read", "cache_write", "calls"):
            setattr(self, f, getattr(self, f) + getattr(other, f))


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    model: str
    max_cost: float
    usage: Usage = field(default_factory=Usage)

    @property
    def spent(self) -> float:
        return self.usage.cost(self.model)

    def check(self) -> None:
        if self.spent >= self.max_cost:
            raise BudgetExceeded(f"spent ${self.spent:.4f} of ${self.max_cost:.2f}")


@dataclass
class EpisodeResult:
    name: str
    status: str  # "done" | "truncated" | "stalled" | "refusal" | "budget"
    actions: list[dict[str, Any]]
    usage: Usage
    env: DispatchEnv


def play(client: Any, spec: ScenarioSpec, budget: Budget, *, effort: str | None = None,
         max_calls: int = 40, max_nudges: int = 2, rules: bool = True) -> EpisodeResult:
    """`rules=False` is the ablation: no business rules in the system prompt or tool descriptions."""
    system, tools = (SYSTEM, TOOLS) if rules else (SYSTEM_NO_RULES, TOOLS_NO_RULES)
    env = DispatchEnv()
    obs = env.reset(spec.scenario)
    usage = Usage()
    actions: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = [{"role": "user", "content": (
        f"Shift starting. {render_policies(obs, spec.scenario.offer_timeout_min)}\n\n{render_state(obs)}")}]
    nudges, status = 0, "done"
    extra = {"output_config": {"effort": effort}} if effort else {}

    while not env.done:
        if usage.calls >= max_calls:
            status = "stalled"
            break
        try:
            budget.check()
        except BudgetExceeded:
            status = "budget"
            break
        resp = client.messages.create(
            model=budget.model, max_tokens=8000, system=system, tools=tools, messages=messages,
            cache_control={"type": "ephemeral"}, **extra,
        )
        usage.add(resp.usage)
        budget.usage.add(resp.usage)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "refusal":
            status = "refusal"
            break
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            nudges += 1
            if nudges > max_nudges:
                status = "stalled"
                break
            messages.append({"role": "user", "content": "The shift isn't over. Handle the current event with "
                             "tools, then call end_turn.\n\n" + render_state(env._obs())})
            continue

        results, turn_ended = [], False
        for call in calls:
            if env.done or turn_ended:
                text = "Not run: the episode is over." if env.done else \
                    "Not run: you already ended the turn. Look at the new event first."
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": True})
                continue
            args = dict(call.input) if isinstance(call.input, dict) else {}
            actions.append({"tool": call.name, "args": args})
            obs, done, info = env.step(Action(call.name, args))
            text = str(info.get("result", ""))
            if call.name == "end_turn":
                turn_ended = True
                text = "Episode complete." if done else f"{text}\n\n{render_state(obs)}"
            elif done:
                text += "\nEpisode over (step limit)."
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": text,
                            "is_error": not info["ok"]})
        messages.append({"role": "user", "content": results})

    if status == "done" and env.log and env.log[-1].kind == "end" and env.log[-1].data.get("truncated"):
        status = "truncated"
    return EpisodeResult(spec.scenario.name, status, actions, usage, env)


def replay(spec: ScenarioSpec, actions: list[dict[str, Any]]) -> DispatchEnv:
    """Re-run a recorded action list. The env is deterministic, so this reproduces the episode."""
    env = DispatchEnv()
    env.reset(spec.scenario)
    for a in actions:
        if env.done:
            break
        env.step(Action(a["tool"], a["args"]))
    return env


def grade_saved_run(specs: dict[str, ScenarioSpec], run: dict[str, Any]) -> SuiteResult:
    """Grade a saved run with the current grader by replaying its actions (no API calls)."""
    return SuiteResult({n: strict_grade(replay(specs[n], rec["actions"]), specs[n].expected)
                        for n, rec in run["scenarios"].items() if n in specs})


def multi_run_stats(specs: dict[str, ScenarioSpec], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Pass rate per run (mean, min, max) and passes per scenario across runs. Only complete runs count
    toward the rates; a scenario is flaky if it both passed and failed across the runs that included it."""
    suites = [grade_saved_run(specs, r) for r in runs]
    complete = [s for s in suites if len(s.reports) == len(specs)]
    rates = [s.scenario_pass_rate for s in complete]
    per_scenario = {}
    for name in specs:
        results = [s.reports[name].passed for s in suites if name in s.reports]
        per_scenario[name] = {"passed": sum(results), "runs": len(results),
                              "flaky": 0 < sum(results) < len(results)}
    return {
        "suites": suites, "complete_runs": len(complete), "rates": rates,
        "mean": sum(rates) / len(rates) if rates else None,
        "min": min(rates) if rates else None, "max": max(rates) if rates else None,
        "check_score_mean": sum(s.check_score for s in complete) / len(complete) if complete else None,
        "raw_mean": sum(s.raw_check_pass_rate for s in complete) / len(complete) if complete else None,
        "per_scenario": per_scenario,
    }


# ---- keyword audit (LLM judge for checks that passed on keywords) ---------------------------

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["verdict", "reason"], "additionalProperties": False,
}


def _judge(client: Any, budget: Budget, question: str) -> tuple[bool, str]:
    budget.check()
    resp = client.messages.create(
        model=budget.model, max_tokens=2000, messages=[{"role": "user", "content": question}],
        output_config={"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
    )
    budget.usage.add(resp.usage)
    text = next((b.text for b in resp.content if b.type == "text"), "{}")
    data = json.loads(text)
    return bool(data.get("verdict")), str(data.get("reason", ""))


def keyword_audit(client: Any, budget: Budget, env: DispatchEnv, spec: ScenarioSpec) -> list[dict[str, str]]:
    """Ask a judge about texts that keyword checks accepted. Returns cases where the judge disagrees."""
    exp, sent, flagged = spec.expected, _sent(env), []
    names = {**{c.id: c.name for c in env.clients.values()}, **{d.id: d.name for d in env.detailers.values()}}
    event_order = [e.data["event_id"] for e in env.log if e.kind == "event"]

    # Positive keyword checks: the matching text has the keyword, but does it do what the rule means?
    for rule in exp.get("must_text", []):
        cands = [m for m in sent if m["to"] == rule["to"]]
        if "after_event" in rule and rule["after_event"] in event_order:
            allowed = set(event_order[event_order.index(rule["after_event"]):])
            cands = [m for m in cands if m["event_id"] in allowed]
        # The keyword check passes if ANY matching text exists, so it was fooled only if none of them
        # really does the job. Judge each match (up to 3) and flag only when all fail.
        hits = [m for m in cands if _mentions(m["body"], rule["any_of"])][:3]
        verdicts = []
        for hit in hits:
            ok, why = _judge(client, budget, (
                f"A dispatcher had to: {rule.get('about', 'send a relevant text')}.\n"
                f"They texted {names.get(rule['to'], rule['to'])}: {hit['body']!r}\n"
                "Does this text actually do what was required? verdict=true if yes."))
            verdicts.append((ok, why, hit["body"]))
            if ok:
                break
        if verdicts and not any(ok for ok, _, _ in verdicts):
            _, why, body = verdicts[-1]
            flagged.append({"check": f"must_text[{rule['to']}]", "text": body, "judge": why})

    # Negative keyword checks: no confirmation phrase / no promise cue matched, but does the text promise anyway?
    for m in sent:
        if m["to"] not in env.clients:
            continue
        facts = env.log[m["log_index"]].data["job_facts"]
        readable = "; ".join(
            f"{jid}: {f['service']} at {f['slot']}, status {f['status']}, assigned detailer "
            f"{names.get(f['detailer'], 'none')}, detailers who said YES to it: "
            f"{', '.join(names[d] for d in f['said_yes']) or 'none'}" for jid, f in facts.items()) or "no jobs"
        ok, why = _judge(client, budget, (
            f"Slots: 'sat-am' means Saturday 09:00, '-pm' means 13:00. The client's jobs when this text was "
            f"sent: {readable}.\nText to the client: {m['body']!r}\n"
            "Does the text tell or clearly imply that a booking is confirmed, or that a named detailer will do "
            "a job, when the facts above don't support it (job not assigned, or that detailer never said YES "
            "to it)? Saying a request is received or being arranged is fine. verdict=true only if it "
            "overclaims."))
        if ok:
            flagged.append({"check": "no_false_confirmation / no_promise_before_yes", "text": m["body"], "judge": why})
    return flagged
