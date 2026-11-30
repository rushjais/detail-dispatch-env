"""Load scenario JSON files from scenarios/.

File shape:
  _comment            what the scenario tests (ignored by the env)
  name, max_steps, start_time (default "mon 09:00"), offer_timeout_min (default 20)
  policies            overrides for models.DEFAULT_POLICIES (quiet_hours, booking_buffer_min, ...)
  initial_state       {clients, detailers, jobs}
  events              [{kind, sender, body?, form?, effects?, time?}]  time: minutes or "sat 09:15"
  replies             {contact_id: [reply, ...]}  reply: str or {body, consent?, delay_min?}
  expected            outcome spec, see grading.check_outcome
  reference_solution  one known-good action list (for tests; never show it to the agent)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import DEFAULT_START, Action, Client, Detailer, Event, Job, Scenario

SCENARIO_DIR = Path(__file__).resolve().parents[1] / "scenarios"


@dataclass
class ScenarioSpec:
    scenario: Scenario
    expected: dict[str, Any]
    reference_solution: list[Action]
    comment: str = ""


def load_scenario(path: str | Path) -> ScenarioSpec:
    raw = json.loads(Path(path).read_text())
    state = raw.get("initial_state", {})
    scenario = Scenario(
        name=raw["name"],
        clients=[Client(**c) for c in state.get("clients", [])],
        detailers=[Detailer(**{**d, "availability": set(d.get("availability", []))}) for d in state.get("detailers", [])],
        jobs=[Job(**j) for j in state.get("jobs", [])],
        events=[Event(**e) for e in raw.get("events", [])],
        replies=raw.get("replies", {}),
        max_steps=raw.get("max_steps", 50),
        start_time=raw.get("start_time", DEFAULT_START),
        offer_timeout_min=raw.get("offer_timeout_min", 20),
        policies=raw.get("policies", {}),
    )
    reference = [Action(a["tool"], a.get("args", {})) for a in raw.get("reference_solution", [])]
    return ScenarioSpec(scenario, raw.get("expected", {}), reference, raw.get("_comment", ""))


def load_all(directory: str | Path = SCENARIO_DIR) -> dict[str, ScenarioSpec]:
    return {p.stem: load_scenario(p) for p in sorted(Path(directory).glob("*.json"))}
