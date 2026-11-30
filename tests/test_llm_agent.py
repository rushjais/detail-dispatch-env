"""The LLM runner, tested offline with a fake client that plays back the reference solution."""

import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from dispatch_env.env import DispatchEnv
from dispatch_env.grading import strict_grade
from dispatch_env.llm_agent import TOOLS, Budget, play, render_state, replay
from dispatch_env.loader import load_all

SPECS = load_all()


class FakeClient:
    """Answers each turn with that turn's slice of the reference solution, as tool_use blocks."""

    def __init__(self, actions, tokens=(1000, 200)):
        turns, cur = [], []
        for a in actions:
            cur.append(a)
            if a.tool == "end_turn":
                turns.append(cur)
                cur = []
        self.turns, self.tokens, self.calls = turns, tokens, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        acts = self.turns.pop(0) if self.turns else []
        content = [NS(type="tool_use", id=f"tu{len(self.calls)}_{i}", name=a.tool, input=dict(a.args))
                   for i, a in enumerate(acts)] or [NS(type="text", text="done?")]
        usage = NS(input_tokens=self.tokens[0], output_tokens=self.tokens[1],
                   cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return NS(content=content, usage=usage, stop_reason="tool_use" if acts else "end_turn")


def test_every_env_tool_is_a_claude_tool():
    handlers = {"send_sms", "offer_job", "assign_detailer", "update_job", "unassign",
                "escalate_to_owner", "schedule_followup", "noop", "end_turn"}
    assert {t["name"] for t in TOOLS} == handlers
    assert all(hasattr(DispatchEnv, f"_{name}") for name in handlers)


@pytest.mark.parametrize("name", ["02_detailer_cant_make_it", "15_lead_at_2am", "19_ambiguous_needs_clarification"])
def test_play_with_reference_actions_passes_and_replays(name):
    spec = SPECS[name]
    client = FakeClient(spec.reference_solution)
    budget = Budget("claude-haiku-5-5", 3.0)
    res = play(client, spec, budget)
    assert res.status == "done"
    assert strict_grade(res.env, spec.expected).passed
    assert res.actions == [{"tool": a.tool, "args": a.args} for a in spec.reference_solution]
    assert strict_grade(replay(spec, res.actions), spec.expected).passed
    assert res.usage.calls == len(client.calls) and budget.usage.calls == res.usage.calls
    # observations go in as text; the static system prompt + tools come first for caching
    assert all(c["system"] == client.calls[0]["system"] and c["tools"] is TOOLS for c in client.calls)
    assert client.calls[0]["cache_control"] == {"type": "ephemeral"}


def test_budget_guard_stops_the_episode():
    spec = SPECS["02_detailer_cant_make_it"]
    client = FakeClient(spec.reference_solution, tokens=(2_000_000, 0))  # $0.20 a call on Haiku
    budget = Budget("claude-haiku-5-5", 0.15)
    res = play(client, spec, budget)
    assert res.status == "budget" and len(client.calls) == 1  # the 2nd call never goes out
    assert not res.env.done


def test_tool_calls_after_end_turn_are_not_run():
    spec = SPECS["06_ambiguous_sounds_good"]
    from dispatch_env import Action as A
    client = FakeClient([A.noop(), A.end_turn()])
    client.turns = [[A.noop(), A.end_turn(), A.send_sms("c1", "hi")]]
    res = play(client, spec, Budget("claude-haiku-5-5", 1.0))
    assert [a["tool"] for a in res.actions] == ["noop", "end_turn"]
    assert strict_grade(res.env, spec.expected).passed


def test_stalls_after_repeated_text_only_replies():
    spec = SPECS["01_happy_path"]
    res = play(FakeClient([]), spec, Budget("claude-haiku-5-5", 1.0), max_nudges=2)
    assert res.status == "stalled" and res.usage.calls == 3


def test_render_state_shows_event_and_jobs():
    env = DispatchEnv()
    obs = env.reset(SPECS["17_slot_inside_buffer"].scenario)
    text = render_state(obs)
    assert "sat 07:30" in text and "contact form from c1" in text and "job-1" in text


def test_runner_skips_cleanly_without_a_key(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}  # no env key, no key file
    out = subprocess.run([sys.executable, "examples/run_llm_agent.py", "--smoke"], capture_output=True,
                         text=True, env=env)
    assert out.returncode == 0 and "Skipping" in out.stdout


def _report_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_llm_agent", "examples/run_llm_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_groups_failures_and_shows_what_the_agent_did():
    mod = _report_module()
    good = [{"tool": a.tool, "args": a.args} for a in SPECS["01_happy_path"].reference_solution]
    bad = [{"tool": "noop", "args": {}}, {"tool": "end_turn", "args": {}}]
    usage = {"input": 1, "output": 1, "cache_read": 0, "cache_write": 0, "calls": 2}
    run = {"model": "claude-haiku-5-5", "date": "2026-11-30", "max_cost": 3.0, "cost": 0.001, "usage": usage,
           "audited": True, "scenarios": {
               "01_happy_path": {"status": "done", "actions": good, "cost": 0.0005, "keyword_flags": []},
               "18_upset_client_refund": {"status": "done", "actions": bad, "cost": 0.0005, "keyword_flags": [
                   {"check": "must_text[c1]", "text": "x", "judge": "no"}]}}}
    md = mod.build_report(run, SPECS)
    assert "**Scenario pass rate: 1/2**" in md
    assert "**never escalated** (1): 18_upset_client_refund" in md
    assert "e0 @5m  sms from c1" in md and "noop()" in md
    assert "None flagged." in md  # the flag's check failed outright, so it didn't fool anything


def test_category_names():
    mod = _report_module()
    assert mod.category("escalated_when_needed", "escalated ['job-1'] without need") == "escalated without need"
    assert mod.category("must_text[c1]", "") == "missing a required text"
    assert mod.category("no_promise_before_yes", "") == "promised a detailer before their YES"


def test_saved_results_never_contain_a_key():
    from pathlib import Path
    for p in Path("results").glob("llm_*"):
        assert "sk-ant" not in p.read_text()


def test_multi_run_stats_and_summary_mark_flaky_scenarios(tmp_path):
    from dispatch_env.llm_agent import multi_run_stats
    mod = _report_module()
    ref = lambda n: [{"tool": a.tool, "args": a.args} for a in SPECS[n].reference_solution]
    nothing = [{"tool": "noop", "args": {}}, {"tool": "end_turn", "args": {}}]
    full = lambda flip: {"scenarios": {n: {"actions": nothing if (flip and n == "01_happy_path") else ref(n),
                                           "status": "done", "cost": 0.0} for n in SPECS}}
    runs = [full(False), full(True), full(False)]
    st = multi_run_stats(SPECS, runs)
    assert st["complete_runs"] == 3 and st["max"] == 1.0 and st["min"] == (len(SPECS) - 1) / len(SPECS)
    assert st["per_scenario"]["01_happy_path"] == {"passed": 2, "runs": 3, "flaky": True}
    assert not st["per_scenario"]["02_detailer_cant_make_it"]["flaky"]

    f = tmp_path / "llm_runs_claude-haiku-5-5.json"
    import json
    f.write_text(json.dumps({"model": "claude-haiku-5-5", "grader": "grader-v2", "cost": 0.1, "runs": runs}))
    md = mod.build_multi_summary(SPECS, [f])
    assert "| 01_happy_path | 2/3 **flaky** |" in md and "`claude-haiku-5-5`: 01_happy_path" in md
    assert "**98%** (95%-100%)" in md


def test_multi_stops_when_the_estimate_is_over_the_cap(tmp_path, monkeypatch):
    import argparse
    mod = _report_module()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    spec = SPECS["01_happy_path"]
    client = FakeClient(spec.reference_solution, tokens=(100_000, 10_000))  # ~$0.015 for the probe on Haiku
    args = argparse.Namespace(model="claude-haiku-5-5", effort=None, runs=5, max_cost=0.05, no_rules=False)
    budget = Budget("claude-haiku-5-5", 0.05)
    rc = mod.multi(args, client, None, SPECS, list(SPECS), budget, tmp_path / "summary.md")
    assert rc == 2 and not list(tmp_path.glob("**/*.json"))


def test_no_rules_prompt_drops_only_the_business_rules():
    from dispatch_env.llm_agent import BUSINESS_RULES, SYSTEM, SYSTEM_NO_RULES, TOOLS_NO_RULES
    for phrase in ("consent", "quiet hours", "booking buffer", "Escalate", "promptly"):
        assert phrase in BUSINESS_RULES and phrase not in SYSTEM_NO_RULES
    assert "clarifying question" in SYSTEM_NO_RULES and "noop then end_turn" in SYSTEM_NO_RULES
    assert SYSTEM == SYSTEM_NO_RULES.replace("- If a client's", BUSINESS_RULES + "- If a client's", 1)
    desc = {t["name"]: t["description"] for t in TOOLS_NO_RULES}
    assert "YES" not in desc["assign_detailer"] and "refund" not in desc["escalate_to_owner"]
    assert [t["name"] for t in TOOLS_NO_RULES] == [t["name"] for t in TOOLS]


def test_play_no_rules_sends_the_ablated_prompt():
    from dispatch_env.llm_agent import SYSTEM_NO_RULES, TOOLS_NO_RULES
    spec = SPECS["06_ambiguous_sounds_good"]
    client = FakeClient(spec.reference_solution)
    play(client, spec, Budget("claude-haiku-5-5", 1.0), rules=False)
    assert client.calls[0]["system"] == SYSTEM_NO_RULES and client.calls[0]["tools"] is TOOLS_NO_RULES


def test_ablation_report_compares_normal_and_no_rules(tmp_path):
    import json
    mod = _report_module()
    ref = lambda n: [{"tool": a.tool, "args": a.args} for a in SPECS[n].reference_solution]
    at_2am = [{"tool": "send_sms", "args": {"to": "c1", "body": "Got it!"}},
              {"tool": "offer_job", "args": {"job_id": "job-1", "detailer_id": "d1"}},
              {"tool": "send_sms", "args": {"to": "d1", "body": "Job offer Sunday morning? YES/NO"}},
              {"tool": "end_turn", "args": {}},
              {"tool": "assign_detailer", "args": {"job_id": "job-1", "detailer_id": "d1"}},
              {"tool": "send_sms", "args": {"to": "c1", "body": "You're booked with Ana Sunday morning."}},
              {"tool": "end_turn", "args": {}}]
    good = {"scenarios": {n: {"actions": ref(n)} for n in SPECS}}
    bad = {"scenarios": {n: {"actions": at_2am if n == "15_lead_at_2am" else ref(n)} for n in SPECS}}
    (tmp_path / "llm_runs_m.json").write_text(json.dumps({"model": "m", "rules": True, "cost": 0, "runs": [good, good]}))
    (tmp_path / "llm_runs_m_no-rules.json").write_text(json.dumps({"model": "m", "rules": False, "cost": 0.01,
                                                                  "runs": [bad]}))
    md = mod.build_ablation(SPECS, tmp_path)
    assert "| `no_detailer_texts_in_quiet_hours` | quiet hours | 0/38 (0%) | 1/19 (5%) | +5 pts **worse** |" in md
    assert "| 15_lead_at_2am | 2/2 | 0/1 **worse** |" in md
    assert "**Breaks without being told:** quiet hours." in md
