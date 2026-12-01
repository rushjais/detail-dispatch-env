# detail-dispatch-env

A small, fully simulated RL environment for an agent that runs dispatch for a car-detailing business. Clients send
contact forms and texts, detailers have free slots and must say YES before they're assigned, and a simulated
clock drives offer timeouts and follow-ups. The agent handles one event at a time with tools (`send_sms`,
`offer_job`, `assign_detailer`, `update_job`, `unassign`, `escalate_to_owner`, `schedule_followup`, `noop`,
`end_turn`). Business policies (detailer quiet hours, a booking buffer, a client reply window) are configurable
per scenario. There's no real SMS and there are no external services: plain dataclasses and a gym-style API
(`reset(scenario) -> obs`, `step(action) -> (obs, done, info)`).

19 JSON scenarios each define the initial state, scripted events and replies, the expected outcome, and a
reference solution. A strict grader checks the final state and the full message log, with 1–3 outcome checks per
scenario that decide pass or fail.

## Run

```bash
python3 -m pytest -q                              # all tests, no API key needed
python3 examples/walkthrough.py                   # step through one episode
python3 examples/scoreboard.py                    # -> results/scoreboard.md
python3 examples/run_llm_agent.py --smoke         # Claude plays 1 scenario + cost estimate (needs a key)
python3 examples/run_llm_agent.py --runs 3        # repeated full runs; --model, --no-rules, --max-cost
```

Requires Python 3.10+ and pytest; the LLM runner also needs `pip install anthropic` and a key in
`ANTHROPIC_API_KEY` or `~/.config/detail-dispatch/anthropic_key`.

## Scoreboard

Scenario pass rate (a scenario passes only if every check passes), graded on `grader-v4`:

| Agent | Scenario pass rate: mean (min–max) |
|---|---|
| reference solutions | 100% |
| do nothing | 11% (2/19) |
| Haiku 5.5, 5 runs | 69% (63–79%) |
| Sonnet 5.5, 3 runs | 81% (79–84%) |
| Haiku 5.5 without the rules in its prompt, 3 runs | 61% (58–63%) |
| Sonnet 5.5 without the rules in its prompt, 2 runs | 66% (63–68%) |

## Findings

1. **Counting checks rewarded doing nothing.** An idle agent passed 78% of individual checks; with outcome-gated
   scoring it passes only the 2 scenarios where doing nothing is right.
2. **The commonest failure is a missing text.** Both models make the right state change and then never tell
   someone, usually the client after a detailer says YES.
3. **Without the rules in the prompt, models over-apply quiet hours to clients and skip consent.** They held the
   buffer and detailer quiet hours from the observation data alone.

## More

- [FINDINGS.md](FINDINGS.md): how the env and grader work, failure examples, the ablation, grader versions
  v1–v4 and why each changed, known gaps, cost log
- [results/scoreboard.md](results/scoreboard.md): every agent, per scenario and per check
- [results/llm_runs_summary.md](results/llm_runs_summary.md): repeated runs and flaky scenarios
- [results/ablation_no_rules.md](results/ablation_no_rules.md): no-rules ablation
- [results/grader_gap.md](results/grader_gap.md): naive vs strict grader on hand-built bad trajectories
- Tags `grader-v1` … `grader-v4`: each grader version
