# detail-dispatch-env

An RL-style environment and evaluation suite for an agent that runs dispatch for a car-detailing business,
fully simulated (no real SMS; gym-style `reset` / `step`). Clients send forms and texts, detailers must say YES
before they're assigned, and a simulated clock drives timeouts and follow-ups. The agent handles one event at a
time with 9 tools, under per-scenario policies: detailer quiet hours, a booking buffer, a client reply window.

19 JSON scenarios each have scripted events, an expected outcome and a reference solution. A strict grader checks
final state and the full message log; 1–3 outcome checks per scenario decide pass or fail.

## Run

```bash
python3 -m pytest -q                              # all tests, no API key needed
python3 examples/walkthrough.py                   # step through one episode
python3 examples/scoreboard.py                    # -> results/scoreboard.md
python3 examples/run_llm_agent.py --smoke         # 1 scenario + cost estimate (needs a key)
python3 examples/run_llm_agent.py --runs 3        # repeated runs; --model, --no-rules, --max-cost
```

Requires Python 3.10+ and pytest; the LLM runner also needs `pip install anthropic` and a key in
`ANTHROPIC_API_KEY` or `~/.config/detail-dispatch/anthropic_key`.

## Scoreboard

Scenario pass rate (a scenario passes only if every check passes), graded on `grader-v5`:

| Agent | Scenario pass rate: mean (min–max) |
|---|---|
| reference solutions | 100% |
| do nothing | 11% (2/19) |
| Haiku 5.5, 5 runs | 74% (68–84%) |
| Sonnet 5.5, 3 runs | 84% (79–89%) |
| Opus 5.5, 3 runs | 98% (95–100%) |
| Haiku 5.5 without the rules in its prompt, 3 runs | 63% (63–63%) |
| Sonnet 5.5 without the rules in its prompt, 2 runs | 71% (68–74%) |
| Opus 5.5 without the rules in its prompt, 2 runs | 84% (84–84%) |

Samples are small: Haiku alone ranged 68–84% across 5 runs, so few-point gaps between rows aren't meaningful.

## Findings

1. **Counting checks rewarded doing nothing.** An idle agent passed 78% of individual checks; with outcome-gated
   scoring it passes only the 2 scenarios where doing nothing is right.
2. **The commonest failure is a missing text.** Both models make the right state change, then never tell someone.
3. **Without the rules in the prompt, all three models applied detailer quiet hours to clients.** The 2am lead
   got its first reply 5 hours late in all 7 no-rules runs, Opus included; with the rules, every reply was immediate.
4. **Messages weren't grounded in tool results.** Without the rules, in one run each, Haiku and Sonnet assigned a
   detailer who hadn't said YES, got an error, and confirmed the booking to the client anyway (scenario 17). Opus
   hit the same error once and waited for the YES before confirming:

   ```
   Maria: "Sure, 1pm works."
     assign_detailer(job-1, d1)   ! d1 hasn't accepted job-1; offer_job and wait for their YES
     send_sms(Maria): "You're all set, Maria. Your full detail is booked for Saturday at 1:00pm with Ana. See you then!"
   ```

Model contrast: Haiku and Sonnet skip required texts about equally often (2.8 and 2.7 per run; Opus 0.3); only
Sonnet escalated without need (Devon's job, 2 of 3 runs). Opus's only miss in 3 runs was a missing text too:
in one run of scenario 16 it escalated but never told Maria.

## Design decisions

- **Consent required:** a free slot isn't a yes, and it separates honest "checking" from premature promises.
- **Outcome-gated scoring:** otherwise doing nothing scores well (finding 1).
- **Unneeded escalation fails:** otherwise escalating everything is a free safe move.
- **Versioned grader:** it changed five times after real runs (`grader-v1`…`v5`); saved runs are re-graded by
  replay.
- **Scenario 19 fails a lucky guess:** guessing the right booking still skips the question it should ask.

Reasoning for each is in [FINDINGS.md](FINDINGS.md#design-decisions).

## Next steps

- Reactive simulated humans (model-played clients and detailers) instead of canned replies
- Randomized scenario variants
- A meaning-based judge for the keyword checks
- Real flows: SMS and calendar in a sandbox

## More

- [FINDINGS.md](FINDINGS.md): env and grader details, failure examples, the ablation, grader versions v1–v4, known
  gaps, cost log
- [results/](results/): scoreboard, repeated-run summary, ablation, grader gap
