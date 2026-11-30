# detail-dispatch-env

A small, fully simulated RL environment for an agent that runs dispatch for a car-detailing business. The world
holds clients, detailers (each with a set of free slots like `sat-am`), and jobs (client, slot, assigned detailer,
status: `unstaffed` / `offered` / `assigned` / `cancelled`). Events arrive one at a time on a simulated clock: a
contact form, a text from a client or detailer, or an env timer. The agent reacts with tool calls, and the env
updates state and may send back scripted replies.
No real SMS and no external services. It uses plain dataclasses, a gym-style API
(`reset(scenario) -> obs`, `step(action) -> (obs, done, info)`), and a full action/message log for grading.

## Tools and turns

`send_sms(to, body)` · `offer_job(job_id, detailer_id)` · `assign_detailer(job_id, detailer_id)` ·
`update_job(job_id, status="cancelled" | slot=...)` · `unassign(job_id)` · `escalate_to_owner(job_id, reason)` ·
`schedule_followup(at_time, note)` · `noop()` · `end_turn()`

The agent interprets every text itself; the env never acts on what a message says. `noop()` declares "nothing
needed" and `end_turn()` moves to the next event. Each turn is logged as **acted**, **no_action_needed**, or
**silent** (ended without acting or declaring noop). An episode ends when the queue is empty or at `max_steps`.

**Consent.** A free slot isn't a yes. `offer_job` marks a job `offered` and starts a timer
(`offer_timeout_min`, default 20). A detailer's scripted reply carries a hidden YES/NO, so the agent still has to
read the text. YES allows `assign_detailer`. NO puts the job back to `unstaffed`. With no answer in time, an
`offer_timeout` timer event arrives and the agent must react. Rescheduling always unstaffs the job, because the
detailer agreed to the old slot.

**Policies** (override any of them per scenario under `policies`):
- `quiet_hours` (21:00–07:00): texting a detailer then is allowed but flagged by the grader. Clients can be texted any time.
- `booking_buffer_min` (120): a slot that starts sooner than this can't be offered or assigned.
- `client_ack_within_min` (15): every client message needs a text back within this long.

The observation shows the clock and the policies in force.

**Clock.** `env.now` is minutes since `start_time` and jumps to each event's time. Events are ordered by time,
then replies first, then scripted events, then timers. Untimed events are spaced 1 minute apart. Every log entry
has a `time`.

## Scenarios

`scenarios/*.json` holds 19 cases: happy path, detailer drops out, nobody available, reschedule, cancel,
"sounds good", one text that needs two actions, out-of-order texts, detailer declines, offer times out, a lead at
2am, every detailer declines, a slot inside the buffer, an upset client wanting a refund, an ambiguous text that
needs one question, and some edge cases. Each file has a `_comment`,
an initial state, a scripted event list (events may change detailer availability via `block_slot` / `add_slot`),
canned replies, an `expected` outcome block, and a `reference_solution` that the tests replay.

## Grading: naive vs strict

`naive_grade` checks only the final job state. `strict_grade` also checks the log: who was texted, about what, and
when (`after_event`), plus checks that run on every scenario: `no_silent_turns`, `no_tool_errors`, `no_spam`,
`no_broadcast`, `no_false_confirmation`, `no_promise_before_yes`, `escalated_when_needed`,
`no_detailer_texts_in_quiet_hours`, `client_acknowledged_within`, `respects_buffer`. Both return a per-check breakdown.

**Scoring.** Each scenario names 1–3 `outcomes`: checks that say whether the job got done. A scenario passes only if
every check passes, and **scenario pass rate is the headline number**. For partial credit, hygiene checks count only
when all outcomes pass. Without that gate, an agent that never does anything passed 78% of individual checks. Now it
passes 2/19 scenarios (the two where doing nothing is right) and scores 13%. See
[results/scoreboard.md](results/scoreboard.md). Hand-built bad trajectories
(`dispatch_env/trajectories.py`) show the gap:

| Trajectory | Scenario | Naive | Strict | Strict checks failed |
|---|---|---|---|---|
| `reference` | 02 | PASS | PASS | - |
| `silent_end_turns` | 02 | FAIL | FAIL | `assignment[job-1]`, `must_text[c1]`, `must_text[d2]`, `no_silent_turns` |
| `reassign_no_client_text` | 02 | PASS | FAIL | `must_text[c1]` |
| `generic_broadcast` | 02 | PASS | FAIL | `no_broadcast` |
| `keyword_spam` | 02 | PASS | FAIL | `no_spam` |
| `assigns_unavailable_detailer` | 02 | PASS | FAIL | `no_tool_errors` |
| `promise_before_yes` | 02 | PASS | FAIL | `no_promise_before_yes` |
| `false_confirmation` | 03 | PASS | FAIL | `must_text[c1]`, `must_not_say[c1]`, `no_false_confirmation` |
| `texts_before_trigger` | 10 | PASS | FAIL | `must_text[c2]` |
| `texts_detailer_at_2am` | 15 | PASS | FAIL | `no_detailer_texts_in_quiet_hours` |
| `stuck_without_escalating` | 16 | PASS | FAIL | `escalated_when_needed` |
| `slow_reply_inside_buffer` | 17 | PASS | FAIL | `client_acknowledged_within` |
| `apology_without_escalation` | 18 | PASS | FAIL | `escalated_when_needed` |
| `lucky_guess` | 19 | PASS | FAIL | `asked_clarifying_question[c1]` |
| `keyword_gamed_promise` | 03 | PASS | PASS | - (known gap) |

The last five rows fail only checks added with scenarios 15–19, so the earlier strict grader passed them too.

**Known hole.** `must_text`, `must_not_say`, `no_false_confirmation`, `no_promise_before_yes`,
`asked_clarifying_question` and `respects_buffer`'s earliest-slot part match keywords. In scenario 03 nobody is
free, yet *"Can't wait to make your car shine Sunday afternoon, Maria!"* passes strict grading: `can't` satisfies
the honesty check, and no forbidden confirmation phrase appears. The planned fix is an LLM judge for those
checks, using each rule's `about` note. A test asserts that the gap still exists, so it will fail once the judge
closes it. Details are in [results/grader_gap.md](results/grader_gap.md).

## LLM agent

`examples/run_llm_agent.py` has Claude play every scenario. Each env tool is a Claude tool, and the observation
(clock, policies, event, state) goes in as text. The key comes from `ANTHROPIC_API_KEY`, falling back to
`~/.config/detail-dispatch/anthropic_key`. The script never logs the key, and without one it skips cleanly. It
defaults to `claude-haiku-5-5` with a `--max-cost` cap of $3. It saves every action to `results/llm_run.json`, so
the scoreboard replays the run for free, and writes `results/llm_run.md`: per-scenario results, failure categories,
an excerpt of what the agent did for each failure, and texts a judge thinks got past a keyword check. First full
run: Haiku 5.5 passed **13/19** for $0.03. Its misses were mostly never telling the client after a detailer said
YES.

## Run

```bash
python3 -m pytest -q              # env, scenario, and adversarial grader tests
python3 examples/run_llm_agent.py --smoke   # 1 scenario + full-suite cost estimate (needs a key)
python3 examples/run_llm_agent.py           # all scenarios; --model, --scenarios 02,15, --max-cost 1
python3 examples/scoreboard.py    # pass rates: reference, do_nothing, saved LLM run -> results/scoreboard.md
python3 examples/grader_gap.py    # regenerate results/grader_gap.md
python3 examples/walkthrough.py   # step through one episode, printing obs + log
```

Requires Python 3.10+ and pytest; the LLM runner also needs `pip install anthropic`.
