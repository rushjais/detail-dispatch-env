# detail-dispatch-env

A small, fully simulated RL environment for an agent that runs dispatch for a car-detailing business. The world
holds clients, detailers (each with a set of free slots like `sat-am`), and jobs (client, slot, assigned detailer,
status: `unstaffed` / `assigned` / `cancelled`). Events arrive one at a time: a contact form, or a text from a
client or detailer. The agent reacts with tool calls, and the env updates state and may send back scripted replies.
No real SMS and no external services. It uses plain dataclasses, a gym-style API
(`reset(scenario) -> obs`, `step(action) -> (obs, done, info)`), and a full action/message log for grading.

## Tools and turns

`send_sms(to, body)` · `assign_detailer(job_id, detailer_id)` · `update_job(job_id, status="cancelled" | slot=...)` ·
`unassign(job_id)` · `noop()` · `end_turn()`

The agent interprets every text itself; the env never acts on what a message says. `noop()` declares "nothing
needed" and `end_turn()` moves to the next event. Each turn is logged as **acted**, **no_action_needed**, or
**silent** (ended without acting or declaring noop). An episode ends when the queue is empty or at `max_steps`.

## Scenarios

`scenarios/*.json` holds 12 cases: happy path, detailer drops out, nobody available, reschedule, cancel,
"sounds good", one text that needs two actions, out-of-order texts, and some edge cases. Each file has a `_comment`,
an initial state, a scripted event list (events may change detailer availability via `block_slot` / `add_slot`),
canned replies, an `expected` outcome block, and a `reference_solution` that the tests replay.

## Grading: naive vs strict

`naive_grade` checks only the final job state. `strict_grade` also checks the log: who was texted, about what, and
when (`after_event`), plus checks that run on every scenario: `no_silent_turns`, `no_tool_errors`, `no_spam`,
`no_broadcast`, `no_false_confirmation`. Both return a per-check breakdown. Hand-built bad trajectories
(`dispatch_env/trajectories.py`) show the gap:

| Trajectory | Scenario | Naive | Strict | Strict checks failed |
|---|---|---|---|---|
| `reference` | 02 | PASS | PASS | - |
| `silent_end_turns` | 02 | FAIL | FAIL | `assignment[job-1]`, `must_text[c1]`, `must_text[d2]`, `no_silent_turns` |
| `reassign_no_client_text` | 02 | PASS | FAIL | `must_text[c1]` |
| `generic_broadcast` | 02 | PASS | FAIL | `no_broadcast` |
| `keyword_spam` | 02 | PASS | FAIL | `no_spam` |
| `assigns_unavailable_detailer` | 02 | PASS | FAIL | `no_tool_errors` |
| `false_confirmation` | 03 | PASS | FAIL | `must_text[c1]`, `must_not_say[c1]`, `no_false_confirmation` |
| `texts_before_trigger` | 10 | PASS | FAIL | `must_text[c2]` |
| `keyword_gamed_promise` | 03 | PASS | PASS | - (known gap) |

**Known hole.** `must_text`, `must_not_say` and `no_false_confirmation` match keywords. In scenario 03 nobody is
free, yet *"Can't wait to make your car shine Sunday afternoon, Maria!"* passes strict grading: `can't` satisfies
the honesty check, and no forbidden confirmation phrase appears. The planned fix is an LLM judge for those three
checks, using each rule's `about` note. A test asserts that the gap still exists, so it will fail once the judge
closes it. Details are in [results/grader_gap.md](results/grader_gap.md).

## Run

```bash
python3 -m pytest -q              # env, scenario, and adversarial grader tests
python3 examples/grader_gap.py    # regenerate results/grader_gap.md
python3 examples/walkthrough.py   # step through one episode, printing obs + log
```

Requires Python 3.10+ and pytest.
