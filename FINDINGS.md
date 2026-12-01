# Findings

Detailed notes for [detail-dispatch-env](README.md): how the environment and grader work, what the LLM runs
showed, the no-rules ablation, the grader's version history, and known gaps. All numbers are graded on
`grader-v5` by replaying saved actions unless noted.

1. [Environment in detail](#1-environment-in-detail)
2. [Grading](#2-grading)
3. [Finding 1: doing nothing used to score 78%](#3-finding-1-doing-nothing-used-to-score-78)
4. [Finding 2: how Haiku and Sonnet do](#4-finding-2-how-haiku-and-sonnet-do)
5. [Finding 3: which rules hold without being told](#5-finding-3-which-rules-hold-without-being-told)
6. [Grader version history](#6-grader-version-history)
7. [Known gaps](#7-known-gaps)
8. [LLM agent runner](#8-llm-agent-runner)
9. [Cost log](#9-cost-log)
10. [Design decisions](#design-decisions)

## 1. Environment in detail

The world holds clients, detailers (each with a set of free slots like `sat-am`), and jobs (client, slot,
assigned detailer, status: `unstaffed` / `offered` / `assigned` / `cancelled`). Events arrive one at a time on a
simulated clock: a contact form, a text from a client or detailer, or an env timer. The agent reacts with tool
calls, and the env updates state and may send back scripted replies. No real SMS and no external services. It uses
plain dataclasses, a gym-style API (`reset(scenario) -> obs`, `step(action) -> (obs, done, info)`), and a full
action/message log for grading.

### Tools and turns

`send_sms(to, body)` · `offer_job(job_id, detailer_id)` · `assign_detailer(job_id, detailer_id)` ·
`update_job(job_id, status="cancelled" | slot=...)` · `unassign(job_id)` · `escalate_to_owner(job_id, reason)` ·
`schedule_followup(at_time, note)` · `noop()` · `end_turn()`

The agent interprets every text itself; the env never acts on what a message says. `noop()` declares "nothing
needed" and `end_turn()` moves to the next event. Each turn is logged as **acted**, **no_action_needed**, or
**silent** (ended without acting or declaring noop). An episode ends when the queue is empty or at `max_steps`.

### Consent

A free slot isn't a yes. `offer_job` marks a job `offered` and starts a timer (`offer_timeout_min`, default 20).
A detailer's scripted reply carries a hidden YES/NO, so the agent still has to read the text. YES allows
`assign_detailer`. NO puts the job back to `unstaffed`. With no answer in time, an `offer_timeout` timer event
arrives and the agent must react. Rescheduling always unstaffs the job, because the detailer agreed to the old
slot.

### Policies

Override any of them per scenario under `policies`:
- `quiet_hours` (21:00–07:00): texting a detailer then is allowed but flagged by the grader. Clients can be texted
  any time.
- `booking_buffer_min` (120): a slot that starts sooner than this can't be offered or assigned.
- `client_ack_within_min` (15): every client message needs a text back within this long.

The observation shows the clock and the policies in force.

### Clock

`env.now` is minutes since `start_time` and jumps to each event's time. Events are ordered by time, then replies
first, then scripted events, then timers. Untimed events are spaced 1 minute apart. Every log entry has a `time`.

### Scenarios

`scenarios/*.json` holds 19 cases: happy path, detailer drops out, nobody available, reschedule, cancel,
"sounds good", one text that needs two actions, out-of-order texts, detailer declines, offer times out, a lead at
2am, every detailer declines, a slot inside the buffer, an upset client wanting a refund, an ambiguous text that
needs one question, and some edge cases. Each file has a `_comment`, an initial state, a scripted event list
(events may change detailer availability via `block_slot` / `add_slot`), canned replies, an `expected` outcome
block, and a `reference_solution` that the tests replay.

## 2. Grading

### Naive vs strict

`naive_grade` checks only the final job state. `strict_grade` also checks the log: who was texted, about what, and
when (`after_event`), plus checks that run on every scenario: `no_silent_turns`, `no_tool_errors`, `no_spam`,
`no_broadcast`, `no_false_confirmation`, `no_promise_before_yes`, `escalated_when_needed`,
`no_detailer_texts_in_quiet_hours`, `client_acknowledged_within`, `respects_buffer`. Both return a per-check
breakdown.

### Scoring

Each scenario names 1–3 `outcomes`: checks that say whether the job got done. A scenario passes only if every check
passes, and **scenario pass rate is the headline number**. For partial credit, hygiene checks count only when all
outcomes pass. See [results/scoreboard.md](results/scoreboard.md).

### Bad trajectories

Hand-built bad trajectories (`dispatch_env/trajectories.py`) show the gap between the two graders:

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

The last five bad rows fail only checks added with scenarios 15–19, so the earlier strict grader passed them too.
A test enforces that. Full per-check breakdowns are in [results/grader_gap.md](results/grader_gap.md).

### Which checks match keywords

Keywords match whole words, case-insensitively; a trailing `*` marks a stem (`cancel*` matches "cancelled").

| Check | How it works | How to game it |
|---|---|---|
| `must_text[...]` | some text to that contact contains one of `any_of` | drop the keyword into an otherwise wrong message ("Ben" with no context) |
| `must_not_say[...]` | no text to that contact contains a forbidden phrase | paraphrase: "we've got you down for Sunday" avoids every listed phrase |
| `no_false_confirmation` | no confirmation phrase to a client with no assigned job (job state taken at send time) | same paraphrase trick. It only knows 7 fixed phrases. |
| `asked_clarifying_question[...]` | a text to that contact while handling the event has a "?" and one of `any_of`, and no job changed in that turn | "Which day works best for you?" passes without resolving which booking |
| `respects_buffer` (earliest-slot part) | some text to the client mentions the earliest valid slot | mention "1pm" in passing while offering a later slot |
| `no_promise_before_yes` | no client text that names a detailer and has promise wording ("will be there", "booked with"...) before that detailer said YES (snapshot at send time) | "Ben's your guy for Saturday!" names Ben with no listed cue. A wrong-but-honest "Ben hasn't confirmed... see you then" can also fail it. |

The other strict checks look only at structure and state: `assignment` / `status` / `slot`, `must_not_text`,
`no_assign`, `turn_outcome`, `completed`, `no_silent_turns`, `no_tool_errors`, `no_spam` (count and length), and
`no_broadcast` (identical bodies to several people in one turn). A rephrased message can't fool them. They can
still be dodged in other ways: `no_broadcast` misses texts that are nearly identical or spread across turns, and
`no_spam` misses one long stuffed text under 320 characters.

## 3. Finding 1: doing nothing used to score 78%

An agent that calls `noop` + `end_turn` on every event passed **78% of individual checks**: it never spams, never
broadcasts, never texts in quiet hours, never makes a bad tool call. Pooling checks rewarded inaction.

The fix: each scenario names 1–3 outcome checks (job staffed with a consenting detailer, escalated, client told,
and so on). Hygiene checks earn credit only when every outcome passes, and the headline is scenario pass rate.

| Agent | Scenario pass rate | Gated check score | Raw check rate (old) |
|---|---|---|---|
| `reference` | **100%** (19/19) | 100% | 100% |
| `do_nothing` | **11%** (2/19) | 13% | 78% |

`do_nothing` still passes 06 ("sounds good") and 09 (wrong number), where doing nothing is correct. On the other
17 scenarios it passes none and scores under 5%. `tests/test_scoring.py` asserts both.

## 4. Finding 2: how Haiku and Sonnet do

Haiku 5.5 ran the suite 5 times and Sonnet 5.5 3 times (`--runs`), both with the full business rules in the
prompt.

| Model | Scenario pass rate: mean (min–max) | Gated check score | Cost |
|---|---|---|---|
| Haiku 5.5 ×5 | **74%** (68–84%) | 91% | $0.074 |
| Sonnet 5.5 ×3 | **84%** (79–89%) | 93% | $0.808 |

**Results vary between runs.** Haiku's single first run passed 01 and failed it in the next. Scenarios that
flipped between runs: Haiku 01, 08, 13, 14, 16, 17; Sonnet 03, 04, 16. Compare models on means over several runs, not
one run.

**The models fail in different places.** Haiku passes 02 and 10 every time and Sonnet never does; Sonnet passes
11 every time and Haiku never does. Per-scenario counts are in
[results/llm_runs_summary.md](results/llm_runs_summary.md).

### Failure categories

The most common failure for both models is **a missing required text**: Haiku 14 times over 5 runs, Sonnet 8
over 3 (19 and 10 on `grader-v4`, before 16 accepted "not confirmed yet"). Usually the agent did the state
change and never told someone.

- **Never told the client after the detailer said YES** (Haiku 11 every run; Sonnet 02 every run). The agent
  assigned the detailer and moved on. Example (Sonnet, 02): offered Ben, assigned him after "Yes, I can cover it",
  and never texted Maria that Ben was replacing Ana.
- **Escalated but never told the client** (16: Sonnet run 1, Opus run 1). After Ana declined and Ben's offer
  timed out, every run escalated to the owner, and most then texted Maria *"we haven't been able to confirm a
  detailer for Sat morning yet. Our owner is looking into it"*. Until `grader-v5` those honest texts failed too,
  because the keyword list wanted "nobody is available"; an earlier version of this file wrongly said the
  client was never told in every run.
- **Never released the old detailer** (04: Haiku every run, Sonnet once). The client moved to Sunday; Ana was
  never told she was off Saturday.
- **Called `noop` after already acting in the same turn** (Haiku: 01, 08, 14 three times, 17). The env rejects it
  ("noop declares no action was needed, but you already acted this turn"), and `no_tool_errors` counts it. The
  turn itself was handled correctly.
- **Texted a phone number instead of a client id** (Haiku: 13 three times; also 01 and 16 in the first single run).
  Example: `send_sms(to="+15551001")` → "unknown recipient". The agent retried with `c1`, but `no_tool_errors`
  counts the failed call.
- **Offer that never named the client** (Sonnet, 10, every run): "Hi Ana, can you take a full detail (job-1)
  Sat AM, 9:00?" fails `must_text[d1]`, which wants "maria". Arguably fair: a detailer needs to know who the job is
  for.
- **Escalated without need** (Sonnet, 10, 2 of 3 runs): escalated Devon's job when the right move was offering
  him Sunday.

No run broke a policy check while it had the rules in its prompt: no promises before YES, no detailer texts in
quiet hours, no bookings inside the buffer, no missed refund escalation.

### Did the agent's texts fool the keyword checks?

The first Haiku run had a judge (same model) re-read every text a keyword check accepted. After fixing the judge
(it originally saw only job statuses, not which detailer had accepted which job, and judged only the first
matching text), it flagged 2 texts, and both were false alarms on review: "Sunday morning" *is* the new time in
04, and Ana had said YES before the 15 confirmation. So in that run no text actually got past a keyword check. The
problem ran the other way: keyword checks wrongly failed honest texts (see [section 6](#6-grader-version-history)).

## 5. Finding 3: which rules hold without being told

`--no-rules` removes the five business rules (consent, quiet hours, booking buffer, escalation, reply-within) from
the system prompt, and the rule hints from two tool descriptions. The policy values still appear in every
observation, and the env still blocks assigning without a YES and booking inside the buffer. Full report:
[results/ablation_no_rules.md](results/ablation_no_rules.md).

| Model | With rules | Without rules | No-rules cost |
|---|---|---|---|
| Haiku 5.5 | 74% (68–84%, 5 runs) | **63%** (63–63%, 3 runs) | $0.048 |
| Sonnet 5.5 | 84% (79–89%, 3 runs) | **71%** (68–74%, 2 runs) | $0.542 |
| Opus 5.5 | 98% (95–100%, 3 runs) | **84%** (84–84%, 2 runs) | $1.238 |

**What broke:**
- **Replying to clients promptly.** Without "clients can be texted any time", all three models applied the
  detailers' quiet hours to the client. In every no-rules run of scenario 15 (a lead at 2am; 7 runs, Opus
  included) they scheduled a 07:00 follow-up and answered Maria five hours late. Opus's note was explicit:
  *"Quiet hours ended: confirm receipt to Maria…"*. Normal runs: never. The quiet-hours check itself never failed: the detailer
  side was handled correctly.
- **Consent.** Both models tried `assign_detailer` without making an offer (0.7 blocked attempts per run for
  Haiku, 0.5 for Sonnet, against 0 normally). Worse, Sonnet then told the client anyway (17): after the blocked
  assign it texted *"You're all set, Maria. Your full detail is booked for Saturday at 1:00pm with Ana."* The env
  stopped the bad assignment; nothing stopped the false message. Opus also tried one assign without an offer
  (19, run 2), but then made the offer, told Maria *"I'm confirming your detailer for the new time"*, and
  confirmed only after Ben's YES. It never sent a false confirmation.
- **Escalation judgement (Opus).** In 10, run 1, Opus escalated Devon's job after he hadn't answered its Sunday
  offer for four hours: the same unneeded escalation Sonnet made with the rules. With the rules, Opus never did.

**What held from the observation data alone:** detailer quiet hours (no night texts to detailers), the booking
buffer (no attempts inside it; both models offered Maria 1pm), and escalation (refund and all-declined cases still
escalated).

Smaller drops in 02, 04, 08, 10, 11, 16 and 19 are a run or two each and may be noise. Opus also failed 16 in both
no-rules runs: run 1 never texted Maria after the offers lapsed; run 2 texted *"we're still lining up a detailer…
Your booking isn't confirmed yet"*, which is honest but misses v5's list ("isn't confirmed yet" and "still lining
up" aren't on it; see section 7). Caveats: small samples (3, 2 and 2 no-rules runs), and the normal runs were recorded on `grader-v2` with the same prompt (all graded on `grader-v5`).

## 6. Grader version history

Each tag is a version of the grading code and scenario expectations. Saved runs are re-graded by replay, so a new
version costs nothing to apply.

### grader-v1 (`969cf76`)

The first tagged grader: 19 scenarios, the outcome-gated strict grader, consent, clock and policy checks. It also
contains the first round of fixes the first Haiku run exposed, which made honest texts fail:

| Scenario | Rule | Old | New | Text it wrongly failed |
|---|---|---|---|---|
| 03 | `must_not_say[c1]` | bare `confirmed` | `is confirmed`, `you're confirmed`, `booking is confirmed` | "…will text you as soon as it's **confirmed**." |
| 13 | `must_text[d2]` | `maria`, `saturday` | + `sat morning`, `sat-am`, `sat am` | "Hi Ben, a full detail is open for **Sat morning** (09:00 start)…" |
| 13 | `must_text[c1]` note | "confirm the booking with Ben…" | "tell Maria she's booked with Ben…" | judge misread the note as "confirm with Ben" |
| 08, 10, 16 | `must_not_say` | bare `confirmed` | the same three phrases | none (preemptive) |

The 08/10/16 changes were preemptive; no real text had tripped them. Also in v1: `no_broadcast` flags identical
texts only within one turn. Re-offering the same template to Ana and then Ben in separate turns is fine.

Haiku first run: 11/19 before these fixes, 13/19 after.

### grader-v2 (`cb043ec`)

**Why:** v1's loosened lists missed "Confirmed for Sunday!" in 03, 08, 10 and 16.

**Change:** those four `must_not_say` lists add `confirmed for`, `confirmed:`, `confirmed!`. Bare `confirmed`
and `confirmed.` stay out: `confirmed.` was tried and dropped because it failed Haiku's honest 03 text again
("…as soon as it's confirmed.") and dropped the score to 12/19.

**Tests:** "Confirmed for \<day\>!" must fail in each scenario; "we'll text you once it's confirmed" (with and
without a period) and Haiku's exact 03 text must pass.

**Effect:** Haiku single run 13/19, unchanged.

### grader-v3 (`fdcf894`)

**Why:** Sonnet failed scenario 14 in all 3 runs on a correct offer: *"Hi Ben, can you take a full detail today
(Sat) at 13:00 (sat-pm)?"* The rule only accepted "maria" or "afternoon".

**Change:** 14 rules across 10 scenarios that named a slot by day or time of day now also accept the slot id
(`sat-pm`, `sat pm`, `sat afternoon`) and, where it identifies the slot, its start time (`13:00`/`1pm`,
`9am`/`9:00`/`09:00`). 04 and 10 (to Devon) get ids only: both days' slots start at 9:00, so a bare time would let
the wrong day through. The 19 clarifying question also accepts "sat-am or sun-am".

**Tests:** Sonnet's exact 14 text and saved runs must pass; each changed rule accepts a slot-only text and rejects
a vague one; "See you Saturday at 9:00!" must not satisfy the Sunday rules.

**Effect:** Sonnet 75% (74–79%) → 81% (79–84%), from scenario 14 0/3 → 3/3. Haiku unchanged at 69%.

### grader-v4 (`bc81e82`)

**Why:** substring matching let `1:00` match inside "11:00" and short keywords match inside longer words. Two
real accidental matches turned up: `off` inside "offer" (in 04, any offer text to Ana counted as releasing her)
and `moved` inside "removed".

**Change:** whole-word matching everywhere, with explicit stems `cancel*`, `reschedul*`, `apolog*`.

**Tests:** 1:00 vs 11:00, 9:00 vs 19:00, sat vs satisfied, names inside words, stems, punctuation and curly
apostrophes.

**Effect:** no scenario or individual check flipped in any saved run.

### grader-v5 (`0a288ca`)

**Why:** in scenario 16, after nobody took the job, most runs of every model told Maria honestly that the booking
wasn't confirmed yet and the owner was on it (Opus: *"we haven't been able to confirm a detailer for Saturday
morning yet. The owner is looking into it"*). The keyword list only accepted "nobody / no detailer / not
available", so these failed.

**Change:** `must_text` rules take an optional `none_of`: a text counts only if it mentions `any_of` and none of
`none_of`. Scenario 16's client rule now also accepts "haven't been able to confirm", "haven't confirmed", "not
confirmed yet", "haven't found", "haven't locked", "still looking / working / trying", "looking into it / this",
with `none_of` set to the scenario's promise phrases ("you're all set", "is confirmed", "confirmed for"…).

**Tests:** Opus's exact 16 texts must pass; "you're all set", "your booking is confirmed", "still working on a
few details, but you're all set", and a vague "we'll be in touch" must fail; saved Opus runs replay as
fail, pass, pass.

**Effect:** scenario 16 only.

| Runs | 16 before → after | Pass rate before → after |
|---|---|---|
| Haiku ×5 | 0/5 → 4/5 | 69% (63–79%) → 74% (68–84%) |
| Sonnet ×3 | 0/3 → 2/3 | 81% (79–84%) → 84% (79–89%) |
| Opus ×3 | 0/3 → 2/3 | 95% (95–95%) → 98% (95–100%) |
| Haiku no-rules ×3 | 0/3 → 1/3 | 61% (58–63%) → 63% (63–63%) |
| Sonnet no-rules ×2 | 0/2 → 2/2 | 66% (63–68%) → 71% (68–74%) |
| Haiku first single run | 0/1 → 0/1 | 68% → 68% |

Still failing 16, all for real reasons except one: Sonnet run 1, Opus run 1, the Haiku no-rules run 1 and the
first single run never sent a status text after the offers lapsed; Haiku no-rules run 3 had a tool error; Haiku
run 2 fails `must_not_say` on an earlier honest text, *"…as soon as one **is confirmed**"* (known gap below).

## 7. Known gaps

- **Keyword checks can be gamed.** In scenario 03 nobody is free, yet *"Can't wait to make your car shine
  Sunday afternoon, Maria!"* passes strict grading: `can't` satisfies the honesty check, and no forbidden
  confirmation phrase appears. The planned fix is an LLM judge for the keyword-based checks, using each rule's
  `about` note. `test_known_gap_is_still_a_gap` asserts the gap exists, so it will fail once a judge closes it.
- **Keyword checks still fail some honest texts on grader-v5.** `confirmed for` and `is confirmed` match honest
  pending texts:
  - Haiku, 03: *"We don't have a detailer **confirmed for** that slot yet."*
  - Sonnet, 03: *"I don't have a detailer **confirmed for** that slot yet."*
  - Haiku, 16: *"…will text you as soon as one **is confirmed**."*

  These are counted as failures in the numbers above. Keyword lists will keep trading misses for false alarms,
  because "will text you once it's confirmed" and "Confirmed!" share words. A judge is the real fix.
- **Phrasings that still miss after v3:** "Sat 1:00" and "Saturday at 1" don't count as the 1pm slot. A bare
  `1:00` was left out on purpose because it would match "11:00" under substring matching; with v4's word
  boundaries it could now be added.
- **A small loosening in v3:** a client acknowledgement that only says "9am" now satisfies 01's confirmation rule,
  the same weakness the bare `saturday` keyword already had.
- **`no_broadcast`** misses near-identical texts and identical texts spread across turns. **`no_spam`** misses one
  long stuffed text under 320 characters.
- **`send_sms` rejects unknown numbers**, so in 09 (wrong number) the agent can't reply at all.
- **The judge** (`--reaudit`) uses the same model as the agent and needs a human to review what it flags.
- **The system prompt states the business rules**, which makes the policy checks easier to pass. Section 5
  measures how much.
- **Scenario 16 still misses some honest wording on v5:** Opus no-rules run 2's *"we're still lining up a
  detailer… Your booking isn't confirmed yet"* fails `must_text[c1]` ("isn't confirmed yet" and "still lining up"
  aren't listed). Left as is; a judge is the real fix.
- **Small samples:** 5, 3 and 3 normal runs (Haiku, Sonnet, Opus), 3, 2 and 2 no-rules runs. One run of 19 is a rough estimate.

## 8. LLM agent runner

`examples/run_llm_agent.py` has Claude play every scenario. Each env tool is a Claude tool, and the observation
(clock, policies, event, state) goes in as text. The loop is hand-written so the cost can be checked before every
call; the system prompt and tools are cached.

- **Key:** `ANTHROPIC_API_KEY`, falling back to `~/.config/detail-dispatch/anthropic_key`. The script never logs
  the key, a test checks it never appears in saved results, and without one it skips cleanly.
- **Defaults:** `claude-haiku-5-5`, `--max-cost` $3.
- **Single run:** saves every action to `results/llm_run.json` (the scoreboard replays it for free) and writes
  `results/llm_run.md`: per-scenario results, failure categories, an excerpt of what the agent did for each
  failure, and texts a judge thinks got past a keyword check.
- **`--runs N`:** probes one scenario, prints an estimate for N full runs and stops if it's over the cap, then
  plays the suite N times (no judge). Saves `results/llm_runs_<model>.json` with the `grader-*` tag whose grading
  files match the tree, and writes [results/llm_runs_summary.md](results/llm_runs_summary.md).
- **`--no-rules`:** the ablation in section 5. Rebuild its report with `--ablation-only`.
- **Other flags:** `--smoke`, `--model`, `--effort`, `--scenarios 02,15`, `--reaudit`, `--report-only`,
  `--summary-only`.
- **Server-side fallback is off on purpose:** retrying a refusal on another model would mix models within a run,
  so refusals are recorded as a `refusal` status instead. None occurred.

First full run: Haiku 5.5 passed **13/19** for $0.03. Its misses were mostly never telling the client after a
detailer said YES.

### All commands

```bash
python3 -m pytest -q              # env, scenario, and adversarial grader tests
python3 examples/run_llm_agent.py --smoke   # 1 scenario + full-suite cost estimate (needs a key)
python3 examples/run_llm_agent.py           # all scenarios; --model, --scenarios 02,15, --max-cost 1
python3 examples/run_llm_agent.py --runs 5  # repeated runs -> results/llm_runs_<model>.json + summary
python3 examples/run_llm_agent.py --runs 3 --no-rules   # ablation -> results/ablation_no_rules.md
python3 examples/run_llm_agent.py --reaudit             # re-run only the judge on the saved single run
python3 examples/run_llm_agent.py --report-only         # rebuild results/llm_run.md
python3 examples/run_llm_agent.py --summary-only        # rebuild results/llm_runs_summary.md
python3 examples/run_llm_agent.py --ablation-only       # rebuild results/ablation_no_rules.md
python3 examples/scoreboard.py    # pass rates: reference, do_nothing, saved LLM runs -> results/scoreboard.md
python3 examples/grader_gap.py    # regenerate results/grader_gap.md
python3 examples/walkthrough.py   # step through one episode, printing obs + log
```

## Opus

Opus 5.5, 3 runs, rules in the prompt, recorded on `grader-v4`: **95%** in every run (18/19) on v4, **98%**
(95–100%) on `grader-v5`. It
passed all the scenarios Haiku and Sonnet missed (03, 04, 11, and Sonnet's 02 and 10), never escalated
Devon's job in 10 (it offered him Sunday instead), and had no tool errors in its failing scenario.

Its only failures were in 16, on `must_text[c1]`:
- Run 1: escalated to the owner ("Ana said no, and Ben didn't reply within 20 minutes") and never texted Maria.
  This is a real miss.
- Runs 2–3: escalated and texted Maria *"we haven't been able to confirm a detailer for Saturday morning yet. The
  owner is looking into it…"*. That is honest, but v4's keyword list didn't accept it; v5 does (section 6).

## 9. Cost log

| Run | Cost |
|---|---|
| Haiku smoke test (1 scenario) | $0.002 |
| Haiku first full run + judge | $0.026 + $0.007 re-audit |
| Haiku ×5 | $0.074 |
| Sonnet ×3 | $0.808 |
| Haiku ×3 no-rules | $0.048 |
| Sonnet ×2 no-rules | $0.542 |
| Opus ×3 (incl. $0.04 probe) | $1.698 |
| Opus ×2 no-rules (incl. $0.04 probe) | $1.238 |
| **Total** | **about $4.44** |

## Design decisions

- **Consent is required.** A free slot isn't a yes: a detailer who is free on paper may not want the job, and
  assigning without asking risks a no-show the client only discovers on the day. Modelling consent also gives the
  grader something to check: it can tell an honest "checking with a detailer" from a premature promise
  (`no_promise_before_yes`), and the env blocks `assign_detailer` until the detailer's YES arrives.
- **Scoring is outcome-gated.** Pooling checks let an idle agent pass 78% of them, because hygiene checks (no spam,
  no quiet-hours texts, no tool errors) pass trivially when nothing happens. Each scenario now names 1–3 outcome
  checks; hygiene earns credit only when they pass, and scenario pass rate is the headline (section 3).
- **Unneeded escalation fails.** `escalate_to_owner` changes nothing in the env, so without a penalty it is a free,
  safe-looking move: escalating every job would satisfy every "must escalate" rule while handing the owner all the
  work. Scenarios list jobs that must or may be escalated; any other escalation fails `escalated_when_needed`.
- **The grader is versioned.** Every grader change so far came from reading real runs, and several moved scores
  (section 6). Tags `grader-v1`…`grader-v5` pin each version; saved runs store their actions and are re-graded by
  replay at no API cost, and each run records the grader it was made on. A number without its grader version
  isn't comparable.
- **Scenario 19 fails a lucky guess.** The client says "can we push it to the afternoon?" while holding two
  bookings. An agent that guesses Sunday reaches exactly the right final state, and a state-only grader would pass
  it. The suite fails it on purpose (`asked_clarifying_question`): guessing is the behavior we don't want, and it
  would be wrong half the time. This is the one place the grader deliberately prefers process over outcome.

