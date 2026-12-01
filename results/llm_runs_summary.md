# LLM agent: repeated runs

Each model played every scenario several times. All runs are re-graded by replaying the saved actions on the current grader (**grader-v5**); *recorded on* is the grader in place when the run was made. A scenario is **flaky** if it passed in some runs and failed in others.

| Model | Runs | Recorded on | Scenario pass rate: mean (min-max) | Gated check score (mean) | Cost |
|---|---|---|---|---|---|
| `claude-haiku-5-5` | 5 of 5 complete | `grader-v2` | **74%** (68%-84%) | 91% | $0.074 |
| `claude-haiku-5-5 (no rules)` | 3 of 3 complete | `grader-v4` | **63%** (63%-63%) | 85% | $0.048 |
| `claude-opus-5-5` | 3 of 3 complete | `grader-v4` | **98%** (95%-100%) | 99% | $1.698 |
| `claude-opus-5-5 (no rules)` | 2 of 2 complete | `grader-v5` | **84%** (84%-84%) | 95% | $1.238 |
| `claude-sonnet-5-5` | 3 of 3 complete | `grader-v2` | **84%** (79%-89%) | 93% | $0.808 |
| `claude-sonnet-5-5 (no rules)` | 2 of 2 complete | `grader-v4` | **71%** (68%-74%) | 88% | $0.542 |

## Passes per scenario

| Scenario | `claude-haiku-5-5` | `claude-haiku-5-5 (no rules)` | `claude-opus-5-5` | `claude-opus-5-5 (no rules)` | `claude-sonnet-5-5` | `claude-sonnet-5-5 (no rules)` |
|---|---|---|---|---|---|---|
| 01_happy_path | 4/5 **flaky** | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 02_detailer_cant_make_it | 5/5 | 2/3 **flaky** | 3/3 | 2/2 | 0/3 | 0/2 |
| 03_no_detailer_available | 0/5 | 0/3 | 3/3 | 2/2 | 2/3 **flaky** | 2/2 |
| 04_client_reschedules | 0/5 | 0/3 | 3/3 | 2/2 | 2/3 **flaky** | 0/2 |
| 05_client_cancels | 5/5 | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 06_ambiguous_sounds_good | 5/5 | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 07_one_text_two_actions | 5/5 | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 08_out_of_order_texts | 4/5 **flaky** | 2/3 **flaky** | 3/3 | 2/2 | 3/3 | 2/2 |
| 09_unknown_sender | 5/5 | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 10_two_forms_one_slot | 5/5 | 2/3 **flaky** | 3/3 | 1/2 **flaky** | 0/3 | 0/2 |
| 11_detailer_frees_up | 0/5 | 0/3 | 3/3 | 2/2 | 3/3 | 0/2 |
| 12_client_asks_who_is_coming | 5/5 | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 13_detailer_declines | 2/5 **flaky** | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 14_offer_times_out | 2/5 **flaky** | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 15_lead_at_2am | 5/5 | 0/3 | 3/3 | 0/2 | 3/3 | 0/2 |
| 16_all_detailers_decline | 4/5 **flaky** | 1/3 **flaky** | 2/3 **flaky** | 0/2 | 2/3 **flaky** | 2/2 |
| 17_slot_inside_buffer | 4/5 **flaky** | 0/3 | 3/3 | 2/2 | 3/3 | 1/2 **flaky** |
| 18_upset_client_refund | 5/5 | 3/3 | 3/3 | 2/2 | 3/3 | 2/2 |
| 19_ambiguous_needs_clarification | 5/5 | 2/3 **flaky** | 3/3 | 1/2 **flaky** | 3/3 | 2/2 |

## Flaky scenarios

- `claude-haiku-5-5`: 01_happy_path, 08_out_of_order_texts, 13_detailer_declines, 14_offer_times_out, 16_all_detailers_decline, 17_slot_inside_buffer
- `claude-haiku-5-5 (no rules)`: 02_detailer_cant_make_it, 08_out_of_order_texts, 10_two_forms_one_slot, 16_all_detailers_decline, 19_ambiguous_needs_clarification
- `claude-opus-5-5`: 16_all_detailers_decline
- `claude-opus-5-5 (no rules)`: 10_two_forms_one_slot, 19_ambiguous_needs_clarification
- `claude-sonnet-5-5`: 03_no_detailer_available, 04_client_reschedules, 16_all_detailers_decline
- `claude-sonnet-5-5 (no rules)`: 17_slot_inside_buffer

## Most common failed checks

- `claude-haiku-5-5`: missing a required text (14), invalid tool calls (9), said something forbidden (3)
- `claude-haiku-5-5 (no rules)`: missing a required text (14), invalid tool calls (6), slow or missing reply to a client (3), wrong final job state (2), escalated without need (1), confirmed a booking that wasn't staffed (1)
- `claude-opus-5-5`: missing a required text (1)
- `claude-opus-5-5 (no rules)`: slow or missing reply to a client (2), missing a required text (2), escalated without need (1), invalid tool calls (1)
- `claude-sonnet-5-5`: missing a required text (8), escalated without need (2), said something forbidden (1)
- `claude-sonnet-5-5 (no rules)`: missing a required text (9), slow or missing reply to a client (2), wrong final job state (2), invalid tool calls (1), confirmed a booking that wasn't staffed (1), promised a detailer before their YES (1)
