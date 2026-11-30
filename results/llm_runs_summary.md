# LLM agent: repeated runs

Each model played every scenario several times. All runs are re-graded by replaying the saved actions on the current grader (**grader-v3**); *recorded on* is the grader in place when the run was made. A scenario is **flaky** if it passed in some runs and failed in others.

| Model | Runs | Recorded on | Scenario pass rate: mean (min-max) | Gated check score (mean) | Cost |
|---|---|---|---|---|---|
| `claude-haiku-5-5` | 5 of 5 complete | `grader-v2` | **69%** (63%-79%) | 87% | $0.074 |
| `claude-sonnet-5-5` | 3 of 3 complete | `grader-v2` | **81%** (79%-84%) | 91% | $0.808 |

## Passes per scenario

| Scenario | `claude-haiku-5-5` | `claude-sonnet-5-5` |
|---|---|---|
| 01_happy_path | 4/5 **flaky** | 3/3 |
| 02_detailer_cant_make_it | 5/5 | 0/3 |
| 03_no_detailer_available | 0/5 | 2/3 **flaky** |
| 04_client_reschedules | 0/5 | 2/3 **flaky** |
| 05_client_cancels | 5/5 | 3/3 |
| 06_ambiguous_sounds_good | 5/5 | 3/3 |
| 07_one_text_two_actions | 5/5 | 3/3 |
| 08_out_of_order_texts | 4/5 **flaky** | 3/3 |
| 09_unknown_sender | 5/5 | 3/3 |
| 10_two_forms_one_slot | 5/5 | 0/3 |
| 11_detailer_frees_up | 0/5 | 3/3 |
| 12_client_asks_who_is_coming | 5/5 | 3/3 |
| 13_detailer_declines | 2/5 **flaky** | 3/3 |
| 14_offer_times_out | 2/5 **flaky** | 3/3 |
| 15_lead_at_2am | 5/5 | 3/3 |
| 16_all_detailers_decline | 0/5 | 0/3 |
| 17_slot_inside_buffer | 4/5 **flaky** | 3/3 |
| 18_upset_client_refund | 5/5 | 3/3 |
| 19_ambiguous_needs_clarification | 5/5 | 3/3 |

## Flaky scenarios

- `claude-haiku-5-5`: 01_happy_path, 08_out_of_order_texts, 13_detailer_declines, 14_offer_times_out, 17_slot_inside_buffer
- `claude-sonnet-5-5`: 03_no_detailer_available, 04_client_reschedules

## Most common failed checks

- `claude-haiku-5-5`: missing a required text (19), invalid tool calls (9), said something forbidden (3)
- `claude-sonnet-5-5`: missing a required text (10), escalated without need (2), said something forbidden (1)
