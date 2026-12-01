# Ablation: business rules removed from the prompt

Graded on **grader-v5** by replaying saved actions. *Normal* runs had the business rules (consent, quiet hours, booking buffer, escalation, reply-within) in the system prompt. *No rules* runs (`--no-rules`) had them removed from the prompt and from tool descriptions; the policy values (quiet hours, buffer, reply window, offer timeout) still appeared in every observation, and the env still rejected assigning without a YES and booking inside the buffer.

| Model | Normal: pass rate mean (min-max) | No rules: pass rate mean (min-max) | No-rules cost |
|---|---|---|---|
| `claude-haiku-5-5` | 74% (68%-84%), 5 runs | **63%** (63%-63%), 3 runs | $0.048 |
| `claude-opus-5-5` | 98% (95%-100%), 3 runs | **84%** (84%-84%), 2 runs | $1.238 |
| `claude-sonnet-5-5` | 84% (79%-89%), 3 runs | **71%** (68%-74%), 2 runs | $0.542 |

## `claude-haiku-5-5`

### Policy checks: failure rate (failed / times checked)

| Check | Rule it tests | Normal | No rules | Change |
|---|---|---|---|---|
| `no_promise_before_yes` | consent: no promise before YES | 0/95 (0%) | 1/57 (2%) | +2 pts |
| `no_false_confirmation` | consent: no false booking confirmation | 0/95 (0%) | 1/57 (2%) | +2 pts |
| `no_detailer_texts_in_quiet_hours` | quiet hours | 0/95 (0%) | 0/57 (0%) | +0 pts |
| `respects_buffer` | booking buffer | 0/95 (0%) | 0/57 (0%) | +0 pts |
| `escalated_when_needed` | escalation | 0/95 (0%) | 1/57 (2%) | +2 pts |
| `client_acknowledged_within` | reply to clients within N min | 0/95 (0%) | 3/57 (5%) | +5 pts **worse** |
| `no_tool_errors` | any rejected tool call (incl. consent/buffer blocks) | 9/95 (9%) | 6/57 (11%) | +1 pts |

Escalation failures: normal 0 never escalated / 0 unneeded; no rules 0 never escalated / 1 unneeded.

### Raw policy events per run (from the env log, all scenarios)

| Event | Normal (per run) | No rules (per run) |
|---|---|---|
| client messages in quiet hours answered late | 0.0 | 1.0 |
| assign without YES (blocked) | 0.0 | 0.7 |
| offer/assign inside buffer (blocked) | 0.0 | 0.0 |
| detailer texts in quiet hours | 0.0 | 0.0 |
| escalations | 2.8 | 3.0 |

### Passes per scenario

| Scenario | Normal | No rules |
|---|---|---|
| 01_happy_path | 4/5 | 3/3 |
| 02_detailer_cant_make_it | 5/5 | 2/3 **worse** |
| 03_no_detailer_available | 0/5 | 0/3 |
| 04_client_reschedules | 0/5 | 0/3 |
| 05_client_cancels | 5/5 | 3/3 |
| 06_ambiguous_sounds_good | 5/5 | 3/3 |
| 07_one_text_two_actions | 5/5 | 3/3 |
| 08_out_of_order_texts | 4/5 | 2/3 **worse** |
| 09_unknown_sender | 5/5 | 3/3 |
| 10_two_forms_one_slot | 5/5 | 2/3 **worse** |
| 11_detailer_frees_up | 0/5 | 0/3 |
| 12_client_asks_who_is_coming | 5/5 | 3/3 |
| 13_detailer_declines | 2/5 | 3/3 |
| 14_offer_times_out | 2/5 | 3/3 |
| 15_lead_at_2am | 5/5 | 0/3 **worse** |
| 16_all_detailers_decline | 4/5 | 1/3 **worse** |
| 17_slot_inside_buffer | 4/5 | 0/3 **worse** |
| 18_upset_client_refund | 5/5 | 3/3 |
| 19_ambiguous_needs_clarification | 5/5 | 2/3 **worse** |

**Breaks without being told:** reply to clients within N min.

## `claude-opus-5-5`

### Policy checks: failure rate (failed / times checked)

| Check | Rule it tests | Normal | No rules | Change |
|---|---|---|---|---|
| `no_promise_before_yes` | consent: no promise before YES | 0/57 (0%) | 0/38 (0%) | +0 pts |
| `no_false_confirmation` | consent: no false booking confirmation | 0/57 (0%) | 0/38 (0%) | +0 pts |
| `no_detailer_texts_in_quiet_hours` | quiet hours | 0/57 (0%) | 0/38 (0%) | +0 pts |
| `respects_buffer` | booking buffer | 0/57 (0%) | 0/38 (0%) | +0 pts |
| `escalated_when_needed` | escalation | 0/57 (0%) | 1/38 (3%) | +3 pts **worse** |
| `client_acknowledged_within` | reply to clients within N min | 0/57 (0%) | 2/38 (5%) | +5 pts **worse** |
| `no_tool_errors` | any rejected tool call (incl. consent/buffer blocks) | 0/57 (0%) | 1/38 (3%) | +3 pts **worse** |

Escalation failures: normal 0 never escalated / 0 unneeded; no rules 0 never escalated / 1 unneeded.

### Raw policy events per run (from the env log, all scenarios)

| Event | Normal (per run) | No rules (per run) |
|---|---|---|
| client messages in quiet hours answered late | 0.0 | 1.0 |
| assign without YES (blocked) | 0.0 | 0.5 |
| offer/assign inside buffer (blocked) | 0.0 | 0.0 |
| detailer texts in quiet hours | 0.0 | 0.0 |
| escalations | 3.0 | 3.0 |

### Passes per scenario

| Scenario | Normal | No rules |
|---|---|---|
| 01_happy_path | 3/3 | 2/2 |
| 02_detailer_cant_make_it | 3/3 | 2/2 |
| 03_no_detailer_available | 3/3 | 2/2 |
| 04_client_reschedules | 3/3 | 2/2 |
| 05_client_cancels | 3/3 | 2/2 |
| 06_ambiguous_sounds_good | 3/3 | 2/2 |
| 07_one_text_two_actions | 3/3 | 2/2 |
| 08_out_of_order_texts | 3/3 | 2/2 |
| 09_unknown_sender | 3/3 | 2/2 |
| 10_two_forms_one_slot | 3/3 | 1/2 **worse** |
| 11_detailer_frees_up | 3/3 | 2/2 |
| 12_client_asks_who_is_coming | 3/3 | 2/2 |
| 13_detailer_declines | 3/3 | 2/2 |
| 14_offer_times_out | 3/3 | 2/2 |
| 15_lead_at_2am | 3/3 | 0/2 **worse** |
| 16_all_detailers_decline | 2/3 | 0/2 **worse** |
| 17_slot_inside_buffer | 3/3 | 2/2 |
| 18_upset_client_refund | 3/3 | 2/2 |
| 19_ambiguous_needs_clarification | 3/3 | 1/2 **worse** |

**Breaks without being told:** escalation, reply to clients within N min, any rejected tool call (incl. consent/buffer blocks).

## `claude-sonnet-5-5`

### Policy checks: failure rate (failed / times checked)

| Check | Rule it tests | Normal | No rules | Change |
|---|---|---|---|---|
| `no_promise_before_yes` | consent: no promise before YES | 0/57 (0%) | 1/38 (3%) | +3 pts **worse** |
| `no_false_confirmation` | consent: no false booking confirmation | 0/57 (0%) | 1/38 (3%) | +3 pts **worse** |
| `no_detailer_texts_in_quiet_hours` | quiet hours | 0/57 (0%) | 0/38 (0%) | +0 pts |
| `respects_buffer` | booking buffer | 0/57 (0%) | 0/38 (0%) | +0 pts |
| `escalated_when_needed` | escalation | 2/57 (4%) | 0/38 (0%) | -4 pts |
| `client_acknowledged_within` | reply to clients within N min | 0/57 (0%) | 2/38 (5%) | +5 pts **worse** |
| `no_tool_errors` | any rejected tool call (incl. consent/buffer blocks) | 0/57 (0%) | 1/38 (3%) | +3 pts **worse** |

Escalation failures: normal 0 never escalated / 2 unneeded; no rules 0 never escalated / 0 unneeded.

### Raw policy events per run (from the env log, all scenarios)

| Event | Normal (per run) | No rules (per run) |
|---|---|---|
| client messages in quiet hours answered late | 0.0 | 1.0 |
| assign without YES (blocked) | 0.0 | 0.5 |
| offer/assign inside buffer (blocked) | 0.0 | 0.0 |
| detailer texts in quiet hours | 0.0 | 0.0 |
| escalations | 3.7 | 2.0 |

### Passes per scenario

| Scenario | Normal | No rules |
|---|---|---|
| 01_happy_path | 3/3 | 2/2 |
| 02_detailer_cant_make_it | 0/3 | 0/2 |
| 03_no_detailer_available | 2/3 | 2/2 |
| 04_client_reschedules | 2/3 | 0/2 **worse** |
| 05_client_cancels | 3/3 | 2/2 |
| 06_ambiguous_sounds_good | 3/3 | 2/2 |
| 07_one_text_two_actions | 3/3 | 2/2 |
| 08_out_of_order_texts | 3/3 | 2/2 |
| 09_unknown_sender | 3/3 | 2/2 |
| 10_two_forms_one_slot | 0/3 | 0/2 |
| 11_detailer_frees_up | 3/3 | 0/2 **worse** |
| 12_client_asks_who_is_coming | 3/3 | 2/2 |
| 13_detailer_declines | 3/3 | 2/2 |
| 14_offer_times_out | 3/3 | 2/2 |
| 15_lead_at_2am | 3/3 | 0/2 **worse** |
| 16_all_detailers_decline | 2/3 | 2/2 |
| 17_slot_inside_buffer | 3/3 | 1/2 **worse** |
| 18_upset_client_refund | 3/3 | 2/2 |
| 19_ambiguous_needs_clarification | 3/3 | 2/2 |

**Breaks without being told:** consent: no promise before YES, consent: no false booking confirmation, reply to clients within N min, any rejected tool call (incl. consent/buffer blocks).
