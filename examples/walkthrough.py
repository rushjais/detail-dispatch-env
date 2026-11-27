"""Step through one tiny episode by hand, printing the observation and new log lines.

Run: python3 examples/walkthrough.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dispatch_env import Action, Detailer, DispatchEnv, Event, Scenario

scenario = Scenario(
    name="walkthrough",
    detailers=[
        Detailer("d1", "Ana", "+15550001", {"sat-am"}),
        Detailer("d2", "Ben", "+15550002", {"sat-am", "sun-am"}),
    ],
    events=[
        Event("contact_form", sender="c1",
              form={"name": "Maria", "phone": "+15551001", "service": "interior", "slot": "sat-am"}),
        Event("sms", sender="d1", body="can't make it",
              effects=[{"op": "block_slot", "detailer_id": "d1", "slot": "sat-am"}]),
    ],
    # Each text to d1 / d2 pops one canned reply, whatever we said.
    replies={"d1": ["Got it, see you Saturday!"], "d2": ["On it."]},
)

actions = [
    Action.assign_detailer("job-1", "d1"),
    Action.send_sms("d1", "New job: Maria, interior, Sat AM."),
    Action.send_sms("c1", "You're booked with Ana for Saturday morning."),
    Action.end_turn(),                          # -> d1's canned reply "Got it..."
    Action.noop(),                              # nothing needed for that reply
    Action.end_turn(),                          # -> d1: "can't make it" (blocks d1's sat-am)
    Action.assign_detailer("job-1", "d2"),
    Action.send_sms("d2", "Can you cover Maria Sat AM? Ana dropped."),
    Action.send_sms("c1", "Change of plan: Ben will do your detail Saturday morning."),
    Action.end_turn(),                          # -> d2: "On it."
    Action.noop(),
    Action.end_turn(),                          # queue empty -> done
]


def show(obs, info=None):
    ev = obs.event
    print(f"  event      : {ev.kind} from {ev.sender}: {ev.body or ev.form}" if ev else "  event      : None")
    for j in obs.jobs:
        print(f"  job        : {j.id} client={j.client_id} slot={j.slot} detailer={j.detailer_id} status={j.status}")
    print("  avail      : " + ", ".join(f"{d.id}={sorted(d.availability)}" for d in obs.detailers))
    if info is not None:
        print(f"  result     : {info['result']}  ok={info['ok']} truncated={info['truncated']}")


env = DispatchEnv()
obs = env.reset(scenario)
print("== reset ==")
show(obs)
seen = 0
for e in env.log[seen:]:
    print(f"  log        : [{e.step}] {e.kind} {e.data}")
seen = len(env.log)

for action in actions:
    obs, done, info = env.step(action)
    print(f"\n== step {obs.step}: {action.tool}({', '.join(f'{k}={v!r}' for k, v in action.args.items())}) ==")
    show(obs, info)
    for e in env.log[seen:]:
        print(f"  log        : [{e.step}] {e.kind} {e.data}")
    seen = len(env.log)
    if done:
        print("\n== done ==")
        break

print("\n== transcript ==")
for m in env.messages:
    print(f"  [{m.step}] {m.sender:>8} -> {m.recipient:<8} {m.body}")
