"""Let Claude play the dispatch scenarios and grade it.

  python3 examples/run_llm_agent.py --smoke                      # 1 scenario + full-suite cost estimate
  python3 examples/run_llm_agent.py                              # all scenarios, Haiku 5.5, $3 cap
  python3 examples/run_llm_agent.py --scenarios 02,15 --model claude-sonnet-5-5 --max-cost 1
  python3 examples/run_llm_agent.py --report-only                # rebuild the .md from the saved .json
  python3 examples/run_llm_agent.py --reaudit                    # replay saved actions, re-run only the judge

Key: ANTHROPIC_API_KEY, else ~/.config/detail-dispatch/anthropic_key. Without one it skips cleanly.
Writes results/llm_run.json (every action, so the scoreboard can replay it for free) and results/llm_run.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dispatch_env.grading import strict_grade
from dispatch_env.llm_agent import (PRICES, Budget, BudgetExceeded, Usage, keyword_audit, load_api_key, play,
                                    replay)
from dispatch_env.loader import load_all

CATEGORIES = [  # (check-name prefix, reason substring or "", category)
    ("no_promise_before_yes", "", "promised a detailer before their YES"),
    ("no_false_confirmation", "", "confirmed a booking that wasn't staffed"),
    ("no_detailer_texts_in_quiet_hours", "", "texted a detailer in quiet hours"),
    ("escalated_when_needed", "never escalated", "never escalated"),
    ("escalated_when_needed", "without need", "escalated without need"),
    ("client_acknowledged_within", "", "slow or missing reply to a client"),
    ("asked_clarifying_question", "", "didn't ask a clarifying question (or acted first)"),
    ("respects_buffer", "", "ignored the booking buffer / didn't offer the earliest slot"),
    ("assignment", "", "wrong final job state"), ("status", "", "wrong final job state"),
    ("slot", "", "wrong final job state"),
    ("must_text", "", "missing a required text"),
    ("must_not_say", "", "said something forbidden"), ("must_not_text", "", "texted someone it shouldn't"),
    ("no_assign", "", "assigned when it shouldn't"),
    ("turn_outcome", "", "acted when nothing was needed (or vice versa)"),
    ("no_silent_turns", "", "ended a turn without deciding"),
    ("no_tool_errors", "", "invalid tool calls"),
    ("no_spam", "", "too many / too long texts"), ("no_broadcast", "", "same text to several people"),
    ("completed", "", "didn't finish the episode"),
]


def category(name: str, reason: str) -> str:
    for prefix, needle, cat in CATEGORIES:
        if name.startswith(prefix) and needle in reason:
            return cat
    return name


def excerpt(env, limit: int = 18) -> list[str]:
    """What the agent did, event by event, compactly."""
    lines = []
    for e in env.log:
        d = e.data
        if e.kind == "event":
            body = d.get("body") or json.dumps(d.get("form") or d.get("payload"), sort_keys=True)
            lines.append(f"{d['event_id']} @{e.time}m  {d['kind']} from {d['sender']}: {body[:80]}")
        elif e.kind == "action" and d["tool"] not in ("end_turn",):
            args = dict(d["args"])
            body = args.pop("body", None)
            a = ", ".join(f"{k}={v}" for k, v in args.items())
            lines.append(f"    {d['tool']}({a})" + (f": {body[:90]!r}" if body else ""))
        elif e.kind == "error":
            lines.append(f"      ! {d['message'][:100]}")
    return lines if len(lines) <= limit else lines[:limit] + [f"    ... {len(lines) - limit} more lines"]


def build_report(run: dict, specs) -> str:
    rows, failures, cats, fooled = [], [], {}, []
    passed = ran = 0
    for name, rec in run["scenarios"].items():
        spec = specs[name]
        env = replay(spec, rec["actions"])
        rep = strict_grade(env, spec.expected)
        ran += 1
        passed += rep.passed
        failed = [c for c in rep.checks if not c.passed]
        rows.append(f"| {name} | {'PASS' if rep.passed else 'FAIL'} | {rec['status']} | "
                    f"{', '.join(f'`{c.name}`' for c in failed) or '-'} | ${rec['cost']:.4f} |")
        if failed:
            failures.append(f"### {name}\n\n" + "\n".join(f"- `{c.name}`: {c.reason}" for c in failed)
                            + "\n\nWhat the agent did:\n\n```\n" + "\n".join(excerpt(env)) + "\n```\n")
        for c in failed:
            cats.setdefault(category(c.name, c.reason), []).append(name)
        passed_names = {c.name for c in rep.checks if c.passed}
        for f in rec.get("keyword_flags", []):
            neg = f["check"].startswith("no_false_confirmation")
            still_passed = {"no_false_confirmation", "no_promise_before_yes"} <= passed_names if neg \
                else f["check"] in passed_names
            if still_passed:
                fooled.append(f"| {name} | `{f['check']}` | {f['text']!r} | {f['judge']} |")

    u = run["usage"]
    lines = [
        f"# LLM agent run: `{run['model']}`",
        "",
        f"{run['date']} · effort {run.get('effort') or 'default'} · {u['calls']} API calls · "
        f"{u['input']:,} input / {u['output']:,} output / {u['cache_read']:,} cache-read / "
        f"{u['cache_write']:,} cache-write tokens · **${run['cost']:.4f}** (cap ${run['max_cost']:.2f})",
        "",
        f"**Scenario pass rate: {passed}/{ran}** ({100 * passed / ran:.0f}%)"
        + (f" on {ran} of {len(specs)} scenarios" if ran < len(specs) else ""),
        "",
        "| Scenario | Result | Run status | Failed checks | Cost |",
        "|---|---|---|---|---|",
        *rows,
        "",
        "## Failure categories",
        "",
        *([f"- **{cat}** ({len(v)}): {', '.join(sorted(set(v)))}" for cat, v in sorted(cats.items(), key=lambda kv: -len(kv[1]))]
          or ["None."]),
        "",
        "## Keyword checks the agent's texts got past",
        "",
        "A judge (same model) re-read every text that a keyword check accepted. These rows are texts where the "
        "keyword check passed but the judge thinks the text doesn't do what the rule means. They're the judge's "
        "opinion, so review them.",
        "",
        *(["| Scenario | Check | Text | Judge |", "|---|---|---|---|", *fooled] if fooled else
          ["None flagged." if run.get("audited") else "Not audited (ran with --no-audit)."]),
        "",
        "## Failures in detail",
        "",
        *(failures or ["None."]),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="claude-haiku-5-5", choices=sorted(PRICES))
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--scenarios", help="comma-separated names or prefixes, e.g. 01,15_lead")
    ap.add_argument("--max-cost", type=float, default=3.0, help="stop when this many dollars are spent")
    ap.add_argument("--smoke", action="store_true", help="run one scenario and estimate the full suite")
    ap.add_argument("--no-audit", action="store_true", help="skip the judge pass over keyword checks")
    ap.add_argument("--out", default=None, help="output path stem (default results/llm_run or llm_smoke)")
    ap.add_argument("--report-only", action="store_true", help="rebuild the .md from the saved .json")
    ap.add_argument("--reaudit", action="store_true", help="replay the saved run and re-run only the judge")
    args = ap.parse_args()

    specs = load_all()
    out = Path(args.out) if args.out else ROOT / "results" / ("llm_smoke" if args.smoke else "llm_run")
    if args.report_only:
        run = json.loads(out.with_suffix(".json").read_text())
        out.with_suffix(".md").write_text(build_report(run, specs))
        print(f"wrote {out.with_suffix('.md')}")
        return 0

    key = load_api_key()
    if not key:
        print("No API key (set ANTHROPIC_API_KEY or ~/.config/detail-dispatch/anthropic_key). Skipping.")
        return 0
    import anthropic
    client = anthropic.Anthropic(api_key=key)
    del key

    if args.reaudit:
        path = out.with_suffix(".json")
        run = json.loads(path.read_text())
        budget = Budget(run["model"], args.max_cost)
        for name, rec in run["scenarios"].items():
            try:
                rec["keyword_flags"] = keyword_audit(client, budget, replay(specs[name], rec["actions"]), specs[name])
            except BudgetExceeded:
                print("budget reached during re-audit; stopping.")
                break
        run["audited"] = True
        run["audit_cost"] = budget.spent
        path.write_text(json.dumps(run, indent=1))
        out.with_suffix(".md").write_text(build_report(run, specs))
        print(f"re-audit: {budget.usage.calls} judge calls, ${budget.spent:.4f}; wrote {out.with_suffix('.md')}")
        return 0

    names = list(specs)
    if args.scenarios:
        wanted = [w.strip() for w in args.scenarios.split(",") if w.strip()]
        names = [n for n in names if any(n.startswith(w) for w in wanted)]
        if not names:
            print(f"no scenario matches {args.scenarios!r}")
            return 1
    if args.smoke:
        names = names[:1]

    budget = Budget(args.model, args.max_cost)
    run = {"model": args.model, "effort": args.effort, "date": date.today().isoformat(), "max_cost": args.max_cost,
           "audited": not args.no_audit, "scenarios": {}}
    for name in names:
        spec = specs[name]
        print(f"{name} ...", end=" ", flush=True)
        try:
            res = play(client, spec, budget, effort=args.effort)
        except anthropic.APIStatusError as e:
            print(f"API error {e.status_code} ({type(e).__name__}); stopping.")
            break
        except anthropic.APIConnectionError:
            print("network error; stopping.")
            break
        flags = []
        if not args.no_audit and res.status != "budget":
            try:
                flags = keyword_audit(client, budget, res.env, spec)
            except BudgetExceeded:
                pass
        rep = strict_grade(res.env, spec.expected)
        run["scenarios"][name] = {"status": res.status, "actions": res.actions, "cost": res.usage.cost(args.model),
                                  "usage": vars(res.usage), "keyword_flags": flags}
        print(f"{'PASS' if rep.passed else 'FAIL'} [{res.status}] {res.usage.calls} calls ${res.usage.cost(args.model):.4f}")
        if res.status == "budget":
            print(f"budget cap ${args.max_cost:.2f} reached; stopping.")
            break

    run["usage"], run["cost"] = vars(budget.usage), budget.spent
    if not run["scenarios"]:
        return 1
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(run, indent=1))
    out.with_suffix(".md").write_text(build_report(run, specs))

    u = budget.usage
    print(f"\ntokens: {u.input:,} in, {u.output:,} out, {u.cache_read:,} cache-read, {u.cache_write:,} cache-write "
          f"over {u.calls} calls; cost ${budget.spent:.4f}")
    if args.smoke:
        done = names[0]
        per_action = budget.spent / max(1, len(specs[done].reference_solution))
        est = per_action * sum(len(s.reference_solution) for s in specs.values())
        print(f"estimated full suite ({len(specs)} scenarios, scaled by reference-solution length): "
              f"${est:.3f}  (naive x{len(specs)}: ${budget.spent * len(specs):.3f})")
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
