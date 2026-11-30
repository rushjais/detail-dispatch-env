"""Let Claude play the dispatch scenarios and grade it.

  python3 examples/run_llm_agent.py --smoke                      # 1 scenario + full-suite cost estimate
  python3 examples/run_llm_agent.py                              # all scenarios, Haiku 5.5, $3 cap
  python3 examples/run_llm_agent.py --scenarios 02,15 --model claude-sonnet-5-5 --max-cost 1
  python3 examples/run_llm_agent.py --report-only                # rebuild the .md from the saved .json
  python3 examples/run_llm_agent.py --reaudit                    # replay saved actions, re-run only the judge
  python3 examples/run_llm_agent.py --runs 5                     # 5 full runs: estimate first, then
                                                                 # results/llm_runs_<model>.json + summary
  python3 examples/run_llm_agent.py --summary-only               # rebuild results/llm_runs_summary.md

Key: ANTHROPIC_API_KEY, else ~/.config/detail-dispatch/anthropic_key. Without one it skips cleanly.
Writes results/llm_run.json (every action, so the scoreboard can replay it for free) and results/llm_run.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dispatch_env.grading import strict_grade
from dispatch_env.llm_agent import (PRICES, Budget, BudgetExceeded, keyword_audit, load_api_key, multi_run_stats,
                                    play, replay)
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


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def build_multi_summary(specs, files: list[Path]) -> str:
    """Per model: mean and min-max scenario pass rate over runs, and passes per scenario (flaky if mixed)."""
    loaded = [json.loads(f.read_text()) for f in sorted(files)]
    stats = [multi_run_stats(specs, d["runs"]) for d in loaded]
    graded_on = grader_version()
    out = ["# LLM agent: repeated runs", "",
           "Each model played every scenario several times. All runs are re-graded by replaying the saved actions "
           f"on the current grader (**{graded_on}**); *recorded on* is the grader in place when the run was made. "
           "A scenario is **flaky** if it passed in some runs and failed in others.", "",
           "| Model | Runs | Recorded on | Scenario pass rate: mean (min-max) | Gated check score (mean) | Cost |",
           "|---|---|---|---|---|---|"]
    for d, st in zip(loaded, stats):
        out.append(f"| `{d['model']}` | {st['complete_runs']} of {len(d['runs'])} complete | `{d['grader']}` | "
                   f"**{pct(st['mean'])}** ({pct(st['min'])}-{pct(st['max'])}) | {pct(st['check_score_mean'])} | "
                   f"${d['cost']:.3f} |")
    out += ["", "## Passes per scenario", "",
            "| Scenario | " + " | ".join(f"`{d['model']}`" for d in loaded) + " |",
            "|---|" + "---|" * len(loaded)]
    for name in specs:
        cells = []
        for st in stats:
            p = st["per_scenario"][name]
            cells.append("-" if not p["runs"] else f"{p['passed']}/{p['runs']}" + (" **flaky**" if p["flaky"] else ""))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["", "## Flaky scenarios", ""]
    for d, st in zip(loaded, stats):
        flaky = [n for n, p in st["per_scenario"].items() if p["flaky"]]
        out.append(f"- `{d['model']}`: {', '.join(flaky) or 'none'}")
    out += ["", "## Most common failed checks", ""]
    for d, st in zip(loaded, stats):
        counts: dict[str, int] = {}
        for s in st["suites"]:
            for rep in s.reports.values():
                for c in rep.checks:
                    if not c.passed:
                        cat = category(c.name, c.reason)
                        counts[cat] = counts.get(cat, 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:6]
        out.append(f"- `{d['model']}`: " + (", ".join(f"{k} ({v})" for k, v in top) or "none"))
    return "\n".join(out) + "\n"


def run_suite(client, anthropic, specs, names, budget, model, effort, audit) -> tuple[dict, bool]:
    """Play `names` once. Returns (run, stopped) where stopped means a budget or API error ended it early."""
    run = {"model": model, "effort": effort, "date": date.today().isoformat(), "audited": audit, "scenarios": {}}
    start, stopped = budget.spent, False
    for name in names:
        spec = specs[name]
        print(f"{name} ...", end=" ", flush=True)
        try:
            res = play(client, spec, budget, effort=effort)
        except anthropic.APIStatusError as e:
            print(f"API error {e.status_code} ({type(e).__name__}); stopping.")
            stopped = True
            break
        except anthropic.APIConnectionError:
            print("network error; stopping.")
            stopped = True
            break
        flags = []
        if audit and res.status != "budget":
            try:
                flags = keyword_audit(client, budget, res.env, spec)
            except BudgetExceeded:
                pass
        rep = strict_grade(res.env, spec.expected)
        run["scenarios"][name] = {"status": res.status, "actions": res.actions, "cost": res.usage.cost(model),
                                  "usage": vars(res.usage), "keyword_flags": flags}
        print(f"{'PASS' if rep.passed else 'FAIL'} [{res.status}] {res.usage.calls} calls ${res.usage.cost(model):.4f}")
        if res.status == "budget":
            print(f"budget cap ${budget.max_cost:.2f} reached; stopping.")
            stopped = True
            break
    run["cost"] = budget.spent - start
    return run, stopped


GRADING_PATHS = ["dispatch_env/env.py", "dispatch_env/grading.py", "dispatch_env/models.py", "dispatch_env/clock.py",
                 "dispatch_env/loader.py", "scenarios"]


def grader_version() -> str:
    """The newest grader-* tag whose grading code and scenarios match the working tree exactly."""
    try:
        tags = subprocess.check_output(["git", "tag", "--list", "grader-*", "--sort=-creatordate"], cwd=ROOT,
                                       text=True).split()
        for tag in tags:
            same = subprocess.run(["git", "diff", "--quiet", tag, "--", *GRADING_PATHS], cwd=ROOT).returncode == 0
            untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "--",
                                                 *GRADING_PATHS], cwd=ROOT, text=True).strip()
            if same and not untracked:
                return tag
        return "untagged (grading code differs from every grader-* tag)"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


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
    ap.add_argument("--runs", type=int, default=1, help="full runs of the suite (>1: no judge audit, estimate first)")
    ap.add_argument("--summary-only", action="store_true", help="rebuild results/llm_runs_summary.md")
    args = ap.parse_args()

    specs = load_all()
    out = Path(args.out) if args.out else ROOT / "results" / ("llm_smoke" if args.smoke else "llm_run")
    summary_path = ROOT / "results" / "llm_runs_summary.md"
    if args.summary_only:
        summary_path.write_text(build_multi_summary(specs, list((ROOT / "results").glob("llm_runs_*.json"))))
        print(f"wrote {summary_path}")
        return 0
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
    if args.runs > 1:
        return multi(args, client, anthropic, specs, names, budget, summary_path)

    run, _ = run_suite(client, anthropic, specs, names, budget, args.model, args.effort, not args.no_audit)
    run["max_cost"] = args.max_cost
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


def multi(args, client, anthropic, specs, names, budget, summary_path) -> int:
    """--runs N: estimate from a one-scenario probe, stop if over the cap, then N full runs (no judge)."""
    grader = grader_version()
    print(f"grading on: {grader}")
    probe = "01_happy_path" if "01_happy_path" in names else names[0]
    print(f"cost probe: {probe} ...", end=" ", flush=True)
    res = play(client, specs[probe], budget, effort=args.effort)
    probe_cost = res.usage.cost(args.model)
    per_action = probe_cost / max(1, len(specs[probe].reference_solution))
    per_run = per_action * sum(len(specs[n].reference_solution) for n in names)
    estimate = budget.spent + per_run * args.runs
    print(f"${probe_cost:.4f}\nestimate: ~${per_run:.3f} per run x {args.runs} runs + probe = ${estimate:.3f} "
          f"(cap ${args.max_cost:.2f})")
    if estimate > args.max_cost:
        print("estimate is over the cap; not running.")
        return 2

    runs = []
    for i in range(args.runs):
        print(f"\n== run {i + 1}/{args.runs}")
        run, stopped = run_suite(client, anthropic, specs, names, budget, args.model, args.effort, audit=False)
        runs.append(run)
        if stopped:
            break
    data = {"model": args.model, "effort": args.effort, "grader": grader, "date": date.today().isoformat(),
            "max_cost": args.max_cost, "estimate": estimate, "probe_cost": probe_cost, "cost": budget.spent,
            "usage": vars(budget.usage), "runs": runs}
    path = ROOT / "results" / f"llm_runs_{args.model}.json"
    path.write_text(json.dumps(data, indent=1))
    summary_path.write_text(build_multi_summary(specs, list((ROOT / "results").glob("llm_runs_*.json"))))
    print(f"\nspent ${budget.spent:.4f} (estimate ${estimate:.3f}); wrote {path.name} and {summary_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
