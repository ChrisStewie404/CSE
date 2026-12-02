#!/usr/bin/env python3
"""Run `bench_ref` and `bench_student`, summarizes their numbers into one table.

Usage:
  uv run python nanoinfer/bench/report.py --ref build/nanoinfer/bench_ref \
      --student build/nanoinfer/bench_student --model tiny:20260832

--repeat defaults to 1. Use --repeat 3 to take the median of three runs, which
smooths out measurement noise. Bench on tiny, not on the real model: a report
there takes far too long.

Grading reads the ratio column: under --threads 4, any one scenario at >= 2.0
is full marks (lab4-tasks.md §1).
"""
import argparse
import os
import statistics
import subprocess
import sys

SCENARIOS = ["agent", "prefill", "decode"]

# Which metric each scenario is scored on, and whether lower or higher is better.
KEY_METRIC = {
    "agent": ("total_s", "lower"),
    "prefill": ("ttft_ms", "lower"),
    "decode": ("tok_s", "higher"),
}


def run_once(exe: str, scenario: str, model: str, extra: list[str],
             thread_limit: int) -> dict:
    """Run bench once and parse its `<scenario> <metric> <value>` lines.

    Returns {metric: value}. The env line lands in the same dict (its
    "scenario" column reads env); callers pick out what they need.

    thread_limit goes in as OMP_THREAD_LIMIT, an upper bound the OpenMP runtime
    enforces for the whole process. omp_set_num_threads cannot raise it, so the
    graded thread count holds whatever the engine does.

    OMP_WAIT_POLICY=active keeps worker threads spinning between parallel
    regions. Without it, Homebrew libomp on macOS puts them to sleep after
    every region, and a decode step opens ~30 regions: measured on an M5,
    --threads 4 gave no speedup at all (1.6k tok/s, same as 1 thread) with the
    default policy and 3.5k with active. Both sides get the same env, and
    bench sets it too, so running bench by hand agrees with this table.
    """
    env = dict(os.environ, OMP_THREAD_LIMIT=str(thread_limit),
               OMP_WAIT_POLICY="active")
    out = subprocess.run([exe, "--scenario", scenario, "--model", model] + extra,
                         capture_output=True, text=True, check=True,
                         env=env).stdout
    metrics = {}
    for line in out.splitlines():
        if line.startswith("#"):
            continue  # bench's `# threads=N openmp=on` header, not a metric
        parts = line.split()
        if len(parts) == 3:
            try:
                metrics[parts[1]] = float(parts[2])
            except ValueError:
                pass  # non-numeric line, not a metric
    return metrics


def median_of(exe: str, scenario: str, model: str, repeat: int,
              extra: list[str], thread_limit: int) -> dict:
    """Run repeat times and take the median of each metric (repeat==1: that run)."""
    runs = [run_once(exe, scenario, model, extra, thread_limit)
            for _ in range(repeat)]
    keys = set().union(*(r.keys() for r in runs))
    return {k: statistics.median([r[k] for r in runs if k in r]) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="bench_ref executable")
    ap.add_argument("--student", required=True, help="bench_student executable")
    ap.add_argument("--model", required=True, help="tiny:SEED, or a path to a .bin")
    ap.add_argument("--repeat", type=int, default=1,
                    help="runs per scenario; the median is reported")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS),
                    help="comma separated; all three by default")
    ap.add_argument("--quick", action="store_true",
                    help="passed to bench: cut every scenario's token count by 10x")
    ap.add_argument("--threads", type=int, default=4,
                    help="threads for both benches, and the process-wide "
                         "OMP_THREAD_LIMIT cap. The graded setting is the "
                         "default 4; reference is single-threaded, so changing "
                         "this only moves the student side")
    ap.add_argument("--bench-arg", action="append", default=[], metavar="ARG",
                    help="extra argument forwarded verbatim to both benches, "
                         "repeatable. Not used for grading; internal measurements "
                         "use it to cap threads or set a KV budget. A value "
                         "starting with - must use the = form, e.g. "
                         "--bench-arg=--threads --bench-arg=2, or argparse reads "
                         "it as a new option")
    args = ap.parse_args()

    # --threads goes before --bench-arg: bench applies flags in order, so an
    # internal measurement passing --bench-arg=--threads --bench-arg=2 still wins.
    extra = (["--quick"] if args.quick else []) + \
        ["--threads", str(args.threads)] + args.bench_arg
    env = {}
    best_ratio = 0.0
    for scenario in args.scenarios.split(","):
        if scenario not in KEY_METRIC:
            print(f"unknown scenario {scenario}", file=sys.stderr)
            return 2
        metric, better = KEY_METRIC[scenario]
        r = median_of(args.ref, scenario, args.model, args.repeat, extra, args.threads)
        s = median_of(args.student, scenario, args.model, args.repeat, extra, args.threads)
        env = env or {k: v for k, v in r.items() if k.startswith(("cores", "rss", "peak", "weights"))}
        if metric not in r or metric not in s:
            print(f"{scenario:9s} {metric:10s} metric missing, skipped",
                  file=sys.stderr)
            continue
        ratio = (r[metric] / s[metric]) if better == "lower" else (s[metric] / r[metric])
        best_ratio = max(best_ratio, ratio)
        print(f"{scenario:9s} {metric:10s} reference={r[metric]:<12.6g} "
              f"student={s[metric]:<12.6g} ratio={ratio:.2f}")

    if env:
        print(f"env       cores={env.get('cores', 0):.0f}   "
              f"rss_minus_weights_mb={env.get('rss_minus_weights_mb', 0):.1f}")
    # Full marks: any one scenario at >= 2.0 (lab4-tasks.md §1). While student
    # is still a copy of reference this stays at 1.00.
    print(f"# best ratio={best_ratio:.2f}"
          f" (full marks at 2.00 @ --threads {args.threads}, lab4-tasks.md §1)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
