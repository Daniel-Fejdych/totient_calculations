#!/usr/bin/env python3
"""
simulator_accuracy.py -- how accurate is the simulated weak-core machine?

It runs the `gt_workloads` micro-benchmarks, whose speedup is known
analytically, on the simulated machine and compares the measurement with
the theoretical value.

Trick used to keep every single run short (~1 s) while still covering
1..64 cores: the amount of work is scaled with the core count so that
the *expected* runtime is the same at every machine size,

    units(P) = base / g(P),      g(P) = T_theory(P) / (units * unit_cost)

so any deviation from a flat line is simulator error, and no run is so
short that the control loop cannot act.

    ideal      g(P) = 1/P                speedup = P
    serial     g(P) = 1                  speedup = 1
    amdahl(f)  g(P) = (1-f) + f/P        speedup = 1/((1-f)+f/P)
    imbalance  g(P) = 2/(P+1)            speedup = (P+1)/2
    half(c)    g(P) = 1/min(P,c)         speedup = min(P,c)

Output: results/simulator_accuracy.csv  + a printed table.
"""

import argparse
import os
import statistics
import sys

from weakcore_sim import (GT, MAX_CORES, NPROC, SHARE, native,
                          run_on_simulated_machine)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

CORES = [1, 2, 4, 8, 16, 24, 32, 48, 64]
BASE_UNITS = 28000            # ~1 s of simulated time


def cases():
    return [
        ("ideal", "ideal", None, lambda p: 1.0 / p, lambda p: float(p)),
        ("serial", "serial", None, lambda p: 1.0, lambda p: 1.0),
        ("amdahl_f0.5", "amdahl", 0.5,
         lambda p: 0.5 + 0.5 / p, lambda p: 1.0 / (0.5 + 0.5 / p)),
        ("amdahl_f0.9", "amdahl", 0.9,
         lambda p: 0.1 + 0.9 / p, lambda p: 1.0 / (0.1 + 0.9 / p)),
        ("imbalance", "imbalance", None,
         lambda p: 2.0 / (p + 1), lambda p: (p + 1) / 2.0),
        ("half_cap8", "half", 8.0,
         lambda p: 1.0 / min(p, 8), lambda p: float(min(p, 8))),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--cores", type=int, nargs="*", default=CORES)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    rows = []

    print("Simulated machine: %d weak cores max, 1 weak core = %.4f host core"
          % (MAX_CORES, SHARE))
    print("Host cores: %d, repetitions per point: %d\n" % (NPROC, args.reps))

    for label, kind, param, g, speedup in cases():
        print("== %s ==" % label)
        print("%6s %8s %8s %8s %9s %9s %8s %7s"
              % ("cores", "median", "min", "max", "speedup", "theory",
                 "error%", "busy"))
        base_time = None
        for p in args.cores:
            units = max(1, int(round(BASE_UNITS / g(p))))
            argv = [GT, kind, str(p), str(units)]
            if param is not None:
                argv.append(str(param))
            ts, busy = [], []
            for _ in range(args.reps):
                r = run_on_simulated_machine(argv, p, threads=p)
                ts.append(r.runtime)
                busy.append(r.meanbusy or 0.0)
            med = statistics.median(ts)
            if base_time is None:
                base_time = med          # 1-core reference (units = base/g(1))
            # measured speedup = (work done) / (time) relative to 1 core
            work_ratio = units / max(1, int(round(BASE_UNITS / g(args.cores[0]))))
            meas_speedup = work_ratio * base_time / med
            theory = speedup(p)
            err = (meas_speedup / theory - 1.0) * 100.0
            rows.append((label, p, units, med, min(ts), max(ts), meas_speedup,
                         theory, err, statistics.median(busy)))
            print("%6d %8.3f %8.3f %8.3f %9.2f %9.2f %+8.1f %7.1f"
                  % (p, med, min(ts), max(ts), meas_speedup, theory, err,
                     statistics.median(busy)))
        print()

    path = os.path.join(RESULTS, "simulator_accuracy.csv")
    with open(path, "w") as f:
        f.write("Case,Cores,Units,MedianRuntime,MinRuntime,MaxRuntime,"
                "MeasuredSpeedup,TheorySpeedup,ErrorPct,MeanBusy\n")
        for r in rows:
            f.write("%s,%d,%d,%.6f,%.6f,%.6f,%.4f,%.4f,%.2f,%.2f\n" % r)
    print("wrote", path)

    errs = [abs(r[8]) for r in rows]
    print("mean |error| = %.1f %%, worst = %.1f %%"
          % (statistics.mean(errs), max(errs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
