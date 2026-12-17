#!/usr/bin/env python3
"""
benchmark_simulated.py -- run the totient benchmark on the simulated
many-weak-core machine provided by weakcore_sim.py.

This is the equivalent of benchmark_totients_full.sh, but instead of real
cores it uses simulated cores that each run at SHARE (= 1/16) of a host
core, so up to 64 of them fit on a 4-core host.

Outputs (in results/):
    simulated_benchmark.csv   raw + scaled numbers, one row per measurement
    simulated_benchmark.md    human readable summary tables

Columns of the CSV
    Algorithm, N, Cores, Threads, Runs, SimRuntime, SimStdDevPct,
    ScaledRuntime, Speedup, Efficiency, Throughput, Sum
where
    SimRuntime    = mean wall-clock time measured on the simulated machine
    ScaledRuntime = SimRuntime * SHARE, i.e. the estimate for the same
                    machine if every core ran at host-core speed
    Speedup       = SimRuntime(sequential twin, 1 core) / SimRuntime
                    (scaling cancels, so it is identical for both)
Usage:
    python3 benchmark_simulated.py [--quick] [--runs R]
"""

import argparse
import os
import statistics
import subprocess
import sys

from weakcore_sim import (MAX_CORES, NPROC, SHARE, calibrate, parse_report,
                          run_on_simulated_machine)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

CORE_COUNTS = [1, 2, 4, 8, 16, 24, 32, 48, 64]

# (family, N) -- sizes chosen so that one weak core needs a few seconds
WORKLOAD = {
    "naive": 2500000,
    "sieve": 20000000,
    "linear": 50000000,
}

# The sequential programs always use exactly one core, so their runtime
# cannot depend on how many cores the simulated machine has.  They are
# still run on several machine sizes (as a control that the simulator is
# consistent), but there is no point in doing all nine.
SEQ_CORE_COUNTS = [1, 8, 64]

PROGRAMS = [
    # (name, family, binary, parallel?)
    ("Naive_Seq", "naive", "./totient_naive_seq", False),
    ("Naive_OMP", "naive", "./totient_naive_omp", True),
    ("Sieve_Seq", "sieve", "./totient_sieve_seq", False),
    ("Sieve_OMP", "sieve", "./totient_sieve_omp", True),
    ("Linear_Seq", "linear", "./totient_linear_seq", False),
    ("Linear_OMP", "linear", "./totient_linear_omp", True),
]


def calibrate_overhead(core_counts, reps=5):
    """
    Residual accuracy of the simulated machine per machine size.

    `gt_workloads ideal` with work proportional to the number of cores
    must take the same time on every machine size.  The factor returned
    (measured / 1-core measurement) is divided out of the benchmark
    numbers, which removes the simulator's remaining systematic error
    (about -12 % at 64 cores, see results/accuracy_v2.txt).
    """
    print("Simulator calibration (ground-truth 'ideal' workload):")
    factors, _ = calibrate(core_counts, reps=reps)
    print()
    return factors


def measure(binary, parallel, n, cores, runs):
    """Run one program `runs` times on a `cores`-weak-core machine."""
    argv = [binary, str(cores), str(n)] if parallel else [binary, str(n)]
    threads = cores if parallel else 1
    times, total = [], None
    for _ in range(runs):
        r = run_on_simulated_machine(argv, cores, threads=threads)
        if total is None:
            total = r.sum
        elif total != r.sum:
            raise RuntimeError("%s produced inconsistent sums (%d != %d)"
                               % (binary, total, r.sum))
        times.append(r.runtime)
    mean = statistics.median(times)
    # A run that is shorter than a few throttle periods is not throttled
    # faithfully (it can finish inside a single "on" slice).
    # A run shorter than ~0.5 s can finish inside a couple of throttle
    # slices, which makes the emulated core speed inaccurate.
    reliable = mean >= 0.3
    sd = (max(times) - min(times)) / mean * 100 if mean else 0.0
    return mean, sd, total, reliable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--quick", action="store_true",
                    help="fewer core counts / smaller N, for a smoke test")
    args = ap.parse_args()

    cores_list = [1, 4, 16, 64] if args.quick else CORE_COUNTS
    work = {k: (v // 10 if args.quick else v) for k, v in WORKLOAD.items()}
    runs = 1 if args.quick else args.runs

    os.makedirs(RESULTS, exist_ok=True)
    os.chdir(HERE)

    for _, _, binary, _ in PROGRAMS:
        if not os.access(binary, os.X_OK):
            sys.exit("missing binary %s -- run 'make' first" % binary)

    print("Simulated machine : up to %d cores, each %.4f x a host core "
          "(host has %d cores)" % (MAX_CORES, SHARE, NPROC))
    print("Core counts       : %s" % cores_list)
    print("Repetitions       : %d\n" % runs)

    factors = calibrate_overhead(sorted(set(cores_list) | {1}))

    rows = []
    baseline = {}       # family -> sequential 1-core simulated runtime

    for name, family, binary, parallel in PROGRAMS:
        n = work[family]
        prog_cores = cores_list if parallel else [c for c in cores_list
                                                  if c in SEQ_CORE_COUNTS]
        prog_runs = runs if parallel else 3
        for cores in prog_cores:
            mean, sd, total, ok = measure(binary, parallel, n, cores, prog_runs)
            threads = cores if parallel else 1
            # remove the measured simulator overhead for this thread count
            corrected = mean / factors[cores if parallel else 1]
            if not parallel and cores == prog_cores[0]:
                baseline[family] = corrected
            base = baseline.get(family, corrected)
            speedup = base / corrected
            rows.append(dict(Algorithm=name, N=n, Cores=cores,
                             Threads=threads, Runs=prog_runs,
                             SimRuntime=mean, SimSpreadPct=sd,
                             OverheadFactor=factors[cores if parallel else 1],
                             CorrectedSimRuntime=corrected,
                             ScaledRuntime=corrected * SHARE,
                             Speedup=speedup, Efficiency=speedup / cores,
                             Throughput=n / (corrected * SHARE), Sum=total,
                             Reliable=int(ok)))
            print("%-11s N=%-9d cores=%-3d sim=%8.3fs (+-%4.1f%%)  "
                  "corr=%8.3fs  scaled=%7.4fs  speedup=%5.2f%s"
                  % (name, n, cores, mean, sd, corrected, corrected * SHARE,
                     speedup,
                     "" if ok else "  [too short to throttle faithfully]"))
        print()

    csv_path = os.path.join(RESULTS, "simulated_benchmark.csv")
    with open(csv_path, "w") as f:
        cols = ["Algorithm", "N", "Cores", "Threads", "Runs", "SimRuntime",
                "SimSpreadPct", "OverheadFactor", "CorrectedSimRuntime",
                "ScaledRuntime", "Speedup", "Efficiency", "Throughput",
                "Sum", "Reliable"]
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(("%.6f" % r[c]) if isinstance(r[c], float)
                             else str(r[c]) for c in cols) + "\n")

    md_path = os.path.join(RESULTS, "simulated_benchmark.md")
    with open(md_path, "w") as f:
        f.write("# Simulated many-weak-core benchmark\n\n")
        f.write("Host: %d cores. Simulated core = %.4f host core "
                "(slowdown %.1fx). Repetitions: %d.\n\n"
                % (NPROC, SHARE, 1 / SHARE, runs))
        for name, family, _, _ in PROGRAMS:
            f.write("## %s (N = %d)\n\n" % (name, work[family]))
            f.write("| Cores | Simulated runtime (s) | Corrected (s) | "
                    "Scaled to host-speed cores (s) | Speedup | Efficiency "
                    "|\n|---|---|---|---|---|---|\n")
            for r in rows:
                if r["Algorithm"] == name:
                    f.write("| %d | %.3f | %.3f | %.4f | %.2f | %.2f |\n"
                            % (r["Cores"], r["SimRuntime"],
                               r["CorrectedSimRuntime"], r["ScaledRuntime"],
                               r["Speedup"], r["Efficiency"]))
            f.write("\n")

    print("wrote %s\nwrote %s" % (csv_path, md_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
