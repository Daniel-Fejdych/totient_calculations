#!/usr/bin/env python3
"""
validate_against_host.py -- sanity check for the weak-core simulator.

For the core counts the host really has (1..NPROC) the programs are run
natively, and the measured runtimes are compared with the *scaled*
predictions produced by benchmark_simulated.py (ScaledRuntime column).
If the simulator and the scaling are sound, the two should agree to
within the host's own noise for compute-bound programs.

Writes results/host_validation.csv and prints a table.
"""

import csv
import os
import statistics
import subprocess
import sys

from weakcore_sim import NPROC, parse_report

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
REPS = 3

PARALLEL = {"Naive_OMP": "./totient_naive_omp",
            "Sieve_OMP": "./totient_sieve_omp",
            "Linear_OMP": "./totient_linear_omp"}
SEQUENTIAL = {"Naive_Seq": "./totient_naive_seq",
              "Sieve_Seq": "./totient_sieve_seq",
              "Linear_Seq": "./totient_linear_seq"}


def native(argv):
    ts = []
    for _ in range(REPS):
        out = subprocess.run(argv, capture_output=True, text=True).stdout
        ts.append(parse_report(out)[1])
    return statistics.median(ts)


def main():
    os.chdir(HERE)
    path = os.path.join(RESULTS, "simulated_benchmark.csv")
    if not os.path.exists(path):
        sys.exit("run benchmark_simulated.py first")
    with open(path) as f:
        sim = {(r["Algorithm"], int(r["Cores"])): r for r in csv.DictReader(f)}

    rows = []
    print("%-11s %5s %12s %12s %8s" % ("Algorithm", "cores", "host(s)",
                                       "scaled sim(s)", "ratio"))
    for name, binary in list(SEQUENTIAL.items()) + list(PARALLEL.items()):
        for cores in range(1, NPROC + 1):
            key = (name, cores)
            if key not in sim:
                continue
            n = sim[key]["N"]
            argv = ([binary, str(cores), n] if name in PARALLEL
                    else [binary, n])
            host = native(argv)
            pred = float(sim[key]["ScaledRuntime"])
            rows.append((name, cores, n, host, pred, pred / host))
            print("%-11s %5d %12.3f %12.3f %8.2f"
                  % (name, cores, host, pred, pred / host))

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "host_validation.csv"), "w") as f:
        f.write("Algorithm,Cores,N,HostRuntime,ScaledSimRuntime,Ratio\n")
        for r in rows:
            f.write("%s,%d,%s,%.6f,%.6f,%.4f\n" % r)
    print("\nwrote results/host_validation.csv")


if __name__ == "__main__":
    sys.exit(main())
