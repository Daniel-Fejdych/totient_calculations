#!/usr/bin/env python3
"""
weakcore_sim.py -- simulate a machine with many very weak CPU cores (v2).

A simulated ("weak") core delivers a fixed fraction SHARE of one host
core.  With a 4-core host and 64 simulated cores, SHARE = 1/16.

All the enforcement happens in the C governor `weakcore_run`, which

  * measures the program's CPU consumption with
    perf_event_open(PERF_COUNT_SW_TASK_CLOCK, inherit=1)  -- nanosecond
    accurate, covering every OpenMP thread;
  * counts how many threads are actually busy (from
    /proc/<pid>/task/<tid>/schedstat deltas) so that a serial phase is
    granted one weak core and not the whole machine;
  * suspends / resumes the program (SIGSTOP/SIGCONT on its process
    group) to hold it at  busy_threads * SHARE  core-seconds per second.

This module is the Python side: it launches the governor, parses the
program output and the governor's diagnostics, and provides the
calibration entry point.

Version 1 of this file did the throttling in Python on top of
/proc/<pid>/stat (10 ms granularity).  See SIMULATION.md for the
measurements that motivated the rewrite.

Usage:
    python3 weakcore_sim.py calibrate
    python3 weakcore_sim.py run <cores> -- ./totient_sieve_omp 8 1000000
"""

import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GOVERNOR = os.path.join(HERE, "weakcore_run")

NPROC = len(os.sched_getaffinity(0))
MAX_CORES = 64
SHARE = NPROC / MAX_CORES          # 4 host cores / 64 weak cores = 1/16

_DIAG = re.compile(r"\[weakcore\] share=(\S+) cores=(\d+) meanbusy=(\S+) "
                   r"achieved=(\S+) cpu=(\S+) wall=(\S+) stops=(\d+)")


class SimResult:
    def __init__(self, stdout, diag, wall):
        self.stdout = stdout
        self.wall = wall
        self.sum = None
        self.runtime = None
        for line in stdout.splitlines():
            if line.startswith("Sum:"):
                self.sum = int(line.split()[1])
            elif line.startswith("Runtime:"):
                self.runtime = float(line.split()[1])
        self.meanbusy = self.achieved = self.cpu = None
        self.stops = None
        m = _DIAG.search(diag or "")
        if m:
            self.meanbusy = float(m.group(3))
            self.achieved = float(m.group(4))
            self.cpu = float(m.group(5))
            self.stops = int(m.group(7))

    def __repr__(self):
        return ("SimResult(runtime=%.3f, busy=%s, achieved=%s)"
                % (self.runtime or -1, self.meanbusy, self.achieved))


def run_on_simulated_machine(argv, cores, threads=None, env=None, timeout=None):
    """
    Run `argv` on a simulated machine with `cores` weak cores.

    `threads` is only used to set OMP_NUM_THREADS when the program does
    not take a thread argument itself; the governor decides the CPU
    budget from the number of threads it observes to be busy, so an idle
    thread never steals budget from a busy one.
    """
    if cores < 1:
        raise ValueError("cores must be >= 1")
    if not os.access(GOVERNOR, os.X_OK):
        raise RuntimeError("missing %s -- run 'make weakcore_run'" % GOVERNOR)

    child_env = dict(os.environ)
    child_env["OMP_NUM_THREADS"] = str(threads if threads else cores)
    child_env["OMP_DYNAMIC"] = "FALSE"
    # PASSIVE: idle threads sleep instead of spinning, so "busy" really
    # means "doing work" -- required for serial phases to be charged one
    # weak core rather than the whole machine.
    child_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if env:
        child_env.update(env)

    cmd = [GOVERNOR, repr(SHARE), str(cores), str(NPROC)] + list(argv)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=child_env,
                          timeout=timeout)
    wall = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError("%s failed (%d):\n%s"
                           % (" ".join(argv), proc.returncode, proc.stderr))
    res = SimResult(proc.stdout, proc.stderr, wall)
    if res.runtime is None:
        raise RuntimeError("could not parse program output:\n" + proc.stdout)
    return res


def parse_report(out):
    """Extract (Sum, Runtime) from a program's stdout."""
    total = runtime = None
    for line in out.splitlines():
        if line.startswith("Sum:"):
            total = int(line.split()[1])
        elif line.startswith("Runtime:"):
            runtime = float(line.split()[1])
    if total is None or runtime is None:
        raise RuntimeError("could not parse program output:\n" + out)
    return total, runtime


def native(argv, env=None):
    """Run a program directly on the host (no simulation)."""
    child_env = dict(os.environ)
    child_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if env:
        child_env.update(env)
    out = subprocess.run(argv, capture_output=True, text=True,
                         env=child_env).stdout
    return parse_report(out)


# ------------------------------------------------------------------ #
# Calibration
# ------------------------------------------------------------------ #
GT = os.path.join(HERE, "gt_workloads")
CALIB_UNITS_PER_CORE = 28000       # ~1 s of simulated time per weak core


def calibrate(core_counts=(1, 2, 4, 8, 16, 24, 32, 48, 64), reps=5,
              verbose=True):
    """
    Measure the speed of a weak core at every machine size.

    `gt_workloads ideal` with a work amount proportional to the number of
    cores must take the *same* time on every machine size if the weak
    cores are equally fast.  Returns {cores: factor}, factor =
    measured / expected (1.00 = perfect).
    """
    base = None
    factors, details = {}, {}
    for p in core_counts:
        ts = []
        for _ in range(reps):
            r = run_on_simulated_machine(
                [GT, "ideal", str(p), str(CALIB_UNITS_PER_CORE * p)], p,
                threads=p)
            ts.append(r.runtime)
        med = statistics.median(ts)
        if base is None:
            base = med
        factors[p] = med / base
        details[p] = (med, min(ts), max(ts))
        if verbose:
            print("  %2d weak cores: median %6.3f s  [%.3f .. %.3f]  "
                  "relative speed %.3f" % (p, med, min(ts), max(ts),
                                           base / med))
    return factors, details


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "calibrate":
        print("host CPUs %d, simulated core = %.4f host core (1/%.0f)"
              % (NPROC, SHARE, 1 / SHARE))
        calibrate()
        return 0
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        cores = int(sys.argv[2])
        argv = sys.argv[3:]
        if argv and argv[0] == "--":
            argv = argv[1:]
        r = run_on_simulated_machine(argv, cores)
        sys.stdout.write(r.stdout)
        print("(simulated cores %d, busy %.2f, achieved %.3f core-s/s, "
              "host wall %.3f s)" % (cores, r.meanbusy or 0, r.achieved or 0,
                                     r.wall))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
