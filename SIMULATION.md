# Simulating a machine with many very weak CPU cores

The host has **4 physical cores**, but the totient benchmark is meant to
run up to 64. The programs are therefore executed on a *simulated*
machine whose cores are a fixed fraction of a host core, and the results
are scaled back to host-core speed afterwards.

This document describes **version 2** of that simulator, why version 1
was unreliable, every experiment that was run to tune and verify it, and
the actual numbers those experiments produced.

```sh
make sim            # build weakcore_run, gt_workloads, calib_spin
make simcalibrate   # are the weak cores equally fast at every machine size?
make simaccuracy    # ground-truth accuracy suite  -> results/accuracy_v2.txt
make simbench       # totient benchmark            -> results/simulated_benchmark.*
make simvalidate    # scaled predictions vs real host runs
```

---

## 1. Model

One simulated ("weak") core delivers

    SHARE = host_cores / MAX_CORES = 4 / 64 = 1/16

of a host core. A program running with `b` busy threads on a simulated
machine is allowed to consume

    budget = b * SHARE        [CPU-seconds per wall second]

so every busy thread receives exactly one weak core, no matter how many
cores the machine has or how many of them are idle. Because the
programs measure **wall-clock** time, the time they print is the time on
the simulated machine (time passes while they are suspended, exactly as
a slow core would make it pass), and

    runtime on host-speed cores  =  simulated runtime * SHARE.

## 2. Implementation

`weakcore_run.c` (C, one process per run) is the governor:

| what | how |
|---|---|
| CPU consumed by the program | `perf_event_open(PERF_COUNT_SW_TASK_CLOCK, inherit=1)` on the child: nanosecond resolution, all OpenMP threads included, one 8-byte read per tick |
| control | 1 ms tick; the budget is integrated over time and the program is SIGSTOPped while it is ahead and SIGCONTinued when it falls behind |
| burst regulator | credit and debt are both capped (`BURST_S` = 50 ms of simulated time, `MAX_DEBT_BURSTS` = 4), so the program runs in ~50 ms chunks rather than being chopped every millisecond |
| busy-thread count | per-thread CPU deltas from `/proc/<pid>/task/<tid>/schedstat`; a thread is busy if it got ≥10 % of the busiest thread's CPU **and** ≥0.2 ms in the window, and stays counted for 50 ms |
| start-up | the CPU used before the first busy measurement (creating up to 64 OpenMP threads) is forgiven, because a real many-core machine pays that cost in parallel |

`weakcore_sim.py` is the Python wrapper (launch, parse, calibrate);
`benchmark_simulated.py` runs the totient benchmark on it;
`simulator_accuracy.py` runs the ground-truth accuracy suite;
`validate_against_host.py` compares the scaled predictions with real
runs on the host's 1–4 cores.

### Why not count instructions?

Retired instructions would be the ideal currency for a simulated core —
they are deterministic and independent of cache/frequency effects. It
does not work on this host:

```
$ ./pt                       # perf_event_open(PERF_TYPE_HARDWARE, INSTRUCTIONS)
perf_event_open: No such file or directory      (ENOENT)
$ ./pt   # same, with PERF_TYPE_SOFTWARE / TASK_CLOCK
instructions=24526970                            (works)
```

The VM does not virtualise the PMU, so no hardware counters exist
(`perf_event_paranoid = 2`, no `perf` binary, no writable cgroups, no
root either). The fallback chosen is `SW_TASK_CLOCK`, which has the
same nanosecond resolution as an instruction counter would and is
inherited by every thread; what it does *not* do is make memory stalls
free, which is the main remaining source of error (§7).

---

## 3. Ground-truth programs (`gt_workloads.c`)

All of them run the same pure-ALU kernel (xorshift, no memory traffic),
so their speedup is known analytically and any deviation is simulator
error:

| kind | distribution of the work | speedup(P) |
|---|---|---|
| `ideal` | W split evenly over P threads | P |
| `serial` | all of W in one thread, others wait | 1 |
| `amdahl f` | (1-f)·W serial, f·W parallel | 1/((1-f)+f/P) |
| `imbalance` | thread *i* gets a share ∝ (i+1) | (P+1)/2 |
| `half cap` | work split over at most `cap` threads | min(P, cap) |

Check that the theory holds on the real host (3 runs, native, host
cores):

```
ideal      1 thr 0.2121 s   2 thr 0.1160 s   4 thr 0.0601 s   -> 1.00 / 1.83 / 3.53
serial     1 thr 0.2145 s   2 thr 0.2128 s   4 thr 0.2136 s   -> 1.00 / 1.01 / 1.00
amdahl .5  1 thr 0.2227 s   2 thr 0.1552 s   4 thr 0.1393 s   -> 1.00 / 1.43 / 1.60  (theory 1.60)
imbalance  1 thr 0.2264 s   2 thr 0.1486 s   4 thr 0.0903 s   -> 1.00 / 1.52 / 2.51  (theory 2.50)
```

The experiments are designed so that **every individual run lasts about
one second**: the work is scaled with the core count,
`units(P) = base / g(P)` where `g(P)` is the theoretical time factor, so
the expected runtime is flat across machine sizes. This is what lets us
use many short runs (5 repetitions × 9 core counts × 6 cases = 270 runs
in ~8 minutes) instead of a few long ones.

---

## 4. What was wrong with version 1, and what each fix did

Version 1 threw a fixed duty cycle at the process from a Python loop
that read `/proc/<pid>/stat` (10 ms granularity) and assumed the machine
size equalled the number of busy threads.

Measured failures of v1 (see §6 for the v2 numbers on the same tests):

| symptom | measurement |
|---|---|
| weak cores not equally fast | same per-thread work took 0.86–1.08 s depending on machine size (±12 %), and the calibration factor itself jumped between 0.91 and 1.27 from run to run |
| superlinear speedup | `Naive_OMP` reached **68x on 64 cores**, efficiency 1.05 at 2–4 cores |
| Amdahl's law broken | never tested in v1; retested with the v1 budget rule: the strictly serial program "sped up" **15.6x on 64 cores** (+1459 % error) |
| optimistic scaling | scaled predictions were 0.39–0.93 of the measured host runtime |

Fixes, in the order they were made, each verified by re-running the
`ideal`/`serial` pair:

1. **Throttle from the thread count, not the machine size** (v1 bug: a
   single-threaded program on a 64-core machine ran 16x too fast).
2. **Nanosecond CPU accounting** via `perf_event_open` instead of
   `/proc/<pid>/stat`, and the control loop moved from Python to C.
   Same-work runtimes tightened from 0.86–1.08 s to 0.95–1.01 s.
3. **Closed loop with an integrated budget.** First version of this
   reset the allowance from the *current* budget each tick, which made a
   16-thread run consume only 0.38 of its 0.89 budget; integrating the
   budget fixed it.
4. **Debt cap.** Creating 64 OpenMP threads burns ~0.12 CPU-seconds
   before the governor can react; at a 6 % budget the program was then
   frozen for **1.9 s** to pay it back (observed directly in the
   `[dbg2]` trace: `used=0.117 allowed=0.006 run=0` for two seconds).
   Both debt and credit are now capped at a few bursts, and the start-up
   CPU is forgiven at the first busy measurement.
5. **Busy-thread detection**, needed so a serial phase only gets one
   weak core. Four estimators were tried:

   | estimator | `ideal` P=16 (want 16) | `serial` P=16 (want 1) | verdict |
   |---|---|---|---|
   | instantaneous state `R` | 7.6 | 1.0 | under-counts busy threads |
   | state `R` or `T` | 7.6–12 | 12.7 | `T` also marks *sleeping* threads (SIGSTOP), so idle threads look busy |
   | `sum(Δcpu)/max(Δcpu)` | 5.8–7.8 | 1.0–1.3 | under-counts: host slices are not equal inside a window |
   | **Δcpu ≥ 10 % of the busiest thread, held 50 ms** | 13–15 | 1.0 | used |

6. **Absolute noise floor (0.2 ms).** Every SIGCONT wakes all threads;
   without the floor an idle thread occasionally passed the relative
   test and the serial case collapsed to 0.12 s instead of ~1.0 s.
7. **Bursts of 50 ms** instead of millisecond chopping: with 1 ms
   slices the host scheduler never rotated through 16–64 oversubscribed
   threads, so the busy count (and with it the budget) was too low.

Parameter sweeps that were actually run (3 repetitions each, times in
seconds, target ≈1.03 s):

| `BUSY_REL_THRESH` | ideal P=16 | ideal P=64 | serial P=16 | serial P=64 |
|---|---|---|---|---|
| 0.05 | 1.06–1.31 | 1.06–1.10 | 0.46–0.83 | 0.26–0.58 |
| **0.10** | 1.00–1.25 | 1.11–1.26 | 0.77–0.87 | 0.86–1.00 |
| 0.20 | 0.92–1.19 | 1.08–1.31 | 0.78–0.86 | 0.20–0.95 |

| `BUSY_HOLD_S` | ideal P=16/64 | serial P=16/64 | imbalance P=16/64 | amdahl .9 P=16/64 |
|---|---|---|---|---|
| 0.30 | 1.09/1.05 | 0.73/0.90 | 0.90/0.83 | 0.59/0.75 |
| 0.10 | 1.12/1.05 | 0.73/0.90 | 0.90/0.83 | 0.59/0.75 |
| **0.05** | 1.29/1.06 | 0.79/0.85 | 0.99/1.01 | 0.85/0.78 |

| busy window | ideal P=16 | serial P=16 |
|---|---|---|
| 20 ms only | 1.28 | 0.28–0.78 (noisy) |
| **100 ms (20 ms for the first 300 ms)** | 0.98 | 1.02 |

Other things that were tried and rejected: pinning the program to
`min(threads, 4)` CPUs instead of all 4 (no measurable difference:
0.88–1.01 vs 0.87–1.03), and running `nice 19` ballast spinners to keep
the host out of idle states (no improvement: 0.88–1.06 vs 0.86–1.01).

---

## 5. Test 1 — are the weak cores equally fast? (`make simcalibrate`)

`gt_workloads ideal` with work proportional to the number of cores must
take the same time on every machine size. 5 repetitions per size
(`results/calibration.txt`):

```
 1 weak cores: median 0.846 s  [0.821 .. 0.849]   relative speed 1.000
 2 weak cores: median 0.891 s  [0.863 .. 0.902]   relative speed 0.949
 4 weak cores: median 0.840 s  [0.809 .. 0.927]   relative speed 1.007
 8 weak cores: median 0.875 s  [0.826 .. 0.921]   relative speed 0.967
16 weak cores: median 0.931 s  [0.877 .. 1.107]   relative speed 0.909
24 weak cores: median 0.968 s  [0.869 .. 1.203]   relative speed 0.874
32 weak cores: median 0.897 s  [0.861 .. 1.231]   relative speed 0.943
48 weak cores: median 0.952 s  [0.872 .. 0.997]   relative speed 0.888
64 weak cores: median 0.971 s  [0.923 .. 0.980]   relative speed 0.871
```

A weak core keeps its speed to within **−13 %** at every machine size,
and the deviation is a smooth, slightly *pessimistic* trend (big
machines a little slow) rather than the noisy ±25 % of version 1, whose
calibration factor alone bounced between 0.91 and 1.27 between repeats
of the same measurement. The remaining slope is divided out by the
calibration step of the benchmark driver.

## 6. Test 2 — ground-truth accuracy (`make simaccuracy`)

5 repetitions per point, ~1 s per run, 270 runs, full output in
`results/accuracy_v2.txt`, raw data in `results/simulator_accuracy.csv`.
Error = measured speedup / theoretical speedup − 1, in per cent:

| case | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| ideal (speedup P) | 0 | −5 | +0 | −16 | −7 | −9 | −7 | −9 | −10 |
| serial (speedup 1) | 0 | −1 | −2 | −4 | −7 | −12 | −15 | −22 | −25 |
| amdahl f=0.5 | 0 | +1 | −9 | −13 | −19 | −18 | −20 | −25 | −26 |
| amdahl f=0.9 | 0 | −4 | −3 | −10 | −18 | −16 | −25 | −17 | −20 |
| imbalance ((P+1)/2) | 0 | +18 | +4 | +17 | +26 | −1 | +14 | +2 | +19 |
| half (cap 8) | 0 | −5 | −1 | −5 | −17 | −10 | −17 | −15 | −16 |

**mean |error| = 10.7 %, worst = 25.7 %.**

Concrete measured speedups at 64 simulated cores (theory in brackets):
ideal 57.5 (64), serial **0.75 (1)**, amdahl f=0.9 7.0 (8.8),
imbalance 38.8 (32.5), half-cap-8 6.8 (8).

The same suite run with the version-1 budget rule (no busy-thread
detection) gave mean |error| = 266 % and a worst case of **+1459 %** —
the strictly serial program "sped up" 15.6x on 64 cores. So the
qualitative laws that matter for a scaling study (a serial program does
not speed up, Amdahl's law holds, a capped workload saturates at its
cap) are now reproduced; the residual bias is mostly negative, i.e. the
simulator slightly over-charges big machines, which is the safe
direction.

## 7. Test 3 — totient benchmark (`make simbench`)

5 repetitions per point (3 for the sequential programs, which cannot
depend on the core count), N chosen so a one-core run takes ~15 s of
simulated time. Full log: `results/simulated_benchmark.log`, data:
`results/simulated_benchmark.csv` / `.md`.

Simulated runtime in seconds (median) and speedup against the matching
sequential program:

| cores | Naive_OMP (N=2.5e6) | Sieve_OMP (N=2e7) | Linear_OMP (N=5e7) |
|---|---|---|---|
| 1 | 14.12 (1.16) | 13.64 (0.88) | 21.42 (0.74) |
| 2 | 7.10 (2.37) | 7.86 (1.58) | 10.80 (1.52) |
| 4 | 3.42 (4.91) | 5.08 (2.44) | 5.49 (2.98) |
| 8 | 1.83 (8.92) | 3.66 (3.30) | 2.81 (5.65) |
| 16 | 0.87 (20.3) | 2.63 (4.94) | 1.51 (11.4) |
| 24 | 0.61 (27.6) | 2.33 (5.31) | 1.10 (14.9) |
| 32 | 0.46 (35.5) | 2.36 (5.13) | 0.92 (17.4) |
| 48 | 0.37 (42.6) | 2.26 (5.08) | 0.89 (17.0) |
| 64 | 0.30 (51.9) | 2.38 (4.80) | 0.67 (22.3) |

Sequential controls (must be flat in the core count, and are):
`Sieve_Seq` 12.07 / 11.90 / 12.09 s at 1 / 8 / 64 cores (±1 %),
`Naive_Seq` 16.34 / 16.09 / 14.32 s (±7 %),
`Linear_Seq` 15.89 / 14.57 / 14.02 s (±7 %, one outlier run).

Scaled back to host-speed cores (simulated time × 1/16):

| cores | Naive_OMP | Sieve_OMP | Linear_OMP |
|---|---|---|---|
| 1 | 0.883 s | 0.853 s | 1.339 s |
| 4 | 0.208 s | 0.309 s | 0.334 s |
| 16 | 0.050 s | 0.153 s | 0.087 s |
| 64 | 0.020 s | 0.157 s | 0.045 s |

## 8. Test 4 — scaled predictions vs the real host (`make simvalidate`)

The host really has 4 cores, so 1–4 can be checked directly. Ratio =
scaled prediction / measured host runtime (1.00 = perfect, >1 =
simulator pessimistic):

| program | 1 core | 2 cores | 4 cores |
|---|---|---|---|
| Naive_OMP | 1.19 | 1.13 | 1.09 |
| Linear_OMP | 1.24 | 1.16 | 1.21 |
| Sieve_OMP | 1.73 | 1.78 | 1.90 |
| Naive_Seq | 1.38 | – | – |
| Sieve_Seq | 1.75 | – | – |
| Linear_Seq | 1.85 | – | – |

Compute-bound code is predicted to ~10–25 %. The memory-bound classic
sieve is predicted ~1.8x too slow, and this is structural: a cache miss
costs wall-clock time on the host, that time is charged to the program's
CPU budget, and the budget is then stretched by 16. In other words the
simulated weak core has a *16x slower pipeline but a full-speed memory
system expressed in 16x more simulated seconds*, so memory stalls are
over-charged. (Version 1 had the opposite bias for the same structural
reason and was 1.6–2.5x optimistic.) Any statement about bandwidth-bound
kernels on a 64-core machine should therefore be treated as
order-of-magnitude only.

Host stability was measured too, because it limits everything above: 10
native runs of the same workload spaced 10 s apart gave 0.0594–0.0613 s
(±1.6 %), but the same workload measured during a different session gave
0.0723 s (+21 %). The host is a shared VM and drifts by up to ~25 %
between sessions; all comparisons are therefore made inside one session
and against a baseline measured in that same session.

---

## 9. Is version 2 more reliable than version 1?

Yes, clearly, on every test that can be checked against a known answer:

| property | v1 | v2 |
|---|---|---|
| weak-core speed constant across machine sizes | ±25 % (and noisy) | −13 % (smooth) |
| strictly serial program on 64 cores | 15.6x speedup (+1459 %) | 0.75x (−25 %) |
| Amdahl f=0.9 on 64 cores | not measurable (no busy detection) | 7.01x vs 8.77x theory (−20 %) |
| embarrassingly parallel on 64 cores | 68x (superlinear, impossible) | 57.5x |
| mean \|error\| over the ground-truth suite | 266 % | **10.7 %** |
| scaled prediction vs host, compute-bound | 0.84–0.93 (optimistic) | 1.09–1.24 (pessimistic) |
| totient naive speedup at 64 cores | 68x (impossible) | 51.9x (plausible) |

What is still imperfect, and what could still be wrong:

1. **Memory-bound code is mis-modelled** (~1.8x pessimistic, §8). The
   `Sieve_OMP` saturation at ~5x is therefore *qualitatively* right
   (bandwidth-bound kernels do saturate) but the number itself is not
   trustworthy.
2. **Systematic −10…−20 % on large machines** for compute-bound code
   (§6). The benchmark divides the measured calibration factor out,
   which removes most of it, but not per-phase.
3. **Phase transitions lag.** The busy count is updated every 100 ms
   (20 ms during the first 300 ms), so a program that alternates between
   serial and parallel phases faster than that gets a blurred budget.
   This is the likely cause of the −20 % on the Amdahl cases.
4. **No caches, no NUMA, no per-core frequency.** 64 weak cores share
   4 real cores, their caches and one memory controller.
5. **Host drift** of up to ~25 % between sessions (§8) — absolute
   scaled seconds should be read with that error bar; speedups, which
   are ratios inside one session, are much safer.
6. **Oversubscription artefacts**: 64 threads on 4 host CPUs with
   `OMP_WAIT_POLICY=PASSIVE` (forced by the simulator) means barrier
   costs are dominated by futex wake-ups rather than spinning, which is
   not what a real 64-core machine would do.

## 10. Files

```
weakcore_run.c             the governor (C): budget, busy detection, bursts
weakcore_sim.py            Python wrapper + calibration
gt_workloads.c             ground-truth workloads with known speedup
calib_spin.c               pure-ALU load used by the early experiments
simulator_accuracy.py      ground-truth accuracy suite
benchmark_simulated.py     totient benchmark on the simulated machine
validate_against_host.py   scaled predictions vs real 1..4-core runs
results/accuracy_v2.txt            ground-truth suite output (§6)
results/calibration.txt            weak-core speed check (§5)
results/simulator_accuracy.csv     the same, machine readable
results/simulated_benchmark.log    totient benchmark log (§7)
results/simulated_benchmark.csv/.md
results/simulated_benchmark_run1.log   earlier v2 run, smaller N
results/host_validation.csv        §8
original_values/                   the original repository's CSV
```
