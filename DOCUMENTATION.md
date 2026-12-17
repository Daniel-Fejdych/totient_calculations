# Technical documentation

This document covers the mathematics, the implementation of each file,
the bugs that were fixed in the original versions, and how to benchmark.

---

## 1. Problem

Euler's totient `phi(n)` counts the integers in `[1, n]` that are
coprime to `n`. With the prime factorisation `n = p1^e1 ... pk^ek`:

    phi(n) = n * prod_i (1 - 1/pi) = prod_i pi^(ei-1) * (pi - 1)

The programs compute the **totient summatory function** over a range,

    Phi(START, END) = sum_{n=START}^{END} phi(n),

Known values used by the self-test (`A002088`, offset 1):

| N | Phi(1,N) |
|---|---|
| 10 | 32 |
| 100 | 3044 |
| 1 000 | 304 192 |
| 100 000 | 3 039 650 754 |
| 1 000 000 | 303 963 552 392 |

Since `Phi(1,N) ~ 3N^2/pi^2`, a `uint64_t` accumulator overflows only
beyond `N ~ 2.5e9`; all programs accumulate in `uint64_t`.

---

## 2. Files

```
totient_common.h            shared helpers (args, timing, allocation, phi, prime sieve)
totient_naive_seq.c         trial division, sequential
totient_naive_omp.c         trial division, OpenMP
totient_sieve_seq.c         classic O(N log log N) table sieve, sequential
totient_sieve_omp.c         classic sieve, blocked over threads
totient_linear_seq.c        linear O(N) sieve, sequential
totient_linear_omp.c        segmented sieve, OpenMP
check_totients.sh           correctness self-test
benchmark_totients_full.sh  benchmark driver -> CSV
Makefile                    build / check / bench
```

### 2.1 `totient_common.h`

* `tc_wtime()` – monotonic **wall-clock** time, used by *all* programs.
* `tc_parse_args()` – one uniform parser: `N` or `START END`, optionally
  preceded by `THREADS`. Rejects zero/negative/non-numeric/overflowing
  input and `END < START`; prints usage to `stderr`.
* `tc_alloc()` – size-overflow-checked `malloc` with a diagnostic.
* `tc_report()` – prints the exact two lines the benchmark greps for.
* `tc_phi_trial(n)` – `phi` by trial division using a 2–3 wheel: after
  removing factors 2 and 3 only candidates `6k ± 1` are tested, ~1/3 of
  the divisions of the original odd-only loop.
* `tc_primes_upto(limit, &count)` – odd-only bit sieve returning the
  prime list (used by `totient_sieve_omp`).

### 2.2 Naive (trial division)

`phi` is computed independently for each `n`, no table, `O(1)` memory,
so the range may be arbitrary (including `10^12 .. 10^12+10^6`). The
OpenMP version is a plain `parallel for ... reduction(+:sum)`. Because
the cost of `phi(n)` ranges from a handful of divisions (smooth numbers)
to `sqrt(n)/3` (primes), the schedule is `guided, 64`: large chunks
early (low overhead), shrinking chunks at the end (load balance).

### 2.3 Classic sieve

```
phi[i] = i
for p = 2..N:
    if phi[p] == p:          # p has not been touched yet -> prime
        for j = p, 2p, ...:  phi[j] -= phi[j] / p
```

Each prime is applied exactly once to each of its multiples, so the
result is independent of the order in which primes are processed — the
key property that makes the parallel version correct.

`totient_sieve_omp` exploits it by **blocking over the array** rather
than over primes:

1. sequentially compute all primes `<= END` (odd bit sieve, a few
   percent of the runtime);
2. give each thread one contiguous block `[lo, hi]`;
3. each thread initialises its block (first touch → local NUMA pages)
   and, for each prime `p <= hi`, walks the multiples of `p` inside the
   block, starting at `ceil(lo/p)*p`;
4. each thread sums its own block; one `reduction(+:sum)` at the end.

No element is written by two threads, so no locks/atomics are needed.
The overhead is that every thread scans the prime list once,
`O(pi(N))` per thread, which is small relative to `O(N log log N / P)`
for the ranges of interest.

### 2.4 Linear sieve

```
phi[1] = 1
for i = 2..N:
    if i not composite: primes += i; phi[i] = i-1
    for p in primes while i*p <= N:
        composite[i*p] = 1
        if i % p == 0: phi[i*p] = phi[i]*p;  break
        else:          phi[i*p] = phi[i]*(p-1)
```

Every composite is produced exactly once, from its smallest prime
factor, hence `O(N)` total work — the fastest of the three sequentially.

It is also **strictly sequential**: `phi(i*p)` needs `phi(i)`, i.e. a
loop-carried dependency on values computed in the same pass. The
original OpenMP variant therefore parallelised only the final summation,
a memory-bound `O(N)` loop that is a few percent of the runtime; by
Amdahl's law the achievable speedup was ≈ 1 no matter how many threads
were used.

`totient_linear_omp` instead uses a **segmented** formulation with the
same asymptotic cost but full parallelism:

1. base primes up to `sqrt(END)` via a linear sieve (microseconds);
2. the range is cut into blocks of `BLOCK = 65536` numbers;
3. each block is processed by a single thread: keep `rem[i] = n` and
   `phi[i] = 1`; for each base prime `p` hitting the block, divide out
   the full power `p^e` while multiplying `phi[i]` by `p^(e-1)*(p-1)`;
   after all base primes, `rem[i]` is 1 or a prime `> sqrt(END)`, whose
   contribution is `rem[i] - 1`;
4. per-block partial sums feed a single reduction.

Consequences: memory is `O(P * 64 KiB + sqrt(END))` instead of `O(N)`,
each block stays in L2, and arbitrary sub-ranges are supported.

---

## 3. Bugs and weaknesses fixed

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | `totient_sieve_omp.c` | `chunk = N/(threads*4)` is **0** whenever `N < 4*threads`; `schedule(static, 0)` is invalid and aborts/UB at runtime. | chunking removed; work is partitioned explicitly per thread. |
| 2 | `totient_sieve_omp.c` | Thread count never validated: `atoi("x")` → 0 → `omp_set_num_threads(0)` and a division by zero in the chunk formula. | `tc_parse_args()` validates `1 <= THREADS <= 4096`. |
| 3 | `totient_sieve_omp.c` | The "parallel" program ran the entire sieve sequentially (the only parallel loops were init and sum), so speedup was bounded by a few percent. | blocked parallel sieve (§2.3). |
| 4 | `totient_linear_omp.c` | Same Amdahl problem: only the summation was parallel. | segmented parallel sieve (§2.4). |
| 5 | `totient_linear_omp.c` | `i * primes[j] <= N` evaluated in `int`: signed overflow (UB, wrong results/crash) for `N` near 2^31, and the product `i*p` was recomputed instead of reused. | all index arithmetic in `uint64_t`. |
| 6 | `totient_linear_*.c` | `primes` allocated with `N+1` ints — about `ln N` times more than `pi(N)` needs (e.g. 400 MB for `N=10^8`). | allocated with the bound `pi(n) < 1.26 n / ln n`. |
| 7 | `totient_linear_*.c` | `phi[0]` left uninitialised and summed over (`startRange` could be 0 in principle); `phi[1]` written even when `N == 0`. | `phi[0]` initialised, range guaranteed `>= 1`, `N == 0` rejected. |
| 8 | sequential programs | Timing used `clock()` = **CPU** time, not wall time, so sequential baselines and OpenMP runs were measured with different clocks (and any OpenMP run would have reported `P x` its real time). | single `CLOCK_MONOTONIC` helper for all six programs. |
| 9 | all | Usage strings disagreed with the code (`"Usage: %s start end"` for a program taking one argument, `"numThreads startRange endRange"` for two arguments). | one parser, usage text matches, and `START END` is now genuinely supported. |
| 10 | all | Input validation was partly missing/wrong: `atoi` silently returns 0 for garbage, negative `N` mapped to huge allocations, no check on `end`. | strict `strtoull`-based validation, errors to `stderr`, exit code 1. |
| 11 | `totient_sieve_omp.c` | Allocation failure path leaked/behaved inconsistently; `printf` used for errors, which pollutes the benchmark's stdout parsing. | errors to `stderr`, all allocations checked and freed. |
| 12 | `totient_naive_*.c` | `phi_naive` tested every odd divisor; `n = 0` would loop on `result -= result/0`-style edge cases. | 2–3 wheel (≈3x fewer divisions) and `n = 0` handled. |
| 13 | `totient_sieve_*.c` | `long long`/`int` mix for the accumulator and `%llu` printing of a `uint64_t` (format/type mismatch on some ABIs). | `uint64_t` everywhere, printed with `PRIu64`. |
| 14 | `benchmark_totients_full.sh` | `$@` unquoted in `average_runs`; fixed 5 runs; benchmark ranges (15 000) far below timer resolution for the sieves; no guard against oversubscribing the machine. | quoted `"$@"`, `RANGES`/`RUNS`/`MAX_THREADS` overridable from the environment, larger defaults, thread list clipped to `nproc`. |
| 15 | memory footprint | `phi` stored as `int` (signed, 4 bytes) without any bound check on `N`. | `uint32_t` + explicit check `END < 2^32-1` with a pointer to the programs that have no such limit. |

---

## 4. Correctness testing

`./check_totients.sh` (or `make check`) verifies

* all six programs against tabulated `Phi(1,N)` for
  `N = 1, 2, 10, 100, 1000, 10^5, 10^6`;
* OpenMP programs with 1, 3 and 8 threads (results must be
  thread-count independent — a floating thread count would expose race
  conditions and the `reduction` is on integers, so results are exactly
  reproducible);
* sub-range agreement `sum_{1000..200000}` across all six programs;
* rejection of invalid command lines (`N = 0`, `END < START`,
  `THREADS = 0`, non-numeric input).

---

## 5. Benchmarking

```sh
make bench
# or
RANGES="1000000 10000000" RUNS=3 MAX_THREADS=16 ./benchmark_totients_full.sh
```

For every range and thread count the driver runs each binary `RUNS`
times, averages the reported runtime and writes

    Range,Algorithm,Threads,AverageRuntime,Speedup,Efficiency,Throughput

to `totient_benchmark_results.csv`, where speedup is relative to the
corresponding *sequential* program (same algorithm), efficiency is
`speedup / threads` and throughput is `N / runtime`.

Notes for interpreting results:

* Use ranges of at least `10^6`; below that the sieves run in tens of
  microseconds and the measurement is dominated by process startup and
  timer noise.
* The sieves are memory-bandwidth bound, so efficiency drops once the
  threads saturate the memory controller; `totient_linear_omp` scales
  best because its working set stays in cache.
* The naive programs are compute bound and should scale almost linearly
  up to the physical core count.
* Thread counts beyond the number of physical cores mainly measure
  SMT/oversubscription effects, which is why the driver clips the list
  to `nproc` by default.

Example (4 cores, `N = 5*10^7`, wall-clock seconds):

| Program | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| `totient_sieve_seq` | 2.21 | – | – |
| `totient_sieve_omp` | 1.74 | 0.98 | 0.65 |
| `totient_linear_seq` | 0.81 | – | – |
| `totient_linear_omp` | 1.23 | 0.64 | 0.34 |

(The segmented version needs more arithmetic per element than the
linear sieve but is cache-resident and parallel, so it overtakes the
sequential linear sieve from two threads on.)
