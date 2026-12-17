# totient_calculations

Six small C programs that compute

    Phi(START, END) = sum_{n=START}^{END} phi(n)

where `phi` is Euler's totient function, using three different
algorithms, each in a sequential and an OpenMP flavour. The package is
meant for benchmarking parallel speedup, so every program prints the
same two lines:

    Sum: <value>
    Runtime: <seconds> seconds

Open source (see `LICENSE`).

## Build

```sh
make              # builds all six binaries (gcc, -O3 -march=native, -fopenmp)
make check        # correctness self-test against known values of Phi(N)
make bench        # runs benchmark_totients_full.sh -> totient_benchmark_results.csv
```

## Usage

```
./totient_naive_seq    N | START END
./totient_sieve_seq    N | START END
./totient_linear_seq   N | START END
./totient_naive_omp    THREADS  N | START END
./totient_sieve_omp    THREADS  N | START END
./totient_linear_omp   THREADS  N | START END
```

`N` is shorthand for the range `1 N`. All arguments must be positive
integers; bad input is rejected with a usage message and exit code 1.

## The programs

| Program | Algorithm | Time | Memory |
|---|---|---|---|
| `totient_naive_seq/omp` | trial division per `n` (2-3 wheel) | `O(N sqrt(N))` | `O(1)` |
| `totient_sieve_seq/omp` | classic table sieve `phi[j] -= phi[j]/p` | `O(N log log N)` | `4(N+1)` bytes |
| `totient_linear_seq` | linear (smallest-prime-factor) sieve | `O(N)` | `5(N+1)` bytes + prime list |
| `totient_linear_omp` | segmented sieve over blocks | `O(N log log N / P)` | `O(P * 64 KiB + sqrt(N))` |

Parallelisation strategy of each OpenMP program:

* **naive** – embarrassingly parallel `for` with `reduction(+:sum)` and a
  `guided` schedule (the cost of `phi(n)` varies strongly with `n`).
* **sieve** – primes up to `N` are produced once by a cheap bit sieve,
  then the `phi` array is split into one contiguous block per thread and
  each thread applies all primes to *its own* block. No races, no
  per-prime barriers, first-touch NUMA placement.
* **linear** – the linear sieve itself is strictly sequential
  (`phi(i*p)` depends on `phi(i)`), so the parallel version switches to
  a segmented formulation: base primes up to `sqrt(END)` are computed
  with a linear sieve and every 64 Ki-number block is then factored
  independently by one thread. Cache-resident, `O(1)`-ish memory in `N`,
  and it also supports ranges that do not start at 1, e.g.

      ./totient_linear_omp 8 1000000000 1000001000

## Benchmarking without enough cores

This machine has 4 cores, so the 64-core benchmark is run on a simulated
machine of many *weak* cores (each 1/16 of a host core).  A C governor
(`weakcore_run`) measures the program's CPU consumption with
`perf_event_open` and how many of its threads are busy, and suspends /
resumes it so that each busy thread gets exactly one weak core:

```sh
make sim            # build the simulator and its workloads
make simcalibrate   # are weak cores equally fast at every machine size?
make simaccuracy    # accuracy against workloads with known speedup
make simbench       # full run -> results/simulated_benchmark.{csv,md,log}
make simvalidate    # scaled predictions vs. real 1..4-core runs
```

Accuracy against the analytically known ground-truth workloads
(`gt_workloads.c`: ideal / serial / Amdahl / imbalanced / capped):
mean |error| 10.7 %, worst 25.7 %.

See `SIMULATION.md` for how it works, the results, how they were scaled
back to real-core speeds, and the limitations. The original benchmark
data shipped with the repository is kept in `original_values/`.

`DOCUMENTATION.md` describes the algorithms, the bugs that were fixed
and the benchmarking methodology in detail.

## Example

```
$ ./totient_linear_omp 4 50000000
Sum: 759908890586254
Runtime: 0.338633 seconds
```
