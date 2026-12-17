/* gt_workloads.c -- "ground truth" workloads for the core simulator.
 *
 * These are micro-benchmarks whose speedup is known analytically, so
 * they can be used to measure how accurate the simulated machine is.
 * All of them execute the *same* pure-ALU kernel (an xorshift chain, no
 * memory traffic, no I/O, no locks), so the only thing that differs is
 * how the work is distributed over the threads.
 *
 *   ideal   W iterations split evenly over P threads
 *           -> T(P) = W/P,          speedup(P) = P
 *   serial  W iterations, all done by one thread while the others wait
 *           -> T(P) = W,            speedup(P) = 1
 *   amdahl  fraction f of W parallel, (1-f) strictly serial
 *           -> T(P) = (1-f)W + fW/P, speedup(P) = 1/((1-f) + f/P)
 *   half    work split over at most HALF_CAP threads (default 8); shows
 *           a speedup that saturates: speedup(P) = min(P, cap)
 *   imbalance  thread i gets a share proportional to (i+1)
 *           -> the slowest thread has 2/(P+1) of the work
 *           -> speedup(P) = (P+1)/2
 *
 * Usage:
 *   gt_workloads <kind> <threads> <work-units> [f | cap]
 *       kind = ideal | serial | amdahl | half | imbalance
 *   One work unit = 1000 kernel iterations.
 *
 * Prints the same two lines as every other program here:
 *   Sum: <checksum>
 *   Runtime: <seconds> seconds
 */

#define _GNU_SOURCE
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#define UNIT 1000ULL          /* kernel iterations per work unit */

static double wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* pure ALU, ~3 instructions per iteration, constant cost per iteration */
static uint64_t kernel(uint64_t units, uint64_t seed)
{
    uint64_t x = seed | 1;
    for (uint64_t u = 0; u < units; u++)
        for (uint64_t i = 0; i < UNIT; i++) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
        }
    return x;
}

int main(int argc, char *argv[])
{
    if (argc < 4) {
        fprintf(stderr,
                "Usage: %s ideal|serial|amdahl|half|imbalance THREADS UNITS [f|cap]\n",
                argv[0]);
        return 2;
    }

    const char *kind = argv[1];
    int threads = atoi(argv[2]);
    uint64_t units = strtoull(argv[3], NULL, 10);
    double param = (argc > 4) ? atof(argv[4]) : 0.0;

    if (threads < 1 || units == 0) {
        fprintf(stderr, "THREADS and UNITS must be positive\n");
        return 2;
    }

    omp_set_num_threads(threads);
    omp_set_dynamic(0);

    double t0 = wtime();
    uint64_t sum = 0;

    if (strcmp(kind, "ideal") == 0) {
        #pragma omp parallel reduction(+ : sum)
        {
            int id = omp_get_thread_num(), nt = omp_get_num_threads();
            uint64_t lo = units * id / nt, hi = units * (id + 1) / nt;
            sum += kernel(hi - lo, 12345 + id);
        }
    } else if (strcmp(kind, "serial") == 0) {
        #pragma omp parallel reduction(+ : sum)
        {
            if (omp_get_thread_num() == 0)
                sum += kernel(units, 999);
            else
                sum += 1;                  /* the others just wait */
        }
    } else if (strcmp(kind, "amdahl") == 0) {
        double f = (param > 0.0 && param <= 1.0) ? param : 0.5;
        uint64_t par = (uint64_t)(units * f + 0.5);
        uint64_t ser = units - par;
        sum += kernel(ser, 4242);          /* strictly serial part */
        #pragma omp parallel reduction(+ : sum)
        {
            int id = omp_get_thread_num(), nt = omp_get_num_threads();
            uint64_t lo = par * id / nt, hi = par * (id + 1) / nt;
            sum += kernel(hi - lo, 777 + id);
        }
    } else if (strcmp(kind, "half") == 0) {
        int cap = (param >= 1.0) ? (int)param : 8;
        if (cap > threads)
            cap = threads;
        #pragma omp parallel reduction(+ : sum)
        {
            int id = omp_get_thread_num();
            if (id < cap) {
                uint64_t lo = units * id / cap, hi = units * (id + 1) / cap;
                sum += kernel(hi - lo, 31337 + id);
            } else {
                sum += 1;
            }
        }
    } else if (strcmp(kind, "imbalance") == 0) {
        #pragma omp parallel reduction(+ : sum)
        {
            int id = omp_get_thread_num(), nt = omp_get_num_threads();
            /* thread i gets 2(i+1)/(P(P+1)) of the work */
            uint64_t total = (uint64_t)nt * (nt + 1) / 2;
            uint64_t lo = units * ((uint64_t)id * (id + 1) / 2) / total;
            uint64_t hi = units * ((uint64_t)(id + 1) * (id + 2) / 2) / total;
            sum += kernel(hi - lo, 555 + id);
        }
    } else {
        fprintf(stderr, "unknown kind '%s'\n", kind);
        return 2;
    }

    double t1 = wtime();
    printf("Sum: %" PRIu64 "\n", sum);
    printf("Runtime: %.6f seconds\n", t1 - t0);
    return 0;
}
