/* calib_spin.c -- calibration load for the weak-core simulator.
 *
 * Each thread executes exactly the same fixed amount of pure integer
 * work (no memory traffic beyond a couple of registers, no I/O, no
 * synchronisation except one barrier at the end), so on an ideal machine
 * with T equally fast cores the runtime is independent of T.
 *
 * It is used to measure how much the duty-cycle throttle in
 * weakcore_sim.py actually costs at each thread count / duty cycle, so
 * that the benchmark numbers can be corrected for simulator overhead.
 *
 * Usage: ./calib_spin THREADS ITERATIONS
 * Prints the same two lines as the totient programs.
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

static double wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char *argv[])
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s THREADS ITERATIONS\n", argv[0]);
        return 1;
    }
    int threads = atoi(argv[1]);
    uint64_t iters = strtoull(argv[2], NULL, 10);
    if (threads < 1 || iters == 0) {
        fprintf(stderr, "THREADS and ITERATIONS must be positive\n");
        return 1;
    }

    omp_set_num_threads(threads);
    omp_set_dynamic(0);

    double t0 = wtime();
    uint64_t sum = 0;

    #pragma omp parallel reduction(+ : sum)
    {
        uint64_t x = 88172645463325252ULL + (uint64_t)omp_get_thread_num();
        for (uint64_t i = 0; i < iters; i++) {   /* xorshift: ALU only */
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
        }
        sum += x;
    }

    double t1 = wtime();
    printf("Sum: %" PRIu64 "\n", sum);
    printf("Runtime: %.6f seconds\n", t1 - t0);
    return 0;
}
