/* totient_naive_omp.c -- OpenMP version of the trial-division baseline
 *
 *   sum_{n=START}^{END} phi(n)
 *
 * Every phi(n) is completely independent, so the loop is embarrassingly
 * parallel and only needs a reduction for the sum.  The cost of phi(n)
 * grows like sqrt(n) and varies wildly between primes and smooth
 * numbers, hence a guided schedule: large chunks first (low scheduling
 * overhead) shrinking towards the end (good load balance).
 *
 * Complexity : O(END * sqrt(END) / (3 * P)) divisions, O(1) memory.
 * Usage      : ./totient_naive_omp THREADS N
 *              ./totient_naive_omp THREADS START END
 */

#include "totient_common.h"
#include <omp.h>

int main(int argc, char *argv[])
{
    int threads;
    uint64_t start, end;

    if (!tc_parse_args(argc, argv, 1, &threads, &start, &end))
        return EXIT_FAILURE;

    omp_set_num_threads(threads);
    omp_set_dynamic(0);                 /* honour the requested count */

    double t0 = tc_wtime();

    uint64_t sum = 0;

    /* Signed induction variable: avoids the unsigned-wraparound trap
     * when end == UINT64_MAX and is portable to older OpenMP runtimes. */
    #pragma omp parallel for schedule(guided, 64) reduction(+ : sum)
    for (int64_t n = (int64_t)start; n <= (int64_t)end; n++)
        sum += tc_phi_trial((uint64_t)n);

    double t1 = tc_wtime();

    tc_report(sum, t1 - t0);
    return EXIT_SUCCESS;
}
