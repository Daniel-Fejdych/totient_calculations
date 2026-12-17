/* totient_sieve_omp.c -- OpenMP classic totient sieve (blocked)
 *
 * The sequential classic sieve (totient_sieve_seq.c) cannot simply be
 * parallelised over primes: two primes p and q both update phi[p*q], so
 * the updates race.  Parallelising the *inner* loop instead (what the
 * original version tried) spawns one parallel region per prime, i.e.
 * ~pi(N) barriers, and is slower than the sequential code.
 *
 * The fix is to parallelise over *disjoint blocks of the phi array*:
 *   - the primes up to N are computed once with a cheap odd-only bit
 *     sieve (sequential, ~N/2 bits, negligible compared to the sieve);
 *   - the array [1, N] is split into one contiguous block per thread;
 *   - each thread applies every relevant prime to its own block only.
 *
 * Each element of phi is therefore written by exactly one thread: no
 * races, no synchronisation except the final reduction, and each block
 * is touched by the thread that initialised it (first-touch NUMA
 * placement).  The price is that every thread walks the prime list
 * once, an O(pi(N)) per-thread overhead.
 *
 * Complexity : O(N log log N / P + pi(N)) time, 4*(N+1) bytes + prime list.
 * Usage      : ./totient_sieve_omp THREADS N
 *              ./totient_sieve_omp THREADS START END
 */

#include "totient_common.h"
#include <omp.h>

int main(int argc, char *argv[])
{
    int threads;
    uint64_t start, end;

    if (!tc_parse_args(argc, argv, 1, &threads, &start, &end))
        return EXIT_FAILURE;

    if (end >= UINT32_MAX) {
        fprintf(stderr, "This sieve stores phi in 32-bit words; END must be < %u.\n"
                        "Use totient_naive_omp or totient_linear_omp for larger ranges.\n",
                UINT32_MAX);
        return EXIT_FAILURE;
    }

    omp_set_num_threads(threads);
    omp_set_dynamic(0);

    uint32_t *phi = tc_alloc(end + 1, sizeof *phi, "phi table");
    if (!phi)
        return EXIT_FAILURE;

    double t0 = tc_wtime();

    uint64_t nprimes = 0;
    uint64_t *primes = tc_primes_upto(end, &nprimes);
    if (!primes) {
        free(phi);
        return EXIT_FAILURE;
    }

    uint64_t sum = 0;

    #pragma omp parallel reduction(+ : sum)
    {
        int nt = omp_get_num_threads();
        int id = omp_get_thread_num();

        /* Contiguous block [lo, hi] of the range [1, end] for this thread. */
        uint64_t span = end;                        /* indices 1..end */
        uint64_t lo = 1 + (uint64_t)((double)span * id / nt);
        uint64_t hi = (uint64_t)((double)span * (id + 1) / nt);

        if (lo <= hi) {
            /* first touch: initialise phi[i] = i inside the own block */
            for (uint64_t i = lo; i <= hi; i++)
                phi[i] = (uint32_t)i;

            for (uint64_t k = 0; k < nprimes; k++) {
                uint64_t p = primes[k];
                if (p > hi)
                    break;                          /* primes are ascending */
                /* first multiple of p that is >= lo */
                uint64_t j = (lo + p - 1) / p * p;
                for (; j <= hi; j += p)
                    phi[j] -= phi[j] / (uint32_t)p;
            }

            /* local part of the requested summation range */
            uint64_t s = lo > start ? lo : start;
            for (uint64_t i = s; i <= hi; i++)
                sum += phi[i];
        }
    }

    double t1 = tc_wtime();

    tc_report(sum, t1 - t0);
    free(primes);
    free(phi);
    return EXIT_SUCCESS;
}
