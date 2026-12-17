/* totient_linear_omp.c -- OpenMP segmented totient sieve
 *
 * The linear sieve of totient_linear_seq.c is inherently sequential:
 * phi(i*p) is derived from phi(i), so value i cannot be processed before
 * every smaller value is done.  The original OpenMP version therefore
 * parallelised only the final summation -- a memory-bound O(N) loop that
 * accounts for a few percent of the runtime, so speedup was capped near
 * 1 (Amdahl).
 *
 * This version parallelises the expensive part instead, by switching to
 * a *segmented* formulation:
 *
 *   1. a linear sieve produces the primes up to sqrt(END)          (cheap,
 *      sequential, O(sqrt N));
 *   2. the range [START, END] is cut into blocks of BLOCK numbers; the
 *      blocks are distributed over the threads;
 *   3. for a block, each base prime p is divided out of the numbers it
 *      hits, maintaining phi multiplicatively:
 *          phi *= p^(e-1) * (p - 1)   for p^e || n
 *      whatever is left of n after all base primes is either 1 or a
 *      single prime factor > sqrt(END), contributing (rem - 1).
 *
 * Properties
 *   - blocks are independent: no races, one reduction for the sum;
 *   - memory is O(threads * BLOCK + sqrt(END)) instead of O(N), so very
 *     large ranges (and sub-ranges such as 10^9..10^9+10^6) are possible;
 *   - each block fits in cache, which makes it faster per element than
 *     the O(N) table sieve for large N.
 *
 * Complexity : O(N log log N / P) time (O(N / P) divisions amortised).
 * Usage      : ./totient_linear_omp THREADS N
 *              ./totient_linear_omp THREADS START END
 */

#include "totient_common.h"
#include <omp.h>

#define BLOCK 65536u        /* numbers per block: 0.75 MB of working set */

/* Primes up to `limit` via a linear sieve (smallest-prime-factor sieve). */
static uint64_t *linear_primes(uint64_t limit, uint64_t *count)
{
    *count = 0;
    uint64_t cap = (uint64_t)(1.26 * (double)(limit + 2) /
                              (limit < 17 ? 1.0 : log((double)limit))) + 8;
    uint64_t *primes = tc_alloc(cap, sizeof *primes, "base primes");
    unsigned char *composite = limit >= 1 ? calloc((size_t)limit + 1, 1) : NULL;
    if (!primes || !composite) {
        if (!composite)
            fprintf(stderr, "Memory allocation failed for sieve flags\n");
        free(primes);
        free(composite);
        return NULL;
    }

    uint64_t n = 0;
    for (uint64_t i = 2; i <= limit; i++) {
        if (!composite[i])
            primes[n++] = i;
        for (uint64_t k = 0; k < n && primes[k] * i <= limit; k++) {
            composite[primes[k] * i] = 1;
            if (i % primes[k] == 0)
                break;
        }
    }
    free(composite);
    *count = n;
    return primes;
}

int main(int argc, char *argv[])
{
    int threads;
    uint64_t start, end;

    if (!tc_parse_args(argc, argv, 1, &threads, &start, &end))
        return EXIT_FAILURE;

    omp_set_num_threads(threads);
    omp_set_dynamic(0);

    double t0 = tc_wtime();

    uint64_t root = (uint64_t)sqrtl((long double)end);
    while ((root + 1) * (root + 1) <= end)
        root++;
    while (root * root > end)
        root--;

    uint64_t nprimes = 0;
    uint64_t *primes = linear_primes(root, &nprimes);
    if (!primes)
        return EXIT_FAILURE;

    uint64_t nblocks = (end - start) / BLOCK + 1;
    uint64_t sum = 0;
    int alloc_failed = 0;

    #pragma omp parallel reduction(+ : sum)
    {
        /* per-thread scratch, allocated once and reused for every block */
        uint64_t *rem = tc_alloc(BLOCK, sizeof *rem, "block remainders");
        uint64_t *phi = tc_alloc(BLOCK, sizeof *phi, "block totients");

        if (!rem || !phi) {
            #pragma omp atomic write
            alloc_failed = 1;
        }

        /* every thread must reach the worksharing construct */
        #pragma omp for schedule(static)
        for (int64_t b = 0; b < (int64_t)nblocks; b++) {
            if (rem && phi) {
                uint64_t lo = start + (uint64_t)b * BLOCK;
                uint64_t hi = lo + BLOCK - 1;
                if (hi > end)
                    hi = end;
                uint64_t len = hi - lo + 1;

                for (uint64_t i = 0; i < len; i++) {
                    rem[i] = lo + i;
                    phi[i] = 1;
                }

                for (uint64_t k = 0; k < nprimes; k++) {
                    uint64_t p = primes[k];
                    if (p > hi)
                        break;
                    uint64_t first = (lo + p - 1) / p * p;
                    if (first < p)              /* never strip 1 itself */
                        first = p;
                    for (uint64_t j = first; j <= hi; j += p) {
                        uint64_t i = j - lo;
                        phi[i] *= p - 1;        /* first power of p */
                        rem[i] /= p;
                        while (rem[i] % p == 0) {
                            phi[i] *= p;        /* p^(e-1) */
                            rem[i] /= p;
                        }
                    }
                }

                uint64_t local = 0;
                for (uint64_t i = 0; i < len; i++)
                    local += (rem[i] > 1) ? phi[i] * (rem[i] - 1) : phi[i];
                sum += local;
            }
        }
        free(rem);
        free(phi);
    }

    double t1 = tc_wtime();

    free(primes);

    if (alloc_failed)
        return EXIT_FAILURE;

    tc_report(sum, t1 - t0);
    return EXIT_SUCCESS;
}
