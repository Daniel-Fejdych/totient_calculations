/* totient_sieve_seq.c -- sequential classic ("Euler product") totient sieve
 *
 *   phi[i] = i for all i, then for every prime p and every multiple j of p:
 *       phi[j] -= phi[j] / p          (i.e. phi[j] *= (1 - 1/p))
 *
 * A number p is prime exactly when phi[p] is still p at the time it is
 * reached, so no separate prime sieve is needed.
 *
 * Complexity : O(N log log N) time, 4*(N+1) bytes of memory.
 * Usage      : ./totient_sieve_seq N
 *              ./totient_sieve_seq START END
 *
 * The table always has to be built from 1, so START only restricts the
 * summation, not the sieving work.
 */

#include "totient_common.h"

int main(int argc, char *argv[])
{
    uint64_t start, end;

    if (!tc_parse_args(argc, argv, 0, NULL, &start, &end))
        return EXIT_FAILURE;

    if (end >= UINT32_MAX) {
        fprintf(stderr, "This sieve stores phi in 32-bit words; END must be < %u.\n"
                        "Use totient_naive_* or totient_linear_omp for larger ranges.\n",
                UINT32_MAX);
        return EXIT_FAILURE;
    }

    uint32_t *phi = tc_alloc(end + 1, sizeof *phi, "phi table");
    if (!phi)
        return EXIT_FAILURE;

    double t0 = tc_wtime();

    for (uint64_t i = 0; i <= end; i++)
        phi[i] = (uint32_t)i;

    for (uint64_t p = 2; p <= end; p++) {
        if (phi[p] != p)
            continue;                           /* p is composite */
        /* p is prime: phi[p] = p - 1 and scale every multiple */
        for (uint64_t j = p; j <= end; j += p)
            phi[j] -= phi[j] / (uint32_t)p;
    }

    uint64_t sum = 0;
    for (uint64_t i = start; i <= end; i++)
        sum += phi[i];

    double t1 = tc_wtime();

    tc_report(sum, t1 - t0);
    free(phi);
    return EXIT_SUCCESS;
}
