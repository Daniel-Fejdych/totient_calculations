/* totient_linear_seq.c -- sequential linear (Euler) totient sieve
 *
 * Every composite is visited exactly once, through its smallest prime
 * factor, so the whole table is built in O(N) time:
 *
 *   phi(p)      = p - 1                     (p prime)
 *   phi(i*p)    = phi(i) * p                (p | i)
 *   phi(i*p)    = phi(i) * (p - 1)          (p does not divide i)
 *
 * Complexity : O(N) time, 4*(N+1) bytes for phi + 1 byte/number for the
 *              composite flags + 8*pi(N) bytes for the prime list
 *              (previously the prime list was allocated with N+1 slots,
 *              roughly ln(N) times more than can ever be used).
 * Usage      : ./totient_linear_seq N
 *              ./totient_linear_seq START END
 */

#include "totient_common.h"

int main(int argc, char *argv[])
{
    uint64_t start, end;

    if (!tc_parse_args(argc, argv, 0, NULL, &start, &end))
        return EXIT_FAILURE;

    if (end >= UINT32_MAX) {
        fprintf(stderr, "This sieve stores phi in 32-bit words; END must be < %u.\n",
                UINT32_MAX);
        return EXIT_FAILURE;
    }

    /* pi(n) < 1.26 n / ln n for n >= 17 */
    uint64_t prime_cap = (uint64_t)(1.26 * (double)end /
                                    (end < 17 ? 1.0 : log((double)end))) + 8;

    uint32_t *phi     = tc_alloc(end + 1, sizeof *phi, "phi table");
    uint32_t *primes  = tc_alloc(prime_cap, sizeof *primes, "prime list");
    unsigned char *composite = calloc((size_t)end + 1, 1);

    if (!phi || !primes || !composite) {
        if (!composite)
            fprintf(stderr, "Memory allocation failed for composite flags\n");
        free(phi);
        free(primes);
        free(composite);
        return EXIT_FAILURE;
    }

    double t0 = tc_wtime();

    uint64_t nprimes = 0;
    phi[0] = 0;
    if (end >= 1)
        phi[1] = 1;

    for (uint64_t i = 2; i <= end; i++) {
        if (!composite[i]) {
            primes[nprimes++] = (uint32_t)i;
            phi[i] = (uint32_t)(i - 1);
        }
        for (uint64_t k = 0; k < nprimes; k++) {
            uint64_t p = primes[k];
            uint64_t ip = i * p;                 /* 64-bit: no overflow */
            if (ip > end)
                break;
            composite[ip] = 1;
            if (i % p == 0) {                    /* p is the smallest prime of i */
                phi[ip] = (uint32_t)(phi[i] * p);
                break;
            }
            phi[ip] = phi[i] * (uint32_t)(p - 1);
        }
    }

    uint64_t sum = 0;
    for (uint64_t i = start; i <= end; i++)
        sum += phi[i];

    double t1 = tc_wtime();

    tc_report(sum, t1 - t0);
    free(phi);
    free(primes);
    free(composite);
    return EXIT_SUCCESS;
}
