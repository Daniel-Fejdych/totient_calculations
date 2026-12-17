/* totient_naive_seq.c -- sequential baseline
 *
 *   sum_{n=START}^{END} phi(n), phi computed independently per n by
 *   trial division (2-3 wheel, see tc_phi_trial()).
 *
 * Complexity : O(END * sqrt(END) / 3) divisions, O(1) memory.
 * Usage      : ./totient_naive_seq N
 *              ./totient_naive_seq START END
 *
 * This program is the reference implementation: it uses no table, so it
 * works for arbitrarily large ranges, and it is the baseline the naive
 * OpenMP version is compared against.
 */

#include "totient_common.h"

int main(int argc, char *argv[])
{
    uint64_t start, end;

    if (!tc_parse_args(argc, argv, 0, NULL, &start, &end))
        return EXIT_FAILURE;

    double t0 = tc_wtime();

    uint64_t sum = 0;
    for (uint64_t n = start; n <= end; n++)
        sum += tc_phi_trial(n);

    double t1 = tc_wtime();

    tc_report(sum, t1 - t0);
    return EXIT_SUCCESS;
}
