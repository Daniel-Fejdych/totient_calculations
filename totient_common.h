/* totient_common.h
 *
 * Shared helpers for the totient benchmark programs:
 *   - consistent command line parsing   (range [start, end])
 *   - consistent wall-clock timing      (CLOCK_MONOTONIC, also for the
 *     sequential programs, so that sequential and OpenMP timings are
 *     directly comparable)
 *   - checked allocation
 *   - a reference "naive" phi() used by the trial-division programs
 *
 * Build with -std=c11 (or later).  No OpenMP dependency here.
 */

#ifndef TOTIENT_COMMON_H
#define TOTIENT_COMMON_H

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ *
 * Timing: monotonic wall-clock seconds.
 * clock() (used by the original sequential versions) measures *CPU*
 * time, which inflates the reported time of any multi-threaded run and
 * makes sequential/parallel comparisons meaningless.  Everything here
 * reports wall-clock time.
 * ------------------------------------------------------------------ */
static inline double tc_wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ------------------------------------------------------------------ *
 * Argument parsing
 * ------------------------------------------------------------------ */

/* Parse a strictly positive integer; returns 0 on failure. */
static inline int tc_parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    errno = 0;
    if (s == NULL || *s == '\0')
        return 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v == 0ULL)
        return 0;
    *out = (uint64_t)v;
    return 1;
}

/*
 * Accepted command lines
 *
 *   sequential programs :  prog N              ->  [1, N]
 *                          prog START END      ->  [START, END]
 *   OpenMP programs     :  prog THREADS N      ->  [1, N]
 *                          prog THREADS START END
 *
 * `wants_threads` selects the second form.  On success the range is
 * stored in the start/end out-parameters (and the thread count), otherwise a
 * usage message is printed and 0 is returned.
 */
static inline int tc_parse_args(int argc, char **argv, int wants_threads,
                                int *threads, uint64_t *start, uint64_t *end)
{
    const char *prog = (argc > 0 && argv[0]) ? argv[0] : "totient";
    int base = wants_threads ? 2 : 1;     /* index of the first range arg */
    int nrange = argc - base;

    if (threads)
        *threads = 1;

    if (nrange != 1 && nrange != 2)
        goto usage;

    if (wants_threads) {
        uint64_t t;
        if (!tc_parse_u64(argv[1], &t) || t > 4096) {
            fprintf(stderr, "%s: THREADS must be an integer in [1, 4096]\n", prog);
            return 0;
        }
        if (threads)
            *threads = (int)t;
    }

    if (nrange == 1) {
        *start = 1;
        if (!tc_parse_u64(argv[base], end))
            goto usage;
    } else {
        if (!tc_parse_u64(argv[base], start) || !tc_parse_u64(argv[base + 1], end))
            goto usage;
    }

    if (*end > (uint64_t)INT64_MAX) {
        fprintf(stderr, "%s: END is too large\n", prog);
        return 0;
    }
    if (*end < *start) {
        fprintf(stderr, "%s: invalid range, need 1 <= START <= END\n", prog);
        return 0;
    }
    return 1;

usage:
    if (wants_threads)
        fprintf(stderr, "Usage: %s THREADS N\n       %s THREADS START END\n", prog, prog);
    else
        fprintf(stderr, "Usage: %s N\n       %s START END\n", prog, prog);
    fprintf(stderr, "  Computes sum of Euler's totient phi(n) over the range.\n"
                    "  All values must be positive integers.\n");
    return 0;
}

/* ------------------------------------------------------------------ *
 * Allocation
 * ------------------------------------------------------------------ */
static inline void *tc_alloc(uint64_t count, size_t size, const char *what)
{
    if (size != 0 && count > (uint64_t)(SIZE_MAX / size)) {
        fprintf(stderr, "Allocation of %s too large (%" PRIu64 " x %zu bytes)\n",
                what, count, size);
        return NULL;
    }
    void *p = malloc((size_t)count * size);
    if (!p)
        fprintf(stderr, "Memory allocation failed for %s (%" PRIu64 " x %zu bytes)\n",
                what, count, size);
    return p;
}

/* ------------------------------------------------------------------ *
 * Result reporting -- the benchmark script greps for these two lines.
 * ------------------------------------------------------------------ */
static inline void tc_report(uint64_t sum, double seconds)
{
    printf("Sum: %" PRIu64 "\n", sum);
    printf("Runtime: %.6f seconds\n", seconds);
}

/* ------------------------------------------------------------------ *
 * phi(n) by trial division, O(sqrt(n)/3) divisions.
 * 2-3 wheel: after removing the factors 2 and 3 only candidates of the
 * form 6k +- 1 have to be tested.
 * ------------------------------------------------------------------ */
static inline uint64_t tc_phi_trial(uint64_t n)
{
    if (n == 0)
        return 0;                       /* phi(0) is undefined; 0 by convention */

    uint64_t result = n;

    if ((n & 1U) == 0) {
        result -= result >> 1;          /* result /= 2 */
        do {
            n >>= 1;
        } while ((n & 1U) == 0);
    }
    if (n % 3 == 0) {
        result -= result / 3;
        do {
            n /= 3;
        } while (n % 3 == 0);
    }

    /* 6k-1 / 6k+1 wheel */
    for (uint64_t f = 5; f * f <= n; f += 6) {
        if (n % f == 0) {
            result -= result / f;
            do {
                n /= f;
            } while (n % f == 0);
        }
        uint64_t g = f + 2;
        if (n % g == 0) {
            result -= result / g;
            do {
                n /= g;
            } while (n % g == 0);
        }
    }

    if (n > 1)                          /* remaining prime factor */
        result -= result / n;

    return result;
}

/* ------------------------------------------------------------------ *
 * Simple odd-only bit sieve: all primes <= limit, ascending.
 * Returns a freshly allocated array, *count receives its length.
 * ------------------------------------------------------------------ */
static inline uint64_t *tc_primes_upto(uint64_t limit, uint64_t *count)
{
    *count = 0;
    if (limit < 2)
        return tc_alloc(1, sizeof(uint64_t), "prime list"); /* empty list */

    uint64_t n_odd = (limit - 1) / 2 + 1;          /* odd numbers 1,3,5,... */
    unsigned char *comp = calloc((size_t)n_odd, 1);
    if (!comp) {
        fprintf(stderr, "Memory allocation failed for sieve\n");
        return NULL;
    }

    for (uint64_t i = 1; (2 * i + 1) * (2 * i + 1) <= limit; i++) {
        if (comp[i])
            continue;
        uint64_t p = 2 * i + 1;
        for (uint64_t j = (p * p - 1) / 2; j < n_odd; j += p)
            comp[j] = 1;
    }

    /* upper bound for pi(limit), valid for limit >= 17, padded for small n */
    uint64_t cap = (uint64_t)(1.26 * (double)limit / (limit < 17 ? 1.0 : log((double)limit))) + 8;
    uint64_t *primes = tc_alloc(cap, sizeof(uint64_t), "prime list");
    if (!primes) {
        free(comp);
        return NULL;
    }

    uint64_t k = 0;
    primes[k++] = 2;
    for (uint64_t i = 1; i < n_odd; i++)
        if (!comp[i] && 2 * i + 1 <= limit)
            primes[k++] = 2 * i + 1;

    free(comp);
    *count = k;
    return primes;
}

#endif /* TOTIENT_COMMON_H */
