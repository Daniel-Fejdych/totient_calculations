#!/bin/bash
# Correctness self-test: all six programs must agree with each other and
# with known values of  Phi(N) = sum_{n=1..N} phi(n).
set -u

SEQ=(./totient_naive_seq ./totient_sieve_seq ./totient_linear_seq)
OMP=(./totient_naive_omp ./totient_sieve_omp ./totient_linear_omp)

# N            -> expected Phi(N)   (OEIS A002088, offset 1)
declare -A EXPECTED=(
    [1]=1 [2]=2 [10]=32 [100]=3044 [1000]=304192
    [100000]=3039650754 [1000000]=303963552392
)

fail=0

for N in "${!EXPECTED[@]}"; do
    want=${EXPECTED[$N]}
    for p in "${SEQ[@]}"; do
        got=$("$p" "$N" | awk '/^Sum:/{print $2}')
        [[ "$got" == "$want" ]] || { echo "FAIL $p $N: got $got want $want"; fail=1; }
    done
    for p in "${OMP[@]}"; do
        for t in 1 3 8; do
            got=$("$p" "$t" "$N" | awk '/^Sum:/{print $2}')
            [[ "$got" == "$want" ]] || { echo "FAIL $p $t $N: got $got want $want"; fail=1; }
        done
    done
    echo "N=$N ok ($want)"
done

# sub-range consistency: sum(1..b) - sum(1..a-1) == sum(a..b)
a=1000; b=200000
full=$(./totient_naive_seq $a $b | awk '/^Sum:/{print $2}')
for p in ./totient_sieve_seq ./totient_linear_seq; do
    got=$("$p" $a $b | awk '/^Sum:/{print $2}')
    [[ "$got" == "$full" ]] || { echo "FAIL $p range: $got != $full"; fail=1; }
done
for p in ./totient_naive_omp ./totient_sieve_omp ./totient_linear_omp; do
    got=$("$p" 4 $a $b | awk '/^Sum:/{print $2}')
    [[ "$got" == "$full" ]] || { echo "FAIL $p range: $got != $full"; fail=1; }
done
echo "range [$a,$b] ok ($full)"

# argument handling must be rejected cleanly
./totient_sieve_seq 0          >/dev/null 2>&1 && { echo "FAIL: N=0 accepted"; fail=1; }
./totient_naive_omp 4 10 5     >/dev/null 2>&1 && { echo "FAIL: END<START accepted"; fail=1; }
./totient_linear_omp 0 10      >/dev/null 2>&1 && { echo "FAIL: 0 threads accepted"; fail=1; }
./totient_naive_seq abc        >/dev/null 2>&1 && { echo "FAIL: junk accepted"; fail=1; }

[[ $fail -eq 0 ]] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $fail
