# Build all six totient programs.
#   make            - build everything
#   make check      - quick correctness self-test
#   make clean

CC      ?= gcc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -march=native
OMPFLAG ?= -fopenmp
LDLIBS  ?= -lm

SEQ = totient_naive_seq totient_sieve_seq totient_linear_seq
OMP = totient_naive_omp totient_sieve_omp totient_linear_omp
ALL = $(SEQ) $(OMP)

all: $(ALL)

$(SEQ): %: %.c totient_common.h
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(OMP): %: %.c totient_common.h
	$(CC) $(CFLAGS) $(OMPFLAG) $< -o $@ $(LDLIBS)

check: all
	@./check_totients.sh

bench: all
	@./benchmark_totients_full.sh

clean:
	rm -f $(ALL) $(SIMBINS)

.PHONY: all check bench clean

# --- simulated many-weak-core machine -------------------------------
SIMBINS = weakcore_run gt_workloads calib_spin

sim: $(SIMBINS)

weakcore_run: weakcore_run.c
	$(CC) $(CFLAGS) $< -o $@

gt_workloads: gt_workloads.c
	$(CC) $(CFLAGS) $(OMPFLAG) $< -o $@

calib_spin: calib_spin.c
	$(CC) $(CFLAGS) $(OMPFLAG) $< -o $@

simcalibrate: $(SIMBINS)
	python3 weakcore_sim.py calibrate

simaccuracy: $(SIMBINS)
	mkdir -p results
	python3 -u simulator_accuracy.py --reps 5 | tee results/accuracy_v2.txt

simbench: all $(SIMBINS)
	mkdir -p results
	python3 -u benchmark_simulated.py --runs 5 | tee results/simulated_benchmark.log

simvalidate: all
	python3 validate_against_host.py

.PHONY: sim simbench simcalibrate simaccuracy simvalidate
