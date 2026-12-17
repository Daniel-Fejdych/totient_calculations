/* weakcore_run.c -- CPU governor for the simulated many-weak-core machine
 *
 * Runs one command on a simulated machine whose cores are a fixed
 * fraction SHARE of a host core.  The command is suspended and resumed
 * (SIGSTOP/SIGCONT on its process group) so that it consumes
 *
 *     busy_threads * SHARE    CPU-seconds per wall second,
 *
 * where busy_threads is *measured*, not assumed.  Because the program
 * itself reports wall-clock time, the time it prints is the time it
 * would take on a machine with that many cores of that speed;
 * multiplying by SHARE converts it back to host-core speed.
 *
 * Three measurements drive the governor:
 *
 *  1. CPU consumed: perf_event_open(PERF_COUNT_SW_TASK_CLOCK, inherit=1)
 *     on the child.  Nanosecond resolution, covers every thread the
 *     child creates, one 8-byte read per control tick.  (Hardware
 *     instruction counters would be the ideal currency -- the simulated
 *     core would then be defined in retired instructions -- but
 *     PERF_TYPE_HARDWARE is not virtualised on this host:
 *     perf_event_open returns ENOENT.  Task-clock is the next best
 *     thing and has the same nanosecond resolution.)
 *
 *  2. Busy threads: per-thread CPU deltas from
 *     /proc/<pid>/task/<tid>/schedstat.  A thread counts as busy if it
 *     did at least 10 % of the work of the busiest thread (and at least
 *     0.2 ms) in the window, and it stays counted for BUSY_HOLD_S.
 *     Without this the whole machine's budget would be handed to a
 *     single thread during a serial phase: the strictly serial
 *     ground-truth program then "sped up" 15x on 64 simulated cores.
 *
 *  3. A burst regulator: the budget is integrated over time, and both
 *     the credit and the debt are limited to a few bursts, so the
 *     program runs in chunks of BURST_S simulated seconds instead of
 *     being chopped every millisecond.  Long bursts let the host
 *     scheduler rotate fairly through an oversubscribed thread set,
 *     which is what keeps the busy-thread count correct.
 *
 * History: version 1 of the simulator did all this in Python on top of
 * /proc/<pid>/stat, which accounts CPU time in 10 ms ticks.  It could
 * not see a 6 % budget accurately, it had no idea how many threads were
 * busy, and its speedups were superlinear (68x on 64 cores) and broke
 * Amdahl's law.  See SIMULATION.md for the measurements.
 *
 * Usage:
 *   weakcore_run <share> <cores> <ncpus> <command> [args...]
 *       share : host-core fraction of ONE simulated core (e.g. 0.0625)
 *       cores : number of simulated cores of the machine
 *       ncpus : host CPUs the program may be spread over
 *
 * Diagnostics on stderr (one line):
 *   [weakcore] share=... cores=... meanbusy=... achieved=... cpu=...
 *              wall=... stops=...
 * The command's own stdout/stderr are passed through untouched.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* control loop period; 1 ms keeps the quantisation error small while the
 * governor itself costs <1 % of one core */
#define TICK_NS 1000000L

/* how often the number of *busy* threads is re-sampled (seconds) */
#define BUSY_WINDOW_S 0.100    /* window over which busy threads are counted */
#define BUSY_FAST_WINDOW_S 0.020  /* during the first 300 ms */
#define BURST_S 0.050          /* burst length in simulated seconds */
#define BUSY_ABS_MIN_NS 200000.0 /* 0.2 ms: below this it is wake-up noise */
#define BUSY_REL_THRESH 0.10   /* busy if >= 10% of the busiest thread */
#define MAX_DEBT_BURSTS 4.0    /* how much catch-up debt may accumulate */
#define BUSY_HOLD_S 0.050      /* a thread stays "busy" this long */


static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/*
 * Busy-thread detection.
 *
 * How many simulated cores is the program actually using right now?  A
 * program in a serial phase has one working thread, and must then be
 * granted only ONE weak core's worth of CPU -- otherwise the whole
 * machine's budget would go to that single thread and the simulator
 * would happily break Amdahl's law.
 *
 * A thread counts as busy if it accumulated CPU time since the previous
 * sample.  This is read from /proc/<pid>/task/<tid>/schedstat, whose
 * first field is sum_exec_runtime in nanoseconds.  Using consumed time
 * rather than the instantaneous thread state (R/S) makes the estimate
 * immune to sampling exactly when a thread happens to be off-CPU, which
 * matters a lot when 64 threads share 4 host CPUs.
 */
#define MAX_TRACKED 4096

struct busy_tracker {
    int tids[MAX_TRACKED];
    uint64_t runtime[MAX_TRACKED];
    double last_busy[MAX_TRACKED];   /* when the thread last did work */
    int n;
};

static uint64_t read_sched_runtime(pid_t pid, const char *tid)
{
    char path[128], buf[128];
    snprintf(path, sizeof path, "/proc/%d/task/%.20s/schedstat", (int)pid, tid);
    int f = open(path, O_RDONLY);
    if (f < 0)
        return 0;
    ssize_t n = read(f, buf, sizeof buf - 1);
    close(f);
    if (n <= 0)
        return 0;
    buf[n] = 0;
    return strtoull(buf, NULL, 10);
}

/*
 * Effective number of busy threads over the last window.
 *
 * For every thread the CPU time consumed since the previous snapshot is
 * computed, and the result is
 *
 *     busy = #{ i : delta_i >= 0.1 * max_j delta_j }
 *
 * One thread working and 63 asleep gives 1; sixteen threads sharing the
 * host evenly gives 16.  Threads that only woke up for a few
 * microseconds (SIGCONT wakes every thread of the process) are orders
 * of magnitude below the busiest thread and are not counted.
 *
 * A relative criterion is used on purpose: the absolute amount of CPU
 * in a window is decided by the governor itself, and an absolute
 * threshold would create a feedback loop (less budget -> fewer threads
 * look busy -> even less budget).  An earlier variant used
 * sum(delta)/max(delta); it systematically under-counted (7-10 instead
 * of 16) because the host scheduler does not hand out exactly equal
 * slices inside one window.
 *
 * Returns -1 if the process is gone.
 */
static double effective_busy(pid_t pid, struct busy_tracker *tr)
{
    char path[64];
    snprintf(path, sizeof path, "/proc/%d/task", (int)pid);
    DIR *d = opendir(path);
    if (!d)
        return -1.0;

    int seen = 0;
    int new_tids[MAX_TRACKED];
    uint64_t new_rt[MAX_TRACKED];
    static double new_last[MAX_TRACKED];
    double tnow = now();
    double sum = 0.0, mx = 0.0;
    static double deltas[MAX_TRACKED];
    struct dirent *e;

    while ((e = readdir(d)) != NULL && seen < MAX_TRACKED) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9')
            continue;
        int tid = atoi(e->d_name);
        uint64_t rt = read_sched_runtime(pid, e->d_name);
        new_tids[seen] = tid;
        new_rt[seen] = rt;
        seen++;

        uint64_t prev = 0;
        int known = 0;
        double last = -1e9;            /* unknown thread: not busy until it works */
        for (int i = 0; i < tr->n; i++)
            if (tr->tids[i] == tid) {
                prev = tr->runtime[i];
                last = tr->last_busy[i];
                known = 1;
                break;
            }
        new_last[seen - 1] = last;
        /* A thread seen for the first time only gets a baseline: its
         * past CPU time (thread creation, the code before the parallel
         * region) must not be mistaken for work done in this window. */
        double delta = known ? (double)(rt - prev) : 0.0;
        if (delta < 0.0)
            delta = 0.0;
        deltas[seen - 1] = delta;
        sum += delta;
        if (delta > mx)
            mx = delta;
    }
    closedir(d);

    memcpy(tr->tids, new_tids, sizeof(int) * seen);
    memcpy(tr->runtime, new_rt, sizeof(uint64_t) * seen);
    tr->n = seen;

    if (mx <= 0.0)
        return -1.0;                    /* no progress at all this window */

    /* Count the threads that did a significant amount of work, i.e. at
     * least 10 % of what the busiest thread did.  Threads that only
     * woke up for a few microseconds (every SIGCONT wakes all of them)
     * fall far below that and are correctly treated as idle. */
    int busy = 0;
    for (int i = 0; i < seen; i++) {
        double need = BUSY_REL_THRESH * mx;
        if (need < BUSY_ABS_MIN_NS)
            need = BUSY_ABS_MIN_NS;      /* ignore wake-up noise */
        if (deltas[i] >= need)
            new_last[i] = tnow;
        /* A thread stays counted for BUSY_HOLD_S after it last did
         * work.  On an oversubscribed host a runnable thread can be
         * skipped for a whole window; without this memory the busy
         * count (and therefore the CPU budget) would oscillate and be
         * systematically too low. */
        if (tnow - new_last[i] <= BUSY_HOLD_S)
            busy++;
    }
    (void)sum;
    memcpy(tr->last_busy, new_last, sizeof(double) * seen);
    return busy > 0 ? (double)busy : 1.0;
}

static int open_taskclock(pid_t pid)
{
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof attr);
    attr.type = PERF_TYPE_SOFTWARE;
    attr.size = sizeof attr;
    attr.config = PERF_COUNT_SW_TASK_CLOCK;
    attr.inherit = 1;          /* count every thread the child creates */
    attr.exclude_kernel = 1;   /* required when perf_event_paranoid >= 1 */
    attr.exclude_hv = 1;
    return (int)syscall(__NR_perf_event_open, &attr, pid, -1, -1, 0);
}

int main(int argc, char *argv[])
{
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <share> <cores> <ncpus> cmd [args...]\n"
                        "  share : host-core fraction of ONE simulated core\n"
                        "  cores : simulated cores available to the program\n"
                        "  ncpus : host CPUs the program may run on\n", argv[0]);
        return 2;
    }

    double share = atof(argv[1]);
    int cores = atoi(argv[2]);
    int ncpus = atoi(argv[3]);
    char **cmd = &argv[4];
    if (cores < 1)
        cores = 1;
    double budget = share * cores;      /* updated dynamically below */

    long host_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus < 1 || ncpus > host_cpus)
        ncpus = (int)host_cpus;

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        perror("pipe");
        return 2;
    }

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 2;
    }

    if (pid == 0) {                         /* ---- child ---- */
        close(pipefd[1]);
        char go;
        /* wait until the parent has attached the counter */
        if (read(pipefd[0], &go, 1) != 1)
            _exit(127);
        close(pipefd[0]);

        setpgid(0, 0);                      /* own group: signal all threads */
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int i = 0; i < ncpus; i++)
            CPU_SET(i, &set);
        if (sched_setaffinity(0, sizeof set, &set) != 0)
            perror("sched_setaffinity");

        execvp(cmd[0], cmd);
        perror(cmd[0]);
        _exit(127);
    }

    /* ---- parent: the governor ---- */
    close(pipefd[0]);
    setpgid(pid, pid);                      /* race-free: set it here too */

    int fd = open_taskclock(pid);
    if (fd < 0) {
        fprintf(stderr, "[weakcore] perf_event_open failed: %s\n",
                strerror(errno));
        /* run unthrottled rather than producing wrong numbers */
    }

    double t0 = now();
    if (write(pipefd[1], "g", 1) != 1) {
        perror("write");
        return 2;
    }
    close(pipefd[1]);

    uint64_t cpu_ns = 0;
    long stops = 0;
    int running = 1, status = 0;
    struct timespec tick = {0, TICK_NS};
    double busy_now = 1.0;     /* conservative until the first measurement */
    int busy_known = 0;
    struct busy_tracker tracker;
    tracker.n = 0;
    double run_time = 0.0;
    double next_busy_sample = 0.005;   /* first sample is only a baseline */
    double busy_sum = 0.0, busy_weight = 0.0;
    double allowed = 0.0;              /* integrated CPU budget, seconds */
    double slack = 0.0;                /* burst size, CPU-seconds */
    double last = now();

    while (1) {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid)
            break;

        nanosleep(&tick, NULL);

        /* --- how many simulated cores is the program actually using? ---
         * Sampled once per BUSY_WINDOW_S of wall time (see
         * effective_busy()).  Without this a serial phase would receive
         * the CPU budget of the whole simulated machine and the
         * simulator would happily violate Amdahl's law: the strictly
         * serial ground-truth program "sped up" 15x on 64 simulated
         * cores before this was added. */
        if (running)
            run_time += TICK_NS * 1e-9;
        double used_now = (double)cpu_ns * 1e-9;
        if (share > 0.0 && now() >= next_busy_sample) {
            double b = effective_busy(pid, &tracker);
            /* Sample quickly at first (the initial value "all cores
             * busy" has to be corrected before a short run is over) and
             * then settle into the longer, more accurate window. */
            next_busy_sample = now() +
                ((now() - t0 < 0.3) ? BUSY_FAST_WINDOW_S : BUSY_WINDOW_S);
            if (b > 0.0) {
                if (b < 1.0)
                    b = 1.0;
                if (b > (double)cores)
                    b = (double)cores;
                if (!busy_known) {
                    /* Forgive everything consumed during the blind
                     * start-up phase (creating the OpenMP threads).  On
                     * a real P-core machine that cost is paid in
                     * parallel; charging it to a single weak core would
                     * freeze the program for seconds. */
                    allowed = used_now;
                    busy_known = 1;
                }
                busy_now = b;
                busy_sum += b;
                busy_weight += 1.0;
                if (getenv("WEAKCORE_DEBUG"))
                    fprintf(stderr, "[dbg] t=%.3f busy=%.2f budget=%.3f\n",
                            now() - t0, b, share * b);
            }
        }
        budget = share * busy_now;
        /* Run in bursts worth BURST_S seconds of the current budget:
         * long enough for the host scheduler to rotate through an
         * oversubscribed thread set, short compared with a measurement. */
        slack = budget * BURST_S;
        if (budget > (double)ncpus)
            budget = (double)ncpus;

        if (fd >= 0 && budget > 0.0) {
            uint64_t v;
            ssize_t got = read(fd, &v, sizeof v);
            if (got == (ssize_t)sizeof v)
                cpu_ns = v;
            else if (got < 0) {
                static int warned = 0;
                if (!warned++) fprintf(stderr, "[weakcore] read: %s\n", strerror(errno));
            }
            double used = (double)cpu_ns * 1e-9;
            double tnow = now();
            allowed += budget * (tnow - last);
            last = tnow;
            /* Hysteresis: let the program run in bursts of SLACK
             * CPU-seconds instead of chopping it every control tick.
             * Long bursts let the host scheduler rotate fairly through
             * an oversubscribed thread set, which is what keeps the
             * busy-thread estimate (and hence the budget) correct. */
            if (allowed > used + slack)
                allowed = used + slack;
            /* ... and never let *debt* accumulate either: a burst of CPU
             * that the program took before the governor could react (for
             * example creating 64 threads) must not freeze it for
             * seconds afterwards.  Both the credit and the debt are
             * limited to one burst. */
            if (allowed < used - MAX_DEBT_BURSTS * slack)
                allowed = used - MAX_DEBT_BURSTS * slack;
            if (getenv("WEAKCORE_DEBUG2")) {
                static double nextp = 0;
                if (tnow > nextp) { nextp = tnow + 0.1;
                  fprintf(stderr, "[dbg2] t=%.2f used=%.3f allowed=%.3f budget=%.3f run=%d\n",
                          tnow - t0, used, allowed, budget, running); }
            }
            if (used > allowed + slack && running) {
                kill(-pid, SIGSTOP);
                running = 0;
                stops++;
            } else if (used <= allowed && !running) {
                kill(-pid, SIGCONT);
                running = 1;
            }
        }
    }

    if (!running)
        kill(-pid, SIGCONT);

    double wall = now() - t0;
    if (fd >= 0) {
        uint64_t v;
        if (read(fd, &v, sizeof v) == (ssize_t)sizeof v)
            cpu_ns = v;
        close(fd);
    }

    fprintf(stderr,
            "[weakcore] share=%.5f cores=%d meanbusy=%.2f achieved=%.4f "
            "cpu=%.3f wall=%.3f stops=%ld\n",
            share, cores, busy_weight ? busy_sum / busy_weight : 0.0,
            wall > 0 ? (double)cpu_ns * 1e-9 / wall : 0.0,
            (double)cpu_ns * 1e-9, wall, stops);

    if (WIFEXITED(status))
        return WEXITSTATUS(status);
    return 1;
}
