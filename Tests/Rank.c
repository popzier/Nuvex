#define _POSIX_C_SOURCE 200809L
#include "Rank.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { float score; int id; } Entry;
typedef struct { int id, rank, hits, sum, row; } Candidate;

static int by_score(const void *a, const void *b) {
    const Entry *x = a, *y = b;
    if (x->score == y->score) return x->id - y->id;
    return x->score > y->score ? -1 : 1;
}

static int by_priority(const void *a, const void *b) {
    const Candidate *x = a, *y = b;
    if (x->rank != y->rank) return x->rank - y->rank;
    if (x->hits != y->hits) return y->hits - x->hits;
    if (x->sum != y->sum) return x->sum - y->sum;
    return x->row - y->row;
}

// Independent full sorts. Every tested budget must be a prefix of this order.
static void check(const float *x, int rows) {
    Entry sorted[256];
    Candidate list[32] = {0};
    int top[4][8], size = 0;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < 256; ++i) {
            float v = x[256*r+i];
            sorted[i] = (Entry){isnan(v) ? -INFINITY : v, i};
        }
        qsort(sorted, 256, sizeof(*sorted), by_score);
        qwen_rank_top8(x + 256*r, top[r]);
        for (int j = 0; j < 8; ++j) {
            int id = sorted[j].id;
            assert(top[r][j] == id);
            int k = 0;
            while (k < size && list[k].id != id) ++k;
            if (k == size) list[size++] = (Candidate){id, j, 0, 0, r};
            if (j < list[k].rank) {
                list[k].rank = j;
                list[k].row = r;
            }
            ++list[k].hits;
            list[k].sum += j;
        }
    }
    qsort(list, (size_t)size, sizeof(*list), by_priority);
    for (int budget = -1; budget <= 17; ++budget) {
        int buf[18];
        for (int i = 0; i < 18; ++i) buf[i] = -77;
        int n = qwen_rank_experts(x, rows, budget, buf+1);
        int expected = budget < 0 ? 0 : budget > 16 ? 16 : budget;
        assert(n == (expected < size ? expected : size));
        int seen[256] = {0};
        for (int j = 0; j < n; ++j) {
            assert(buf[j+1] == list[j].id);
            assert(!seen[buf[j+1]]++);
        }
        assert(buf[0] == -77);
        for (int j = n+1; j < 18; ++j) assert(buf[j] == -77);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < expected/rows && j < 8; ++j) assert(seen[top[r][j]]);
    }
}

static uint32_t seed = 4127643;
static uint32_t next_value(void) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return seed;
}

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int by_time(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static volatile unsigned sink;
static void bench(void) {
    enum { NUM = 32, REPS = 64, TRIALS = 9 };
    static float samples[NUM][1024];
    for (int n = 0; n < NUM; ++n) {
        for (int i = 0; i < 1024; ++i) {
            float jitter = (float)(next_value() & 0xffff);
            samples[n][i] = i < 256 ? jitter : samples[n][i%256]+0.2f*jitter;
        }
    }
    int ids[16];
    for (int rows = 1; rows <= 4; ++rows) {
        double times[TRIALS];
        unsigned sum = 0;
        for (int t = -1; t < TRIALS; ++t) {
            double start = seconds();
            for (int i = 0; i < REPS*NUM; ++i) {
                int written = qwen_rank_experts(samples[i % NUM], rows, 16, ids);
                for (int j = 0; j < written; ++j) sum += (unsigned)ids[j];
            }
            double ns = 1e9 * (seconds() - start)/(REPS*NUM);
            if (t >= 0) times[t] = ns;
        }
        qsort(times, TRIALS, sizeof(double), by_time);
        printf("%d rows x 256  limit 16  %.0f ns per call\n", rows, times[TRIALS/2]);
        sink += sum;
    }
}

int main(int argc, char **argv) {
    float x[1024];
    int out[16];
    assert(!qwen_rank_experts(NULL, 1, 8, out));
    assert(!qwen_rank_experts(x, 1, 8, NULL));
    assert(!qwen_rank_experts(x, 0, 8, out));
    assert(!qwen_rank_experts(x, 5, 8, out));
    for (int trial = 0; trial < 200; ++trial) {
        for (int i = 0; i < 1024; ++i) {
            int id = i%256;
            switch (trial) {
            case 0: x[i] = id % 2 ? 0.f : -0.f; break;
            case 1: x[i] = (float)id; break;
            case 2: x[i] = (float)(255-id); break;
            case 3: x[i] = -INFINITY; break;
            case 4: x[i] = NAN; break;
            case 5: x[i] = id % 7 ? NAN : id % 2 ? INFINITY : -INFINITY; break;
            case 6: x[i] = -(float)((id + 32*(i/256))%256); break;
            default: x[i] = (float)(next_value() % (trial%2 ? 32u : 65536u));
            }
        }
        float copy[1024];
        memcpy(copy,x,sizeof x);
        for (int r = 1; r <= 4; ++r) check(x,r);
        assert(!memcmp(copy,x,sizeof x));
    }
    puts("15,200 ranked-prefix checks passed");
    if (argc == 2 && !strcmp(argv[1], "--bench")) bench();
    return 0;
}
