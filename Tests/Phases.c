// Stress one synchronized worker team across UINT_MAX, with a different
// straggler every round. No shared access occurs outside the two barriers.
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include "Phases.h"

enum { rounds = 32768 };
static struct qwen_phase progress[8];
static uint32_t payload[8];

static void *run(void *arg) {
    const int worker = *(int *)arg;
    for (uint32_t n = 1; n <= rounds; ++n) {
        if ((n & 127) == (uint32_t)worker) sched_yield();
        payload[worker] = n*8 + worker;
        qwen_phase_wait(progress, worker);
        for (int k = 0; k < 8; ++k) {
            if (payload[k] != n*8 + k) abort();
        }
        qwen_phase_wait(progress, worker);
    }
    return NULL;
}

int main(void) {
    pthread_t threads[8];
    int id[8];
    const unsigned initial = UINT32_MAX - rounds;
    qwen_phase_init(progress, initial);
    for (int i=0; i<8; ++i) {
        id[i] = i;
        if (pthread_create(threads+i, NULL, run, id+i)) abort();
    }
    for (int i=0; i<8; ++i) {
        if (pthread_join(threads[i], NULL)) abort();
        if (atomic_load(&progress[i].value) != initial + 2u * rounds) abort();
    }
    printf("8 workers, %d barriers across uint32 wrap, %d payloads verified\n",2*rounds,64*rounds);
}
