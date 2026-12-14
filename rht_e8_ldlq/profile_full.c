// Observe the unchanged GCC OpenMP regions from the unrotated baseline decode.c. Never
// enable tracing for the nested multi-sequence teacher-forcing path.
#define _POSIX_C_SOURCE 200809L
#include <omp.h>
#include <stdint.h>
#include <time.h>

typedef void (*Fn)(void *);
void __real_GOMP_parallel(Fn, void *, unsigned, unsigned);

enum { NT=8, FIELDS=5 };
typedef struct { _Alignas(64) uint64_t t0,t1; } Stamp;
typedef struct { Fn fn; void *data; Stamp stamps[NT]; } Call;

static uint64_t *log_ns;
static int capacity,count;

void profile_reset(uint64_t *buf, int size) {
    log_ns=buf;
    capacity=size;
    count=0;
}

int profile_count(void) { return count; }

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return (uint64_t)t.tv_sec*1000000000u+t.tv_nsec;
}

static void observe(void *arg) {
    Call *call=arg;
    int id=omp_get_thread_num();
    uint64_t a=now();
    call->fn(call->data);
    uint64_t b=now();
    if (id<NT) call->stamps[id]=(Stamp){a,b};
}

void __wrap_GOMP_parallel(Fn fn, void *data, unsigned n, unsigned flags) {
    if (!log_ns || count>=capacity) {
        if (log_ns) ++count;
        __real_GOMP_parallel(fn,data,n,flags);
        return;
    }
    Call call={.fn=fn,.data=data};
    uint64_t start=now();
    __real_GOMP_parallel(observe,&call,n,flags);
    uint64_t end=now();
    uint64_t first=end,dur[NT];
    int last=0;
    for (int i=0; i<NT; ++i) {
        Stamp s=call.stamps[i];
        if (!s.t0 || s.t1<s.t0) { count=capacity+1; return; }
        if (s.t0<first) first=s.t0;
        if (s.t1>call.stamps[last].t1) last=i;
        uint64_t d=s.t1-s.t0;
        int j=i;
        for (; j>0 && dur[j-1]>d; --j) dur[j]=dur[j-1];
        dur[j]=d;
    }
    Stamp s=call.stamps[last];
    uint64_t med=(dur[3]+dur[4])/2, elapsed=s.t1-s.t0;
    uint64_t *out=log_ns+FIELDS*count++;
    out[0]=first-start;
    out[1]=s.t0-first;
    out[2]=med<elapsed ? med : elapsed;
    out[3]=elapsed-out[2];
    out[4]=end-s.t1;
}
