// Batch-one decoder. Transformer arithmetic follows the unrotated baseline decode.c.
// The immutable payload and VNNI row kernels use the the packed kernel wire format.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "e8_gemv.h"
#include "baselines.h"

enum { LAYERS=30, D=576, M=1536, V=49152, KV=192, T=128, HD=64 };
enum { Q, K, VAL, O, GATE, UP, DOWN, PROJS };
enum { OUTS=3*D+2*KV+2*M, INPUTS=3*D+M, MAX_THREADS=8 };
typedef struct {
    const float *table, *norm, *trig;
    const e8_matrix *weights;
    const float *signs;  // regenerated [layer][q | o | gate | down] or NULL
} Model;

static e8_book book;

int init_engine(const int8_t *oracle) {
    if (!e8_available(E8_VNNI) || !e8_init(&book) || !base_init()) return 0;
    for (int i=0; i<E8_LARGE; ++i)
        for (int j=0; j<8; ++j)
            if (book.biased[i][j] != 8 + oracle[i*8+j]) return 0;
    return 1;
}

static uint64_t ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec*1000000000u + t.tv_nsec;
}

static void rms(float *out, const float *x, const float *weight) {
    double sum=0;
    for (int i=0; i<D; ++i) sum += (double)x[i]*x[i];
    double r=1.0/sqrt(sum/D + 1e-5);
    for (int i=0; i<D; ++i) out[i]=(float)(r*x[i])*weight[i];
}

static void rope(float *x, int n, const float *trig) {
    for (int h=0; h<n; h+=HD) for (int i=0; i<HD/2; ++i) {
        float a=x[h+i], b=x[h+i+HD/2], c=trig[i], s=trig[HD/2+i];
        x[h+i]=a*c-b*s;
        x[h+i+HD/2]=a*s+b*c;
    }
}

static void attention(float *out, float *q, float *keys, const float *vals,
                      int t, const float *trig) {
    rope(q,D,trig);
    rope(keys+t*KV,KV,trig);
    for (int h=0; h<D/HD; ++h) {
        int off=(h/3)*HD;
        double s[T], peak=-INFINITY, den=0;
        for (int a=0; a<=t; ++a) {
            double dot=0;
            for (int j=0; j<HD; ++j) dot += (double)q[h*HD+j]*keys[a*KV+off+j];
            s[a]=dot*0.125;
            if (s[a]>peak) peak=s[a];
        }
        double acc[HD]={0};
        for (int a=0; a<=t; ++a) {
            double w=exp(s[a]-peak);
            den+=w;
            for (int j=0; j<HD; ++j) acc[j]+=w*vals[a*KV+off+j];
        }
        for (int j=0; j<HD; ++j) out[h*HD+j]=(float)(acc[j]/den);
    }
}

// One A8 conversion per projection group, in FP32 butterfly order. The
// four lane-local stages use the same XOR partner at every 16-lane offset.
static inline __m512 fold16(__m512 v) {
    const __m512i lane=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    for (int d=1; d<=8; d*=2) {
        __m512i bit=_mm512_set1_epi32(d);
        __m512 mate=_mm512_permutexvar_ps(_mm512_xor_si512(lane,bit),v);
        v=_mm512_mask_sub_ps(_mm512_add_ps(v,mate),_mm512_test_epi32_mask(lane,bit),mate,v);
    }
    return v;
}

static inline void fwht64(float *y, const float *x, const float *s) {
    __m512 a[4];
    for (int i=0; i<4; ++i)
        a[i]=fold16(_mm512_mul_ps(_mm512_loadu_ps(x+16*i),_mm512_loadu_ps(s+16*i)));
    __m512 b[4]={a[0]+a[1],a[0]-a[1],a[2]+a[3],a[2]-a[3]};
    __m512 factor=_mm512_set1_ps(0.125f);
    for (int i=0; i<2; ++i) {
        _mm512_store_ps(y+16*i,(b[i]+b[i+2])*factor);
        _mm512_store_ps(y+16*i+32,(b[i]-b[i+2])*factor);
    }
}

static double encode(int8_t *q, const float *x, const float *sign, int k,
                     float *rotated) {
    _Alignas(64) float y[M];
    __m512 peak=_mm512_setzero_ps();
    for (int j=0; j<k; j+=64) {
#ifdef RHT128
        // H128 is two H64 blocks followed by one normalized butterfly.
        // At an odd multiple of 64, keep the last H64 block unchanged.
        if (!sign) memcpy(y+j,x+j,64*sizeof(float));
        else if (j%128==0) {
            fwht64(y+j,x+j,sign+j);
            if (j+128<=k) {
                fwht64(y+j+64,x+j+64,sign+j+64);
                const __m512 norm=_mm512_set1_ps(0.7071067811865475f);
                for (int h=j;h<j+64;h+=16) {
                    __m512 a=_mm512_load_ps(y+h),b=_mm512_load_ps(y+h+64);
                    _mm512_store_ps(y+h,(a+b)*norm);
                    _mm512_store_ps(y+h+64,(a-b)*norm);
                }
            }
        }
#else
        if (sign) fwht64(y+j,x+j,sign+j);
        else memcpy(y+j,x+j,64*sizeof(float));
#endif
        for (int a=0; a<64; a+=16) {
            __m512 mag=_mm512_abs_ps(_mm512_load_ps(y+j+a));
            if (_mm512_cmp_ps_mask(mag,_mm512_set1_ps(INFINITY),_CMP_NLT_UQ)) return 0;
            peak=_mm512_max_ps(peak,mag);
        }
    }
    if (rotated) memcpy(rotated,y,k*sizeof(float));
    double mx=_mm512_reduce_max_ps(peak);
    double step=mx>0 ? mx/127.0 : 1.0;
    for (int j=0; j<k; j+=8) {
        __m512d z=_mm512_cvtps_pd(_mm256_load_ps(y+j));
        __m256i r=_mm512_cvtpd_epi32(_mm512_div_pd(z,_mm512_set1_pd(step)));
        _mm_storel_epi64((__m128i *)(q+j),_mm256_cvtepi32_epi8(r));
    }
    return step;
}

// A job lives until all workers join. Each worker writes *only* its private
// scratch. On completion it competes to publish an owner, once, by release
// CAS. The main thread acquires each winning owner and copies the tile.
// It may redo any outstanding tile, so an interrupted worker cannot hold up
// a layer. Scratch reuse requires acquiring the next job, published only
// after all copies. A late worker cannot publish into a reused job.
// The queue counter is intentionally shared. Tile flags, worker buffers
// and job inputs are disjoint cache lines.
enum { SHORT_TILE=64, LONG_TILE=32, HEAD_TILE=256, JOBS=LAYERS*4+1,
       FLAGS=LAYERS*((D+2*KV+D+2*M)/SHORT_TILE+D/LONG_TILE)+V/HEAD_TILE };
typedef struct { _Alignas(64) atomic_int owner; } Flag;
typedef struct {
    _Alignas(64) atomic_int next;
    _Alignas(64) const e8_matrix *w;
    const float *table;
    Flag *flags;
    int count, tile;
    _Alignas(64) union { int8_t q[M]; float x[D]; } in;
} Job;
typedef union {
    _Alignas(64) double dots[2*M];
    float logits[V];
} Scratch;
typedef struct Pool Pool;
typedef struct {
    _Alignas(64) Pool *pool;
    int id;
    pthread_t thread;
    uint64_t tiles;
} Worker;
struct Pool {
    _Alignas(64) _Atomic(Job *) active;
    _Alignas(64) Job *jobs;
    Flag *flags;
    uint64_t rescues;
    _Alignas(64) Scratch *scratch;
    int n;
    bool fixed;
    Worker workers[MAX_THREADS];
};
static Job stop;

static void tile(Job *job, Worker *self, int index) {
    const int begin=index*job->tile, end=begin+job->tile;
    Scratch *s=self->pool->scratch+self->id;
    if (job->table) {
        for (int i=begin; i<end; ++i) {
            __m512 y=_mm512_setzero_ps();
            for (int j=0; j<D; j+=16)
                y+=_mm512_loadu_ps(job->table+i*D+j)*_mm512_load_ps(job->in.x+j);
            s->logits[i]=_mm512_reduce_add_ps(y);
        }
    } else {
        const e8_matrix *p=job->w;
        int off=begin;
        // All matrix row counts are multiples of the chosen tile size.
        while (off>=(int)p->rows) { off-=(int)p->rows; ++p; }
        const int8_t *q=job->in.q;
        if (p->bits==12 || p->bits==15) {
            e8_matrix part=*p;
            part.rows=job->tile;
            part.scale+=off;
            part.data+=off*e8_stride(p->bits,p->cols);
            // Only zero-escape weights are admitted to this path.
            if (!e8_gemv(&book,&part,q,s->dots+begin,E8_VNNI,1)) abort();
        } else {
            size_t stride=base_stride(p->bits,p->cols);
            base_gemv(p->bits,p->cols,job->tile,p->data+off*stride,q,s->dots+begin);
        }
    }
    ++self->tiles;
    int unclaimed=0;
    atomic_compare_exchange_strong_explicit(&job->flags[index].owner,&unclaimed,
                                            self->id+1,memory_order_release,memory_order_relaxed);
}

static void drain(Job *j, Worker *self) {
    if (self->pool->fixed) {
        for (int i=self->id; i<j->count; i+=self->pool->n) tile(j,self,i);
        return;
    }
    int index;
    while ((index=atomic_fetch_add_explicit(&j->next,1,memory_order_relaxed))<j->count)
        tile(j,self,index);
}

static void *worker(void *arg) {
    Worker *self=arg;
    Job *last=NULL;
    for (;;) {
        Job *j=atomic_load_explicit(&self->pool->active,memory_order_acquire);
        if (j==&stop) break;
        if (j==last) { _mm_pause(); continue; }
        drain(j,self);
        last=j;
    }
    return NULL;
}

static bool dispatch(Pool *pool, Job *j, void *out) {
    int n=j->count;
    atomic_init(&j->next,0);
    j->flags=pool->flags;
    pool->flags+=n;
    for (int i=0; i<n; ++i) atomic_init(&j->flags[i].owner,0);
    atomic_store_explicit(&pool->active,j,memory_order_release);
    drain(j,pool->workers);
    for (int i=0; i<n; ++i) {
        int winner=atomic_load_explicit(&j->flags[i].owner,memory_order_acquire);
        while (!winner && pool->fixed) {
            _mm_pause();
            winner=atomic_load_explicit(&j->flags[i].owner,memory_order_acquire);
        }
        if (!winner) {
            ++pool->rescues;
            tile(j,pool->workers,i);
            winner=atomic_load_explicit(&j->flags[i].owner,memory_order_acquire);
        }
        if (winner<1 || winner>pool->n) return false;
        int offset=i*j->tile;
        Scratch *s=pool->scratch+winner-1;
        if (j->table) memcpy((float *)out+offset,s->logits+offset,j->tile*sizeof(float));
        else memcpy((double *)out+offset,s->dots+offset,j->tile*sizeof(double));
    }
    return true;
}

typedef struct {
    double *raw;
    float *rotated;
    int8_t *ticks;
    double *step;
} Trace;

static bool project(Pool *pool, const e8_matrix *w, const float *x, const float *sign,
                    float *y, int rows, Trace *trace) {
    Job *j=pool->jobs++;
    j->w=w;
    j->table=NULL;
    j->tile=w->cols==D ? SHORT_TILE : LONG_TILE;
    j->count=rows/j->tile;
    double step=encode(j->in.q,x,sign,w->cols,trace ? trace->rotated : NULL);
    if (!step) return false;
    if (w->bits==BASE_Q2_K) memset(j->in.q+w->cols,0,(w->cols+255)/256*256-w->cols);
    _Alignas(64) double raw[2*M];
    if (!dispatch(pool,j,raw)) return false;
    if (trace) {
        memcpy(trace->raw,raw,rows*sizeof(double));
        memcpy(trace->ticks,j->in.q,w->cols);
        trace->raw+=rows;
        trace->ticks+=w->cols;
        trace->rotated+=w->cols;
        *trace->step++=step;
    }
    if (w->bits==BASE_Q2_K) step*=32.0;
    for (int i=0; i<rows; ++i) y[i]=(float)(raw[i]*step);
    return true;
}

static int head(Pool *pool, float *logits, const float *x, const float *table) {
    Job *j=pool->jobs++;
    j->table=table;
    j->tile=HEAD_TILE;
    j->count=V/HEAD_TILE;
    memcpy(j->in.x,x,sizeof j->in.x);
    if (!dispatch(pool,j,logits)) return -1;
    int best=0;
    for (int i=0; i<V; ++i) {
        if (!isfinite(logits[i])) return -1;
        if (logits[i]>logits[best]) best=i;
    }
    return best;
}

static int decode(Pool *pool, const Model *model, const int *prompt, int prefix, int steps,
                  float *cache, float *logits, int *next, Trace *trace, uint64_t *times) {
    float h[D], x[D], qkv[D+2*KV], both[2*M];
    for (int t=0; t<steps; ++t) {
        uint64_t start=ns(), lin=0;
        int token=t<prefix ? prompt[t] : next[t-1];
        if (token<0 || token>=V) return 0;
        memcpy(h,model->table+token*D,sizeof h);
        for (int l=0; l<LAYERS; ++l) {
            const e8_matrix *w=model->weights+l*PROJS;
            const float *s=model->signs ? model->signs+l*INPUTS : NULL;
            float *keys=cache+l*2*T*KV, *vals=keys+T*KV;
            const float *norm=model->norm+2*l*D;
            rms(x,h,norm);
            uint64_t then=ns();
            if (!project(pool,w+Q,x,s,qkv,D+2*KV,trace)) return 0;
            memcpy(keys+t*KV,qkv+D,KV*sizeof(float));
            memcpy(vals+t*KV,qkv+D+KV,KV*sizeof(float));
            lin+=ns()-then;
            attention(x,qkv,keys,vals,t,model->trig+t*HD);
            then=ns();
            if (!project(pool,w+O,x,s ? s+D : NULL,qkv,D,trace)) return 0;
            lin+=ns()-then;
            for (int i=0; i<D; ++i) h[i]+=qkv[i];
            rms(x,h,norm+D);
            then=ns();
            if (!project(pool,w+GATE,x,s ? s+2*D : NULL,both,2*M,trace)) return 0;
            lin+=ns()-then;
            for (int i=0; i<M; ++i) {
                double a=both[i];
                both[i]=(float)(a/(1.0+exp(-a)))*both[M+i];
            }
            then=ns();
            if (!project(pool,w+DOWN,both,s ? s+3*D : NULL,qkv,D,trace)) return 0;
            lin+=ns()-then;
            for (int i=0; i<D; ++i) h[i]+=qkv[i];
        }
        rms(x,h,model->norm+2*LAYERS*D);
        next[t]=head(pool,logits+t*V,x,model->table);
        if (next[t]<0) return 0;
        times[2*t]=lin;
        times[2*t+1]=ns()-start;
    }
    return 1;
}

// Python validates all matrix shapes, ranks, scales and immutable buffers.
// One team spans the entire sequence including all 121 dispatches per token.
// Setup and teardown are outside per-token timers. The caller is thread 0.
int generate(const Model *model, const int *prompt, int prefix, int steps, int nth,
             float *cache, float *logits, int *next, const Trace *trace, uint64_t *times,
             uint64_t *stats, int fixed) {
    if (steps>T || prefix<1 || prefix>steps || nth<1 || nth>MAX_THREADS) return 0;
    Job *jobs=aligned_alloc(64,steps*JOBS*sizeof(Job));
    Flag *flags=aligned_alloc(64,steps*FLAGS*sizeof(Flag));
    Scratch *scratch=aligned_alloc(64,nth*sizeof(Scratch));
    Pool pool={.jobs=jobs,.flags=flags,.scratch=scratch,.n=nth,.fixed=fixed};
    atomic_init(&pool.active,NULL);
    int ok=0, n=1;
    if (!jobs || !flags || !scratch) goto end;
    memset(jobs,0,steps*JOBS*sizeof(Job));
    memset(flags,0,steps*FLAGS*sizeof(Flag));
    memset(scratch,0,nth*sizeof(Scratch));
    for (int i=0; i<nth; ++i) {
        Worker *p=pool.workers+i;
        p->id=i;
        p->pool=&pool;
        if (i) {
            if (pthread_create(&p->thread,NULL,worker,p)) goto end;
            ++n;
        }
    }
    Trace dst;
    if (trace) dst=*trace;
    ok=decode(&pool,model,prompt,prefix,steps,cache,logits,next,trace ? &dst : NULL,times);
    if (ok && (pool.jobs!=jobs+steps*JOBS || pool.flags!=flags+steps*FLAGS)) ok=0;
end:
    atomic_store_explicit(&pool.active,&stop,memory_order_release);
    for (int i=1; i<n; ++i)
        if (pthread_join(pool.workers[i].thread,NULL)) abort();
    stats[0]=pool.rescues;
    for (int i=0; i<n; ++i) stats[1+i]=pool.workers[i].tiles;
    free(jobs);
    free(flags);
    free(scratch);
    return ok;
}
