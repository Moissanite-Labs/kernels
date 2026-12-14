// Replay the old decoder on real, method-specific activations. Build with
// decode.c's flags. Its static project() calls the the packed kernel entry points.
#include "../e8-unrotated-baseline/decode.c"

void profile_rows(const e8_book *, const e8_matrix *, const int8_t *,
                  double *, int, size_t, size_t);

enum { NM = LAYERS*PROJS, NT = 8 };
enum { OLD1, OLD8, ALIGNED, SHARE, TRACE, EMPTY, BARRIER, BULK };
enum { DISPATCH, SKEW, WORK, OFFCPU, JOIN, FIELDS };
typedef struct {
    _Alignas(64) uint64_t enter, leave, cpu;
} Stamp;

static _Alignas(64) float x[NM][M], reference[NM][M];
static _Alignas(64) int8_t q8[NM][M];
static _Alignas(64) double raw[NM][M+8];
static double step[NM];
static int bias[NM];

static int capture(const e8_matrix *w, int i, const float *input) {
    int k=w[i].cols;
    memcpy(x[i],input,k*sizeof(float));
    if (!project(w+i,x[i],reference[i],1,NULL)) return 0;
    double peak=0;
    for (int j=0; j<k; ++j) peak=fmax(peak,fabs(x[i][j]));
    step[i]=peak ? peak/127.0 : 1.0;
    bias[i]=0;
    for (int j=0; j<k; ++j) {
        q8[i][j]=(int8_t)nearbyint(x[i][j]/step[i]);
        bias[i]+=8*q8[i][j];
    }
    if (w[i].bits==BASE_Q2_K) step[i]*=32.0;
    return 1;
}

// Only the first test token is needed. At t=0, RoPE is identity.
int profile_capture(const e8_matrix *w, const float *embedding, const float *norm) {
    float h[D], input[M], trig[HD]={0};
    for (int j=0; j<HD/2; ++j) trig[j]=1;
    memcpy(h,embedding,sizeof h);
    for (int i=0; i<NM; i+=PROJS,norm+=2*D) {
        rms(input,h,norm);
        for (int z=Q; z<=VAL; ++z) if (!capture(w,i+z,input)) return 0;
        attention(input,reference[i+Q],reference[i+K],reference[i+VAL],0,trig);
        if (!capture(w,i+O,input)) return 0;
        for (int j=0; j<D; ++j) h[j]+=reference[i+O][j];
        rms(input,h,norm+D);
        for (int z=GATE; z<=UP; ++z) if (!capture(w,i+z,input)) return 0;
        for (int j=0; j<M; ++j) {
            double a=reference[i+GATE][j];
            input[j]=(float)(a/(1.0+exp(-a)))*reference[i+UP][j];
        }
        if (!capture(w,i+DOWN,input)) return 0;
        for (int j=0; j<D; ++j) h[j]+=reference[i+DOWN][j];
    }
    return 1;
}

static uint64_t cpu_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return (uint64_t)t.tv_sec*1000000000u + t.tv_nsec;
}

static void tile(const e8_matrix *w, int i, int id, int shift) {
    int start=w->rows*id/NT, end=w->rows*(id+1)/NT;
    double *out=raw[i]+shift;
    if (w->bits>=12) {
        profile_rows(&book,w,q8[i],out,bias[i],start,end);
    } else {
        size_t stride=base_stride(w->bits,w->cols);
        base_gemv(w->bits,w->cols,end-start,w->data+stride*start,q8[i],out+start);
    }
}

static void trace_team(const e8_matrix *w,int i,uint64_t *terms) {
    Stamp ts[NT];
    uint64_t t0=ns();
    #pragma omp parallel num_threads(NT)
    {
        int id=omp_get_thread_num();
        uint64_t start=ns(), c=cpu_ns();
        tile(w,i,id,0);
        ts[id].cpu=cpu_ns()-c;
        ts[id].leave=ns();
        ts[id].enter=start;
    }
    uint64_t t1=ns(), first=ts[0].enter;
    int last=0;
    for (int j=1; j<NT; ++j) {
        if (ts[j].enter<first) first=ts[j].enter;
        if (ts[j].leave>ts[last].leave) last=j;
    }
    Stamp s=ts[last];
    uint64_t duration=s.leave-s.enter;
    terms[DISPATCH]=first-t0;
    terms[SKEW]=s.enter-first;
    // Different clocks. Clamp tiny negative residuals to zero.
    terms[WORK]=s.cpu>duration ? duration : s.cpu;
    terms[OFFCPU]=duration-terms[WORK];
    terms[JOIN]=t1-s.leave;
}

int profile_run(const e8_matrix *w,int mode,int verify,uint64_t *elapsed,uint64_t *terms) {
    static _Alignas(64) float y[NM][M];
    int shift=(mode==SHARE), threads=0;
    #pragma omp parallel num_threads(NT)
    {
        #pragma omp single
        threads=omp_get_num_threads();
    }
    if (threads!=NT) return 0;
    uint64_t start=ns();
    if (mode==BARRIER || mode==BULK) {
        #pragma omp parallel num_threads(NT)
        {
            int id=omp_get_thread_num();
            for (int i=0; i<NM; ++i) {
                tile(w+i,i,id,0);
                if (mode==BARRIER) {
                    #pragma omp barrier
                }
            }
        }
    } else {
        for (int i=0; i<NM; ++i) {
            if (mode==OLD1 || mode==OLD8) {
                if (!project(w+i,x[i],y[i],mode==OLD1 ? 1 : NT,NULL)) return 0;
            } else if (mode==TRACE) {
                trace_team(w+i,i,terms+i*FIELDS);
            } else if (mode==EMPTY) {
                #pragma omp parallel num_threads(NT)
                {
                    __asm__ volatile ("" ::: "memory");
                }
            } else {
                #pragma omp parallel num_threads(NT)
                {
                    tile(w+i,i,omp_get_thread_num(),shift);
                }
            }
        }
    }
    *elapsed=ns()-start;
    if (verify && mode!=EMPTY) {
        for (int i=0; i<NM; ++i) {
            if (mode!=OLD1 && mode!=OLD8)
                for (size_t j=0; j<w[i].rows; ++j)
                    y[i][j]=(float)(raw[i][j+shift]*step[i]);
            // Ignore signed zero in the t=0 RoPE reference.
            for (size_t j=0; j<w[i].rows; ++j)
                if (y[i][j]!=reference[i][j]) return 0;
        }
    }
    return 1;
}
