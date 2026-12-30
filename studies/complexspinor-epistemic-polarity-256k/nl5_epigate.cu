// One block per sequence, one thread per hidden coordinate. All persistent
// state is owned by that block. No shared atomics, host decisions, or scratch
// allocations. BF16 reads use the exact FP32 high-half representation.
#include <cuda_runtime.h>
using I = long long;
constexpr int W=24, D=256;
enum {Words=0, Len=24, Start=48, Ptr=72, Pending=73, Count=74, InWord=75, Clock=76, Keys=77};
enum {Project=0, Local=6144, LocalB=10944, Refine=10984, RefineB=18984,
      Pointer=19024, PointerB=19264, Event=19270, EventB=19558,
      Action=19590, ActionB=19686};
__device__ float silu(float x) {return x/(1.f+expf(-x));}
__device__ float sum_warp(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1) x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
template<int N>
__device__ float dot(const float* x, const float* w, int lane) {
    float acc=0;
    #pragma unroll
    for(int i=0;i<N;i+=32)
        if(i+lane<N) acc=fmaf(x[i+lane],w[i+lane],acc);
    return sum_warp(acc);
}
__device__ int best(const float *a,int n) {
    int k=0;
    for(int j=1;j<n;++j) if(a[j]>a[k]) k=j;
    return k;
}
struct Shared {
    float z[28*24], local[28*40], refined[24*40], logits[24*6];
    float features[26], event[64], act[3];
    int first,n,ns,no,nr,rels[24],invalid;
    I src,dst;
    float epi[640],hidden[24],logit; int native;
    float margin; int written, eligible; float span, scores[5];
};
// The order of relation tags in the sentence is reversed at read time.
__device__ void classify(Shared& s,I* m,int ch,int mode) {
    int tags[24],a=-1,b=-1,ne=0;
    for(int i=0;i<s.n;++i) {
        int k=tags[i]=best(s.logits+i*6,6);
        if(k==1||k==2) {if(!ne) a=i; else b=i; ++ne;}
    }
    if(ne==2) {
        float u=s.logits[a*6+1]-s.logits[a*6+2];
        float v=s.logits[b*6+1]-s.logits[b*6+2];
        tags[a]=u>v?1:u<v?2:0;
        tags[b]=v>u?1:v<u?2:0;
    }
    s.invalid=s.nr=0;
    for(int j=0;j<5;++j) s.features[j]=0;
    for(int i=0;i<s.n;++i) {
        int k=tags[i],slot=(s.first+i)%24;
        if(k) ++s.features[k-1];
        if(k==1||k==2) {
            if(m[Len+slot]>7) s.invalid=1;
            if(k==1) s.src=m[Words+slot]; else s.dst=m[Words+slot];
        }
        if(k>=3) s.rels[s.nr++]=k-3;
    }
    s.ns=(int)s.features[0]; s.no=(int)s.features[1];
    s.features[5]=ch==46; s.features[6]=ch==33;
    s.features[7]=ch==63; s.features[8]=ch==10;
    s.eligible=(!s.invalid && s.ns==1 && ((s.no==1 && s.nr==1)||(!s.no && s.nr>=1 && s.nr<=4)));
    if(!mode || !s.eligible) return;
    // Each pointer is a distribution for one pooled word, shared by its bytes.
    float *f=s.features, lo=1e20f, tot=0.f, sq=0.f;
    int count=0,amb=0,tagged=0,left=-1,right=-1,gap[2]={0,0};
    int begin=m[Start+s.first%24],end=m[Clock],extent=end-begin;
    for(int j=9;j<15;j++) f[j]=0;
    for(int i=0;i<s.n;i++) if(tags[i]) {
        int w=(s.first+i)%24, len=m[Len+w], a=m[Start+w], r=min(tags[i]-1,2);
        const float *z=s.logits+i*6;
        int win=best(z,6);
        float runner=-1e30f;
        for(int j=0;j<6;j++) if(j!=win) runner=fmaxf(runner,z[j]);
        float u=z[win]-runner;
        f[9+r]+=u; f[12+r]+=len;
        lo=fminf(lo,u);
        tot=__fadd_rn(tot,__fmul_rn(len,u));
        sq=__fadd_rn(sq,__fmul_rn(len,__fmul_rn(u,u)));
        count+=len; if(u<1.f) amb+=len;
        if(!tagged) left=a;
        else if(tagged<=2) gap[tagged-1]=a-right;
        right=a+len; ++tagged;
    }
    float avg=tot/count, sd=sqrtf(fmaxf(0.f,sq/count-__fmul_rn(avg,avg)));
    float equal=((f[9]+f[10])+f[11])/3.f;
    int sh=0;
    for(int i=0;i<3;i++) sh+=max(0,4-int(f[12+i]));
    float penalty=.5f*(max(0,extent-48)+max(0,gap[0]-24)+max(0,gap[1]-24))+3.f*sh;
    if(mode==7){s.scores[0]=lo;s.scores[1]=avg;s.scores[2]=equal;s.scores[3]=avg-sd;s.scores[4]=lo-penalty;}
    s.span=mode==1?lo:mode==2?avg:mode==3?equal:mode==4?avg-sd:lo-penalty;
    f[9]/=10.f; f[10]/=10.f; f[11]/=(10.f*s.nr);
    for(int i=12;i<15;i++) f[i]/=8.f;
    f[15]=lo/10.f; f[16]=avg/10.f; f[17]=sd/10.f;
    f[18]=extent/96.f; f[19]=float(extent-count)/extent;
    f[20]=gap[0]/32.f; f[21]=gap[1]/32.f; f[22]=s.n/24.f;
    f[23]=(left-begin)/32.f; f[24]=(end-1-right)/32.f; f[25]=float(amb)/count;
}
// Destinations occupy at most seven bytes. The spare high byte stores
// last-write timestamp rank (0 oldest, <=127 newest). Refresh on hits,
// with no clock truncation or wraparound and no separate time allocation.
constexpr I mask=(1LL<<56)-1;
__device__ int put(I* m, float* priority, int cap, I key, I dst, float score, bool keep_max=false) {
    I *keys=m+Keys, *values=keys+cap;
    int idx=-1;
    for(int i=0;i<cap;i++) if(keys[i]==key) {idx=i;break;}
    if(!priority) {
        if(idx<0) {idx=m[Ptr]; m[Ptr]=(idx+1)%cap;}
        keys[idx]=key; values[idx]=dst;
        return idx;
    }
    int n=m[Ptr];
    if(idx>=0 && keep_max) score=fmaxf(score,priority[idx]);
    if(idx<0 && n<cap) {
        idx=n; m[Ptr]=++n;
    } else {
        if(idx<0) {
            idx=0;
            for(int j=1;j<cap;++j) {
                if(priority[j]<priority[idx] ||
                   (priority[j]==priority[idx] && (values[j]>>56)<(values[idx]>>56))) idx=j;
            }
            // A new event is strictly newer, including on an exact FP32 tie.
            if(score<priority[idx]) return -1;
        }
        I old=values[idx]>>56;
        for(int j=0;j<n;++j) if((values[j]>>56)>old) values[j]-=1LL<<56;
    }
    keys[idx]=key;
    values[idx]=dst|(I(n-1)<<56);
    priority[idx]=score;
    return idx;
}
__device__ int commit(Shared& s,I* m,int limit,float* priority,int cap,float delta,int mode) {
    if(s.invalid||s.ns!=1) return 0;
    s.margin=s.act[1]-fmaxf(s.act[0],s.act[2]);
    s.written=-2;
    int op=best(s.act,3);
    if((mode>=1 && mode<=5)||mode>=8) s.margin=s.span;
    s.native=(op==1 && s.no==1 && s.nr==1)?1:(op==2 && !s.no && s.nr>=1 && s.nr<=limit)?2:0;
    if(mode>=8 && s.native==1 && s.logit<delta) return 0;
    if(mode==6 && s.no==1) op=1;
    if(op==1 && s.no==1 && s.nr==1) {
        I key=s.src*4+s.rels[0];
        if(mode && mode<=6 && s.margin<delta) return 0;
        s.written=put(m,priority,cap,key,s.dst,s.margin);
        return 1;
    }
    if(op==2 && !s.no && s.nr>=1 && s.nr<=limit) {
        I node=s.src;
        for(int j=s.nr-1;j>=0 && node;--j) {
            I key=node*4+s.rels[j];
            node=0;
            for(int i=0;i<cap;++i) if(m[Keys+i]==key) node=m[Keys+cap+i]&mask;
        }
        if(node) m[Pending]=node;
        return 2;
    }
    return 0;
}
__device__ int router(Shared& s, I* m,const float* pools,const float* p,int ch,int limit,float* priority,int cap,float delta,int mode) {
    int d=threadIdx.x,warp=d/32,lane=d%32;
    // Two real zero-context words on each side of each layer.
    if(d<48) s.z[d]=s.z[(s.n+2)*24+d]=0;
    if(d<80) s.local[d]=s.local[(s.n+2)*40+d]=0;
    for(int k=warp;k<s.n*24;k+=8) {
        const float* word=pools+((s.first+k/24)%24)*D;
        float y=dot<256>(word,p+Project+k%24*D,lane);
        if(!lane) s.z[48+k]=y;
    }
    __syncthreads();
    for(int i=warp;i<s.n;i+=8) {
        float* z=s.z+48+i*24;
        float v=lane<24?z[lane]:0;
        float sum=sum_warp(v*v);
        float norm=fmaxf(sqrtf(__shfl_sync(0xffffffff,sum,0)),1e-12f);
        if(lane<24) z[lane]=v/norm;
    }
    __syncthreads();
    for(int k=warp;k<s.n*40;k+=8) {
        int i=k/40,j=k%40;
        float y=dot<120>(s.z+i*24,p+Local+j*120,lane);
        // Match the zero-vector mask even for an exactly zero projection.
        bool live=__any_sync(0xffffffff,lane<24 && s.z[(i+2)*24+lane]!=0.f);
        if(!lane) s.local[80+k]=live?silu(y+p[LocalB+j]):0;
    }
    __syncthreads();
    for(int k=warp;k<s.n*40;k+=8) {
        int i=k/40,j=k%40;
        const float* h=s.local+i*40;
        float y=0;
        #pragma unroll
        for(int q=0;q<200;q+=32) {
            int u=q+lane;
            if(u<200) y=fmaf(h[u]-h[80+u%40],p[Refine+j*200+u],y);
        }
        y=sum_warp(y);
        if(!lane) s.refined[k]=h[80+j]+silu(y+p[RefineB+j]);
    }
    __syncthreads();
    for(int k=warp;k<s.n*6;k+=8) {
        float y=dot<40>(s.refined+k/6*40,p+Pointer+k%6*40,lane);
        if(!lane) s.logits[k]=y+p[PointerB+k%6];
    }
    __syncthreads();
    if(!d) classify(s,m,ch,mode);
    __syncthreads();
    if(!s.eligible) return 0;
    // The native detector and its 96-byte window are unchanged. The two
    // byte reductions cover the whole clause, even for truncated words.
    if(mode>=8 && s.no==1) {
        if(d<64) {
            const int n=d<24?24:40, j=d<24?d:d-24;
            const float* u=d<24?s.z+48:s.refined;
            float total=0,hi=-1.e30f;
            for(int i=0;i<s.n;i++) {
                float v=u[i*n+j];
                total+=v;hi=fmaxf(hi,v);
            }
            int base=d<24?512:560;
            s.epi[base+j]=total/s.n;
            s.epi[base+n+j]=hi;
        }
        __syncthreads();
        const float* w=p+19689;
        if(mode==8) {
            if(warp==0) {
                float v=dot<640>(s.epi,w,lane);
                if(!lane) s.logit=v+w[640];
            }
        } else {
            for(int i=warp;i<24;i+=8) {
                float v=dot<640>(s.epi,w+i*640,lane);
                if(!lane) s.hidden[i]=silu(v+w[15360+i]);
            }
            __syncthreads();
            if(!warp) {
                float v=dot<24>(s.hidden,w+15384,lane);
                if(!lane) s.logit=v+w[15408];
            }
        }
    }
    if(mode==6) {
        if(d<64) {
            float y=p[Event+26*64+d];
            for(int i=0;i<26;i++) y=fmaf(s.features[i],p[Event+26*d+i],y);
            s.event[d]=silu(y);
        }
        __syncthreads();
        if(warp<3) {
            float y=dot<64>(s.event,p+Event+27*64+warp*64,lane);
            if(!lane) s.act[warp]=y+p[Event+30*64+warp];
        }
        __syncthreads();
        return !d?commit(s,m,limit,priority,cap,delta,mode):0;
    }
    __syncthreads();
    if(d<32) {
        float y=p[EventB+d];
        for(int i=0;i<9;++i) y=fmaf(s.features[i],p[Event+d*9+i],y);
        s.event[d]=silu(y);
    }
    __syncthreads();
    if(warp<3) {
        float y=dot<32>(s.event,p+Action+warp*32,lane);
        if(!lane) s.act[warp]=y+p[ActionB+warp];
    }
    __syncthreads();
    return !d?commit(s,m,limit,priority,cap,delta,mode):0;
}
template<bool STREAM>
__global__ void nl5_step(const I* ids,int stride,const float* h,const void* scores,
                        int bf16,const float* params,float* state,I* meta,
                        float* out,I* copy,I* action,int limit,int width,unsigned char* tape,I* operands,float* pri,int cap,float delta,int mode) {
    __shared__ Shared s;
    __shared__ int slot,letter,byte;
    int b=blockIdx.x,d=threadIdx.x,k=b*D+d;
    float* hist=state+b*(7+W+(mode>=8?2:0))*D;
    float* pools=hist+7*D;
    I* m=meta+b*(Keys+2*cap+(mode>=8));
    float* priority=pri?pri+b*cap:nullptr;
    float total=0, high=-1.e30f;
    I count=0;
    if(mode>=8) {
        total=hist[31*D+d]; high=hist[32*D+d]; count=m[Keys+2*cap];
    }
    for(int pos=0;pos<(STREAM?width:1);++pos) {
    int index=b*width+pos;
    int ch=ids[b*stride+pos];
    bool term=ch==46||ch==33||ch==63||ch==10;
    bool alpha=(ch|32)>=97 && (ch|32)<=122;
    I t=m[Clock];
    // Circular history always excludes the current byte until the mean is read.
    float x=h[STREAM?index*D+d:k],sum=0;
    int oldest=t%7;
    #pragma unroll
    for(int j=0;j<7;++j) sum+=hist[((oldest+j)%7)*D+d];
    hist[oldest*D+d]=x;
    __syncthreads();
    if(!d) {
        m[Clock]=t+1;
        int n=m[Count];
        letter=8;
        if(alpha) {
            if(!m[InWord]) {
                slot=n%W; m[Count]=++n;
                m[Words+slot]=0; m[Len+slot]=0; m[Start+slot]=t;
            } else if(n) slot=(n-1)%W;
            if(n) {
                letter=m[Len+slot];
                if(letter<7) m[Words+slot]|=I(ch)<<(8*letter);
                if(letter<8) m[Len+slot]=letter+1;
            }
        }
        m[InWord]=alpha;
        if(term) {
            int first=n>W?n-W:0;
            while(first<n && t-m[Start+first%W]>=96) ++first;
            s.first=first; s.n=n-first;
            m[Count]=0;
        }
    }
    __syncthreads();
    if(mode>=8) {
        float y=x-(sum+x)*.125f;
        total+=y;high=count?fmaxf(high,y):y;++count;
        if(term) {
            s.epi[d]=total/count; s.epi[256+d]=high;
            count=0; total=0; high=-1.e30f;
        }
    }
    if(letter<7) {
        float z=x-(sum+x)*.125f;
        float* dst=pools+slot*D+d;
        *dst=letter?*dst+z:3.f*z;
    }
    int op=0;
    if(term && s.n) op=router(s,m,pools,params,ch,limit,priority,cap,delta,mode);
    if(!d) {
        I v=m[Pending];
        byte=v&255;
        m[Pending]=v>>8;
        if constexpr(STREAM) {
            tape[3*index]=byte;
            tape[3*index+1]=op;
            int valid=term && s.n && s.eligible;
            tape[3*index+2]=valid?(mode>=8?1+2*s.native:1):0;
            if(valid && operands) {
                I* row=operands+index*(mode==7?21:mode>=8?6:5);
                row[0]=s.src; row[1]=s.no?s.dst:0;
                I rel=0;
                for(int i=0;i<s.nr;++i) rel=4*rel+1+s.rels[i];
                row[2]=rel; row[3]=__float_as_int(s.margin); row[4]=s.written;
                if(mode>=8) row[5]=s.no?__float_as_int(s.logit):0;
                if(mode==7) {
                    float *z=(float*)(row+5);
                    for(int k=0;k<26;k++) z[k]=s.features[k];
                    for(int k=0;k<5;k++) z[26+k]=s.scores[k]; z[31]=0.f;
                }
            }
        } else {
            copy[b]=byte;
            action[b]=op;
        }
    }
    __syncthreads();
    if constexpr(!STREAM) {
    float base=bf16?__uint_as_float(unsigned(((const unsigned short*)scores)[k])<<16)
                   :((const float*)scores)[k];
    out[k]=byte?(d==byte?32.f:0.f):base;
    }
    }
    if(mode>=8) {
        hist[31*D+d]=total; hist[32*D+d]=high;
        if(!d) m[Keys+2*cap]=count;
    }
}

extern "C" int launch(void* stream,int b,const I* x,int stride,const float* h,
                      const void* scores,int bf16,const float* p,float* state,I* meta,
                      float* out,I* copy,I* action,int limit,float* pri,int cap,float delta,int mode) {
    nl5_step<false><<<b,256,0,(cudaStream_t)stream>>>(x,stride,h,scores,bf16,p,state,meta,out,copy,action,limit,1,nullptr,nullptr,pri,cap,delta,mode);
    return (int)cudaGetLastError();
}


// Sequential within a sequence. The same device transition as cached serving.
// The clock and both state buffers survive each slab boundary.
extern "C" int scan(void* stream,int b,int width,const I* x,const float* h,
                    const float* p,float* state,I* meta,unsigned char* tape,I* operands,float* pri,int cap,float delta,int mode) {
    nl5_step<true><<<b,256,0,(cudaStream_t)stream>>>(x,width,h,nullptr,0,p,state,meta,
                     nullptr,nullptr,nullptr,4,width,tape,operands,pri,cap,delta,mode);
    return (int)cudaGetLastError();
}

// Direct intervention on the same put function. Never used by inference.
__global__ void intervention(I* m,float* pri,int cap,const I* triples,int n,I* history,int keep) {
    for(int i=0;i<n;i++){
        I slot=put(m,pri,cap,triples[i*3],triples[i*3+1],__int_as_float((int)triples[i*3+2]),keep);
        history[i]=slot;
    }
}
extern "C" int force(void* stream,I* meta,float* pri,int cap,const I* rows,int n,I* history,int keep) {
    intervention<<<1,1,0,(cudaStream_t)stream>>>(meta,pri,cap,rows,n,history,keep);
    return (int)cudaGetLastError();
}
