#include <cuda_runtime.h>
#include <stdint.h>
using I=int64_t;
struct Table {I key[32],value[32];float score[32];};
struct Event {I x,chain,y,priority,gate;};
struct Word {I text,start,end;};
static_assert(sizeof(Table)==640 && sizeof(Event)==40,"packing");
constexpr I MASK=(1LL<<56)-1;
__global__ void extract(const float *tags,const float *logits,const Word *words,const I *extent,Event *events,int n,double a,double d){
    int b=blockDim.x*blockIdx.x+threadIdx.x;
    if(b>=n)return;
    tags+=b*144; words+=b*24; logits+=3*b;
    int gate=(double(logits[0])-fmax(double(logits[1]),double(logits[2]))>=a)?0:((double(logits[2])-logits[1]>=d)?2:1);
    events[b]={0,0,0,0,gate};
    int ne=0,nr=0,idx[2]={},left=0,pen=0;I code=0;float lo=1e20f;
    for(int i=0;i<24 && words[i].end;i++){
        const float *z=tags+6*i;
        int win=0;float second=-1e30f;
        for(int j=1;j<6;j++){
            if(z[j]>z[win]){second=z[win];win=j;}
            else second=fmaxf(second,z[j]);
        }
        if(!win)continue;
        if(win<3){
            if(!words[i].text || ne==2)return;
            idx[ne++]=i;
        }else{
            if(nr==4)return;
            code=(code<<2)+(win-2);nr++;
        }
        lo=fminf(lo,z[win]-second);
        int l=words[i].start,r=words[i].end;
        if(left)pen+=max(0,l-left-24);
        left=r;pen+=6*max(0,4-(r-l));
    }
    if(!nr || !ne || (ne==2 && nr!=1))return;
    if(ne==1 && !(tags[6*idx[0]+1]>=tags[6*idx[0]+2]))return;
    int x=idx[0],y=idx[1];
    if(ne==2 && tags[x*6+1]-tags[x*6+2]<tags[y*6+1]-tags[y*6+2]){x=idx[1];y=idx[0];}
    pen+=max(0,int(extent[b]-words[0].start)-48);
    events[b]={words[x].text,code,ne==2?words[y].text:0,ne==2?I(__float_as_uint(lo-.5f*pen)):0,gate};
}
__device__ int findkey(Table &t,I key){
    for(int j=0;j<32;j++)if(t.key[j]==key)return j;
    return -1;
}
__device__ int step(Table &t,Event e,int policy,I &read){
    if(e.x==0)return -3;
    if(e.y==0){
        I x=e.x;
        for(I c=e.chain;c;c>>=2){
            int j=findkey(t,x|((c&3)<<56));
            if(j<0)return -2;
            x=t.value[j]&MASK;
        }
        read=x;return -2;
    }
    I key=e.x|(e.chain<<56);
    int j=findkey(t,key);
    if(policy==2 && e.gate==1)return -4;
    bool del=policy==2 && e.gate==2;
    if(del && j<0)return -5;
    float s=policy?__uint_as_float((unsigned int)e.priority):0.f;
    if(j>=0 && !policy){t.value[j]=(t.value[j]&~MASK)|e.y;return j;}
    int count=0,empty=-1,least=0;
    for(int i=0;i<32;i++){
        if(!t.key[i]){if(empty<0)empty=i;continue;}
        ++count;
        if(t.score[i]<t.score[least] || (t.score[i]==t.score[least] && (t.value[i]>>56)<(t.value[least]>>56)))least=i;
    }
    if(j<0 && empty<0 && s<t.score[least])return -1;
    if(j<0)j=empty>=0?empty:least;
    if(t.key[j]){
        I rank=t.value[j]>>56;
        for(int i=0;i<32;i++)if((t.value[i]>>56)>rank)t.value[i]-=1LL<<56;
        count--;
    }
    if(del){t.key[j]=0;t.value[j]=0;t.score[j]=0;return -6-j;}
    t.key[j]=key;t.value[j]=e.y|(I(count)<<56);t.score[j]=s;
    return j;
}
__global__ void scan(Table *tables,const Event *events,I *actions,int b,int n,int policy){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=b)return;
    Table &t=tables[i];
    for(int j=i*n;j<(i+1)*n;j++){
        I read=0;
        int slot=step(t,events[j],policy,read);
        actions[j*2]=slot;actions[j*2+1]=read;
    }
}
extern "C" void classify(float *z,float *p,Word *w,I *extent,Event *e,int n,double a,double d,cudaStream_t stream){
    extract<<<(n+127)/128,128,0,stream>>>(z,p,w,extent,e,n,a,d);
}
extern "C" void apply_events(Table *t,Event *e,I *act,int b,int n,int policy,cudaStream_t stream){
    scan<<<(b+31)/32,32,0,stream>>>(t,e,act,b,n,policy);
}
