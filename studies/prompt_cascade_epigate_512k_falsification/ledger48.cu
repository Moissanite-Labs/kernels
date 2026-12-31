#include <cuda_runtime.h>
#include <stdint.h>
using I=int64_t;
struct Table {I key[32],value[32];float score[32];};
struct Event {I x,chain,y,priority,gate;};
static_assert(sizeof(Table)==640 && sizeof(Event)==40,"packing");
constexpr I MASK=(1LL<<56)-1;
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
extern "C" void apply_events(Table *t,Event *e,I *act,int b,int n,int policy,cudaStream_t stream){
    scan<<<(b+31)/32,32,0,stream>>>(t,e,act,b,n,policy);
}
