#define MATMUL_DIAL_LIBRARY
#include "xor.cpp"
#include <queue>
using Base=array<int,4>;
struct Choice { Base x,dual; };
vector<Choice> group;
void bases(){
    for(int a=1;a<16;a++)for(int b=a+1;b<16;b++)
    for(int c=b+1;c<16;c++)for(int d=c+1;d<16;d++){
        Base u{a,b,c,d},v{};
        for(int i=1;i<16;i++){
            int z=0;
            for(int j=0;j<4;j++)z|=(countBits(u[j]&i)%2)<<j;
            if(countBits(z)==1)v[__builtin_ctz(z)]=i;
        }
        if(*min_element(v.begin(),v.end()))group.push_back({u,v});
    }
    require(group.size()==840);
}
int apply4(const Base& b,int x){
    int v=0;for(int i=0;i<4;i++)v|=(countBits(x&b[i])%2)<<i;
    return v;
}
Forms left4(const Base& b,const Forms& f){
    Forms t;
    for(int x:f){
        int y=0;
        for(int i=0;i<4;i++){
            int r=0;
            for(int j=0;j<4;j++)if(b[i]>>j&1)r^=(x>>(4*j))&15;
            y|=r<<(4*i);
        }
        t.push_back(y);
    }
    return t;
}
Forms right4(const Base& b,const Forms& f){
    int table[16];
    for(int i=0;i<16;i++)table[i]=apply4(b,i);
    Forms t; t.reserve(f.size());
    for(int x:f)t.push_back(table[x&15]|(table[(x>>4)&15]<<4)|
                            (table[(x>>8)&15]<<8)|(table[x>>12]<<12));
    return t;
}
struct Metric {int bound,heur;};
Metric metric(const Forms& t){
    static int seen[65536]={},stamp=0;
    ++stamp;int have[64],size=16,forced=0;
    for(int i=0;i<16;i++){have[i]=1<<i;seen[1<<i]=stamp;}
    for(int x:t)forced+=countBits(x)>1;
    int old=-1;
    while(old!=size){
        old=size;
        for(int x:t)if(seen[x]!=stamp){
            for(int j=0;j<size;j++)if(seen[x^have[j]]==stamp){
                seen[x]=stamp;have[size++]=x;break;
            }
        }
    }
    int left=16+forced-size;
    return {forced+(left>0),forced*10+left*3};
}
using Tag=array<int,4>;
int main(int argc,char**argv){
    require(argc==3);
    SLP seed(argv[1]);verify(seed,seed.maps());
    Triple t=masks(seed.maps());
    for(auto& f:t)require(set<int>(f.begin(),f.end()).size()==47);
    bases();
    static Metric metricTable[3][840][840];
    for(int s=0;s<3;s++)for(int i=0;i<840;i++){
        Forms u=left4(s==2?group[i].dual:group[i].x,t[s]);
        for(int j=0;j<840;j++)
            metricTable[s][i][j]=metric(right4(s==2?group[j].x:group[j].dual,u));
    }
    priority_queue<Tag> shortlist;
    int lower=200,scored=0,baseCost=0;
    for(auto& v:seed.stages)baseCost+=int(v.g.size());
    for(int i=0;i<840;i++)for(int j=0;j<840;j++){
        auto a=metricTable[0][i][j];
        for(int k=0;k<840;k++){
            auto b=metricTable[1][j][k],c=metricTable[2][i][k];
            int bound=a.bound+b.bound+c.bound+31;
            lower=min(lower,bound);
            if(bound>=baseCost)continue;
            scored++;
            Tag x{a.heur+b.heur+c.heur,i,j,k};
            if(shortlist.size()<1200)shortlist.push(x);
            else if(x<shortlist.top()){shortlist.pop();shortlist.push(x);}
        }
    }
    cout<<argv[1]<<" tested_basis_triples="<<840*840*840<<" floor="<<lower
        <<" below_seed_bound="<<scored<<" shortlist="<<shortlist.size()<<endl;
    array<map<pair<int,int>,Stage>,3> cache;
    int best=baseCost;SLP out=seed;
    while(!shortlist.empty()){
        auto [val,i,j,k]=shortlist.top();shortlist.pop();SLP tmp(seed);
        int total=0;
        for(int s=0;s<3;s++){
            int a=s==1?j:i,b=s==0?j:k;
            auto& g=cache[s][{a,b}];
            if(g.taps.empty()){
                auto u=left4(s==2?group[a].dual:group[a].x,t[s]);
                auto f=right4(s==2?group[b].x:group[b].dual,u);
                Pool p(16,f);
                g=p.greedy(f);
                if(s==2)g=reverseGraph(g,16);
            }
            tmp.stages[s]=g;
            total+=int(g.g.size());
        }
        if(total<best){
            verify(tmp,tmp.maps());best=total;out=tmp;
            cout<<"better="<<best<<" at "<<i<<","<<j<<","<<k<<endl;
        }
    }
    verify(out,out.maps());out.write(argv[2]);
    cout<<"result="<<best<<endl;
}
