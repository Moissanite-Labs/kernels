#include "core.hpp"
using namespace mm;
namespace {
mt19937 rng(44017);
using Forms=vector<int>;
using Triple=array<Forms,3>;
int mask(const V& x){int a=0; for(int i=int(x.size())-1;i>=0;i--)a=a*2+(x[i]&1);return a;}
int countBits(int x){return __builtin_popcount(unsigned(x));}
Triple masks(const Factors& t){
    Triple a;
    for(int h=0;h<3;h++)for(auto& v:t[h])a[h].push_back(mask(v));
    return a;
}
// Only distinct nonunit targets cost a forced gate. Other gates are helpers.
// Begin with free unit vectors, close under every available target, then branch.
struct Pool{
    int n;
    V have,need,loc;
    Stage plan;
    Pool(int bits,const Forms& targets):n(bits),loc(1<<bits){
        for(int i=0;i<n;i++){loc[1<<i]=i+1;have.push_back(1<<i);}
        for(int x:targets)if(!loc[x]&&find(need.begin(),need.end(),x)==need.end())need.push_back(x);
    }
    void add(int a,int b){
        int c=a^b;
        loc[c]=plan.add(n,loc[a],loc[b]);
        have.push_back(c);
    }
    void undo(size_t sz){
        while(have.size()>sz){loc[have.back()]=0;have.pop_back();plan.g.pop_back();}
    }
    int close(){
        int old=-1;
        while(old!=int(have.size())){
            old=int(have.size());
            for(int x:need)if(!loc[x]){
                for(size_t j=0;j<have.size();j++){
                    int a=have[j];
                    if(loc[x^a]){add(a,x^a);break;}
                }
            }
        }
        int left=0;
        for(int x:need)left+=(!loc[x]);
        return left;
    }
    bool dfs(int budget,long long& nodes){
        nodes++;
        if(!close())return true;
        if(!budget)return false;
        size_t size=have.size();
        for(size_t i=1;i<size;i++)for(size_t j=0;j<i;j++){
            int a=have[i],b=have[j];if(loc[a^b])continue;
            add(a,b);
            if(dfs(budget-1,nodes))return true;
            undo(size);
        }
        return false;
    }
    Stage extract(const Forms& t){
        for(int x:t){require(loc[x]);plan.taps.push_back(loc[x]);}
        return plan;
    }
    // Prefer triggers that free the longest cascades of requested sums.
    // If all cascades are empty, minimise the weight of a residual target.
    Stage greedy(const Forms& t){
        while(close()){
            int best=-1000000,ways=0,l=0,r=0;
            size_t sz=have.size();
            for(size_t i=1;i<sz;i++)for(size_t j=0;j<i;j++){
                int a=have[i],b=have[j],c=a^b;if(loc[c])continue;
                bool hits=false;int score=0,minD=20;
                for(int x:need)if(!loc[x]){
                    hits|=bool(loc[x^c]);
                    int d=countBits(x^c);
                    minD=min(d,minD);
                    score+=max(0,countBits(x)-d);
                }
                if(hits){
                    add(a,b);int rem=close();
                    score+=50000-1000*rem;
                    undo(sz);
                }else score-=1000*minD;
                if(score>best){best=score;ways=1;l=a;r=b;}
                else if(score==best&&rng()%++ways==0){l=a;r=b;}
            }
            require(l&&r&&have.size()<250);add(l,r);
        }
        return extract(t);
    }
};
// Cheap lower bound: one helper if any target is still missing after closure.
int floorCost(const Forms& t,int n){
    Pool p(n,t);return int(p.need.size())+(p.close()!=0);
}
void flip(Triple& t,int h,int i,int j){
    t[(h+1)%3][i]^=t[(h+1)%3][j];
    t[(h+2)%3][j]^=t[(h+2)%3][i];
}
bool randomFlip(Triple& t){
    int count=0,H=-1,I=0,J=0;
    for(int h=0;h<3;h++)for(int i=0;i<int(t[h].size());i++)for(int j=0;j<i;j++)
        if(t[h][i]==t[h][j]&&rng()%++count==0){H=h;I=i;J=j;}
    if(!count)return false;
    if(rng()%2)swap(I,J);
    flip(t,H,I,J);
    return true;
}
// A' = P A Q^-1, B' = Q B R^-1, C = P^-1 C' R.
// Row addition a+=b on a matrix is column addition b+=a on its dual.
void transvection(Triple& t,const Shape& h){
    int axis=rng()%3,w=axis==0?h.m:axis==1?h.k:h.n;
    int a=rng()%w,b=(a+1+rng()%(w-1))%w;
    auto rows=[&](int v,int n,int dst,int src){
        for(int& x:t[v])x^=((x>>(src*n))&((1<<n)-1))<<(dst*n);
    };
    auto cols=[&](int v,int m,int n,int dst,int src){
        for(int& x:t[v])for(int i=0;i<m;i++)x^=((x>>(i*n+src))&1)<<(i*n+dst);
    };
    if(axis==0){rows(0,h.k,b,a);rows(2,h.n,a,b);}
    if(axis==1){cols(0,h.m,h.k,a,b);rows(1,h.n,b,a);}
    if(axis==2){cols(1,h.k,h.n,a,b);cols(2,h.m,h.n,b,a);}
}
int score(const Triple& t,const V& dims){
    int s=0;
    for(int h=0;h<3;h++){
        Pool p(dims[h],t[h]);
        int left=p.close();
        s+=1000*int(p.need.size())+200*left;
        for(int x:t[h])s+=countBits(x);
    }
    return s;
}
[[maybe_unused]] void hunt(const string& name,const Shape& base,const Factors& t,int rounds,string dir){
    Shape h=base;h.p=2;Triple start=masks(t),cur=start,record=start;
    V dims{h.a(),h.b(),h.c()};
    int cost=score(cur,dims),low=cost,best=10000,flips=0,tiny=0;
    auto test=[&](const Triple& u){
        SLP z(h);
        for(int v=0;v<3;v++){
            Pool p(dims[v],u[v]);Stage g=p.greedy(u[v]);
            z.stages[v]=v==2?reverseGraph(g,h.c()):g;
        }
        int c=0;
        for(auto& g:z.stages)c+=int(g.g.size());
        if(c<best){
            verify(z,z.maps());best=c;
            z.write(dir+"/"+name+".slp");
            cerr<<name<<" "<<c<<"\n";
        }
    };
    test(start);
    for(int i=1;i<=rounds;i++){
        if(i%500==0){cur=(rng()%3?record:start);cost=score(cur,dims);}
        Triple next=cur;
        if((h.s||rng()%2)&&randomFlip(next))flips++;
        else if(!h.s)transvection(next,h);else continue;
        int sc=score(next,dims);
        if(sc<=cost||sc-cost<int(rng()%(1+((500-i%500)*3)))){cur=next;cost=sc;}
        if(sc<low){low=sc;record=next;if(name!="f333")test(record);}
        if(name=="f333"){
            int bound=h.r-h.c();
            for(int v=0;v<3;v++)bound+=floorCost(next[v],dims[v]);
            if(bound<55&&tiny++<150)test(next);
        }else if(i%500==0)test(cur);
    }
    cout<<name<<" trials="<<rounds<<" flip_proposals="<<flips<<" best="<<best<<"\n";
}
}
#ifndef MATMUL_DIAL_LIBRARY
int main(int argc,char** argv){
    require(argc==2);
    string dir=argv[1];
    for(string label:{"333","244","344","444"}){
        SLP h("circuits/m"+label+".slp");Factors t=h.maps();verify(h,t);
        Triple u=masks(t);V sizes{h.a(),h.b(),h.c()};
        int lower=h.r-h.c();
        for(int v=0;v<3;v++){
            Pool p(sizes[v],u[v]);long long nodes=0;
            int d=0,limit=label=="333"?3:1;
            for(;d<=limit;d++){p.undo(sizes[v]);if(p.dfs(d,nodes))break;}
            lower+=int(p.need.size())+d;
            cout<<label<<" side="<<v<<" forced="<<p.need.size()<<" extra"
                <<(d<=limit?"=":">=")<<d<<" nodes="<<nodes<<"\n";
        }
        cout<<label<<" fixed_maps_lower="<<lower<<"\n";
        require(lower<=int(h.stages[0].g.size()+h.stages[1].g.size()+h.stages[2].g.size()));
        if(label!="444")hunt("f"+label,h,t,label=="333"?25000:5000,dir);
    }
    Shape h;
    auto u=readfac("seeds/sym32.fac",h);verify(h,u);hunt("fsym",h,u,5000,dir);
    u=readfac("seeds/at47.fac",h);verify(h,u);hunt("f444",h,u,24000,dir);
}
#endif
