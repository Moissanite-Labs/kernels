#include "core.hpp"
#include <bitset>
using namespace mm;
using Bits=bitset<4096>;
struct Basis{
    vector<Bits> piv=vector<Bits>(4096);
    V active;
    int first(const Bits& b){
#ifdef __GLIBCXX__
        return int(b._Find_first());
#else
        int i=0;while(i<4096&&!b[i])i++;return i;
#endif
    }
    void add(Bits b){
        for(int k=first(b);k<4096;k=first(b)){
            if(!piv[k][k]){piv[k]=b;active.push_back(k);return;}
            b^=piv[k];
        }
    }
    void restore(size_t n){while(active.size()>n){piv[active.back()].reset();active.pop_back();}}
    Bits separator(Bits r){
        int k=first(r);
        while(k<4096&&piv[k][k]){r^=piv[k];k=first(r);}
        Bits ans;
        if(k<4096){
            ans[k]=true;
            for(int i=k-1;i>=0;i--)if(piv[i][i]&&((piv[i]&ans).count()&1))ans.set(i);
        }
        return ans;
    }
};
using Axes=array<int,3>;
int main(int argc,char**argv){
    require(argc==2);
    Shape h;Factors t=readfac("seeds/at47.fac",h);verify(h,t);
    for(int u=0;u<16;u++)for(auto& a:t){V e(16);e[u]=1;a.push_back(e);}
    auto tensor=[&](const Axes& q){
        Bits z;
        for(int i=0;i<16;i++)if(t[0][q[0]][i])
            for(int j=0;j<16;j++)if(t[1][q[1]][j])
                for(int k=0;k<16;k++)if(t[2][q[2]][k])z.set(i*256+j*16+k);
        return z;
    };
    // Reduce the coefficient error modulo four, then divide it by two.
    Bits lo,hi;
    for(int i=0;i<47;i++){auto a=tensor({i,i,i});hi^=(lo&a);lo^=a;}
    for(int i=0;i<4096;i++)require(int(lo[i])==h.target(i/256,(i/16)%16,i%16));
    Basis basis;
    auto vary=[&](int i,int j,int d){
        for(int k=47;k<63;k++){
            Axes ax{};ax[d]=k;ax[(d+1)%3]=i;ax[(d+2)%3]=j;
            basis.add(tensor(ax));
        }
    };
    for(int i=0;i<47;i++)for(int d=0;d<3;d++)vary(i,i,d);
    size_t init=basis.active.size();
    cout<<"jacobian_rank="<<init<<"\n";
    vector<Axes> todo;
    for(int i=0;i<47;i++)for(int j=0;j<i;j++)for(int k=0;k<j;k++)todo.push_back({i,j,k});
    // A repeated last index >=47 encodes an arbitrary one-mode split.
    for(int i=0;i<47;i++)for(int d=0;d<3;d++)todo.push_back({i,47+d,47+d});
    mt19937 gen(441);
    for(size_t i=todo.size();i>1;i--)swap(todo[i-1],todo[gen()%i]);
    ofstream out(argv[1]);
    int count=0,pass=0,miss=0;
    while(!todo.empty()){
        basis.restore(init);
        Bits cert;
        int batch=0;
        for(int u=0;u<22&&!todo.empty();u++){
            auto q=todo.back();
            if(q[1]>=47){
                // Both other factors fixed. Permit all perturbations of
                // either fixed factor for every value of the split factor.
                int d=q[1]-47;
                for(int x=47;x<63;x++){
                    vary(q[0],x,(d+1)%3); vary(x,q[0],(d+2)%3);
                }
            }else{
                for(int i:q)for(int j:q)if(i!=j)for(int d=0;d<3;d++)vary(i,j,d);
            }
            Bits next=basis.separator(hi);
            if(next.none()){
                if(!batch){miss++;todo.pop_back();}
                break;
            }
            cert=next;batch++;todo.pop_back();
        }
        if(!batch)continue;
        require((cert&hi).count()%2==1);
        out<<cert<<"\n";count++;pass+=batch;
    }
    cout<<"grouped_witnesses="<<count<<" covered_by_construction="<<pass<<" missed="<<miss<<"\n";
    require(bool(out)&&miss==0);
}
