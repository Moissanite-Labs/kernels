#include "core.hpp"
#include <bitset>
using namespace mm;
// Solve J delta = (T - S)/q mod 2, q=2^e.  A pivot tracks the
// source equations on request so inconsistency has a checkable witness.
using Row=bitset<2368>;
using Witness=bitset<4096>;
int solve(const Shape& h,Factors& t,int q,bool signs,string proof=""){
    int dims[]={h.a(),h.b(),h.c()};
    int stride=dims[0]+dims[1]+dims[2],cols=h.r*stride;
    require(cols<2368);
    vector<Row> piv(cols);
    vector<Witness> combination(proof.empty()?0:cols);
    int rank=0;
    for(int x=0;x<h.a();x++)for(int y=0;y<h.b();y++)for(int z=0;z<h.c();z++){
        Row row;Witness use;
        if(!proof.empty())use.set((x*h.b()+y)*h.c()+z);
        int64_t err=h.target(x,y,z);
        for(int i=0;i<h.r;i++){
            int a=t[0][i][x],b=t[1][i][y],c=t[2][i][z];
            err-=int64_t(a)*b*c;
            int off=stride*i;
            if((b&c&1)&&(!signs||(a&1)))row.set(off+x);
            if((a&c&1)&&(!signs||(b&1)))row.set(off+dims[0]+y);
            if((a&b&1)&&(!signs||(c&1)))row.set(off+dims[0]+dims[1]+z);
        }
        require(err%q==0,"not a solution at input precision");
        if((err/q)%2)row.set(cols);
        while(row.any()){
            // GNU libstdc++ fast bit scan, with portable C++17 fallback.
#ifdef __GLIBCXX__
            int j=int(row._Find_first());
#else
            int j=0;while(!row[j])++j;
#endif
            if(j==cols){
                if(!proof.empty()){
                    ofstream out(proof);
                    for(size_t k=0;k<use.size();k++)if(use[k])out<<k<<"\n";
                    require(bool(out));
                }
                return -1;
            }
            if(!piv[j][j]){
                piv[j]=row;
                if(!proof.empty())combination[j]=use;
                rank++;break;
            }
            row^=piv[j];
            if(!proof.empty())use^=combination[j];
        }
    }
    Row bits;bits.set(cols);
    for(int j=cols-1;j>=0;j--)if((piv[j]&bits).count()%2)bits.set(j);
    int col=0;
    for(int i=0;i<h.r;i++)for(auto& side:t)for(int& a:side[i]){
        a+=bits[col++]?q:0;
        if(a>=q)a-=2*q;
    }
    return rank;
}
void reduce(Factors& t){for(auto& side:t)for(auto& row:side)for(int& x:row)x&=1;}
void add(V& u,const V& v){for(size_t i=0;i<u.size();i++)u[i]^=v[i];}
bool flip(Factors& t,mt19937& gen){
    int n=0,l=0,r=0,h=0;
    for(int d=0;d<3;d++)for(int i=0;i<int(t[d].size());i++)for(int j=0;j<i;j++)
        if(t[d][i]==t[d][j]&&gen()%++n==0){l=i;r=j;h=d;}
    if(!n)return false;
    if(gen()%2)swap(l,r);
    Mat& a=t[(h+1)%3];Mat& b=t[(h+2)%3];
    if(a[l]==a[r]||b[l]==b[r])return false;
    add(a[l],a[r]);add(b[r],b[l]);return true;
}
Factors split(const Factors& seed,int i,int j,int h,int order){
    Factors t=seed;
    Mat& a=t[h];Mat& b=t[(h+order)%3];Mat& c=t[(h+3-order)%3];
    // u*v*w + x*y*z -> u*(v+y)*w + (x+u)*y*z + u*y*(w+z)
    a.push_back(a[i]); b.push_back(b[j]); c.push_back(c[i]);
    add(c.back(),c[j]);add(a[j],a[i]);add(b[i],b[j]);
    return t;
}
int main(int argc,char** argv){
    require(argc==3);
    string dir=argv[1];int trials=stoi(argv[2]);require(trials>0&&trials<=20000);
    mt19937 gen(4407);
    for(string name:{"333","244","344","444"}){
        SLP h("circuits/m"+name+".slp");Factors t=h.maps();reduce(t);
        int q=2;
        for(;q<256;q*=2)if(solve(h,t,q,true)<0)break;
        cout<<name<<" support_only reached_mod="<<q;
        if(q==256){verify(h,t);cout<<" exact=1";}
        cout<<"\n";
    }
    Shape h;Factors seed=readfac("seeds/at47.fac",h),t=seed;
    verify(h,t);
    require(solve(h,t,2,false,dir+"/mod4.rows")==-1);
    cout<<"at47 unrestricted mod4 inconsistent\n";
    int flips=0,pass=0,high=2,exact=0;
    h.r++;
    set<V> seen;
    for(int k=0;k<trials;k++){
        int i=gen()%47,j=(i+1+gen()%46)%47,d=gen()%3,o=1+gen()%2;
        t=split(seed,i,j,d,o);
        for(int q=gen()%17;q>0;q--)flips+=flip(t,gen);
        V repr;
        for(auto& side:t)for(auto& row:side)repr.insert(repr.end(),row.begin(),row.end());
        if(!seen.insert(repr).second)continue;
        verify(h,t);
        int q=2;
        for(;q<256;q*=2)if(solve(h,t,q,false)<0)break;
        pass+=q>=4;high=max(high,q);
        if(q==256){
            Shape z=h;z.p=0;
            try{verify(z,t);}catch(const runtime_error&){continue;}
            exact++;
            ofstream f(dir+"/lifted"+to_string(k)+".fac");
            f<<"4 4 4 0 0 48 1 1\n";
            for(int j1=0;j1<h.r;j1++){
                for(auto& mat:t)for(int x:mat[j1])f<<x<<" ";
                f<<"\n";
            }
        }
    }
    cout<<"rank48 plus="<<trials<<" flips="<<flips<<" distinct_ordered="<<seen.size()
        <<" mod4_pass="<<pass<<" best_mod="<<high<<" exact="<<exact<<"\n";
}
