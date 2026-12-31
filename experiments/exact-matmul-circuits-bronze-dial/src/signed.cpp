#include "core.hpp"
using namespace mm;
namespace {
mt19937 rng(4409);
int key(int a,int b){
    // Sign-normalized pair, including doublings.
    if(abs(a)>abs(b))swap(a,b);
    if(a<0){a=-a;b=-b;}
    return a*4096+b+2048;
}
Stage synth(const Mat& m){
    int n=int(m[0].size());
    Mat expr;
    for(auto& row:m){
        V f;
        for(int i=0;i<n;i++)for(int j=0;j<abs(row[i]);j++)f.push_back(row[i]>0?i+1:-i-1);
        expr.push_back(f);
    }
    Stage s;
    while(true){
        map<int,int> hits;
        for(auto& e:expr)for(size_t i=0;i<e.size();i++)for(size_t j=0;j<i;j++)
            hits[key(e[i],e[j])]++;
        int high=1,code=0,nways=0;
        for(auto [pair,score]:hits){
            if(score>high){high=score;code=pair;nways=1;}
            else if(score==high&&score>1&&rng()%++nways==0)code=pair;
        }
        if(!code)break;
        int a=code/4096,b=code%4096-2048,id=s.add(n,a,b);
        for(auto& e:expr)for(int sg:{1,-1})while(true){
            auto x=find(e.begin(),e.end(),sg*a);
            if(x==e.end())break;
            auto y=find(a==b?x+1:e.begin(),e.end(),sg*b);
            if(y==e.end())break;
            *x=sg*id;e.erase(y);
        }
    }
    for(auto& e:expr){
        int x=e.at(0);
        for(size_t i=1;i<e.size();i++)x=s.add(n,x,e[i]);
        s.taps.push_back(x);
    }
    return s;
}
// Always try both orientations, retaining the cheaper directed graph.
Stage best(const Mat& rows,int rounds){
    auto tr=transpose(rows);Stage record;
    for(int i=0;i<rounds;i++){
        Stage g=i%2?reverseGraph(synth(tr),int(rows.size())):synth(rows);
        if(i==0||g.g.size()<record.g.size())record=g;
    }
    require(record.linear(int(rows[0].size()),1,false)==rows);
    return record;
}
}
int main(int argc,char**argv){
    require(argc==2);
    for(string f:{"sym32","sym30"}){
        Shape h;auto t=readfac("seeds/"+f+".fac",h);verify(h,t);
        SLP out(h);
        for(int j=0;j<3;j++){
            auto mat=j==2?transpose(t[j]):t[j];
            int cost=0;
            for(auto& row:mat)for(int x:row)cost+=abs(x);
            out.stages[j]=best(mat,128);
            cout<<f<<" side="<<j<<" separate="<<cost-int(mat.size())<<" shared="<<out.stages[j].g.size()<<"\n";
        }
        verify(h,out.maps());out.write(string(argv[1])+"/"+f+".slp");
    }
}
