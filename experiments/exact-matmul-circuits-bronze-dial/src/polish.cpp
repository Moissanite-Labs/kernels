#include "core.hpp"
using namespace mm;
namespace {
mt19937 gen(44319);
int mask(const V& x){
    int a=0;
    for(int i=int(x.size())-1;i>=0;i--)a=a*2+(x[i]&1);
    return a;
}
struct Exchange {
    int n;
    V goals,forced,helpers,ids,pool,available;
    Stage stage;
    void insert(V& v,int x){
        if(x>0&&(x&(x-1))&&find(v.begin(),v.end(),x)==v.end())v.push_back(x);
    }
    Exchange(const Mat& mat,const Stage& base):n(int(mat[0].size())),ids(1<<n){
        for(auto& row:mat){int x=mask(row);goals.push_back(x);insert(forced,x);}
        V wires{0};
        for(int i=0;i<n;i++){ids[1<<i]=i+1;wires.push_back(1<<i);}
        for(auto g:base.g){
            int x=wires[abs(g.x)]^wires[abs(g.y)];
            wires.push_back(x);
            if(find(forced.begin(),forced.end(),x)==forced.end())insert(helpers,x);
        }
        available.assign(wires.begin()+1,wires.begin()+1+n);
    }
    bool take(int x){
        if(ids[x])return false;
        for(size_t i=0;i<available.size();i++){
            int a=available[i];
            if(ids[x^a]){
                ids[x]=stage.add(n,ids[a],ids[x^a]);available.push_back(x);
                return true;
            }
        }
        return false;
    }
    bool cover(const V& h){
        while(int(available.size())>n){ids[available.back()]=0;available.pop_back();}
        stage.g.clear();stage.taps.clear();
        int missing=int(forced.size());
        for(;;){
            int before=int(available.size());
            for(int x:forced)missing-=int(take(x));
            if(!missing){
                for(int x:goals)stage.taps.push_back(ids[x]);
                return true;
            }
            if(int(available.size())==before){
                bool more=false;
                for(int x:h)if(take(x)){more=true;break;}
                if(!more)return false;
            }
        }
    }
    Stage walk(int steps){
        require(cover(helpers));
        Stage best=stage;
        for(int step=0;step<steps&&!helpers.empty();step++){
            size_t j=gen()%helpers.size();
            V test=helpers;test.erase(test.begin()+j);
            if(cover(test)){
                helpers=test;
            }else{
                V frozen=available;
                bool changed=false;
                // The first helper in a replacement must be computable
                // from the maximal closure before it. Try a random prefix.
                for(int attempt=0;attempt<96;attempt++){
                    int x=frozen[gen()%frozen.size()]^frozen[gen()%frozen.size()];
                    if(x==helpers[j]||!x||find(frozen.begin(),frozen.end(),x)!=frozen.end())continue;
                    test.push_back(x);
                    if(cover(test)){changed=true;helpers=test;break;}
                    test.pop_back();
                }
                if(!changed)continue;
            }
            if(stage.g.size()<best.g.size())best=stage;
        }
        return best;
    }
};
}
int main(int argc,char** argv){
    require(argc==2);
    for(string name:{"f333","f244","f344","f444","fsym"}){
        string path=string(argv[1])+"/"+name+".slp";SLP h(path);Factors t=h.maps();
        for(int d=0;d<3;d++){
            auto& side=h.stages[d];
            Stage init=d==2?reverseGraph(side,h.r):side;
            Exchange x(t[d],init);
            auto a=x.walk(name=="f444"?2500:500);
            if(d==2)a=reverseGraph(a,h.c());
            cout<<name<<" "<<d<<" old="<<side.g.size()<<" new="<<a.g.size()<<endl;
            if(a.g.size()<side.g.size())side=a;
        }
        require(t==h.maps());verify(h,t);h.write(path);
    }
}
