#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace mm {
using namespace std;
using V=vector<int>;
using Mat=vector<V>;
using Factors=array<Mat,3>; // one vector per product on all three sides
inline void require(bool pass,const string& why="invalid circuit"){
    if(!pass)throw runtime_error(why);
}
struct Shape {
    int m,k,n,s,p,r,scale,den;
    int a()const{return s?10:m*k;}
    int b()const{return s?10:k*n;}
    int c()const{return m*n;}
    int idx(int i,int j,int w)const{
        if(!s)return i*w+j;
        if(i>j)swap(i,j);
        return i*(7-i)/2+j;
    }
    int target(int x,int y,int z)const{
        int t=0;
        for(int h=0;h<k;++h)
            if(x==idx(z/n,h,k)&&y==idx(h,z%n,n))t+=den;
        return t;
    }
    void read(istream& f){
        f>>m>>k>>n>>s>>p>>r>>scale>>den;
        require(f&&m>0&&m<=4&&n>0&&n<=4&&k>0&&k<=4&&r>0&&r<=64&&
                (!s||(s==1&&m==4&&n==4&&k==4))&&(p==0||p==2)&&
                (scale==1||scale==2)&&(den==1||den==4)&&(!p||(scale==1&&den==1)));
    }
};
struct Gate{int x,y,d=1;};
struct Stage{
    vector<Gate> g;
    V taps;
    int add(int n,int x,int y){g.push_back({x,y});return n+int(g.size());}
    void read(istream& f,int n,int size){
        int l=0; f>>l;require(f&&l>=0&&l<=1024);
        auto wire=[&](int x){return x!=0&&x>=-n&&x<=n;};
        for(int j=0;j<l;j++){
            Gate t{};f>>t.x>>t.y>>t.d;
            require(f&&wire(t.x)&&wire(t.y)&&(t.d==1||t.d==2));g.push_back(t);n++;
        }
        taps.resize(size);
        for(int& x:taps){f>>x;require(f&&wire(x));}
    }
    V run(V v,bool p)const{
        auto get=[&](int i){return i>0?v.at(i-1):-v.at(-i-1);};
        for(auto t:g){
            int64_t z=int64_t(get(t.x))+get(t.y);
            require(z%t.d==0&&(!p||t.d==1)&&abs(z)<(1LL<<30),"overflow or nonexact half");
            v.push_back(p?int(z&1):int(z/t.d));
        }
        V w;
        for(int i:taps)w.push_back(p?(get(i)&1):get(i));
        return w;
    }
    Mat linear(int n,int scale,bool p)const{
        Mat t(taps.size(),V(n));
        for(int j=0;j<n;j++){
            V x(n);x[j]=scale;V y=run(x,p);
            for(size_t i=0;i<y.size();i++)t[i][j]=y[i];
        }
        return t;
    }
};
inline Mat transpose(const Mat& m){
    Mat t(m.at(0).size(),V(m.size()));
    for(size_t i=0;i<m.size();i++)
        for(size_t j=0;j<t.size();j++)t[j][i]=m[i][j];
    return t;
}
struct SLP: Shape {
    array<Stage,3> stages;
    SLP()=default;
    explicit SLP(const Shape& h):Shape(h){}
    explicit SLP(string path){
        ifstream f(path);read(f);
        stages[0].read(f,a(),r);stages[1].read(f,b(),r);stages[2].read(f,r,c());
        require((f>>ws).eof());
    }
    Factors maps()const{
        return {stages[0].linear(a(),scale,p),stages[1].linear(b(),scale,p),
                transpose(stages[2].linear(r,1,p))};
    }
    void write(string path)const{
        ofstream out(path);
        out<<m<<" "<<k<<" "<<n<<" "<<s<<" "<<p<<" "<<r<<" "<<scale<<" "<<den<<"\n";
        for(auto& v:stages){
            out<<v.g.size()<<"\n";
            for(auto g:v.g)out<<g.x<<" "<<g.y<<" "<<g.d<<"\n";
            for(size_t i=0;i<v.taps.size();++i)out<<(i?" ":"")<<v.taps[i];
            out<<"\n";
        }
        require(bool(out));
    }
};
inline Factors readfac(string path,Shape& h){
    ifstream f(path);h.read(f);
    Factors t={Mat(h.r,V(h.a())),Mat(h.r,V(h.b())),Mat(h.r,V(h.c()))};
    for(int j=0;j<h.r;++j)for(auto& m:t)for(int& x:m[j]){
        f>>x;require(f&&x>=-64&&x<=64);
    }
    require((f>>ws).eof());return t;
}
inline void verify(const Shape& h,const Factors& t){
    for(auto& m:t)for(auto& row:m)for(int x:row)require(abs(x)<=65536);
    for(int x=0;x<h.a();++x)for(int y=0;y<h.b();++y)for(int z=0;z<h.c();++z){
        int64_t v=-h.target(x,y,z);
        for(int i=0;i<h.r;i++)v+=int64_t(t[0][i][x])*t[1][i][y]*t[2][i][z];
        require(h.p?v%2==0:v==0,"Brent equation failed");
    }
}
inline Stage reverseGraph(const Stage& forward,int nin){
    // Reverse all edges. Each wire accumulates adjoints from its fanout.
    int r=int(forward.taps.size());
    V accum(1+nin+forward.g.size());
    Stage out;
    auto deposit=[&](int pos,int x){
        if(pos<0)x=-x;
        int& a=accum[abs(pos)];
        a=a?out.add(r,a,x):x;
    };
    for(int i=0;i<r;i++)deposit(forward.taps[i],i+1);
    for(int i=int(forward.g.size())-1;i>=0;i--){
        int a=accum[nin+1+i];
        if(a){deposit(forward.g[i].x,a);deposit(forward.g[i].y,a);}
    }
    out.taps=V(accum.begin()+1,accum.begin()+1+nin);
    for(int a:out.taps)require(a!=0);
    return out;
}
}
