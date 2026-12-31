#include "fragment.hpp"
#include "admission.hpp"
#include "core.hpp"
#include "exact.hpp"
#include "lut4.hpp"
#include "dial.hpp"
using namespace mm;
using Fn=void(*)(const int64_t*,const int64_t*,int64_t*);
static mt19937 gen(4427);
static void checkOne(string name,Fn eval){
    SLP h("circuits/"+name+".slp");
    auto maps=h.maps();verify(h,maps);
    if(name=="f444"){
        Shape seed;
        require(readfac("seeds/at47.fac",seed)==maps);
    }
    int64_t a[16]={},b[16]={},out[16]={};
    auto test=[&](){
        eval(a,b,out);
        for(int i=0;i<h.m;i++)for(int j=0;j<h.n;j++){
            int64_t z=0;
            for(int v=0;v<h.k;v++)z+=a[h.idx(i,v,h.k)]*b[h.idx(v,j,h.n)];
            require((h.p?(z&1):z)==out[i*h.n+j],name);
        }
    };
    for(int i=0;i<h.a();i++)for(int j=0;j<h.b();j++){
        a[i]=b[j]=1;test();a[i]=b[j]=0;
    }
    for(int u=0;u<4096;u++){
        for(auto& x:a)x=h.p?int(gen()%2):int(gen()%65536)-32768;
        for(auto& x:b)x=h.p?int(gen()%2):int(gen()%65536)-32768;
        test();
    }
    // Independent bound for the generated int64_t path at signed 16-bit inputs.
    auto growth=[](const Stage& layer,vector<uint64_t> v){
        for(auto g:layer.g){
            uint64_t x=v.at(abs(g.x)-1),y=v.at(abs(g.y)-1);
            require(x<=INT64_MAX-y);
            v.push_back((x+y)/g.d);
        }
        vector<uint64_t> w;
        for(int x:layer.taps)w.push_back(v.at(abs(x)-1));
        return w;
    };
    auto left=growth(h.stages[0],vector<uint64_t>(h.a(),32768*h.scale));
    auto right=growth(h.stages[1],vector<uint64_t>(h.b(),32768*h.scale));
    for(int i=0;i<h.r;i++){require(right[i]&&left[i]<=INT64_MAX/right[i]);left[i]*=right[i];}
    auto vals=growth(h.stages[2],left);
    cout<<name<<" products="<<h.r<<" adds=";
    int total=0;for(auto& g:h.stages)total+=int(g.g.size());
    cout<<total<<" coordinates="<<h.a()*h.b()*h.c()<<" random=4096 abs_bound="
        <<*max_element(vals.begin(),vals.end())<<"\n";
}
static void lutCheck(){
    int32_t a[16]={INT32_MIN,INT32_MAX,0,1,-5,6,12,-2,34,56,8,45,2,-9,-8,-3};
    int64_t c[16];
    uint8_t raw[24]={};
    for(unsigned q=0;q<65536;q++){
        for(unsigned t=0;t<4;t++){
            unsigned nib=(q>>(4*t))&15;
            raw[16+2*t]=raw[17+2*t]=uint8_t(nib*17);
        }
        exact44::lut4(a,raw+16,c);
        for(int i=0;i<4;i++){
            int64_t z=0;for(int t=0;t<4;t++)z+=int64_t(a[i*4+t])*(int((q>>(4*t))&15)-8);
            for(int j=0;j<4;j++)require(c[4*i+j]==z);
        }
    }
    for(int k=0;k<2048;k++){
        for(int j=16;j<24;j++)raw[j]=uint8_t((1+gen()%15)+16*(1+gen()%15));
        require(exact44::weft4(a,raw,24,c));
        for(int i=0;i<4;i++)for(int j=0;j<4;j++){
            int64_t z=0;
            for(int t=0;t<4;t++){
                int v=(raw[16+2*t+j/2]>>((j%2)*4))%16;
                z+=int64_t(a[i*4+t])*(v-8);
            }
            require(c[4*i+j]==z);
        }
    }
    raw[16]=0;
    require(!exact44::weft4(a,raw,24,c)&&!exact44::weft4(a,raw,23,c));
    cout<<"lut4 code_quads=65536 wire_blocks=2048 invalid=2\n";
}
static void packed(){
    using namespace dial44;
    int runs=0;
    for(auto [r,n]:{pair{16,16},pair{32,32},pair{64,32},pair{64,64},pair{128,64}})
    for(int s=1;s<32;s+=2){
        Config c;c.rows=r;c.cols=n;c.stride=s;c.tiles=33;
        c.metallic=3;c.age=8;
        auto p=compile(c);require(!p.bubbles&&!p.readReplays&&!p.writeReplays);
        V result(n),ref(n);
        for(auto& t:p.tiles){
            vector<uint32_t> x(c.words());
            for(auto& a:x)a=gen();
            auto gpu=packTile(c,x.data(),t.id);
            for(int k=0;k<r;k++){
                int a=int(gen()%256)-128;
                for(int j=0;j<n;j++){
                    int logical=k*(n/8)+j/8;
                    int phys=(logical&~31)|((logical+s*(logical/32)+t.ph)&31);
                    int shift=(j%8)*4;
                    result[j]+=a*(int((gpu[phys]>>shift)&15)-8);
                    ref[j]+=a*(int((x[logical]>>shift)&15)-8);
                }
            }
        }
        require(result==ref);runs++;
    }
    cout<<"packed GEMM row tests="<<runs<<" tiles_each=33\n";
}
static void fragments(){
    using namespace frag44;
    for(unsigned trial=0;trial<128;trial++){
        int a[16][32],b[32][8],c[16][8]={};
        int lut[16];
        unsigned src[32],aHits[16][32]={},bHits[32][8]={},cHits[16][8]={};
        for(auto& x:lut)x=int(gen()%256)-128;
        for(auto& x:src)x=gen();
        for(unsigned lane=0;lane<32;lane++){
            for(unsigned reg=0;reg<4;reg++){
                for(unsigned k=0;k<4;k++){
                    unsigned row=aRow(lane,reg),col=4*aWord(lane,reg)+k;
                    require(row<16&&col<32&&!aHits[row][col]++);
                    a[row][col]=int(gen()%256)-128;
                }
                unsigned row=cRow(lane,reg),col=cCol(lane,reg);
                require(row<16&&col<8&&!cHits[row][col]++);
            }
            for(unsigned i=0;i<8;i++){
                unsigned row=bRow(lane,i),col=bCol(lane);
                require(row<32&&col<8&&!bHits[row][col]++);
                b[row][col]=lut[(src[row]>>(4*col))&15];
            }
        }
        for(unsigned lane=0;lane<32;lane++)for(unsigned reg=0;reg<4;reg++){
            unsigned i=cRow(lane,reg),j=cCol(lane,reg);
            for(int k=0;k<32;k++)c[i][j]+=a[i][k]*b[k][j];
        }
        for(int i=0;i<16;i++)for(int j=0;j<8;j++){
            int ref=0;
            for(int k=0;k<32;k++)ref+=a[i][k]*lut[(src[k]>>(4*j))&15];
            require(c[i][j]==ref);
        }
    }
    cout<<"IMMA fragment layouts and CPU product checks=128\n";
}
int main(){
    fragments();
#define TEST(label) checkOne(#label,exact44::label)
    TEST(atgl);TEST(c3);TEST(f244);TEST(f333);TEST(f344);TEST(f444);TEST(fsym);
    TEST(m244);TEST(m333);TEST(m344);TEST(m444);TEST(q444);TEST(sym30);TEST(sym32);
#undef TEST
    lutCheck();packed();
    for(unsigned q=1;q<=64;q++)for(unsigned num=0;num<=q;num++){
        dial44::Admission gate(num,q);unsigned skipped=0;
        for(unsigned i=1;i<=512;i++){
            skipped+=!gate.admit();require(skipped==i*num/q&&gate.remainder()==i*num%q);
        }
    }
    cout<<"admission fractions=2144 prefixes=512 each\n";
}
