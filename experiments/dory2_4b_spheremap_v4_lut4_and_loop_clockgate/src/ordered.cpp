#include <cmath>
#include <cstddef>
#include <vector>
using sz=std::size_t;
// Independent unpacked reference. No reuse of device transforms or reductions.
extern "C" int ordered(const float* x,const signed char* d,const float* w,
                       sz n,sz k,float* y,double* ideal) {
    if(!k||k%64||k>65536||!n||n>131072) return 1;
    std::vector<float> a(k);
    std::vector<double> b(k);
    for(sz j=0;j<k;++j) b[j]=a[j]=x[j]*float(d[j]);
    for(sz h=1;h<64;h*=2) {
        for(sz j=0;j<k;++j) if(!(j&h)) {
            const float u=a[j],v=a[j+h];
            const double r=b[j],s=b[j+h];
            a[j]=u+v; a[j+h]=u-v;
            b[j]=r+s; b[j+h]=r-s;
        }
    }
    for(sz i=0;i<n;++i) {
        float tile[128]={};
        double exact=0;
        for(sz j=0;j<k;++j) {
            float& part=tile[(j/2)%128];
            const float v=w[i*k+j];
            part=std::fma(v,a[j]*.125f,part);
            exact+=double(v)*b[j]*.125;
        }
        for(sz base=0;base<128;base+=32)
            for(sz h=16;h;h/=2)
                for(sz j=0;j<h;++j) tile[base+j]+=tile[base+j+h];
        y[i]=(tile[0]+tile[64])+(tile[32]+tile[96]);
        ideal[i]=exact;
    }
    return 0;
}

extern "C" int ordered_direct(const float* x,const float* w,sz n,sz k,float* y,double* ideal) {
    if(!k||k%64||k>65536||!n||n>131072) return 1;
    for(sz i=0;i<n;++i) {
        float tile[32]={};
        double exact=0;
        for(sz j=0;j<k;++j) {
            const float v=w[i*k+j];
            float& a=tile[(j/4)%32];
            a=std::fma(v,x[j],a);
            exact+=double(v)*double(x[j]);
        }
        for(sz h=16;h;h/=2)
            for(sz j=0;j<h;++j) tile[j]+=tile[j+h];
        y[i]=tile[0];
        ideal[i]=exact;
    }
    return 0;
}
