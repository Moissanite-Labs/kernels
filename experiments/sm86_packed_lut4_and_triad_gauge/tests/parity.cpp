#include <cmath>
#include <cstddef>
#include <vector>

using sz = std::size_t;
// Reference visits the unpacked FP32 tile with scalar arithmetic. The
// repeated weight rows make 64 distinct dot products per input sufficient.
extern "C" int ordered(const float* tile,const unsigned char* rot,const float* signs,
                       const float* x,float* y,sz k,sz batch) {
    if(!k || k%64 || k>65536 || !batch || batch>16) return 1;
    std::vector<float> hx(k);
    for(sz b=0;b<batch;++b) {
        const auto input=x+b*k;
        for(sz i=0;i<k;++i) hx[i]=input[i]*signs[i%512];
        for(sz h=1;h<64;h*=2) {
            for(sz j=0;j<k;++j) if(!(j&h)) {
                const float a=hx[j], v=hx[j+h];
                hx[j]=a+v;
                hx[j+h]=a-v;
            }
        }
        for(auto& z:hx) z*=.125f;
        for(sz r=0;r<64;++r) {
            float sums[32]={};
            for(sz j=0;j<k;j+=32) {
                const sz offset=r*512+j%512;
                const auto v=rot[offset/64] ? hx.data() : input;
                float& s=sums[(j/32)%32];
                for(sz d=0;d<32;++d) s=std::fma(tile[offset+d],v[j+d],s);
            }
            for(sz h=16;h;h/=2)
                for(sz j=0;j<h;++j) sums[j]+=sums[j+h];
            y[b*64+r]=sums[0];
        }
    }
    return 0;
}
