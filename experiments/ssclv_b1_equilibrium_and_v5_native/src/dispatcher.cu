#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
using byte = unsigned char;
using sz = std::size_t;

#define RUN(call) do { const cudaError_t status=(call); if(status!=cudaSuccess) return static_cast<int>(status); } while(false)

// Queue one input, run the prefix and observe its pinned count. The suffix
// mutates the same output. No query can overlap another on this stream.
extern "C" int dispatch(cudaStream_t stream, cudaGraphExec_t first, cudaGraphExec_t second,
                        const std::int32_t* count, const byte* in, byte* x,
                        const byte* out, byte* result, const byte* flags, byte* depths,
                        sz batches, sz input_size, sz output_size, sz batch) {
    if (!first || !in || !x || !out || !result || batch==0) return -1;
    for(sz i=0; i<batches; ++i) {
        RUN(cudaMemcpyAsync(x,in+i*input_size,input_size,cudaMemcpyDeviceToDevice,stream));
        RUN(cudaGraphLaunch(first,stream));
        if(second) {
            RUN(cudaStreamSynchronize(stream));
            if(*count<0 || static_cast<sz>(*count)>(batch+1)/2) return -2;
            if(*count) RUN(cudaGraphLaunch(second,stream));
            RUN(cudaMemcpyAsync(depths+i*batch,flags,batch,cudaMemcpyDeviceToDevice,stream));
        }
        RUN(cudaMemcpyAsync(result+i*output_size,out,output_size,cudaMemcpyDeviceToDevice,stream));
    }
    return static_cast<int>(cudaStreamSynchronize(stream));
}

// At batch one, the CPU already knows the chosen depth. Save the flag
// there and return the selected graph's own output without staging it.
extern "C" int single(cudaStream_t stream, cudaGraphExec_t first, cudaGraphExec_t second,
                      const std::int32_t* count, const byte* in, byte* x,
                      const byte* out, byte* result, const byte* late, byte* depths,
                      sz batches, sz input_size, sz output_size, sz batch) {
    if(batch!=1 || !first || !in || !x || !out || !result) return -1;
    for(sz i=0;i<batches;++i) {
        RUN(cudaMemcpyAsync(x,in+i*input_size,input_size,cudaMemcpyDeviceToDevice,stream));
        RUN(cudaGraphLaunch(first,stream));
        const byte* prediction=out;
        if(second) {
            cudaError_t rc;
            do { rc=cudaStreamQuery(stream); } while(rc==cudaErrorNotReady);
            if(rc!=cudaSuccess) return static_cast<int>(rc);
            if(*count<0 || *count>1) return -2;
            depths[i]=static_cast<byte>(*count);
            if(*count) {
                RUN(cudaGraphLaunch(second,stream));
                prediction=late;
            }
        }
        RUN(cudaMemcpyAsync(result+i*output_size,prediction,output_size,cudaMemcpyDeviceToDevice,stream));
    }
    return static_cast<int>(cudaStreamSynchronize(stream));
}
