#include <cuda.h>
#include <cupti.h>
#include <cupti_pcsampling.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
using sz = std::size_t;
namespace {
constexpr sz cap=8192;
struct Pool {
    std::vector<CUpti_PCSamplingPCData> pcs;
    std::vector<CUpti_PCSamplingStallReason> bins;
    CUpti_PCSamplingData data{};
    explicit Pool(sz n):pcs(cap),bins(cap*n) {
        data.size=sizeof(data);
        data.collectNumPcs=cap;
        data.pPcData=pcs.data();
        for(sz i=0;i<cap;++i) pcs[i].stallReason=bins.data()+i*n;
    }
};
using callback=void(*)(const char*,uint64_t);
#define CALL(fn,params) do { auto res=fn(&params); if(res!=CUPTI_SUCCESS) return int(res); } while(false)
#define INIT(type,var) CUpti_PCSampling##type##Params var{}; var.size=CUpti_PCSampling##type##ParamsSize; var.ctx=ctx
struct Release {
    CUcontext ctx;
    ~Release() {
        INIT(Disable,d);
        cuptiPCSamplingDisable(&d);
    }
};
}
extern "C" const char* reason(int code) {
    const char* msg=nullptr;
    cuptiGetResultString(CUptiResult(code),&msg);
    return msg?msg:"unknown";
}
extern "C" int profile(void (*work)(),callback emit) {
    CUcontext ctx=nullptr;
    if(cuCtxGetCurrent(&ctx)!=CUDA_SUCCESS || !ctx) return -1;
    INIT(Enable,e);
    CALL(cuptiPCSamplingEnable,e);
    sz n=0;
    INIT(GetNumStallReasons,count);
    count.numStallReasons=&n;
    auto status=cuptiPCSamplingGetNumStallReasons(&count);
    if(status!=CUPTI_SUCCESS || !n || n>512) {
        Release reset{ctx};
        return status==CUPTI_SUCCESS ? -1 : int(status);
    }
    Pool scratch(n),out(n);
    Release reset{ctx};
    std::vector<std::array<char,CUPTI_STALL_REASON_STRING_SIZE>> labels(n);
    std::vector<char*> names(n);
    std::vector<uint32_t> ids(n);
    for(sz i=0;i<n;++i) names[i]=labels[i].data();
    INIT(GetStallReasons,keys);
    keys.numStallReasons=n; keys.stallReasonIndex=ids.data(); keys.stallReasons=names.data();
    CALL(cuptiPCSamplingGetStallReasons,keys);
    CUpti_PCSamplingConfigurationInfo config[2]{};
    config[0].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
    config[0].attributeData.enableStartStopControlData.enableStartStopControl=true;
    config[1].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
    config[1].attributeData.samplingDataBufferData.samplingDataBuffer=&scratch.data;
    INIT(ConfigurationInfo,cfg);
    cfg.numAttributes=2; cfg.pPCSamplingConfigurationInfo=config;
    CALL(cuptiPCSamplingSetConfigurationAttribute,cfg);
    INIT(Start,a);
    CALL(cuptiPCSamplingStart,a);
    work();
    INIT(Stop,b);
    CALL(cuptiPCSamplingStop,b);
    INIT(GetData,get);
    get.pcSamplingData=&out.data;
    CALL(cuptiPCSamplingGetData,get);
    emit("dropped",out.data.droppedSamples);
    emit("remaining",out.data.remainingNumPcs);
    for(sz i=0;i<out.data.totalNumPcs && i<cap;++i) {
        auto& pc=out.pcs[i];
        if(!pc.functionName || (!std::strstr(pc.functionName,"paired") && !std::strstr(pc.functionName,"project"))) continue;
        for(sz j=0;j<pc.stallReasonCount;++j)
            for(sz t=0;t<n;++t)
                if(ids[t]==pc.stallReason[j].pcSamplingStallReasonIndex)
                    emit(names[t],pc.stallReason[j].samples);
    }
    return 0;
}
