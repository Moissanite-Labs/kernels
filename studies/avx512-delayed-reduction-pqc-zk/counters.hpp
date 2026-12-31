#pragma once
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdint>
#include <stdexcept>
#include <array>

// Per-thread, user-mode only. Instructions and core cycles, then model-specific
// Tiger Lake port dispatches and line fills. Two non-multiplexed groups.
struct Counters {
    using U=uint64_t;
    using Reading=std::array<U,8>; // nr, enabled, running, cycles, instructions, three raw
    int fds[5]={-1,-1,-1,-1,-1};
    explicit Counters(int group) {
        static constexpr U event[2][3]={{0x01a1,0x02a1,0x20a1},{0x04a1,0x0151,0x1ff1}};
        for(int i=0;i<5;i++) {
            perf_event_attr attr{};
            attr.type=i<2?PERF_TYPE_HARDWARE:PERF_TYPE_RAW;
            attr.config=i==0?U(PERF_COUNT_HW_CPU_CYCLES):i==1?U(PERF_COUNT_HW_INSTRUCTIONS):event[group][i-2];
            attr.size=sizeof(attr);
            attr.exclude_kernel=1;
            attr.exclude_hv=1;
            attr.read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
            fds[i]=syscall(SYS_perf_event_open,&attr,0,-1,fds[0],0);
            if(fds[i]<0) throw std::runtime_error("cannot open user PMU group");
        }
    }
    Reading read_all() {
        Reading r{};
        if(read(fds[0],r.data(),sizeof(r))!=sizeof(r)||r[0]!=5)
            throw std::runtime_error("PMU read failure");
        return r;
    }
    ~Counters() { for(int f:fds) if(f>=0) close(f); }
};
