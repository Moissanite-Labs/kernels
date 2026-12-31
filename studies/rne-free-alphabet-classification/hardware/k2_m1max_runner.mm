// Runs the serial FP32 test words on this machine and prints raw result bits as JSON.
//
// Build:  clang++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off -fobjc-arc -framework Foundation
//           -framework Metal -framework IOKit hardware/k2_m1max_runner.mm -o <somewhere outside the bundle>
// Run:    <binary> hardware/serial.metal > data/k2_m1max_fp32_witness.json
//
// This program holds no expected answers. src/verify_k2_rne_alphabets.py recomputes every word with integers.
// It takes no timings.

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <sys/sysctl.h>
#include <vector>

#if !defined(__aarch64__)
#error "This runner is for Apple silicon."
#endif
#if defined(__FAST_MATH__)
#error "Build without fast math."
#endif

typedef std::vector<int> Word;
typedef std::vector<uint32_t> Bits;

static const int B = 1 << 24;

static uint32_t bits_of(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

// One scalar fadd per term, in order.
__attribute__((noinline)) static float serial_scalar(float x, const int *terms, size_t n) {
    for (size_t k = 0; k < n; ++k) x = x + (float)terms[k];
    return x;
}

struct Job { Word word; std::vector<int> seeds; };

static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
        return false;
    }
    return true;
}

struct Gpu {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> add, fma, mma;
};

static std::vector<Bits> run_scalar(const std::vector<Job> &jobs) {
    std::vector<Bits> out;
    for (const Job &j : jobs) {
        Bits row;
        for (int s : j.seeds) row.push_back(bits_of(serial_scalar((float)s, j.word.data(), j.word.size())));
        out.push_back(row);
    }
    return out;
}

// 32 seeds per tile, one SIMD group per tile.
static bool run_serial32(Gpu &g, id<MTLComputePipelineState> pso, const std::vector<Job> &jobs, std::vector<Bits> &out) {
    std::vector<int> terms;
    Bits seeds;
    for (const Job &j : jobs)
        for (size_t base = 0; base < j.seeds.size(); base += 32)
            for (size_t i = 0; i < 32; ++i) {
                terms.push_back(i < j.word.size() ? j.word[i] : 0);
                const size_t at = base + i < j.seeds.size() ? base + i : j.seeds.size() - 1;
                seeds.push_back(bits_of((float)j.seeds[at]));
            }
    id<MTLBuffer> t = [g.dev newBufferWithBytes:terms.data() length:terms.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> s = [g.dev newBufferWithBytes:seeds.data() length:seeds.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> o = [g.dev newBufferWithLength:seeds.size() * 4 options:MTLResourceStorageModeShared];
    std::memset(o.contents, 0xff, seeds.size() * 4);
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:t offset:0 atIndex:0];
    [e setBuffer:s offset:0 atIndex:1];
    [e setBuffer:o offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(seeds.size() / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    if (!finish(cb)) return false;
    const uint32_t *p = (const uint32_t *)o.contents;
    for (const Job &j : jobs) {
        out.push_back(Bits(p, p + j.seeds.size()));
        p += (j.seeds.size() + 31) / 32 * 32;
    }
    return true;
}

// One word per tile in all eight left rows, eight seeds per tile. All eight output rows must agree.
static bool run_mma(Gpu &g, const std::vector<Job> &jobs, std::vector<Bits> &out) {
    std::vector<float> left, right;
    for (const Job &j : jobs)
        for (size_t base = 0; base < j.seeds.size(); base += 8) {
            for (int r = 0; r < 8; ++r)
                for (size_t k = 0; k < 40; ++k)
                    left.push_back(k == 0 ? 1.0f : k - 1 < j.word.size() ? (float)j.word[k - 1] : 0.0f);
            for (size_t k = 0; k < 40; ++k)
                for (size_t c = 0; c < 8; ++c) {
                    const size_t at = base + c < j.seeds.size() ? base + c : j.seeds.size() - 1;
                    right.push_back(k == 0 ? (float)j.seeds[at] : 1.0f);
                }
        }
    const size_t tiles = left.size() / 320;
    id<MTLBuffer> l = [g.dev newBufferWithBytes:left.data() length:left.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> r = [g.dev newBufferWithBytes:right.data() length:right.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> o = [g.dev newBufferWithLength:tiles * 256 options:MTLResourceStorageModeShared];
    std::memset(o.contents, 0xff, tiles * 256);
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g.mma];
    [e setBuffer:l offset:0 atIndex:0];
    [e setBuffer:r offset:0 atIndex:1];
    [e setBuffer:o offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    if (!finish(cb)) return false;
    const uint32_t *p = (const uint32_t *)o.contents;
    for (const Job &j : jobs) {
        Bits row;
        for (size_t base = 0; base < j.seeds.size(); base += 8, p += 64) {
            for (int q = 1; q < 8; ++q)
                if (std::memcmp(p, p + 8 * q, 32) != 0) {
                    std::fprintf(stderr, "matrix rows of one tile disagree\n");
                    return false;
                }
            for (size_t c = 0; c < 8 && base + c < j.seeds.size(); ++c) row.push_back(p[c]);
        }
        out.push_back(row);
    }
    return true;
}

static std::string hex(const Bits &row) {
    std::string s;
    char b[9];
    for (uint32_t u : row) { std::snprintf(b, sizeof b, "%08x", u); s += b; }
    return s;
}

static std::string digest(const std::vector<Bits> &rows) {
    CC_SHA256_CTX c;
    CC_SHA256_Init(&c);
    for (const Bits &row : rows) { const std::string h = hex(row); CC_SHA256_Update(&c, h.data(), (CC_LONG)h.size()); }
    unsigned char d[32];
    CC_SHA256_Final(d, &c);
    std::string s;
    char b[3];
    for (unsigned char x : d) { std::snprintf(b, sizeof b, "%02x", x); s += b; }
    return s;
}

static std::string ints(const std::vector<int> &v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

static Word repeat(const Word &w, int n) {
    Word out;
    for (int i = 0; i < n; ++i) out.insert(out.end(), w.begin(), w.end());
    return out;
}

// Integers from lo to hi that FP32 can hold exactly at this size.
static std::vector<int> legal(int lo, int hi) {
    std::vector<int> v;
    for (int s = lo; s <= hi; ++s) if (s <= B || s % 2 == 0) v.push_back(s);
    return v;
}

struct Pair { const char *name; Word left, right; std::vector<int> seeds; };

static int gpu_cores() {
    int n = 0;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS) return 0;
    for (io_registry_entry_t e = IOIteratorNext(it); e; e = IOIteratorNext(it)) {
        CFTypeRef v = IORegistryEntrySearchCFProperty(e, kIOServicePlane, CFSTR("gpu-core-count"), kCFAllocatorDefault, kIORegistryIterateRecursively);
        if (v) { CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &n); CFRelease(v); }
        IOObjectRelease(e);
    }
    IOObjectRelease(it);
    return n;
}

static std::string sysctl_text(const char *name) {
    char buf[256] = {0};
    size_t n = sizeof buf - 1;
    return sysctlbyname(name, buf, &n, nullptr, 0) == 0 ? std::string(buf) : std::string("unknown");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) { std::fprintf(stderr, "usage: runner serial.metal\n"); return 2; }
        uint64_t fpcr = 0;
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));

        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        if (!src) { std::fprintf(stderr, "cannot read the Metal source\n"); return 1; }
        Gpu g;
        g.dev = MTLCreateSystemDefaultDevice();
        if (!g.dev) { std::fprintf(stderr, "no Metal device\n"); return 1; }
        g.queue = [g.dev newCommandQueue];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        opt.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> lib = [g.dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { std::fprintf(stderr, "Metal compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        g.add = [g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"serial32_add"] error:&err];
        g.fma = [g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"serial32_fma"] error:&err];
        g.mma = [g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"serial_mma8"] error:&err];
        if (!g.add || !g.fma || !g.mma) { std::fprintf(stderr, "Metal pipeline failed\n"); return 1; }
        if (g.add.threadExecutionWidth != 32 || g.fma.threadExecutionWidth != 32 || g.mma.threadExecutionWidth != 32) {
            std::fprintf(stderr, "SIMD group width is not 32\n");
            return 1;
        }

        const int C = 2 * B;
        std::vector<Pair> pairs = {
            {"up_3_5_order", repeat({3, 5}, 16), repeat({5, 3}, 16), {B - 122}},
            {"down_5_7_order", repeat({-5, -7}, 16), repeat({-7, -5}, 16), {B + 8}},
            {"down_3_5_order", repeat({-3, -5}, 16), repeat({-5, -3}, 16), {B + 4}},
            {"down_1_5_order", {-1, -5}, {-5, -1}, {B + 4}},
            {"phase_trap", {-2, -2, -1, -2, -1}, {-1, -2, -1, -2, -2}, {B + 2}},
            {"phase_trap_multiples_of_4", {-2, -2, -1, -2, -1}, {-1, -2, -1, -2, -2},
             {B, B + 4, B + 8, B + 12, B + 16, B + 20, B + 24, B + 28, B + 32, B + 36, B + 40}},
            {"second_boundary_6_1_1_10_1", {6, 1, 1, 10, 1}, {10, 1, 1, 6, 1}, {C - 4}},
            {"second_boundary_6_5_7_5", {6, 5, 7, 5}, {18, 5}, {C - 16}},
            {"equal_up_f9", {6, 1, 1, 10, 1}, {10, 1, 1, 6, 1}, legal(B - 19, B + 2)},
            {"equal_up_quartet", {6, 5, 7, 5}, {18, 5}, legal(B - 23, B + 2)},
            {"equal_up_1_2", {1, 1, 2, 2, 2, 1}, {2, 2, 1, 1, 2, 1}, legal(B - 9, B + 2)},
            {"equal_down_quartet_5", {-3, -5, -3, -7, -15}, {-3, -15, -5, -3, -7}, legal(B - 40, B + 80)},
            {"equal_down_quartet", {-3, -5, -3, -7}, {-3, -15}, legal(B - 40, B + 80)},
            {"equal_down_1_2", {-1, -1, -2, -1, -2, -2}, {-1, -2, -2, -1, -2, -1}, legal(B - 20, B + 40)},
            {"equal_mixed_5_3", {5, -3, -3, 5, 5}, {-3, 5, -3, 5, 5}, legal(B - 60, B + 60)},
            {"equal_mixed_1_1", {1, 1, -1, 1}, {1, -1, 1, 1}, legal(B - 20, B + 20)},
        };
        const int letters[7][2] = {{-5, -7}, {-3, -5}, {-3, -7}, {-1, -2}, {-2, -4}, {1, 2}, {3, 5}};

        // Jobs in a fixed order: three words per pair (left, right, all terms summed first), then the word panels.
        std::vector<Job> jobs;
        for (const Pair &p : pairs) {
            int l = 0, r = 0;
            for (int a : p.left) l += a;
            for (int a : p.right) r += a;
            if (l != r) { std::fprintf(stderr, "pair with unequal sums\n"); return 1; }
            jobs.push_back({p.left, p.seeds});
            jobs.push_back({p.right, p.seeds});
            jobs.push_back({{l}, p.seeds});
        }
        std::vector<std::vector<int>> panel_seeds;
        for (const auto &a : letters) {
            const int m = std::max(std::abs(a[0]), std::abs(a[1]));
            std::vector<int> seeds;
            if (a[0] < 0) for (int x = 0; x <= 10 * m + 14; x += 2) seeds.push_back(B + x);
            else { for (int x = -10 * m; x <= 0; ++x) seeds.push_back(B + x); seeds.push_back(B + 2); }
            panel_seeds.push_back(seeds);
            for (int code = 0; code < 1024; ++code) {
                Word w;
                for (int i = 9; i >= 0; --i) w.push_back(a[(code >> i) & 1]);
                jobs.push_back({w, seeds});
            }
        }

        const std::vector<Bits> cpu = run_scalar(jobs);
        std::vector<Bits> add, fma, mma;
        if (!run_serial32(g, g.add, jobs, add) || !run_serial32(g, g.fma, jobs, fma) || !run_mma(g, jobs, mma)) return 1;

        const NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
        std::string out = "{\n\"schema\": \"k2.m1max_fp32_witness.v1\",\n";
        out += "\"hardware\": {\"chip\": \"" + sysctl_text("machdep.cpu.brand_string") + "\", \"gpu\": \"" + g.dev.name.UTF8String +
               "\", \"gpu_cores\": " + std::to_string(gpu_cores()) +
               ", \"apple7_family\": " + ([g.dev supportsFamily:MTLGPUFamilyApple7] ? "true" : "false") +
               ", \"apple8_family\": " + ([g.dev supportsFamily:MTLGPUFamilyApple8] ? "true" : "false") +
               ", \"simd_width\": " + std::to_string(g.add.threadExecutionWidth) +
               ", \"macos\": \"" + std::to_string(os.majorVersion) + "." + std::to_string(os.minorVersion) +
               "\", \"fpcr\": " + std::to_string(fpcr) + "},\n";
        out += "\"build\": {\"compiler\": \"" __VERSION__ "\", \"flags\": [\"-std=c++17\", \"-O2\", \"-fno-fast-math\", "
               "\"-ffp-contract=off\", \"-fobjc-arc\"], \"metal_language\": \"3.2\", \"metal_math_mode\": \"safe\", "
               "\"metal_functions\": \"precise\", \"metal_contract\": \"off\"},\n";
        out += "\"arms\": {\"arm64_scalar_fadd\": \"executed\", \"apple7_metal_add\": \"executed\", "
               "\"apple7_metal_fma\": \"executed\", \"apple7_metal_simdgroup_matrix\": \"executed\", "
               "\"amx\": \"untested\", \"neon_vector\": \"untested\", \"cuda\": \"untested\"},\n\"pairs\": [\n";
        size_t at = 0;
        for (size_t i = 0; i < pairs.size(); ++i) {
            const Pair &p = pairs[i];
            Bits seed_bits;
            for (int s : p.seeds) seed_bits.push_back(bits_of((float)s));
            out += "{\"name\": \"" + std::string(p.name) + "\", \"left\": " + ints(p.left) + ", \"right\": " + ints(p.right) +
                   ", \"seeds\": " + ints(p.seeds) + ", \"seed_bits\": \"" + hex(seed_bits) + "\"";
            const std::vector<std::pair<const char *, const std::vector<Bits> *>> arms = {
                {"arm64_scalar_fadd", &cpu}, {"apple7_metal_add", &add}, {"apple7_metal_fma", &fma},
                {"apple7_metal_simdgroup_matrix", &mma}};
            for (const auto &a : arms)
                out += std::string(",\n \"") + a.first + "\": {\"left\": \"" + hex((*a.second)[at]) + "\", \"right\": \"" +
                       hex((*a.second)[at + 1]) + "\", \"sum_first\": \"" + hex((*a.second)[at + 2]) + "\"}";
            out += i + 1 < pairs.size() ? "},\n" : "}\n";
            at += 3;
        }
        out += "],\n\"word_panels\": [\n";
        for (size_t p = 0; p < 7; ++p) {
            auto part = [&](const std::vector<Bits> &v) { return std::vector<Bits>(v.begin() + at, v.begin() + at + 1024); };
            const std::vector<Bits> c = part(cpu), a = part(add);
            auto distinct = [](const std::vector<Bits> &v) { return std::set<Bits>(v.begin(), v.end()).size(); };
            auto rows = [&](const std::vector<Bits> &v) {
                std::string s = "[";
                for (size_t i = 0; i < v.size(); ++i) s += (i ? ",\n\"" : "\n\"") + hex(v[i]) + "\"";
                return s + "]";
            };
            out += "{\"letters\": [" + std::to_string(letters[p][0]) + "," + std::to_string(letters[p][1]) +
                   "], \"length\": 10, \"seeds\": " + ints(panel_seeds[p]) +
                   ", \"distinct_rows\": {\"arm64_scalar_fadd\": " + std::to_string(distinct(c)) +
                   ", \"apple7_metal_add\": " + std::to_string(distinct(a)) +
                   ", \"apple7_metal_fma\": " + std::to_string(distinct(part(fma))) +
                   ", \"apple7_metal_simdgroup_matrix\": " + std::to_string(distinct(part(mma))) +
                   "},\n\"sha256\": {\"arm64_scalar_fadd\": \"" + digest(c) + "\", \"apple7_metal_add\": \"" + digest(a) +
                   "\", \"apple7_metal_fma\": \"" + digest(part(fma)) + "\", \"apple7_metal_simdgroup_matrix\": \"" +
                   digest(part(mma)) + "\"},\n\"arm64_scalar_fadd\": " + rows(c) + ",\n\"apple7_metal_add\": " + rows(a) + "}" +
                   (p + 1 < 7 ? ",\n" : "\n");
            at += 1024;
        }
        out += "]\n}\n";
        std::fwrite(out.data(), 1, out.size(), stdout);
        return std::fflush(stdout) == 0 ? 0 : 1;
    }
}
