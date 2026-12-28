#include "../src/cpp/projection.hpp"
#include <iomanip>
#include <iostream>
#include <string>

namespace {
using sphere::Bytes;
using sphere::Floats;
using sphere::Packed;
using Doubles = std::vector<double>;

void expect(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct Reader {
    const Bytes& raw;
    std::size_t bit;
    unsigned read(unsigned n) {
        unsigned x = 0;
        for (unsigned j = 0; j < n; ++j, ++bit)
            x += unsigned((raw.at(bit / 8) >> (bit % 8)) & 1) << j;
        return x;
    }
};

// Matrix form H_ij = (-1)^popcount(i&j) / 8, independent of the fast transform.
using Walsh = std::array<std::array<double, 64>, 64>;
Walsh walsh() {
    Walsh h{};
    for (unsigned i = 0; i < 64; ++i)
        for (unsigned j = 0; j < 64; ++j) {
            double s = .125;
            for (unsigned bits = i & j; bits; bits &= bits - 1) s = -s;
            h[i][j] = s;
        }
    return h;
}

// Decode the wire directly in double precision and rebuild it from the
// individual fields. The fixed tables are shared in their original precision.
Doubles decode64(const Bytes& wire, const Packed& p) {
    Doubles w(std::size_t(p.rows()) * p.cols());
    if (p.pairs()) {
        const unsigned bits = wire[2];
        const unsigned pairs = w.size() < 10000 ? (bits == 3 ? 6 : 3) : 6 - bits;
        expect(pairs == p.pairs(), "W80 pair grouping");
        Reader in{wire, 64};
        const std::uint64_t lo = in.read(32);
        const std::uint64_t raw = lo + (std::uint64_t(in.read(32)) << 32);
        double peak;
        std::memcpy(&peak, &raw, sizeof(peak));
        std::array<std::uint16_t, 160> book{};
        for (auto& u : book) u = std::uint16_t(in.read(16));
        std::vector<unsigned> codes;
        for (std::size_t i = 0; i < w.size();) {
            const unsigned id = in.read(7);
            unsigned code = id;
            for (unsigned j = 0; j < pairs; ++j) {
                double a = (book.at(2*std::size_t(id)) / 65535.) * peak;
                double b = (book.at(2*std::size_t(id) + 1) / 65535.) * peak;
                const unsigned f = in.read(3);
                code |= f << (7 + 3 * j);
                if (f & 1) std::swap(a, b);
                w.at(i++) = (f & 2) ? -a : a;
                w.at(i++) = (f & 4) ? -b : b;
            }
            codes.push_back(code);
        }
        expect(sphere::pack_w80(unsigned(w.size()), bits, peak, book, codes) == wire,
               "W80 byte round trip");
        return w;
    }
    static const Walsh h = walsh();
    const unsigned bits = wire[4];
    Reader header{wire, 128};
    const unsigned seed = header.read(32);
    std::mt19937 rng(seed);
    Doubles signs(p.cols());
    for (double& s : signs) s = 2. * (rng() % 2) - 1.;
    const auto& t = sphere::detail::tables(bits);
    Reader meta{wire, 24 * 8}, codes{wire, 24 * 8 + w.size() / 4};
    sphere::Words heads;
    Bytes ids(w.size());
    for (std::size_t g = 0; g < w.size() / 64; ++g) {
        const unsigned mant = meta.read(9), exp = meta.read(5), mode = meta.read(2);
        heads.push_back(std::uint16_t(mant + 512 * exp + 16384 * mode));
        const double gain = (exp ? 1. + mant / 512. : mant / 512.) *
                            std::exp2(exp ? int(exp) - 15 : -14);
        double z[64];
        for (unsigned j = 0; j < 64; ++j) ids[64 * g + j] = std::uint8_t(codes.read(bits));
        for (unsigned j = 0; j < 64; ++j) {
            const auto first = 64 * g + (j & ~1u);
            const auto index = ids[first] + (unsigned(ids[first + 1]) << bits);
            z[j] = mode >= 2 ? t.polar.at(2*std::size_t(index) + j % 2) : t.scalar.at(ids[64 * g + j]);
        }
        for (unsigned j = 0; j < 64; ++j) {
            double v = z[j];
            if (mode % 2) {
                v = 0;
                for (unsigned k = 0; k < 64; ++k) v += h[j][k] * z[k];
                v *= signs[(64 * g + j) % p.cols()];
            }
            w[64 * g + j] = gain * v;
        }
    }
    expect(sphere::pack_lut(p.rows(), p.cols(), bits, seed, heads, ids) == wire,
           "LUT byte round trip");
    return w;
}

struct Stats {
    unsigned cases = 0, gemv = 0, tails = 0;
    std::size_t outputs = 0, mismatches = 0;
    double worst = 0;
};

Doubles verify(Stats& stats, const Bytes& wire, const Packed& p,
               const Floats& x, unsigned batch) {
    const auto dense = decode64(wire, p);
    const auto ref = sphere::reference(p, x, batch);
    const auto y = sphere::project(p, x, batch);
    expect(ref.size() == y.size() && y.size() == std::size_t(batch) * p.rows(), "shape");
    Doubles oracle(y.size());
    double error = 0, signal = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const std::size_t row = i % p.rows(), b = i / p.rows();
        for (unsigned k = 0; k < p.cols(); ++k)
            oracle[i] += dense[row * p.cols() + k] * double(x[b * p.cols() + k]);
        const double e = double(y[i]) - oracle[i];
        error += e * e;
        signal += oracle[i] * oracle[i];
        stats.mismatches += std::memcmp(&ref[i], &y[i], sizeof(float)) != 0;
    }
    expect(std::isfinite(error) && std::isfinite(signal), "non-finite result");
    expect(signal || !error, "nonzero output for a zero oracle");
    const double rel = signal ? std::sqrt(error / signal) : 0.;
    expect(rel < 1.e-6, "FP64 relative error");
    expect(stats.mismatches == 0, "FP32 FMA disagreement");
    stats.worst = std::max(stats.worst, rel);
    stats.outputs += y.size();
    ++stats.cases;
    stats.gemv += batch == 1;
    stats.tails += p.cols() % 64 != 0;
    return oracle;
}

void seal(Bytes& b, bool w80) {
    if (w80) sphere::detail::put(b, b.size() - 4, 4, sphere::detail::fnv(b));
    else sphere::detail::put(b, 20, 4, sphere::detail::crc(b));
}

// The first 16 cases exercise degenerate inputs, boundary shapes and scales.
// Every fourth subsequent group of four cases has one large activation spike
// per vector. Its empirical Pearson kurtosis is checked before projection.
double kurtosis(const float* x, unsigned n) {
    double mean = 0, m2 = 0, m4 = 0;
    for (unsigned i = 0; i < n; ++i) mean += x[i] / double(n);
    for (unsigned i = 0; i < n; ++i) {
        const double d = double(x[i]) - mean;
        m2 += d * d;
        m4 += d * d * d * d;
    }
    return n * m4 / (m2 * m2);
}

void sweep(Stats& stats, bool w80, unsigned bits) {
    std::mt19937 rng(12791 + 3 * unsigned(w80) + bits);
    unsigned spikes = 0;
    for (unsigned i = 0; i < 256; ++i) {
        const unsigned batch = 1 + i % 4;
        unsigned rows = w80 ? 12 * (2 + rng() % 5) : 24 + rng() % 32;
        unsigned cols = w80 ? 65 + rng() % 176 : 64 * (1 + rng() % 4);
        if (w80 && i < 4) {
            rows = 12;
            cols = 1 + 2 * i;
        }
        if (i == 15) {
            rows = 96;
            cols = 1024;
        }
        auto wire = sphere::sample_bytes(rows, cols, bits, w80, rng());
        if (i >= 4 && i <= 9) {
            if (w80) {
                const double scale = std::ldexp(1., int(i) * 19 - 124);
                std::uint64_t u;
                std::memcpy(&u, &scale, sizeof(u));
                sphere::detail::put(wire, 8, 8, u);
                if (i == 4) std::fill(wire.begin() + 16, wire.begin() + 336, 0);
            } else {
                constexpr unsigned scales[] = {0, 1, 511, 512, 15871, 15360};
                for (unsigned g = 0; g < rows * cols / 64; ++g)
                    sphere::detail::put(wire, 24 + std::size_t(g) * 2, 2, scales[i - 4] | ((g % 4) << 14));
            }
            seal(wire, w80);
        }
        auto p = w80 ? sphere::parse_w80(wire, rows, cols) : sphere::parse_lut(wire);
        Floats x(std::size_t(batch) * cols);
        for (auto& v : x) v = float(int(rng() % 65537) - 32768) / 32768.f;
        if (i == 0) std::fill(x.begin(), x.end(), 0.f);
        if (i == 1) std::fill(x.begin(), x.end(), 1.f);
        if (i == 2)
            for (unsigned j = 0; j < x.size(); ++j) x[j] = (j % 2) ? 1.f : -1.f;
        if (i == 3) {
            std::fill(x.begin(), x.end(), -0.f);
            for (unsigned b = 0; b < batch; ++b) x[std::size_t(b) * cols + (b % 2 ? cols - 1 : 0)] = 1;
        }
        if (i >= 10 && i <= 14)
            for (auto& v : x) v = std::ldexp(v, (int(i) - 12) * 30);
        if (i >= 16 && (i / 4) % 4 == 0) {
            ++spikes;
            for (unsigned b = 0; b < batch; ++b) {
                float* v = x.data() + std::size_t(b) * cols;
                const unsigned at = rng() % cols;
                v[at] = rng() % 2 ? -256.f : 256.f;
                expect(kurtosis(v, cols) > 50., "insufficient kurtosis");
            }
        }
        verify(stats, wire, p, x, batch);
    }
    expect(spikes == 60, "high kurtosis coverage");
}

// Each of these independent packets has four rows. The SM4A packets use
// all four modes. The M1 packets came from fitting folded pairs with ten
// centroid updates. Expected dots use the original binary64 decoders.
struct Fixture {
    const char* hex;
    std::array<double, 4> expected;
};
constexpr Fixture fixtures[] = {
  {
    "534d344103004000040000004000000015cd5b07878e9261001ac05a809b20dc"
    "730db1d5887556313c2c090afa2993d118b6e3e1e41533896fe07e0b5f20ee4b"
    "7cb1ee656e8553d573f210435b9ad3358420f15d7e07f7add65d56a99ab614b9"
    "afb30e18a60379d3dfbfabd15c371299048c608313cd8489e05adc2ca4ddfc24",
    {1.2055808271874999, -2.4457386759179687, -1.7939092416048201, 1.3958281197570175}
  },
  {
    "534d344104004000040000004000000015cd5b0778d732ed001ac05a809b20dc"
    "c0e764a4d9643e0c1c9d03d3ae85179bb49e44d2512e2b485ea6a2cb9952ecd4"
    "9386a0e78d665d56fc0e14c6d29cadb4966561ea36e05d0f048331d0e5aefedb"
    "d024179e7feb5ba6d18931c642af0d444cbf152c3f8d3de69d01922fcbd2cd17"
    "d5a41129e47caff0584e5c9e5c872a7f3f3270b995f3c3ed5c018bac6eb9a9f2",
    {0.83405685424804688, -1.4185076951980591, -0.37301719780378478, -3.6455412320998315}
  },
  {
    "4d310300cc0300000000000000811340c2a96e64dcd51f27b3cded640b7c9834"
    "88e3385c90ad9345379c544805bf5671918e683fcab8f25debaee55a97cc383d"
    "e2c20c8b61c10d53aa87bc4aab92534d4e84b01e3fd0d67a0ad3167111a0805d"
    "bbb5ca49c79b866c90ab8c2c7277fe44c485dc3ad2c6bc29fec41b3e29aaee7e"
    "6fa3d7674eab1136a2c8ab6e6dcf5c25a7b81e55347e083d23c68a6cc1b78966"
    "91ba6570f4b1d35fc8d7877bc6b3a475bf708e32d1d3da8300cf83506db23a67"
    "fec7cd3755a33977848f6b56cc9c0859bdbbd07439bda741b4c2ef7502818043"
    "08d22b5a839c0661a1a661436172a741408d604ec5c7214415ae9e6f9ab3c74f"
    "46c41562f0cfa67c77b7d56cd1b91a5cb8bd3f50e0b7934f9191304be7d28064"
    "39ca65712ba6d969d49e014345ab9c46bdb20f5520b62f68a7bcf37784b8ce51"
    "43a8866646ce9578f79c805b9ab600481cd609416a875f7e46a964d8080c585b"
    "216ca0246bcd55688611e60f6e1770a224b123ccb4b91316ff27b77b11907e9a"
    "e74d19e7c17464ee4c9880c6f1173920f2536373c23089019b6ffeacb94f4a91"
    "0e104512a8717b410198f7a9988e28145e97c4fd80f40a30a7757934afede024"
    "1fd85ef7e80e77826fbe2666ad3cac9c0a8abb9c8aab17ea066b1cd5f351fc5c"
    "0aa99fcd427e2affe992301ee65c1c836d23de833422749960431640c623944e"
    "84d8571c5130516b3ad492b81c65d5110b2c820ad99882fa26efef6656422acd"
    "d913907bf7dade42f6c43692f7f35621653e60d848e57d8c02a93474eb116c54"
    "ed8383bea5f291859021902d5b01e94a5592",
    {42.505233824952498, -9.1708174084056431, 0.68443912253769668, 6.4416172210653766}
  },
  {
    "4d310400ec01000000000000007c134002a2ab2ec19c5f87b5a9074597b6fe77"
    "b6b8c056fbd5a97a803d3319c6e00d40f89bf56a75925051087e422ebadb5404"
    "bcb9d67ee0b2101b4cc1eb9df378be2064a1d517ce8fde7113c1b0865ac32c44"
    "e09add55d87f254c6ab2623465630525ab79b6247ed2a2b789727841ecac1c57"
    "5f9d424411c0ca2e9d8b2e2bf4a6bd3ba19e1926cda8b87734ecfb6b58845863"
    "46dabb900cc7fb74039b625ebb52c82d696c473d7fd12d67c3b85d8a4897695f"
    "99775a4ee2c54f3744ce6f887f63e335b5b4ce617cdebc168ead5c4d63afbe20"
    "f1796a3b34c0ae6637d9e57f2a90e94892c177a513b63847549eda7e6ebb6452"
    "58847020e4987c465ec5777dedd19a7db67a203009913f4c13a9b02e02af192f"
    "ccdb6d94d1c09d899a86d25f759fee5369a3ae475f917d4e069e738a9d75ea1e"
    "b2a84e7eeeab224999a1538b62b45176204680281cf397d5c90045470a189543"
    "849abbb6ab209232c09b116037c5ba58bf97a8e6995d4444c3e1935c1a5b8359"
    "b4e3c752094594f64627b81e1868cdb822edb563051536674f0c1ed6420d81b7"
    "8fb6a00d1d112c96aed7bcc9c9a825100d4e8c5c0ee6295cce87275f9b2439a5"
    "3dab4cfab3692a2587f1a1beb0bd08e3b1072668afe5b217c8572d43967f4a22"
    "be4024090242a3f18b8ac1bf86521047cb741fb7b776e28e",
    {-16.557263707936361, -1.5383413547508011, 5.5473078145563894, -1.7189076008108741}
  },
};

void golden(Stats& stats) {
    for (const auto& f : fixtures) {
        Bytes wire;
        const std::string hex(f.hex);
        for (std::size_t i = 0; i < hex.size(); i += 2)
            wire.push_back(std::uint8_t(std::stoul(hex.substr(i, 2), nullptr, 16)));
        const auto p = wire[0] == 'M'
            ? sphere::parse_w80(wire, 4, unsigned(sphere::detail::get(wire, 4, 4)) / 4)
            : sphere::parse_lut(wire);
        Floats x(p.cols());
        for (unsigned j = 0; j < p.cols(); ++j) x[j] = (int(j % 19) - 7) / 16.f;
        const auto sums = verify(stats, wire, p, x, 1);
        for (unsigned i = 0; i < 4; ++i)
            expect(std::abs(sums[i] - f.expected[i]) < 1.e-12, "wire compatibility");
    }
}

template<class F>
void reject(unsigned& count, F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        ++count;
        return;
    }
    throw std::runtime_error("accepted invalid input");
}

void tamper() {
    unsigned flips = 0, malformed = 0, inputs = 0;
    for (bool w80 : {false, true}) for (unsigned bits : {3u, 4u}) {
        const unsigned cols = w80 ? 12u : 64u;
        auto bytes = sphere::sample_bytes(1, cols, bits, w80, 1234);
        auto parse = [&] {
            return w80 ? sphere::parse_w80(bytes, 1, cols) : sphere::parse_lut(bytes);
        };
        const auto p = parse();
        for (auto& u : bytes)
            for (unsigned k = 0; k < 8; ++k) {
                u ^= 1u << k;
                reject(flips, parse);
                u ^= 1u << k;
            }
        const auto original = bytes;
        bytes.pop_back();
        reject(malformed, parse);
        bytes = original;
        bytes.push_back(0);
        reject(malformed, parse);
        auto bad = [&](unsigned off, unsigned n, std::uint64_t value) {
            bytes = original;
            sphere::detail::put(bytes, off, n, value);
            seal(bytes, w80);
            reject(malformed, parse);
        };
        bad(0, 1, 0);
        if (w80) {
            bad(2, 1, 2);
            bad(3, 1, 1);
            bad(4, 4, 11);
            bad(8, 8, 0);
            bad(8, 8, 0xbff0000000000000ull);
            bad(8, 8, 0x7ff8000000000000ull);
            bad(8, 8, 0x7ff0000000000000ull);
            bad(8, 8, 0x7fefffffffffffffull);
            bad(16, 4, 0xffff0000u);
            bad(336, 1, 80);
            if (bits == 3) bad(339, 1, 128);
        } else {
            bad(4, 1, 5);
            bad(5, 1, 1);
            bad(6, 2, 32);
            bad(8, 4, 0);
            bad(8, 4, UINT32_MAX);
            bad(12, 4, 63);
            bad(24, 2, 31 << 9);
        }
        reject(inputs, [&] { sphere::project(p, {}, 0); });
        reject(inputs, [&] { sphere::reference(p, Floats(cols - 1), 1); });
        reject(inputs, [&] {
            sphere::project(p, Floats(cols, std::numeric_limits<float>::infinity()), 1);
        });
    }
    reject(inputs, [] { sphere::pack_lut(1, 64, 3, 0, {0}, Bytes(64, 8)); });
    reject(inputs, [] { sphere::pack_w80(12, 3, 1., {}, {80}); });
    reject(inputs, [] { sphere::sample(1, 64, 3, true, 0); });
    std::cout << "rejected_single_bit=" << flips << " malformed=" << malformed
              << " invalid_inputs=" << inputs << '\n';
}
} // namespace

int main() try {
    Stats stats;
    for (bool w80 : {false, true}) for (unsigned bits : {3u, 4u}) sweep(stats, w80, bits);
    golden(stats);
    std::cout << std::setprecision(12)
              << "projection_cases=" << stats.cases << " gemv=" << stats.gemv
              << " gemm=" << stats.cases - stats.gemv << " unaligned_K=" << stats.tails
              << " edge=64 random=720 high_kurtosis=240 golden=4\n"
              << "outputs=" << stats.outputs << " fp32_bit_mismatches=" << stats.mismatches
              << " max_fp64_relative_l2=" << stats.worst << '\n';
    tamper();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "projection failure: " << e.what() << '\n';
    return 1;
}
