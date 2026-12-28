#include "benchmark.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
template<typename T>
void save(const fs::path& path, const std::vector<T>& a) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const T zero{};
    out.write(reinterpret_cast<const char*>(a.empty() ? &zero : a.data()),
              sizeof(T)*std::max<std::size_t>(1,a.size()));
    out.close();
}

int main(int argc, char** argv) {
    using loxo::Words;
    if (argc!=2) throw std::invalid_argument("expected a fresh output directory");
    const unsigned one=1;
    if (*reinterpret_cast<const unsigned char*>(&one)!=1) throw std::runtime_error("need little endian");
    const fs::path root(argv[1]);
    fs::create_directories(root);
    auto folder=[&](const std::string& name) {
        auto path=root/name;
        if (!fs::create_directory(path)) throw std::runtime_error("fixture directory exists");
        return path;
    };
    for (bool fold : {false,true}) for (unsigned bits : {3u,4u}) {
        const auto dir=folder(std::string(fold ? "w80" : "lut")+std::to_string(bits));
        const Trial f(bits,fold);
        const auto& p=f.p;
        save(dir/"params",Words{f.rows,f.cols,bits,p.pairs(),f.experts,f.batch,unsigned(p.data().size()),f.seed});
        save(dir/"meta",p.meta());
        save(dir/"raw",p.data());
        save(dir/"scalar",p.scalar());
        save(dir/"polar",p.polar());
        save(dir/"signs",p.signs());
        save(dir/"x",f.x);
        save(dir/"route",f.route);
        save(dir/"expected",f.expected);
    }
    const auto dir=folder("attn");
    const auto a=make_head(96,64,true,179);
    const auto y=loxo::attention(a);
    save(dir/"params",Words{a.n,a.d,unsigned(a.unit),unsigned(a.gated)});
    save(dir/"q",a.q);
    save(dir/"k",a.k);
    save(dir/"v",a.v);
    save(dir/"beta",a.beta);
    save(dir/"omega",a.omega);
    save(dir/"clock",a.clock);
    save(dir/"expected",y.y);
    save(dir/"label",y.label);
    std::cout<<"fixtures projections=4 attention=1\n";
}
