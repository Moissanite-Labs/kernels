// Check the complete issue-time vectors emitted by the Python compiler.
#include "dial_compiler_suite/dial_verifier.hpp"
#include <iostream>
#include <vector>

int main() {
    using dial::i64;
    dial::Machine m{};
    int count=0;
    while (std::cin >> std::ws && std::cin.peek() != std::char_traits<char>::eof()) {
        i64 expected;
        if (!(std::cin >> m.n >> m.buffers >> m.read_lat >> m.write_lat
                       >> m.read_ports >> m.write_ports >> m.shared_ports >> expected)) return 1;
        if (!dial::valid(m) || m.n>120) return 1;
        std::vector<i64> r(m.n),w(m.n);
        for (auto &x:r) if (!(std::cin>>x)) return 2;
        for (auto &x:w) if (!(std::cin>>x)) return 3;
        if (dial::verify(m,r,w)!=dial::Fault::none || expected!=w.back()+m.write_lat) return 4;
        ++count;
    }
    if (!std::cin.eof() || !count) return 5;
    std::cout << count << '\n';
}
