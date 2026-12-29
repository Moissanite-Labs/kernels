// Step 2: max-plus schedule verifier and O(N) irregular prefetch sizer. C++20, header only, no allocation, no dependencies.
// Model: a read issued at t delivers at t+read_lat; a write issued at t frees its buffer at t+write_lat; ports cap issues per cycle.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace dial {
using i64 = std::int64_t;
inline constexpr i64 kFree = i64{1} << 30;  // "no limit" port count
constexpr i64 cdiv(i64 a, i64 b) { return (a + b - 1) / b; }

struct Machine {
  i64 n, buffers, read_lat, write_lat, read_ports, write_ports, shared_ports = kFree;
};

// Precondition of every function that takes a Machine.
constexpr bool valid(const Machine& m) {
  const auto in = [](i64 x) { return x >= 1 && x <= kFree; };
  return in(m.n) && in(m.buffers) && in(m.read_lat) && in(m.write_lat) && in(m.read_ports) && in(m.write_ports) && in(m.shared_ports);
}

// Earliest start of read i on separate ports, O(1): max_j [ j*hold + floor((i - jB)/P) ] in closed form.
constexpr i64 earliest_read(i64 i, i64 B, i64 hold, i64 P) {
  return B >= P * hold ? i / P : hold * (i / B) + i % B / P;
}
// Free ports, order read 0, write 0, read 1, write 1, ...
constexpr i64 t_simple(const Machine& m) {
  return std::max(m.n * m.read_lat + m.write_lat,
                  cdiv(m.n, m.buffers) * (m.read_lat + m.write_lat) + (m.n - 1) % m.buffers * m.read_lat);
}
// Optimal makespan with separate read and write ports.
constexpr i64 t_optimal(const Machine& m) {
  const i64 h = m.read_lat + m.write_lat;
  return earliest_read(m.n - 1, m.buffers, h, std::min(m.read_ports, m.write_ports)) + h;
}
// Fewest buffers that reach the port ceiling. Separate ports: P(a+b). One shared pool: half that, plus the 2-adic exception.
constexpr i64 saturating_buffers(i64 a, i64 b, i64 P) { return P * (a + b); }
constexpr i64 saturating_buffers_shared(i64 a, i64 b, i64 P) {
  const i64 h = a + b;
  return cdiv(P * h, 2) + ((P % 2 == 1 && h % 2 == 0 && (a & -a) != (b & -b)) ? 1 : 0);
}

enum class Fault : std::uint8_t { none, length, order, data, buffer, port };

// Accepts exactly the legal schedules whose r and w are non-decreasing in tile order. O(n) time, O(1) space.
constexpr Fault verify(const Machine& m, std::span<const i64> r, std::span<const i64> w) {
  if (!valid(m)) return Fault::length;
  const auto n = static_cast<std::size_t>(m.n), B = static_cast<std::size_t>(m.buffers);
  const auto PR = static_cast<std::size_t>(m.read_ports), PW = static_cast<std::size_t>(m.write_ports);
  const auto PS = static_cast<std::size_t>(m.shared_ports);
  if (r.size() != n || w.size() != n || r[0] < 0) return Fault::length;
  for (std::size_t i = 0; i < n; ++i) {
    if (i && (r[i] < r[i - 1] || w[i] < w[i - 1])) return Fault::order;
    if (w[i] < r[i] + m.read_lat) return Fault::data;
    if (i >= B && r[i] < w[i - B] + m.write_lat) return Fault::buffer;
    if ((i >= PR && r[i] == r[i - PR]) || (i >= PW && w[i] == w[i - PW])) return Fault::port;
  }
  if (m.shared_ports < kFree) {  // merge both issue streams and look at every window of PS+1 issues
    std::size_t x = 0, y = 0, run = 0;
    i64 last = -1;
    while (y < n) {
      const i64 t = x < n ? std::min(r[x], w[y]) : w[y];
      run = t == last ? run + 1 : 1;
      if (run > PS) return Fault::port;
      last = t;
      if (x < n && r[x] == t) ++x; else ++y;
    }
  }
  return Fault::none;
}

// Serial read and write stations with per-tile costs (max-plus recurrence). O(n). reads/writes receive start times; returns the end.
constexpr i64 maxplus(std::span<const i64> a, std::span<const i64> b, std::size_t B, bool in_order, std::span<i64> reads, std::span<i64> writes) {
  for (std::size_t i = 0; i < a.size(); ++i) {
    i64 t = i ? reads[i - 1] + a[i - 1] : 0;
    if (i && in_order) t = std::max(t, writes[i - 1]);
    if (i >= B) t = std::max(t, writes[i - B] + b[i - B]);
    reads[i] = t;
    writes[i] = std::max(t + a[i], i ? writes[i - 1] + b[i - 1] : i64{0});
  }
  return a.empty() ? 0 : writes.back() + b.back();
}

// ---- irregular prefetch. need[i] = cycle in which the consumer takes tile i, non-decreasing.

// The old test, min(need[i+B]-need[i]-L-1) >= 0. Necessary for zero stalls, NOT sufficient. Kept to show what it misses.
constexpr bool margin_ok(std::span<const i64> need, std::size_t B, i64 L) {
  for (std::size_t i = B; i < need.size(); ++i)
    if (need[i] - need[i - B] < L + 1) return false;
  return true;
}
enum class Stall : std::uint8_t { startup, port, buffer, order };
struct StallAt { std::size_t tile; Stall why; };

// Full forward plan. Fills issue[] with a zero-stall plan, or names the first tile that must stall and why. O(N).
constexpr std::optional<StallAt> prefetch(std::span<const i64> need, std::size_t B, i64 L, std::size_t P, std::span<i64> issue) {
  for (std::size_t i = 0; i < need.size(); ++i) {
    i64 t = 0;
    Stall why = Stall::startup;
    const auto raise = [&](i64 v, Stall s) { if (v > t) { t = v; why = s; } };
    if (i >= P) raise(issue[i - P] + 1, Stall::port);
    if (i >= B) raise(need[i - B] + 1, Stall::buffer);
    if (i) raise(issue[i - 1], Stall::order);
    if (t + L > need[i]) return StallAt{i, why};
    issue[i] = t;
  }
  return std::nullopt;
}

// Exact repair of any stream: delay the consumer by `lead` cycles once and use `buffers`; then nothing stalls. Both are minimal.
// latest[] receives the latest useful issue times. A negative entry is before cycle 0 until the lead is added. O(N), no search.
struct PrefetchSize { i64 lead; std::size_t buffers; };
constexpr PrefetchSize size_prefetch(std::span<const i64> need, i64 L, std::size_t P, std::span<i64> latest) {
  const std::size_t n = need.size();
  for (std::size_t i = n; i-- > 0;) {
    i64 t = need[i] - L;
    if (n - i > P) t = std::min(t, latest[i + P] - 1);
    if (i + 1 < n) t = std::min(t, latest[i + 1]);
    latest[i] = t;
  }
  std::size_t B = 1, freed = 0;  // freed = number of tiles consumed strictly before latest[i]
  for (std::size_t i = 0; i < n; ++i) {
    while (freed < i && need[freed] < latest[i]) ++freed;
    B = std::max(B, i - freed + 1);
  }
  return {n ? std::max(i64{0}, -latest[0]) : 0, B};
}

static_assert(t_simple({16, 4, 1, 8, 1, 1}) == 39);
static_assert(t_optimal({16, 4, 1, 1, 1, 1}) == 17);
static_assert(t_optimal({16, 4, 4, 1, 1, 1}) == 23);
static_assert(t_optimal({16, 5, 4, 1, 1, 1}) == 20 && saturating_buffers(4, 1, 1) == 5);
static_assert(saturating_buffers_shared(8, 1, 1) == 5 && saturating_buffers_shared(4, 2, 1) == 4 && saturating_buffers_shared(4, 2, 2) == 6);
}  // namespace dial
