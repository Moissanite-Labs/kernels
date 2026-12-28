"""Exact wire-traffic ceilings for one generated token at batch size one.

One synthetic shard holds one billion logical weights. A token visits every
active shard once. The calculation counts headers and packed dictionaries
on each visit. It excludes arithmetic, activations, KV traffic, routing,
initial loading and transfer latency. It does not simulate paging.
"""
import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
import sys

GB = 10**9
GIB = 1 << 30
U32 = (1 << 32) - 1
SHARD = 10**9
FORMATS = ("LUT-4", "LUT-3", "W80-4", "W80-3")
# Total and active shard counts. The sparse case samples three out of 35.
WORKLOADS = {"8B": (8, 8), "14B": (14, 14), "35B-A3B": (35, 3)}


@dataclass(frozen=True)
class Device:
    name: str
    capacity: int
    peak: int
    unified: bool


# Capacity is an input assumption. GB/s is decimal, GiB is binary.
DEVICES = (
    Device("RTX 3080", 8 * GIB, 760 * GB, False),
    Device("H200", 141 * GB, 4800 * GB, False),
    Device("M1 Max", 64 * GIB, 400 * GB, True),
)


@dataclass(frozen=True)
class Packet:
    weights: int
    padded_weights: int
    pairs_per_id: int
    code_bits: int
    meta_bytes: int
    frame_bytes: int
    dictionary_bytes: int

    @property
    def tail_bits(self):
        return -self.code_bits % 8

    @property
    def size(self):
        return ((self.code_bits + self.tail_bits) // 8 + self.meta_bytes
                + self.frame_bytes + self.dictionary_bytes)


def packet(codec, n=SHARD):
    """Cost one packet. Pad to complete groups, then to a whole last byte."""
    if codec not in FORMATS or type(n) is not int or not 0 < n <= U32:
        raise ValueError("invalid codec or weight count")
    width = int(codec[-1])
    if codec.startswith("LUT"):
        groups = (n + 63) // 64
        return Packet(n, groups * 64, 0, groups * 64 * width, groups * 2, 24, 0)
    # M1 stores the *padded* count as uint32. Re-evaluate the layout if
    # padding a short packet would cross the 10,000 weight threshold.
    pairs = 6 if width == 3 else 3
    if n + (-n % (2 * pairs)) >= 10000:
        pairs = 6 - width
    padded = n + (-n % (2 * pairs))
    if padded > U32:
        raise ValueError("split before padding the W80 packet")
    groups = padded // (2 * pairs)
    return Packet(n, padded, pairs, groups * (7 + 3 * pairs), 0, 20, 80 * 4)


def decimal(rate):
    """Display only. Round a nonnegative rational to six decimals, half up."""
    units, rem = divmod(rate.numerator * 10**6, rate.denominator)
    units += int(2 * rem >= rate.denominator)
    return f"{units // 10**6}.{units % 10**6:06d}"


def predict(device, workload, codec, *, reserve_gib=2, efficiency=Fraction(1),
            pcie_gbps=Fraction(24), miss_fraction=None):
    """Return a CSV row. The optional miss rate applies to discrete devices.

    Without an override, a fixed cache stores as much of the full weight set
    as fits. Uniform selection makes the missing share the uncached fraction.
    Round the expected transfer up to a byte. A forced rate cannot reduce
    transfers below the number of active bytes that exceed the cache limit.
    Host fills use a staging window in the reserve and incur a device write.
    """
    if workload not in WORKLOADS or type(device.capacity) is not int or type(device.peak) is not int:
        raise ValueError("unknown workload or invalid device")
    if efficiency is None or pcie_gbps is None:
        raise ValueError("need efficiency and bandwidth")
    for x in (efficiency, pcie_gbps, miss_fraction):
        if x is not None and type(x) not in (int, Fraction):
            raise ValueError("supply exact rates as integers or Fractions")
    if not (0 < efficiency <= 1 and pcie_gbps > 0 and device.peak > 0):
        raise ValueError("need 0 < efficiency <= 1 and positive bandwidth")
    if miss_fraction is not None and not 0 <= miss_fraction <= 1:
        raise ValueError("miss fraction must be in [0,1]")
    if type(reserve_gib) is not int or not 0 <= reserve_gib * GIB < device.capacity:
        raise ValueError("reserve must leave positive memory capacity")

    total_shards, active_shards = WORKLOADS[workload]
    part = packet(codec)
    total = part.size * total_shards
    active = part.size * active_shards
    available = device.capacity - reserve_gib * GIB
    cache_limit = min(total, available)
    if device.unified and total > available:
        raise ValueError("weight set exceeds unified memory, paging is outside the model")

    if device.unified:
        policy, requested = "unified", Fraction(0)
    elif miss_fraction is None:
        policy, requested = "uniform", Fraction(total - cache_limit, total)
    else:
        policy, requested = "forced", Fraction(miss_fraction)
    required = max(Fraction(active - cache_limit, active), requested)
    missed = ceil(required * active)
    bus = 0 if device.unified else Fraction(pcie_gbps) * GB
    host_time = Fraction(missed, bus) if missed else Fraction(0)
    memory_time = Fraction(active + missed, device.peak) / efficiency

    # Serial and fully overlapped resources bracket the assumed transfer
    # schedule. Both are ideal bandwidth calculations, not timings.
    serial = 1 / (memory_time + host_time)
    overlap = 1 / max(memory_time, host_time)
    return {
        "device": device.name, "workload": workload, "codec": codec,
        "total_packets": total_shards, "active_packets": active_shards,
        "weights_per_packet": part.weights, "pairs_per_id": part.pairs_per_id,
        "pad_weights_per_packet": part.padded_weights - part.weights,
        "tail_bits_per_packet": part.tail_bits, "code_bits_per_packet": part.code_bits,
        "meta_B_per_packet": part.meta_bytes, "frame_B_per_packet": part.frame_bytes,
        "book_B_per_packet": part.dictionary_bytes, "packet_B": part.size,
        "total_B": total, "active_B": active, "capacity_B": device.capacity,
        "reserve_B": reserve_gib * GIB, "cache_limit_B": cache_limit,
        "peak_B_s": device.peak, "efficiency": efficiency, "pcie_B_s": bus,
        "miss_policy": policy, "requested_miss_fraction": requested,
        "effective_miss_fraction": Fraction(missed, active), "miss_B": missed,
        "device_B": active + missed, "device_s": memory_time, "pcie_s": host_time,
        "local_peak_tok_s": Fraction(device.peak, active),
        "overlap_ceiling_tok_s": overlap, "serial_ceiling_tok_s": serial,
        "serial_ceiling_tok_s_decimal": decimal(serial),
    }


def write_csv(stream, **options):
    # Compute all rows before writing so invalid configurations emit no prefix.
    rows = [predict(device, workload, codec, **options)
            for device in DEVICES for workload in WORKLOADS for codec in FORMATS]
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def rational(text):
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("expected a rational number") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve-gib", type=int, default=2,
                        help="whole GiB held out on each device (default 2)")
    parser.add_argument("--pcie-gbps", "--pcie-GB-s", type=rational, default=Fraction(24),
                        help="effective one-way PCIe GB/s, decimal bytes (default 24)")
    parser.add_argument("--efficiency", type=rational, default=Fraction(1),
                        help="fraction of peak local bandwidth (default 1)")
    parser.add_argument("--miss-fraction", type=rational,
                        help="force discrete cache misses, subject to capacity (default uniform)")
    args = parser.parse_args()
    try:
        write_csv(sys.stdout, **vars(args))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
