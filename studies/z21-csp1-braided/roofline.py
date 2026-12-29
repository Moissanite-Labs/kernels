#!/usr/bin/env python3
"""Logical traffic and roofline scenarios. No accelerator imports."""
import json


def row(m, k=4096, n=4096):
    if min(m,k,n) <= 0 or k % 512 or n % 8:
        raise ValueError("need full H64 octet groups")
    i, j = k//8, n//8
    r, b = (1,128) if m == 1 else (4,32)
    if m % r or i % b:
        raise ValueError("this issue model excludes padded lanes")
    count, tiles = i*j, m//r
    activations, rot = 2*m*(k+n), 4*m*k
    payload, scales, auxiliary = 4*count, 2*count*8//64, i+32
    packed = payload+scales+auxiliary
    weights = {"dense": 2*k*n, "tied": 16*count, "lut4": packed}
    traffic = {key: v+activations+(rot if key == "lut4" else 0)
               for key,v in weights.items()}
    reduction = 8*(b-1)*m*j
    # Before compiler simplification and masked lane effects.
    adds = 20*tiles*count + (19+32+8)*m*count + reduction
    z21 = 21*m*count + adds
    h64, unpack = 8*m*k, 8*count*tiles
    direct = (32+24+8)*m*count + reduction
    ops = dict(dense=2*m*k*n, z21=z21, zorn=direct,
               z21_q=z21+h64+unpack, zorn_q=direct+h64+unpack)
    keys = dict(dense="dense", z21="tied", zorn="tied", z21_q="lut4", zorn_q="lut4")
    ai = {name: f/traffic[keys[name]] for name,f in ops.items()}
    # Source-level references, before coalescing or caching. Excludes H64.
    requested = dict(x=2*m*k*j, codes=4*tiles*count, lut=16*tiles*count,
                     scales=16*tiles*count, y=2*m*n)
    # One 32-lane SIMD group per Metal row and output octet. No row sharing.
    metal_reduction = 8*31*m*j
    metal_q = dict(z21_q=108*count*m+metal_reduction+h64,
                   zorn_q=72*count*m+metal_reduction+h64)
    scenarios = {}
    for host,bw in (("rtx3080",356.5679), ("m1_nominal",400),
                    ("m1_peer_low",302), ("m1_peer_high",352)):
        us = {key: size/(bw*1000) for key,size in traffic.items()}
        # M1 dense compute rate unknown. Use an ideal bandwidth-only comparison.
        td = max(us["dense"], ops["dense"]/(33.722*1e6)) if host=="rtx3080" else us["dense"]
        work = ops if host == "rtx3080" else metal_q
        item = dict(logical_transfer_us=us, dense_scenario_us=td,
                    z21_q_required_TFps=work["z21_q"]/td/1e6,
                    zorn_q_required_TFps=work["zorn_q"]/td/1e6,
                    q_required_GBs=traffic["lut4"]/td/1000)
        if host == "rtx3080":
            for key in ("z21_q","zorn_q"):
                item[key+"_optimistic_us"] = max(us["lut4"], ops[key]/(17.1444*1e6))
        scenarios[host] = item
    return dict(m=m, k=k, n=n, tile_rows=r, lanes=b, weights=weights,
                raw_codes=payload, scale_bytes=scales, signs_and_lut_bytes=auxiliary,
                dense_per_packed_weight_byte=2*k*n/packed,
                logical_bytes=traffic, packed_core_requested_bytes=requested,
                source_flops=ops, source_flops_per_byte=ai, metal_packed_flops=metal_q,
                metal_packed_flops_per_byte={k:v/traffic["lut4"] for k,v in metal_q.items()},
                scenarios=scenarios)


if __name__ == "__main__":
    grid = [row(m) for m in (1,4,8,16,32,64,128,256,1024)]
    case = grid[0]
    if (case["weights"] != {"dense":33554432, "tied":4194304, "lut4":1114656}
            or case["logical_bytes"]["lut4"] != 1147424):
        raise ValueError("inconsistent footprint")
    print(json.dumps(grid, sort_keys=True, indent=2, allow_nan=False))
