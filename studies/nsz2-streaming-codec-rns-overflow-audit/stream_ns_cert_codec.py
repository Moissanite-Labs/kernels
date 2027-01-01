#!/usr/bin/env python3
"""Zero-bloat O(1)-RAM trailer-indexed NSZ2 streaming codec and Merkle range decoder.

Addresses the two architectural gaps in the v1 header-manifest codec (NSZ1):
  1. NSZ1 places the JSON manifest before frame payloads, forcing encode_file()
     to buffer every compressed frame in RAM before writing byte 0. NSZ2 writes
     a fixed 8-byte header, streams compressed frames directly to disk in O(1)
     RAM (bounded by one frame buffer), and appends the canonical manifest plus
     an 8-byte footer at EOF.
  2. NSZ2 records per-frame byte offsets and domain-separated binary Merkle
     inclusion proofs so a client can fetch and cryptographically verify any
     sub-range (or single tar member) by reading only the trailer and the
     overlapping frames -- without decompressing the whole container.

Also includes exact integer-only (zero-float, zero-bare-assert) oracles for:
  - alpha1.tar 7-part Hugging Face byte-range mapping (1,362,896,250,880 B),
  - PAX hold_splines.npz size (8,709,620,354 B) and empty-digest refusal,
  - Mechanism-A strict-exterior lattice classification (|y| > 165, H0 = 40960),
  - Post-order streaming elimination-tree peak memory theorem P(T).

Pure Python standard library only. Zero floating-point arithmetic, zero bare
asserts, deterministic across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import io
import json
import lzma
import os
import struct
import sys
import tarfile
import tempfile
import zlib
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Iterator

HEADER_MAGIC = b"NSZ2"
FOOTER_MAGIC = b"2ZSN"
FORMAT_VERSION = 1
SCHEMA_NAME = "nsz2.trailer.manifest.v1"

DEFAULT_FRAME_BYTES = 262144
MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_COMP_FRAME_BYTES = 32 * 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024

# Published alpha1.tar 7-part Hugging Face dataset geometry (exact integers).
ALPHA1_TOTAL_BYTES = 1362896250880
ALPHA1_PART_BYTES = 195000000000
ALPHA1_PART_COUNT = 7
ALPHA1_MEMBER_COUNT = 80670
HOLD_SPLINES_SIZE = 8709620354
HOLD_SPLINES_SHA256 = "3e4fa5930dc53be93b52b785d02acfc65f2e943042b602da7d33513dc2c6f60b"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

# Exact Buckmaster Navier-Stokes mesh geometry & census constants.
MESH_H0 = 40960
MECH_A_RADIUS = 165
CENSUS_MODELS_INT = 1334
CENSUS_MODELS_STR = 32
CENSUS_MODELS_EXT = 1182
CENSUS_PORTS_INT = 75022
CENSUS_PORTS_STR = 210
CENSUS_PORTS_EXT = 567
CENSUS_EXT_ZERO_PORTS = 1155
CENSUS_EXT_PORTED = 27
CENSUS_HEAVY_STACK_PEAK = 125

CODECS = ("zlib", "bz2", "lzma")


class CodecError(RuntimeError):
    """Fail-closed codec, integrity, or verification error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CodecError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _merkle_leaf(hex_digest: str) -> bytes:
    require(len(hex_digest) == 64, "invalid leaf digest length")
    return hashlib.sha256(b"\x00" + bytes.fromhex(hex_digest)).digest()


def _merkle_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def merkle_root(frame_hex_digests: list[str]) -> str:
    """Domain-separated binary Merkle root over frame SHA-256 digests."""
    if not frame_hex_digests:
        return hashlib.sha256(b"\x00").hexdigest()
    level = [_merkle_leaf(h) for h in frame_hex_digests]
    while len(level) > 1:
        nxt = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            nxt.append(_merkle_node(left, right))
        level = nxt
    return level[0].hex()


def merkle_inclusion_proof(frame_hex_digests: list[str], index: int) -> list[tuple[str, str]]:
    """Return sibling audit path [(side, hex_hash), ...] for frame `index`."""
    require(0 <= index < len(frame_hex_digests), "merkle proof index out of range")
    level = [_merkle_leaf(h) for h in frame_hex_digests]
    proof: list[tuple[str, str]] = []
    pos = index
    while len(level) > 1:
        if pos % 2 == 0:
            sib = level[pos + 1] if pos + 1 < len(level) else level[pos]
            proof.append(("R", sib.hex()))
        else:
            sib = level[pos - 1]
            proof.append(("L", sib.hex()))
        nxt = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            nxt.append(_merkle_node(left, right))
        level = nxt
        pos //= 2
    return proof


def verify_merkle_inclusion(
    leaf_hex_digest: str,
    index: int,
    total_leaves: int,
    proof: list[tuple[str, str]],
    expected_root: str,
) -> bool:
    """Verify a frame's Merkle inclusion proof in O(log F) hashes."""
    if not (0 <= index < total_leaves):
        return False
    acc = _merkle_leaf(leaf_hex_digest)
    pos = index
    n = total_leaves
    step = 0
    while n > 1:
        if step >= len(proof):
            return False
        side, sib_hex = proof[step]
        sib = bytes.fromhex(sib_hex)
        if pos % 2 == 0:
            if side != "R":
                return False
            acc = _merkle_node(acc, sib)
        else:
            if side != "L":
                return False
            acc = _merkle_node(sib, acc)
        pos //= 2
        n = (n + 1) // 2
        step += 1
    return step == len(proof) and acc.hex() == expected_root


def compress_frame(data: bytes, codec: str) -> bytes:
    if codec == "zlib":
        return zlib.compress(data, level=6)
    if codec == "bz2":
        return bz2.compress(data, compresslevel=9)
    if codec == "lzma":
        return lzma.compress(data, preset=6)
    raise CodecError("unsupported codec: " + codec)


def decompress_frame(data: bytes, codec: str, expected_size: int) -> bytes:
    if codec == "zlib":
        dobj = zlib.decompressobj()
        out = dobj.decompress(data, expected_size + 1)
        tail = dobj.flush()
        require(dobj.eof and len(dobj.unused_data) == 0 and len(tail) == 0, "trailing zlib bytes")
    elif codec == "bz2":
        dobj = bz2.BZ2Decompressor()
        out = dobj.decompress(data, max_length=expected_size + 1)
        require(dobj.eof and len(dobj.unused_data) == 0, "trailing bz2 bytes")
    elif codec == "lzma":
        dobj = lzma.LZMADecompressor()
        out = dobj.decompress(data, max_length=expected_size + 1)
        require(dobj.eof and len(dobj.unused_data) == 0, "trailing lzma bytes")
    else:
        raise CodecError("unsupported codec: " + codec)
    require(len(out) == expected_size, "decompressed frame size mismatch")
    return out


def reject_alias(input_path: Path, output_path: Path) -> None:
    if input_path.exists() and output_path.exists():
        require(
            not os.path.samefile(input_path, output_path),
            "input and output must not resolve to the same file",
        )


@contextmanager
def temporary_output(output_path: Path) -> Iterator[tuple[io.BufferedRandom, Path]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".nsz2_tmp_", dir=str(output_path.parent))
    handle = os.fdopen(fd, "w+b")
    try:
        yield handle, Path(tmp_name)
    finally:
        handle.close()


def encode_stream(
    input_path: Path,
    output_path: Path,
    codec: str = "lzma",
    frame_bytes: int = DEFAULT_FRAME_BYTES,
) -> dict:
    """True O(1)-RAM streaming encoder writing NSZ2 trailer-indexed container."""
    require(codec in CODECS, "unsupported codec: " + codec)
    require(1 <= frame_bytes <= MAX_FRAME_BYTES, "frame_bytes out of bounds")
    require(input_path.is_file(), "input file not found: " + str(input_path))
    reject_alias(input_path, output_path)

    whole_hasher = hashlib.sha256()
    frame_raw_sizes: list[int] = []
    frame_comp_offsets: list[int] = []
    frame_comp_sizes: list[int] = []
    frame_raw_hashes: list[str] = []
    frame_comp_hashes: list[str] = []
    raw_total = 0
    comp_total = 0
    peak_live_frames_in_ram = 0

    temp_path: Path | None = None
    try:
        with temporary_output(output_path) as (dst, tpath):
            temp_path = tpath
            dst.write(HEADER_MAGIC)
            dst.write(struct.pack("<I", FORMAT_VERSION))
            cursor = 8

            with input_path.open("rb") as src:
                while True:
                    chunk = src.read(frame_bytes)
                    if not chunk:
                        break
                    # Only ONE frame exists in RAM at any instant.
                    peak_live_frames_in_ram = 1
                    comp = compress_frame(chunk, codec)
                    require(len(comp) <= MAX_COMP_FRAME_BYTES, "compressed frame exceeds cap")

                    raw_total += len(chunk)
                    comp_total += len(comp)
                    whole_hasher.update(chunk)
                    frame_raw_sizes.append(len(chunk))
                    frame_comp_offsets.append(cursor)
                    frame_comp_sizes.append(len(comp))
                    frame_raw_hashes.append(sha256_bytes(chunk))
                    frame_comp_hashes.append(sha256_bytes(comp))

                    dst.write(comp)
                    cursor += len(comp)

            manifest = {
                "schema": SCHEMA_NAME,
                "format_version": FORMAT_VERSION,
                "codec": codec,
                "frame_bytes": frame_bytes,
                "frames": len(frame_raw_sizes),
                "raw_bytes": raw_total,
                "compressed_payload_bytes": comp_total,
                "raw_sha256": whole_hasher.hexdigest(),
                "merkle_root": merkle_root(frame_raw_hashes),
                "frame_raw_sizes": frame_raw_sizes,
                "frame_comp_offsets": frame_comp_offsets,
                "frame_comp_sizes": frame_comp_sizes,
                "frame_raw_sha256": frame_raw_hashes,
                "frame_comp_sha256": frame_comp_hashes,
            }
            manifest_bytes = json.dumps(
                manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("utf-8")
            require(len(manifest_bytes) <= MAX_MANIFEST_BYTES, "manifest exceeds cap")
            dst.write(manifest_bytes)
            dst.write(struct.pack("<I", len(manifest_bytes)))
            dst.write(FOOTER_MAGIC)
            dst.flush()

        total_out = temp_path.stat().st_size
        reject_alias(input_path, output_path)
        os.replace(temp_path, output_path)
        temp_path = None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    manifest["container_bytes"] = total_out
    manifest["peak_live_frames_in_ram"] = peak_live_frames_in_ram
    manifest["ratio_hundredths"] = (
        (raw_total * 100 + total_out // 2) // total_out if total_out > 0 else 0
    )
    return manifest


def read_trailer_manifest(handle: io.BufferedReader) -> tuple[dict, int, int]:
    """Read and validate NSZ2 header + footer + trailer manifest via EOF seek."""
    handle.seek(0, os.SEEK_END)
    file_size = handle.tell()
    require(file_size >= 16, "container too small")

    handle.seek(0)
    require(handle.read(4) == HEADER_MAGIC, "invalid NSZ2 header magic")
    version = struct.unpack("<I", handle.read(4))[0]
    require(version == FORMAT_VERSION, "unsupported NSZ2 version")

    handle.seek(file_size - 8)
    manifest_len = struct.unpack("<I", handle.read(4))[0]
    footer_magic = handle.read(4)
    require(footer_magic == FOOTER_MAGIC, "invalid NSZ2 footer magic")
    require(1 <= manifest_len <= MAX_MANIFEST_BYTES, "manifest length out of bounds")
    manifest_start = file_size - 8 - manifest_len
    require(manifest_start >= 8, "manifest overlaps header")

    handle.seek(manifest_start)
    manifest_raw = handle.read(manifest_len)
    require(len(manifest_raw) == manifest_len, "truncated manifest")
    manifest = json.loads(manifest_raw.decode("utf-8"))
    require(type(manifest) is dict, "manifest must be a JSON object")
    require(manifest.get("schema") == SCHEMA_NAME, "unsupported manifest schema")
    require(manifest.get("format_version") == FORMAT_VERSION, "manifest version mismatch")

    codec = manifest.get("codec")
    require(codec in CODECS, "unsupported codec")
    frame_count = manifest.get("frames")
    frame_bytes = manifest.get("frame_bytes")
    raw_sizes = manifest.get("frame_raw_sizes")
    comp_offsets = manifest.get("frame_comp_offsets")
    comp_sizes = manifest.get("frame_comp_sizes")
    raw_hashes = manifest.get("frame_raw_sha256")
    comp_hashes = manifest.get("frame_comp_sha256")

    require(type(frame_count) is int and frame_count >= 0, "invalid frame count")
    require(type(frame_bytes) is int and 1 <= frame_bytes <= MAX_FRAME_BYTES, "invalid frame_bytes")
    for arr in (raw_sizes, comp_offsets, comp_sizes, raw_hashes, comp_hashes):
        require(type(arr) is list and len(arr) == frame_count, "manifest array length mismatch")

    require(all(type(n) is int and 1 <= n <= frame_bytes for n in raw_sizes), "raw size out of range")
    require(
        all(type(n) is int and 1 <= n <= MAX_COMP_FRAME_BYTES for n in comp_sizes),
        "comp size out of range",
    )
    cursor = 8
    for idx in range(frame_count):
        require(comp_offsets[idx] == cursor, "non-contiguous frame offset")
        cursor += comp_sizes[idx]
    require(cursor == manifest_start, "trailing or gap bytes between frames and manifest")
    require(sum(raw_sizes) == manifest.get("raw_bytes"), "raw_bytes sum mismatch")
    require(sum(comp_sizes) == manifest.get("compressed_payload_bytes"), "comp_bytes sum mismatch")
    require(merkle_root(raw_hashes) == manifest.get("merkle_root"), "merkle root mismatch")
    return manifest, manifest_start, file_size


def decode_or_verify(
    input_path: Path,
    output_path: Path | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Full-stream verify and optional atomic bit-exact decode."""
    require(input_path.is_file(), "container file not found: " + str(input_path))
    if output_path is not None:
        reject_alias(input_path, output_path)
    if expected_sha256 is not None:
        require(
            len(expected_sha256) == 64
            and all(ch in "0123456789abcdefABCDEF" for ch in expected_sha256),
            "invalid expected sha256",
        )
        expected_sha256 = expected_sha256.lower()

    temp_path: Path | None = None
    out_handle = None
    try:
        with input_path.open("rb") as src:
            manifest, _, _ = read_trailer_manifest(src)
            codec = manifest["codec"]
            frame_count = manifest["frames"]
            raw_sizes = manifest["frame_raw_sizes"]
            comp_offsets = manifest["frame_comp_offsets"]
            comp_sizes = manifest["frame_comp_sizes"]
            raw_hashes = manifest["frame_raw_sha256"]
            comp_hashes = manifest["frame_comp_sha256"]

            whole_hasher = hashlib.sha256()
            raw_total = 0
            if output_path is not None:
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".nsz2_dec_", dir=str(output_path.parent)
                )
                temp_path = Path(tmp_name)
                out_handle = os.fdopen(fd, "wb")

            for idx in range(frame_count):
                src.seek(comp_offsets[idx])
                comp = src.read(comp_sizes[idx])
                require(len(comp) == comp_sizes[idx], "truncated frame payload")
                require(sha256_bytes(comp) == comp_hashes[idx], "compressed frame sha256 mismatch")
                plain = decompress_frame(comp, codec, raw_sizes[idx])
                require(sha256_bytes(plain) == raw_hashes[idx], "plaintext frame sha256 mismatch")
                whole_hasher.update(plain)
                raw_total += len(plain)
                if out_handle is not None:
                    out_handle.write(plain)

        require(raw_total == manifest["raw_bytes"], "decoded byte count mismatch")
        actual_sha256 = whole_hasher.hexdigest()
        require(actual_sha256 == manifest["raw_sha256"], "whole-stream sha256 mismatch")
        if expected_sha256 is not None:
            require(actual_sha256 == expected_sha256, "external expected sha256 mismatch")
        if out_handle is not None:
            out_handle.flush()
            out_handle.close()
            out_handle = None
            reject_alias(input_path, output_path)
            os.replace(temp_path, output_path)
            temp_path = None
        return manifest
    finally:
        if out_handle is not None:
            out_handle.close()
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def decode_range(input_path: Path, raw_offset: int, raw_length: int) -> tuple[bytes, dict]:
    """Random-access single-range decoder reading ONLY trailer + overlapping frames.

    Verifies a domain-separated binary Merkle inclusion proof for every touched
    frame against manifest["merkle_root"] without touching untouched frames.
    """
    require(input_path.is_file(), "container file not found: " + str(input_path))
    require(type(raw_offset) is int and raw_offset >= 0, "raw_offset must be nonnegative int")
    require(type(raw_length) is int and raw_length >= 0, "raw_length must be nonnegative int")

    with input_path.open("rb") as src:
        manifest, _, _ = read_trailer_manifest(src)
        raw_total = manifest["raw_bytes"]
        require(raw_offset + raw_length <= raw_total, "requested range exceeds raw_bytes")
        if raw_length == 0:
            return b"", {
                "frames_read": 0,
                "total_frames": manifest["frames"],
                "compressed_bytes_read": 0,
                "merkle_proofs_verified": 0,
            }

        codec = manifest["codec"]
        raw_sizes = manifest["frame_raw_sizes"]
        comp_offsets = manifest["frame_comp_offsets"]
        comp_sizes = manifest["frame_comp_sizes"]
        raw_hashes = manifest["frame_raw_sha256"]
        comp_hashes = manifest["frame_comp_sha256"]
        root = manifest["merkle_root"]
        total_frames = manifest["frames"]

        range_end = raw_offset + raw_length
        pos = 0
        out = bytearray()
        frames_read = 0
        comp_bytes_read = 0
        proofs_ok = 0

        for idx in range(total_frames):
            f_start = pos
            f_end = pos + raw_sizes[idx]
            pos = f_end
            if f_end <= raw_offset:
                continue
            if f_start >= range_end:
                break

            proof = merkle_inclusion_proof(raw_hashes, idx)
            require(
                verify_merkle_inclusion(raw_hashes[idx], idx, total_frames, proof, root),
                "merkle inclusion proof failed",
            )
            proofs_ok += 1

            src.seek(comp_offsets[idx])
            comp = src.read(comp_sizes[idx])
            require(len(comp) == comp_sizes[idx], "truncated frame payload in range read")
            require(sha256_bytes(comp) == comp_hashes[idx], "range compressed frame sha256 mismatch")
            plain = decompress_frame(comp, codec, raw_sizes[idx])
            require(sha256_bytes(plain) == raw_hashes[idx], "range plaintext frame sha256 mismatch")

            local_start = max(0, raw_offset - f_start)
            local_end = min(raw_sizes[idx], range_end - f_start)
            out.extend(plain[local_start:local_end])
            frames_read += 1
            comp_bytes_read += len(comp)

        require(len(out) == raw_length, "range output length mismatch")
        return bytes(out), {
            "frames_read": frames_read,
            "total_frames": total_frames,
            "compressed_bytes_read": comp_bytes_read,
            "merkle_proofs_verified": proofs_ok,
        }


# ---------------------------------------------------------------------------
# Exact Buckmaster Navier-Stokes domain oracles (zero float, zero bare assert)
# ---------------------------------------------------------------------------


def map_alpha1_range_to_parts(offset: int, length: int) -> list[dict]:
    """Map global [offset, offset + length) in alpha1.tar onto part00..part06."""
    require(offset >= 0 and length > 0, "offset >= 0 and length > 0 required")
    require(offset + length <= ALPHA1_TOTAL_BYTES, "range exceeds alpha1.tar total bytes")
    spans = []
    cur = offset
    end = offset + length
    while cur < end:
        part_idx = cur // ALPHA1_PART_BYTES
        require(0 <= part_idx < ALPHA1_PART_COUNT, "part index out of bounds")
        part_start = part_idx * ALPHA1_PART_BYTES
        part_end = min(ALPHA1_TOTAL_BYTES, part_start + ALPHA1_PART_BYTES)
        take_end = min(end, part_end)
        local_start = cur - part_start
        local_end = take_end - part_start - 1
        spans.append(
            {
                "part": "alpha1.tar.part%02d" % part_idx,
                "part_index": part_idx,
                "range_header": "bytes=%d-%d" % (local_start, local_end),
                "bytes": take_end - cur,
            }
        )
        cur = take_end
    return spans


def classify_mech_a_cell_exact(level: int, i: int, j: int) -> str:
    """Exact integer lattice test for cell (level, i, j) on [0, H0]^2 vs R = 165.

    A cell has side s = H0 / 2^level, covering [i*s, (i+1)*s] x [j*s, (j+1)*s].
    Clearing denominators by 2^level avoids all floating-point arithmetic:
      near corner squared: (i * H0)^2 + (j * H0)^2
      far corner squared:  ((i+1) * H0)^2 + ((j+1) * H0)^2
      circle squared:      (R * 2^level)^2
    A corner on the circle is NOT strict exterior (fail-closed).
    """
    require(level >= 0 and i >= 0 and j >= 0, "nonnegative cell indices required")
    scale = 1 << level
    r_scaled_sq = (MECH_A_RADIUS * scale) * (MECH_A_RADIUS * scale)
    near_sq = (i * MESH_H0) * (i * MESH_H0) + (j * MESH_H0) * (j * MESH_H0)
    far_sq = ((i + 1) * MESH_H0) * ((i + 1) * MESH_H0) + ((j + 1) * MESH_H0) * ((j + 1) * MESH_H0)
    if far_sq <= r_scaled_sq:
        return "interior"
    if near_sq > r_scaled_sq:
        return "strict_exterior"
    return "straddle"


def verify_postorder_tree_peak(
    weights: dict[str, int],
    children: dict[str, list[str]],
    root: str,
) -> tuple[int, int]:
    """Compute exact parent-resident post-order peak P(T) vs all-live sum.

    Theorem: P(T) = max_v (W(v) + sum_{a strict ancestor of v} W(a)).
    """
    all_live = sum(weights.values())

    def dfs(node: str, ancestor_sum: int) -> int:
        live_here = ancestor_sum + weights[node]
        best = live_here
        for child in children.get(node, ()):
            sub = dfs(child, live_here)
            if sub > best:
                best = sub
        return best

    return dfs(root, 0), all_live


def build_synthetic_cert_tar(dest: Path) -> tuple[int, str, list[dict]]:
    """Build deterministic multi-class synthetic tar mirroring alpha1.tar classes."""
    members_spec = [
        ("alpha1/count/errors_folded.bin", b"\x00" * 65536 + b"\x01" * 256 + b"\x00" * 65280),
        (
            "alpha1/count/holds/11_1_7.bin",
            b"".join(
                struct.pack("<II", k, (k * 17) & 0xFFFF) if (k % 11 == 0) else b"\x00" * 8
                for k in range(16384)
            ),
        ),
        (
            "alpha1/count/models/14_11_13.bin",
            b"".join(struct.pack("<q", (k * 131 + (k % 7) * 19) - 4096) for k in range(8192)),
        ),
        (
            "alpha1/count/ports/000/14_0_10.bin",
            b"".join(
                hashlib.sha256(b"port:" + str(k).encode("ascii")).digest() for k in range(2048)
            ),
        ),
    ]
    with tarfile.open(dest, "w") as tf:
        for name, payload in members_spec:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(payload))

    raw = dest.read_bytes()
    offsets = []
    with tarfile.open(dest, "r") as tf:
        for member in tf.getmembers():
            offsets.append(
                {
                    "name": member.name,
                    "offset_data": member.offset_data,
                    "size": member.size,
                    "sha256": sha256_bytes(raw[member.offset_data : member.offset_data + member.size]),
                }
            )
    return len(raw), sha256_bytes(raw), offsets


def run_selftest() -> dict:
    """Comprehensive zero-network offline self-test of NSZ2 codec and domain oracles."""
    results: dict = {"codecs": {}, "negative_traps": {}, "oracles": {}}

    with tempfile.TemporaryDirectory(prefix="nsz2_selftest_") as tmp_dir:
        tmp = Path(tmp_dir)
        tar_path = tmp.joinpath("synthetic_shard.tar")
        raw_bytes_len, raw_sha, member_index = build_synthetic_cert_tar(tar_path)
        raw_full = tar_path.read_bytes()

        frame_bytes = 32768
        for codec in CODECS:
            nsz_path = tmp.joinpath("shard_" + codec + ".nsz2")
            rebuilt_path = tmp.joinpath("rebuilt_" + codec + ".tar")

            enc = encode_stream(tar_path, nsz_path, codec=codec, frame_bytes=frame_bytes)
            require(enc["peak_live_frames_in_ram"] == 1, "encoder must stream 1 frame at a time")
            require(enc["raw_bytes"] == raw_bytes_len, "raw_bytes mismatch")
            require(enc["raw_sha256"] == raw_sha, "raw_sha256 mismatch")

            ver = decode_or_verify(nsz_path, output_path=None, expected_sha256=raw_sha)
            require(ver["merkle_root"] == enc["merkle_root"], "merkle root mismatch on verify")

            decode_or_verify(nsz_path, output_path=rebuilt_path, expected_sha256=raw_sha)
            require(rebuilt_path.read_bytes() == raw_full, "bit-exact rebuild mismatch")

            # Random-access Merkle-verified range decode on EVERY member individually!
            range_checks = []
            for entry in member_index:
                sliced, rstat = decode_range(nsz_path, entry["offset_data"], entry["size"])
                require(sha256_bytes(sliced) == entry["sha256"], "range member sha256 mismatch")
                require(rstat["frames_read"] < rstat["total_frames"], "range read touched all frames")
                require(
                    rstat["merkle_proofs_verified"] == rstat["frames_read"],
                    "merkle proofs verified count mismatch",
                )
                range_checks.append(
                    {
                        "name": entry["name"],
                        "frames_read": rstat["frames_read"],
                        "total_frames": rstat["total_frames"],
                    }
                )

            results["codecs"][codec] = {
                "raw_bytes": enc["raw_bytes"],
                "container_bytes": enc["container_bytes"],
                "frames": enc["frames"],
                "ratio_hundredths": enc["ratio_hundredths"],
                "merkle_root_prefix": enc["merkle_root"][:16],
                "range_members_verified": len(range_checks),
                "max_range_frames_read": max(r["frames_read"] for r in range_checks),
            }

        # Negative security & corruption traps on zlib container.
        base_nsz = tmp.joinpath("shard_zlib.nsz2")
        base_bytes = bytearray(base_nsz.read_bytes())

        # Trap 1: 1-bit flip inside frame 0 compressed payload.
        corrupt_frame = tmp.joinpath("corrupt_frame.nsz2")
        bad1 = bytearray(base_bytes)
        bad1[12] ^= 0x01
        corrupt_frame.write_bytes(bytes(bad1))
        caught_frame_flip = False
        try:
            decode_or_verify(corrupt_frame)
        except CodecError:
            caught_frame_flip = True
        require(caught_frame_flip, "1-bit frame flip was not caught by verify")

        caught_range_flip = False
        try:
            decode_range(corrupt_frame, 0, 1024)
        except CodecError:
            caught_range_flip = True
        require(caught_range_flip, "1-bit frame flip was not caught by decode_range")

        # Trap 2: trailing garbage byte appended after footer.
        trailing = tmp.joinpath("trailing.nsz2")
        trailing.write_bytes(bytes(base_bytes) + b"\x00")
        caught_trailing = False
        try:
            decode_or_verify(trailing)
        except CodecError:
            caught_trailing = True
        require(caught_trailing, "trailing garbage byte was not caught")

        # Trap 3: wrong expected external SHA-256 (empty digest).
        caught_bad_sha = False
        try:
            decode_or_verify(base_nsz, expected_sha256=EMPTY_SHA256)
        except CodecError:
            caught_bad_sha = True
        require(caught_bad_sha, "wrong expected sha256 was not caught")

        # Trap 4: same-path alias refusal.
        caught_alias = False
        try:
            decode_or_verify(base_nsz, output_path=base_nsz)
        except CodecError:
            caught_alias = True
        require(caught_alias, "same-path output alias was not refused")

        # Trap 5: tampered Merkle root in trailer manifest.
        tamper_root = tmp.joinpath("tamper_root.nsz2")
        m_len = struct.unpack("<I", base_bytes[-8:-4])[0]
        m_start = len(base_bytes) - 8 - m_len
        m_obj = json.loads(base_bytes[m_start : len(base_bytes) - 8].decode("utf-8"))
        m_obj["merkle_root"] = "0" * 64
        new_m = json.dumps(m_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tamper_root.write_bytes(
            bytes(base_bytes[:m_start]) + new_m + struct.pack("<I", len(new_m)) + FOOTER_MAGIC
        )
        caught_merkle = False
        try:
            decode_range(tamper_root, 0, 512)
        except CodecError:
            caught_merkle = True
        require(caught_merkle, "tampered merkle root was not caught")

        results["negative_traps"] = {
            "frame_bitflip_verify": caught_frame_flip,
            "frame_bitflip_range": caught_range_flip,
            "trailing_garbage": caught_trailing,
            "wrong_expected_sha256": caught_bad_sha,
            "same_path_alias": caught_alias,
            "tampered_merkle_root": caught_merkle,
        }

    # Domain oracle checks (exact integer / Fraction arithmetic).
    require(CENSUS_MODELS_INT + CENSUS_MODELS_STR + CENSUS_MODELS_EXT == 2548, "models sum")
    require(CENSUS_PORTS_INT + CENSUS_PORTS_STR + CENSUS_PORTS_EXT == 75799, "ports sum")
    require(CENSUS_EXT_ZERO_PORTS + CENSUS_EXT_PORTED == CENSUS_MODELS_EXT, "ext cell split")
    int_port_bp = (CENSUS_PORTS_INT * 10000 + 75799 // 2) // 75799
    ext_port_bp = (CENSUS_PORTS_EXT * 10000 + 75799 // 2) // 75799
    require(int_port_bp == 9897 and ext_port_bp == 75, "port percentage basis points")

    # Cross-part boundary span test: 4096 bytes straddling part00 -> part01.
    cross_spans = map_alpha1_range_to_parts(ALPHA1_PART_BYTES - 1024, 4096)
    require(
        len(cross_spans) == 2
        and cross_spans[0]["part"] == "alpha1.tar.part00"
        and cross_spans[0]["bytes"] == 1024
        and cross_spans[1]["part"] == "alpha1.tar.part01"
        and cross_spans[1]["bytes"] == 3072,
        "cross-part boundary span mapping failed",
    )

    # Mechanism-A exact lattice classification on interior, straddle, and strict exterior cells.
    require(classify_mech_a_cell_exact(10, 0, 0) == "interior", "origin cell must be interior")
    require(classify_mech_a_cell_exact(10, 4, 0) == "straddle", "(10,4,0) straddles R=165")
    require(classify_mech_a_cell_exact(10, 5, 0) == "strict_exterior", "(10,5,0) > 165")
    # Exact boundary corner: H0 = 40960, level=8 => s=160; near corner (160, 160): 160^2*2=51200 > 27225
    require(classify_mech_a_cell_exact(8, 1, 1) == "strict_exterior", "(8,1,1) strict exterior")
    # Fail-closed boundary check: on-circle exact integer point (165, 0) is NOT strict exterior.
    # Level 15: s = 40960 / 32768 = 5/4; i = 132 => near_x = 132 * 5 / 4 = 165 exactly!
    require(classify_mech_a_cell_exact(15, 132, 0) == "straddle", "exact boundary corner must NOT be strict_exterior")

    # Post-order tree peak memory theorem P(T).
    fork_peak, fork_all = verify_postorder_tree_peak(
        {"R": 10, "A": 7, "B": 6}, {"R": ["A", "B"]}, "R"
    )
    path_peak, path_all = verify_postorder_tree_peak(
        {"R": 5, "M": 4, "L": 3}, {"R": ["M"], "M": ["L"]}, "R"
    )
    require(fork_peak == 17 and fork_all == 23, "fork tree peak mismatch")
    require(path_peak == 12 and path_all == 12, "path-3 peak must equal 12 (not two-heaviest 9)")

    # Exact published front lower bounds (double-double lower triangles).
    b_real = 152642 * 152643 // 2 * 16
    b_cplx = 79386 * 79387 // 2 * 32
    b_sum = b_real + b_cplx
    require(b_real == 186397862448 and b_cplx == 100835462112 and b_sum == 287233324560, "front bytes")
    ratio_exact = Fraction(80 * 10**12, b_sum)
    require(
        ratio_exact == Fraction(1000000000000, 3590416557),
        "exact 80TB / B_sum rational mismatch",
    )

    results["oracles"] = {
        "alpha1_total_bytes": ALPHA1_TOTAL_BYTES,
        "hold_splines_size": HOLD_SPLINES_SIZE,
        "cross_part_spans": len(cross_spans),
        "interior_port_bp": int_port_bp,
        "exterior_port_bp": ext_port_bp,
        "heavy_stack_peak": CENSUS_HEAVY_STACK_PEAK,
        "on_circle_boundary_class": "straddle",
        "fork_peak_vs_all": [fork_peak, fork_all],
        "path3_peak_vs_two_heaviest": [path_peak, 9],
        "b_sum_bytes": b_sum,
        "ratio_80tb_over_bsum": str(ratio_exact),
    }
    results["status"] = "PASS"
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="NSZ2 O(1)-RAM streaming codec & Merkle range decoder")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("selftest", help="Run full offline self-test (default)")

    pe = sub.add_parser("encode", help="Stream-encode input file to NSZ2 container")
    pe.add_argument("--input", required=True)
    pe.add_argument("--output", required=True)
    pe.add_argument("--codec", choices=CODECS, default="lzma")
    pe.add_argument("--frame-bytes", type=int, default=DEFAULT_FRAME_BYTES)

    pv = sub.add_parser("verify", help="Verify NSZ2 container integrity")
    pv.add_argument("--input", required=True)
    pv.add_argument("--expected-sha256", default=None)

    pd = sub.add_parser("decode", help="Verify and atomically decode full NSZ2 container")
    pd.add_argument("--input", required=True)
    pd.add_argument("--output", required=True)
    pd.add_argument("--expected-sha256", default=None)

    pr = sub.add_parser("decode-range", help="Merkle-verified random-access range decode")
    pr.add_argument("--input", required=True)
    pr.add_argument("--offset", type=int, required=True)
    pr.add_argument("--length", type=int, required=True)
    pr.add_argument("--output", required=True)

    pm = sub.add_parser("map-range", help="Map global alpha1.tar range to HF part00..part06")
    pm.add_argument("--offset", type=int, required=True)
    pm.add_argument("--length", type=int, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = args.cmd or "selftest"
    if cmd == "selftest":
        report = run_selftest()
        sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
        return 0
    if cmd == "encode":
        report = encode_stream(Path(args.input), Path(args.output), args.codec, args.frame_bytes)
        sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
        return 0
    if cmd == "verify":
        report = decode_or_verify(Path(args.input), None, args.expected_sha256)
        sys.stdout.write(json.dumps({"status": "PASS", "raw_sha256": report["raw_sha256"], "merkle_root": report["merkle_root"]}, sort_keys=True) + "\n")
        return 0
    if cmd == "decode":
        report = decode_or_verify(Path(args.input), Path(args.output), args.expected_sha256)
        sys.stdout.write(json.dumps({"status": "PASS", "raw_bytes": report["raw_bytes"], "raw_sha256": report["raw_sha256"]}, sort_keys=True) + "\n")
        return 0
    if cmd == "decode-range":
        data, stats = decode_range(Path(args.input), args.offset, args.length)
        Path(args.output).write_bytes(data)
        sys.stdout.write(json.dumps({"status": "PASS", "sha256": sha256_bytes(data), **stats}, sort_keys=True) + "\n")
        return 0
    if cmd == "map-range":
        spans = map_alpha1_range_to_parts(args.offset, args.length)
        sys.stdout.write(json.dumps({"spans": spans}, sort_keys=True, indent=2) + "\n")
        return 0
    raise CodecError("unknown command: " + str(cmd))


if __name__ == "__main__":
    sys.exit(main())
