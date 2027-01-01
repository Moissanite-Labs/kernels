# Clifford and split-octonion CPU reference

Pure Python standard library integer engine for exact `Cl(0,6)` (`8x8` matrix), `Cl(3,1)` (`4x4` matrix), and Zorn vector-matrix octonion multiplication, paired with `G2` automorphism words, `INT32` accumulator bounds, and cache-footprint accounting.

## Contents

- `spin6_g2_l2_engine.py`: exact Python `int` reference for `Cl(0,6)` (`IIJ/IJX/XJZ/ZJZ/JIZ/JXX`, Gram scale `8`, det `2^96`) and `Cl(3,1)` (`IX/IZ/JJ/XJ`, det `2^16`).

  - Also implements Zorn octonions (`& 0xFF` / `& 0xFFFF` wraparound, `Zorn(F_2)` simplicity, Artin-Hensel lift `3e^2 - 2e^3`), integral `G2` router words (`SL(3,Z)`, nilpotent shears, order-2 swap), and signed/unsigned `INT32` `K_max` bounds.

- `verify_spin6_g2_r4.py`: standalone Python standard library verifier with zero bare `assert` statements and deterministic output.

- `SHA256SUMS.txt`: Checksums for the verified files in this directory.

## Scope limits

- Exact CPU integer reference only. No GPU benchmark receipt or tensor-core timing is claimed (`PyTorch` CUDA unavailable in the verification environment).

- `G2` checks cover an explicit subset of integral automorphisms and do not enumerate `G2(Z)`.

The code does not implement Spin(6) group elements or their action. The split norm N=a*b-u·v has signature (4,4), not the compact sphere S^7. The operation-count comparison 4096→512 excludes packing and unpacking, and no timing is implied.

For length-4 dots accumulated as Python integers and bounded against signed INT32, radius 125 permits 34359 terms, symmetric radius 127 permits 33286, unrestricted signed int8 radius 128 permits 32767, and unsigned radius 255 permits 8256. Negation must be widened before negating -128; the arithmetic count does not establish representable hardware packing. The RNS matrix product rejects non-prime moduli.

## Verification

The verifier passes all three isolated Python modes with zero bare `assert` statements and empty stderr:

```bash
python3 -I -B verify_spin6_g2_r4.py
python3 -I -O -B verify_spin6_g2_r4.py
python3 -I -B -W error verify_spin6_g2_r4.py
```

The derived Cayley table check is self-consistency, not independent evidence. The modular samples compare the eight-dot path reduced by ordinary remainder against the product wrapping path; the bound checks exercise actual extreme dots and K/K+1.

The engine is a module, not a CLI; running it directly is only an import/initialization check.
