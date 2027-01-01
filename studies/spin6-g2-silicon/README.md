# Spin(6) and G2 Integer Engine

Pure Python standard library integer engine for exact `Cl(0,6)` (`8x8` matrix), `Cl(3,1)` (`4x4` matrix), and Zorn vector-matrix octonion multiplication, paired with `G2` automorphism words, `INT32` accumulator bounds, and cache-footprint accounting.

## Contents

- `spin6_g2_l2_engine.py`: 1453 lines, exact Python `int` reference for `Cl(0,6)` (`IIJ/IJX/XJZ/ZJZ/JIZ/JXX`, Gram scale `8`, det `2^96`) and `Cl(3,1)` (`IX/IZ/JJ/XJ`, det `2^16`).

  - Also implements Zorn octonions (`& 0xFF` / `& 0xFFFF` wraparound, `Zorn(F_2)` simplicity, Artin-Hensel lift `3e^2 - 2e^3`), integral `G2` router words (`SL(3,Z)`, nilpotent shears, order-2 swap), and signed/unsigned `INT32` `K_max` bounds.

- `verify_spin6_g2_r4.py`: 344 lines, standalone Python standard library verifier with zero bare `assert` statements and deterministic output.

- `SHA256SUMS.txt`: Checksums for the verified files in this directory.

## Scope limits

- Exact CPU integer reference only. No GPU benchmark receipt or tensor-core timing is claimed (`PyTorch` CUDA unavailable in the verification environment).

- `G2` checks cover an explicit subset of integral automorphisms and do not enumerate `G2(Z)`.

## Verification

Both scripts pass all three isolated Python modes with zero bare `assert` statements and empty stderr:

```bash
python3 -I -B verify_spin6_g2_r4.py
python3 -I -O -B verify_spin6_g2_r4.py
python3 -I -B -W error verify_spin6_g2_r4.py
```

Output SHA-256 of `verify_spin6_g2_r4.py`: `e5bf6bf3f3be629b` (1435 bytes).

Output SHA-256 of `spin6_g2_l2_engine.py`: `e3b0c44298fc1c14` (0 bytes).
