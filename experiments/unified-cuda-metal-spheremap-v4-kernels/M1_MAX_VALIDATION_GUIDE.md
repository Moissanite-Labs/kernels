# Validate the unified memory kernels

This benchmark checks packed expert selection and signed attention on a 64 GiB machine with 32 lanes per group. It compares device outputs with CPU results before reporting timing.

Use a native arm64 session on the peer with the shared prerequisites in `requirements.conf`. The compiler must support shading language version 3.2. Run from the package root with a writable parent directory.

```
ALLOW_DEVICE=1 ./validate-peer shared
```

The launcher creates four projections with three experts each. Each expert has 256 rows and 768 columns. The ordered path tests batches of one and eight. The route list starts with expert two and includes repeated choices. The attention test uses 96 rows of 64 channels.

## What the measurements include

The native harness reads each plane directly into a shared allocation. Routes select rows in place. Changing experts requires no copy of their weights. One dispatch computes the requested outputs, including the lookup, transform and dot product.

The matrix path computes tiles of eight rows by eight inputs. It skips experts that no input in the tile selects and writes only the requested rows. The device timer covers command execution. The array library also runs the ordered kernels. Its host timer includes output allocation and synchronisation. Keep the two timing series separate.

## Accept a run

- Require bitwise agreement on ordered projections. Matrix tiles can reorder sums. Require relative L2 error below 0.00005 for those.
- Require all 96 clock labels to match and maximum absolute attention error at most 0.00002.
- Save the output, package digest, system and compiler versions, power state and temperature. Each timing is the median of seven rounds after warmup.

The launcher exits on a build failure or numerical mismatch. A CPU replay of the shader helpers passed locally. Native compilation, the matrix instructions and device timings still need this peer run.
