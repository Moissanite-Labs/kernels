# Validate the discrete kernels after the pause

This benchmark checks packed projections and gated attention on the 8 GiB device. Run it only after device use resumes. The local verification script never starts this benchmark.

Use the discrete prerequisites in `requirements.conf`. Run from the package root with a writable parent directory. The command selects device zero and architecture 86 for this process.

```
ALLOW_DEVICE=1 DEVICE_INDEX=0 ./validate-peer discrete
```

For a separate architecture 90 host, select that target explicitly.

```
ALLOW_DEVICE=1 DEVICE_INDEX=0 SM=90 ./validate-peer discrete
```

## Check the outputs

Each projection selects among three experts. The first shape uses 256 rows and 768 columns. The second uses 257 rows and 704 columns to exercise a partial warp and an incomplete tile. Batches of one and eight use the same ordered accumulation rule. Both fixed widths and both folded widths must give zero bit differences against the CPU.

The attention runs use 96 rows of 64 channels with and without gating. Require the same label on every row and maximum absolute error at most 0.00002. A mismatch, launch failure or device error stops the run.

## Interpret the times

The harness checks outputs after eight warmup launches and again after timing. Each reported value is the median of seven rounds of 96 launches in microseconds per launch. Device events exclude fixture creation, allocation and host transfers.

Save the output with the package digest, driver and compiler versions, clocks, power limit and temperature. These small fixtures test execution and rounding. They do not establish token throughput. The bank counts in the package come from an address simulation. Hardware replay counters require a separate measurement.
