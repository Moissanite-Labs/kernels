# Packed hybrid inference on SM_89

**Release status:** The CPU contract and the benchmark's packed replay pass. Device compilation, execution, correctness, resource use and timing await a guarded hardware run. **NO_FORCED_LINK** applies to GPU performance, power, memory savings, learned operand accuracy and perplexity. An error-free byte transcript certifies none of those measurements.

The local [oracle](verify_hybrid_kernel_abi.py) needs only the adjacent [kernel module](hybrid_inference_kernels.py). It pins the full 2,224-case reference state/report digest and independently reconstructs 1,008 of those transactions. The extra invalid direct-selector case is local. CPU verification needs no external files.

## Ownership and wire contract

Use little-endian, contiguous, disjoint buffers with 16-byte-aligned bases, one owner per stream and one stream per independent row. The PyTorch wrapper binds packed uint8 storage by byte extent. CUDA interprets u32, i32, u64 and i64 at their natural alignments. A 20-byte undo record needs only four-byte internal alignment.

The guard kernel views the same bytes as signed i32 inputs and i64 reports. No floating tensor conversions occur.

| Row | Byte offsets | Exact fields |
|---|---|---|
| Before or private candidate, 96 B | 0-79 | 10 little-endian u64 lanes, equivalently 20 u32 limbs |
| | 80, 82, 84 | signed i16 state numerators X0, X1, X2 at scale 1024 |
| | 86, 88, 90, 91, 92 | two u16 answers below 65521, u8 carry, u8 completed count j, zero u32 |
| Port, 144 B | 0, 4, 8-139, 140 | next ordinal and entry carry as u32, 33 u32 event words, zero u32 |
| Loan, 128 B | 0-125, 126 | 63 arbitrary u16 words and zero u16 |
| Wire report, 16 B | 0, 4, 8, 12 | four u32 fields for status, prefix, swap, corrected |

The initial state is zero except for X0=128 and X1=−256. Loan word i starts at 65535−13i. The earliest event is bit zero. The sentinel is zero. Tiles 1-62 have 1056 events each and tile 63 has 64, with unused bits zero. Include the incoming crossing edge and the final stamp. The all-ones prefix wraps to 14 modulo 65521. The protected endpoint loop advances once per tile.

Mask bits 0-3 enable coding, signed shear, reversible routed read and growth. Freeze the mask for the frame. Profile 15 enables all four. The separate direct=1 control changes the read algorithm while retaining the same swap. Reject an unknown mask, selector, bad size, overlap, stale order, carry mismatch, noncanonical field, padding or incompatible rank.

A veto writes report `(1,0xffffffff,0xffffffff,0xffffffff)` only. The caller keeps the old image. A raw candidate slot can still contain poison. Success writes all 96 bytes and status zero. A completed launch and checked report precede publication. One stream cannot reuse another stream's mutable tape, graph, state or descriptor.

`HybridStream.advance` holds a host lock, compares the received metadata and substitution count against an independently retained clean frame, constructs the authorized port, stages the boundary tick, then asks the graph to commit the same range. A late shell veto discards the candidate. The locked reference changes only after a successful shell report.

Snapshot readers use the same lock. A runtime failure during a mutation quarantines the stream until reconstruction from a trusted checkpoint. This protocol assumes reliable launch completion and memory outside the declared fault model. It supplies no crash consistency across power loss. `Device.bind` is a lower-level launch API.

Keep allocations, ownership and the current stream stable until completion.

## A. Physical protection and logical decoding

Bits 0-9 have columns 1,2,4,…,512. Assign the 629 data bits at 10-638 the increasing positive nonpowers of two through 639. Bit 639 has column zero. Compute each syndrome bit as the parity of the popcount under its 640-bit mask. Fill the check bits to cancel the syndrome and set bit 639 for even overall parity. With coding disabled, place the rank at bit zero and clear all eleven high bits.

`ecc` assigns a 32-thread block to one record. Lanes 0-9 load one u64 apiece. Remaining lanes contribute zero. Eleven popcounts per lane form a packed local result. Five XOR shuffles at distances 16,8,4,2,1 distribute syndrome and parity to every lane. The constant tables occupy 800 B for masks and 2,048 B for 1,024 u16 locations.

Distinct constant addresses can serialize. The correction uses a masked shift by position modulo 64 and a lane equality predicate. The decision and bit repair contain no data-dependent branch. Bounds and final writes are predicated. No global atomics occur on any path.

| Parity | Syndrome | Standalone flag and write |
|---|---|---|
| even | 0 | 0, clean |
| odd | 0-639 | 1, flip the mapped bit in a register, including overall parity for zero |
| even | nonzero | 2, no destination write |
| odd | 640-1023 | 2, no destination write |

Each distinct pair has even parity and nonzero XOR of columns. Linearity transfers the exhaustive result to every clean word. Three flips at 0,1,10 can look like an overall parity error. Four flips adding 639 can produce a different clean codeword. Only the trusted shadow or other independent authority can reject all such changes. Never treat ECC as semantic authorization.

The rank is a left fold multiplying by 1057 for each of the first 62 digits and by 65 for the last. Decode backwards. A residual quotient, impossible path, nonzero future digit or impossible carry vetoes. Start with possible exits {0}. At width w, a count ≤w−2 admits both exits, w requires and preserves one, and w−1 toggles the set. An empty set stays empty.

In `tick`, lanes 0-19 hold least-significant-first u32 limbs. For radix r, a five-stage shuffle scan combines suffix residues at stride k by adding the higher residue times `(2^32)^k mod r`. The quotient limb equals `(limb − suffix_residue) * inverse(r) mod 2^32`. The inverses are 1072725985 and 3237744577 for 1057 and 65.

During encoding, multiply each limb by r in u64 and add the digit only at lane zero. Add the preceding high half to each low half. With ballot masks g for wrap and p for an all-ones partial sum, carry-in bits equal `(p + (g << 1)) XOR p` in u32. Intermediates before splitting are below 2^43. Check all high limbs.

Recompute fresh check bits, verify zero syndrome and parity, then unpack again and compare all intended digits before publication.

## B. Integer contraction before commit

`guard_rows` and `guard_triton` consume eight i32 values per row, ordered `(kind,a,b,c,d,D,f,u)`. Require kind 0 or 1, 1≤D≤4096, |coefficient|≤2D, 0≤f≤32 and 1≤u≤32. Invalid inputs yield four zero i64 words before any unsafe product. Triton zeroes invalid lanes before multiplication. For R=D² the report is `(P,Q,N,accept)` in i64. The strict floor is f/u and defaults to 0/1.

* For kind 0, M=[[a,b],[c,d]]/D and S=I−MᵀM. Set P=R−a²−c², Q=R−b²−d², H=ab+cd, N=4(PQ−H²).

* For kind 1, M has rows (a,0,0), (b,d,0), (c,0,d), all divided by D. Rotate the secondary coordinates onto the incoming vector. The resulting active two-dimensional block has incoming magnitude √(b²+c²)/D. Define S as its defect. Use P=R−a², Q=R−d² and N=4[PQ−R(b²+c²)]. The full three-dimensional determinant has the extra factor Q/R. The implementation needs no square root.

Thus **B = 4 det(S) = N/R²**. Require P>0, Q>0 and Nu>fR². These tests imply strict positive definiteness in the indicated family. B here is separate from batch size and the feedback amplitude budget. A positive multiplier alone cannot change a zero-threshold sign decision.

The verifier compares the actual numerator and uses a positive floor to expose a dropped factor. At M=I/2, B=9/4 exceeds 1 while det(S)=9/16 does not. At M=[[4,3],[0,3]]/5 both diagonal defects are positive and 63−144 is negative. A plus sign accepts the wrong matrix.

With |P|,|Q|≤7R and |H|≤8R, the largest comparison magnitude is bounded by 32·4·113·4096⁴ < 2^62. All products widen before use.

The deployed arrow uses D=1024 and the signs s=2(Y'0 mod 2)−1, z=2((Y'0 XOR Y'1) mod 2)−1. Its secondary couplings are c=16s with shear on, e=16 with growth on and j≥21, otherwise zero. Require the joint kind-1 gate on (1023,c,e,512), |−257X0+1024s|≤258·1024, the input and output box (1024,768,256) and output squared energy ≤2·1024². Form all three raw numerators on frozen state.

```
1023 X0 + 1024 s
c X0 + 512 X1 + 262144 z
e X0 + 512 X2
```

Round once by sign times floor((|raw|+512)/1024). The birth tick is ordinal 22. The dormant numerator must be zero before birth. Lane zero computes the gate and a full-warp veto precedes every candidate store. The deployed constants may be folded by the compiler. Dynamic guards and the expansion kernel exercise runtime decisions.

Unsupported dense couplings need a full positive-definite certificate for the actual matrix and are outside this ABI.

## C. Clean tape, deterministic lookup and reversal

The port count uses popcount of each word AND its left shift with the preceding high bit injected. Lane 31 handles word 33 as well. Freeze the route on X0+X1≥0 when routing is enabled. Split each loan into residue mod 65521 and an overflow bit. Lane zero uses the ordered inclusive prefix sweep F and its descending subtraction inverse.

Subtract (Fr)j from the separate answer, uncompute, translate the residues by digits, add F(r+digits)j, uncompute and remove the translation. This costs 374 residue writes and two answer operations. Rejoin and compare every word, including overflow. Expose the increment before the conditional XOR swap. No answer enters the tape.

The inverse uses the retained port and trigger. Rounded continuous state and physical substitutions require their own snapshots.

The auxiliary graph uses a 16-byte header (u32 clock and three zero words) followed by the following fixed allocations. The trusted 8,192-byte source bitmap and trusted request are separate. Bit i−1 is event i. Never derive authority from the candidate log.

| Section | Offset | Stride | Index for stamp i=1…65536 |
|---|---:|---:|---|
| shell row | 16 | 16 | (65535−i) mod 65536 |
| undo | 1048592 | 20 | i−1 |
| ring | 2359312 | 4 | i mod 65536 |

For distance d=65536−i>0, concatenating the dyadic shell and offset gives index d−1. The head uses 65535. A row is four u32s `(i,i−1,i,0x80000000 | edge)` for edge=b[i−1]·b[i]. The exact 160-bit witness appends prior clock i−1 as a fifth u32. Field k occupies bits 32k through 32k+31, giving a bijection on five-u32 records by disjoint masks and shifts.

Semantic validity is stricter. The independent ring holds 2i+edge. All vacancies are zero. No live overwrite is permitted.

`graph_tx` takes u32 request (op,expected_clock,arg,veto), with append=0, rollback=1, lookup=2. Arg is a length 1…1056 or an absolute committed stamp for lookup. Its success report is (0,new_clock,highest_touched_stamp,edge_at_that_stamp). A nonzero veto or any failed check returns the wire rejection report. Prevalidate the whole touched set at stride 32.

Check vacancy on append and all three representations against the trusted source on rollback or lookup. After an all-lane vote, publish validated rows or clear the suffix, synchronize the warp and update the clock last. Complexity is O(1) per point lookup and O(arg) per mutation. Untouched corruption is outside a single point check.

Restoring a popped suffix recreates the exact earlier vacant image. A full frame requires reset or separate storage for the next frame.

A probabilistic reader may propose typed operands. The host must supply the authorized bits, stamps, ordering and abstention policy. Keep its random streams, cache, normalization and mutable outputs isolated. A closed feature latch returns the untouched base result before any side evaluation. No learned reader is included in the benchmark.

## D. Staged capacity changes

The wire implements the 2→3 arrow directly. `expand_tile` additionally supports 1…256 independent old/new channel pairs, so a wider tile is a direct sum of guarded lower triangles. Both use W_o[old,new]=0. A change to old weights, scaling, ordering, routing, input drives or shared statistics would require a new projection proof.

* State begins with four i32 words (epoch,live,width,zero), then (x,n,stored_s,stored_d) per cell. Birth starts from n=0, s=0, d=512. Epoch must be nonnegative and below 2³¹−1.

* A plan begins with (expected_epoch,birth,width,zero), followed by (a,outgoing,s,d,drive,0,0,0) per cell. Live and birth are bits. No second birth or coefficient changes outside birth are permitted. The trusted old coefficient is 768, outgoing is zero and |drive|≤256.

* Validate all cells with a warp vote, including |x|,|n|≤1024, |s|+|d|≤1024 and the strict triangular gate. Then stage x′=round(768x/1024)+drive and n′=round((sx+dn)/1024), preserving s,d. Widen before taking an absolute value on untrusted i32. The row bounds keep both channels in the box.

* The u32 status is zero for success, one for veto. `TileBank.commit` waits for completion under a lock, then replaces the single immutable image reference. A stale epoch or even a bad last cell leaves the old object intact. An invalid new plan can veto the whole step. The zero-shock theorem concerns admitted plans.

Given identical drives and old state, the old numerator is identical at every step by induction. The wire also preserves the old comparator and the answer path. The verifier checks old state bytes for widths 1,7,31,32,33,64,127,256 and birth epochs 0,5,17. The reverse connection control both trips validation and changes a rounded old value if allowed through.

## SM_89 execution budget

[SM_89 tuning guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html) specifies a **128 KB combined L1, texture and shared pool**, with up to **100 KB shared per SM**, 99 KB per block and a 48 KB static limit. There are 65,536 32-bit registers per SM, at most 255 per thread, 48 resident warps and 24 resident blocks. Use a warp size of 32 throughout.

Each CUDA block and each Triton program here uses one warp. Thus even very small blocks have a ceiling of 24 resident warps per SM. Small batches may leave many SMs idle.

| Entry point | Work per block | Static shared payload | Register planning allowance per thread in 32-bit units |
|---|---|---:|---:|
| ecc | one 80 B codeword | 0 | 32 |
| guard_rows, guard_triton | 32 independent rows, masked tail | 0 requested | 64 |
| tick | one boundary, 20 limb lanes and ordered loan | 508 B | 80 |
| graph_tx | one stream, at most 33 slots per lane per pass | 0 | 48 |
| expand_tile | one tile, at most eight cells per lane per pass | 0 | 48 |

The register counts are design allowances. They are neither compiler measurements nor imposed caps. A u64 consumes two register units. The ECC hot path holds a word, mask, syndrome, location, status and predicates. Rank arithmetic keeps one limb, a u64 product, shuffle temporaries and two ballot masks per lane.

The guard widens all quadratic products to signed i64. Expansion reloads cells after validation to avoid per-thread arrays. The 65,536-word ring alone costs 256 KiB and stays in global memory. In the tick the 63 u32 digits and 64 volatile u32 residues use four-byte banks with index (word offset mod 32).

The two loan slices at offsets lane and lane+32 use separate instructions. Only lane zero writes the ordered sweeps. The volatile storage and warp barriers separate initialization, evaluation and restore.

For r physical registers per thread and s rounded shared bytes including any block reservation, an upper bound on resident blocks is min(24,48,⌊65536/(32r)⌋,⌊102400/s⌋), omitting the final term when s=0. Allocation granularity can lower it. Collect actual compiler attributes, local loads/stores, spills and occupancy before choosing a different block size.

A forced cap can add local traffic. The NVRTC module is built through raw device kernels with unowned memory views over PyTorch allocations on the same stream. Triton independently evaluates the dynamic guard. The CUDA version performs every transaction without depending on a host boolean from Triton.

## Capacity and bandwidth ledger

Use binary units, 8 GiB = 8,589,934,592 bytes. Let B be any batch 1…64, L any event length 4096…262144, F=ceil(L/65536) and N=63·floor(L/65536)+ceil((L mod 65536)/1056). The final short tile of each complete frame is 64 events. Each segment restarts at the sentinel and initial state. A partial last tile is zero-padded and charged as a full physical tick.

The result is a batch of bounded frames. It does not implement an uninterrupted 256K context. A cross-frame query needs an additional aggregation contract.

| Quantity | Exact payload bytes |
|---|---:|
| Active streaming boundary, including double buffer | 480 B per stream |
| Completed protected records retained alone | 80·B·F |
| Timed private trace, one batch | B·(224+256N) |
| Optional shell arena and trusted bitmap per retained frame | B·F·(2621456+8192) |
| Shell request and report in flight | 32·B |
| Independent expansion stage, both states, plan and status | B·(52+64w) |
| Standalone ECC / guard with distinct outputs | 164·B / 64·B |

The trace formula uses one seed and one loan plus N ports, candidates and reports. All arms reuse the same device buffers. The retained record charge applies only if storing an extra copy. The coupled host wrapper also keeps 96 trusted bytes and 8192 source bytes per stream on the host. It stages transient device buffers.

The shell microbenchmark retains three requests and three reports per stream. CPU fixtures, temporary copies, JIT code, allocator reserve, driver, display, application weights and cache must be budgeted separately.

| L | N | Trace at B=64 | Shell + source at B=64, all frames retained | Full-profile boundary payload per replay at B=64 |
|---:|---:|---:|---:|---:|
| 4096 | 4 | 79,872 | 168,297,472 | 122,880 |
| 8192 | 8 | 145,408 | 168,297,472 | 245,760 |
| 16384 | 16 | 276,480 | 168,297,472 | 491,520 |
| 32768 | 32 | 538,624 | 168,297,472 | 983,040 |
| 65536 | 63 | 1,046,528 | 168,297,472 | 1,935,360 |
| 131072 | 126 | 2,078,720 | 336,594,944 | 3,870,720 |
| 262144 | 252 | 4,143,104 | 673,189,888 | 7,741,440 |

Rows scale exactly by B/64. For a dense transformer KV cache with H layers, h KV heads, d entries per head and z bytes per entry, add 2BLHhdz bytes, plus paging, scales and metadata. No model dimensions are assumed. Admission requires the live payload plus all other allocations and a 1 GiB reserve to fit the measured usable memory.

The harness also aborts below 1 GiB free. A small side structure cannot guarantee the base workload fits.

**Logical traffic.** Count distinct required fields once per read/write phase. A successful full tick has 368 input bytes and 112 output bytes, yielding 480BN bytes per replay. A direct or unrouted read can omit 126 loan bytes. The trace transfers B(224+144N) bytes H2D and B(224+256N) D2H including input integrity checks.

Successful standalone ECC moves 164 bytes including its flag, a reject 84. A guard row moves 64. Expansion uses 52+64w unique input/output bytes. Its second pass may reread the inputs. For m changed stamps a shell mutation uses 52+80m+A bytes for header, request, output, clock, slot reads and writes, and A distinct authority bytes. A lookup uses 88+A.

Compute A by counting packed bytes intersecting bit indices max(0,lo−2)…hi−1 of the trusted source for edges i>1, with A=0 for the sentinel edge alone.

Divide payload bytes by measured interval seconds for effective bandwidth. To sustain R logical events/s the boundary payload rate is 480NR/L bytes/s. DRAM traffic can differ through alignment, cache reuse, constant loads, replay, redundant lane reads and spills. Use measured DRAM counters for physical bandwidth.

## RTX 4060 benchmark protocol

The CPU path needs only Python 3.10+ and its standard library. Run it with device visibility empty.

```sh
CUDA_VISIBLE_DEVICES="" python3 -I -B hybrid_inference_kernels.py --mode cpu-verify
```

For the later hardware run, use a Linux environment with one physical RTX 4060, a compatible NVIDIA driver and CUDA runtime with NVRTC, CUDA-enabled PyTorch, Triton and the required device bindings. The runner searches ancestor scripts directories for `host_resource_guard.py`. A relocated kit accepts `--guard PATH`.

It re-executes under `--require-gpu-idle --timeout-seconds 3600 --exec`, checks the guard environment and requires PyTorch CUDA availability and SM_89. An explicitly empty visibility setting exits before any device probe.

**Future command only**, after the hardware restriction is lifted, from this directory with a fresh log name.

```sh
CUDA_VISIBLE_DEVICES=0 python3 -B hybrid_inference_kernels.py --mode gpu-bench > hybrid_bench.jsonl
```

1. Check the manifest first. Preserve stdout as JSON Lines, stderr separately, the exit status, source hashes and the environment record. The CPU gate runs before importing the device packages. The runner records the driver, toolkit-facing versions, GPU, memory and raw kernel attributes.

   Record power mode, clock policy, compiler flags, cooling conditions and background load with the run. Keep them fixed across pairs.

2. Device correctness precedes timing. Compare 205,124 physical frames including all singles and doubles, 4,835 guard rows per backend, 2,225 wire vectors, 984 expansion vectors, 174 shell transactions, host swaps and 63 coupled commits. Compare all outputs, immutable inputs, complete arena images and untouched candidate sentinels.

   An external profiler run should separately check synchronization, memory access, register allocation, local traffic, spills, occupancy and DRAM counters.

3. Default batches are 1,8,32,64 and lengths 4096,65536,262144. Supply `--batches` and `--lengths` lists for denser sweeps. Each row replays the same authorized stream. Default warmups are 3 and measured repetitions 12. For a reporting run use at least 5 warmups and 30 measured repetitions. Use the same ordered streams and allocation for all arms.

   Rotate starting arm by iteration. Keep raw paired samples as well as nearest-rank p50 and p95. Re-run with independent work batches before extrapolating beyond this synthetic stream.

4. Contrast mask 15 against same-route direct, dormant growth (7), no shear (13), plain rank (14), and direct without routing (11). The last two policy-changing comparisons require checking their own CPU traces. Report state differences where policies intentionally differ.

   Microbenchmarks include clean/correct/reject ECC, both guard implementations, birth versus dormant width 64, and one append/query/rollback cycle. The optional shell cycle is separate from the 480-byte boundary workload.

5. Device events bracket the launches on the owner stream and may include dispatch gaps. End-to-end boundary time starts before H2D and ends after D2H, full byte comparison and acceptance of the private trace. Preparation, allocation, compilation, poisoning and telemetry are outside that interval. Speculative suffixes are private and discarded on any failure.

   This benchmark omits tokenization, transformer evaluation and the synchronous shell wrapper. Report logical events/s as BL divided by batch seconds, ticks/s as BN divided by batch seconds, and microbenchmark stream operations/s as B divided by interval seconds. Report batch latency separately from normalized cost.

6. Device telemetry records device-wide power in mW, temperature, utilization, clocks and VRAM before and after trials. Also retain peak PyTorch allocated and reserved bytes. Samples may be stale or coarser than a kernel.

   For energy estimates, repeat a matched arm continuously over many sensor periods, integrate timestamped power samples using trapezoids and report idle background and sampling uncertainty. Endpoint readings alone cannot establish per-kernel energy.

7. **Kill gates** include any wrong byte, bad status, unexpected release, stale epoch, dirty restore, changed projected channel, unauthorized write, failed negative control, compile or launch failure, OOM, telemetry loss, competing compute PID, temperature ≥85 °C, free VRAM below 1 GiB, guard denial or one-hour timeout.

   Temperature, reserve and timeout are operational choices for this harness. The sample checks run between trials. Discard incomplete logs, including any run without the final completion row and exit zero. Do not infer a speedup from a shorter code path or a quality gain from an exact side channel.
