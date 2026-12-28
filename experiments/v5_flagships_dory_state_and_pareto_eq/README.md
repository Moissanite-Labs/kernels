# Equalization, state continuity and adaptive depth

[Results](RESULTS.md) cover full-vocabulary next-token scores, cached greedy decoding and a controlled state-tracking task on a single SM 86 laptop. This package contains source, token decisions, loss summaries and timestamped board samples. It contains no checkpoint, fitted bridge or full logits.

## Replay

Run `./reproduce_cpu.sh` with Python 3.12 or later and GNU core utilities. It checks file hashes, replays the tables three times and compares the output byte for byte. The analysis uses only the standard library. It recomputes scores from window or token statistics and integrates linear power segments between samples. It cannot rerun inference from those statistics.

## Fresh measurements

Use a separate copy for new results. The scripts write under `results/`. Set `PYTHON` to the absolute interpreter path, `GPU_SMI` to the board query utility, `HF_HUB_CACHE` to a local hub cache and `BLOCK_CACHE` to a new private directory outside the package. Temporary tensors, including validation and test logits, go there. Keep it through decode.

Set `RESOURCE_GUARD_SCRIPT` to the host guard. The launcher requests one idle device, 12 GiB available host RAM and a time limit. It runs directly when this variable is absent or `RESOURCE_GUARD_ACTIVE=1`. Use the guard on shared hosts. All runs use offline mode. Each stage checks allocator cleanup and reads board memory after the child exits.

The two local release directories supply architecture code, configuration, tokenizers and packed tensors. Verify their provenance before importing any code. Set `HYBRID_ROOT` and `DENSE_ROOT` to those directories and set `HYBRID_RUNTIME` and `DENSE_RUNTIME` to their importable loader names. The hybrid loader must also provide the cached four-pass graph implementation.

The source revisions are pinned in `src/models.py`. The text loader expects the raw WikiText-2 parquet snapshot pinned in `src/data.py`. Install the tensor framework with GPU support, its transformer library, tokenizer and tensor file readers, the parquet reader, Triton and the management library bindings. The launcher builds the native projection in a temporary directory.

```sh
./stage.sh bridge hybrid
./stage.sh bridge isolate
for seed in 11 22 33; do ./stage.sh loops "$seed"; done
./stage.sh pipeline branch
./stage.sh quality robust
./stage.sh compact batch
./stage.sh compact fused
for arch in hybrid dense; do
    ./stage.sh quality "$arch"
    if [ "$arch" = hybrid ]; then ./stage.sh cross hybrid; fi
    ./stage.sh decode "$arch"
done
```

## Quantization protocol

The RMS fit and exponent selection use validation offsets 0 and 512, with 512 targets each. Selection minimizes forward KL. A separate inverse-temperature search minimizes validation loss for each arm.

Test starts at 32,768, past the original selection windows. Each independent 256-target window begins with token 1. The dense backbone uses causal attention for this diagnostic. Its native bidirectional classification task has different semantics.

The follow-up uses 4,096 RMS targets starting at validation offset 4096, then 1,024 selection targets at offset 8192. Each projection floors channel RMS at 10% of its channel mean. Testing starts at offset 65536. The follow-up changes both sample size and floor, so it cannot distinguish their individual effects.

Group size is 64. Rotated projections use a normalized Walsh transform and a 16-entry half-precision table. We scale weight columns by RMS raised to the chosen exponent, center scales geometrically and clip them to [1/128,128]. The reciprocal multiplies the signs offline.

The same half-precision diagonal kernel serves both exponents. The reference release reconstructs byte signs from seeds, so storage comparisons must specify the representation.

The hybrid release protects 29 mixer projections and both vocabulary matrices at eight bits. The matched experiment retains those pins. The expanded experiment covers every mixer and the additional matrices listed in `src/inventory.json`, including the output head. It assigns the last adapter gate to NF4. The input embedding stays at eight bits. The dense experiment keeps both vocabulary matrices at full precision.

The dense embedding stays on the host. The reference models stream selected linear weights from host memory. The measurements include these transfers. The packed hybrid uses captured graphs, while the dense model uses a dynamic cache. Prefill, model loading, graph capture and warmup precede each timed interval. Each round rotates the arm order and emits 64 tokens after prefill.

## State intervention

Four passes share the recurrent layers. Each pass has its own cache. Two rank-256 maps fit centered residuals by reduced-rank ridge regression on 2,048 validation positions. The first uses pass three and the second uses pass four with all feedforward blocks omitted. A disjoint 512 positions set the margin to the third largest erroneous prediction margin. Only strictly larger margins exit.

Each branch first evaluates the speculative tail. A rejection restores the tail state and executes the fourth pass. Skip copies the current attention entries and freezes dynamic state. Keep restores the tail, executes every fourth-pass mixer except feedforwards and applies the second map.

Transfer shifts the fourth ring and appends the newest third-pass input. It applies the third-pass projected writes and decays to the fourth accumulator and copies attention entries.

The live prompts use test offsets 512, 1024 and 1536. Each starts from token 1 and 32 text tokens. Replay replaces generated inputs with fixed-policy tokens. Four further text windows start at offset 2048. All policies maintain independent cache histories. Alternating interventions compare each full step against the repaired trajectory with the same preceding text and bridge readout.

## State tracking

A conditional sequence model predicts the last symbol of a four-instruction program. Each instruction applies one of eight fixed random permutations to a parent symbol. Easy programs reference the initial symbol directly. Hard programs form a chain.

The input contains the initial symbol, instructions and causal parent indices. Targets are withheld from the network. The train and test sets use disjoint instruction tuples.

One shared update reads the previous parent state and the local operation. Only the root starts with symbol information. A two-pass final node on the chain cannot see the initial symbol. Because every operation is bijective and the start is uniform, the population optimum there is chance. This limit depends on the local architecture.

Training supervises all four states equally. The shallow and standard arms add the old state before normalization. The equilibrium arm retains 5% of the old state and penalizes motion after parent information arrives.

The exit tests mean squared hidden change after pass two against 0.0144. It never evaluates the output head to choose depth. Each timed prediction reads one program and emits one symbol. Predictions are independent across programs.

The first implementation reads the gate score on the host. The follow-up retrains the same equilibrium arm, checks every test loss and prediction, then queues two independent queries. A pinned buffer and a completion event let the host read one score while the next query runs.

This measures throughput with two requests in flight. Exactly one branch runs the head. The longer branch first executes two more passes. Both implementations record every chosen depth. The comparison includes dispatch, input copies from device storage and output collection.

The measurement environment used Python 3.12, torch 2.15.0, transformers 5.24.0, tokenizers 0.23.3, safetensors 0.8.0, Triton 3.9.0, pyarrow 26.0.1 and toolkit 13.4. The stage launcher uses the default binding import or a verified file supplied through `NVML_MODULE`.

The batch comparison shuffles the same test programs, groups them in 512s and gathers unresolved states after the second pass. The extra two passes run only on that subset. Each interval repeats the full shuffled test 16 times, including the gate, indexing and final argmax. The repeats increase measurement time without increasing the number of distinct test examples.

A throughput follow-up processes all 2,048 shuffled programs together. A single reduction computes each hidden-change flag. The shorter index list selects programs for re-encoding. Only their final states scatter back for the shared readout. The batch size and implementation both change. Each reported ratio compares the two policies at the same batch size.

The file `results/inputs.json` identifies each checkpoint revision and source size. Shard identifiers come from local content-addressed cache names and release manifests. Timed rows retain the complete token or program decisions. The short crash record contains only board samples and an explicit unknown allocator result.
