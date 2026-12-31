# Data and attribution

## Source text

The prose in the three compressed development pools and the 6,004 test sentences comes from the archived WikiText-2 raw training, validation and test splits, respectively. Credit goes to Wikipedia contributors and the WikiText curators Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher. The [WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext#licensing-information) describes the corpus and its licensing. Its metadata lists CC BY-SA 3.0 and GFDL, and its licensing section links to CC BY-SA 4.0. The adapted prose excerpts here are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The archived preprocessing normalized Unicode to ASCII, collapsed whitespace, regularized punctuation, split at clause boundaries, selected sentences by length and excluded collisions. Some sentences contain section headings. The source split headings and links inferred from them for contributor histories are recorded in RAW_OMISSIONS_PROVENANCE.json (the inventory file itself is omitted from this public copy; see REPRODUCE.md). Tokenized or subsequently renamed headings can differ from current page titles. The source splits came from the local archive. No additional prose was fetched for this study.

## Tokenizer and frozen checkpoints

The Qwen team supplied the shared tokenizer for [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). The modified subset in bpe.gz retains only merge ranks and output token IDs needed to re-encode the fixtures. See the [snapshot license](inputs/QWEN_LICENSE.txt). Model revisions, file hashes and parameter hashes appear in MODELS.json. This release contains zero model or head tensors.

## Study fixtures

The development pools, original two grammars, hybrid lock, stored score tapes, attack inventory and MARGINS.csv.gz come from the prior local release (OOD-55). PREREGISTRATION.json pins every input by checksum. The new 24 frames are in inputs/new.txt. design48.py generates disjoint names in deterministic seed order. streams48.py constructs the 16-fact workloads with the last 224 tokens reserved for branch-specific material and a query.

The data.gz records in raw contain the shared pointer outputs, token lengths, sparse distinct zero-shot log probabilities and, on OOD-58, the hybrid components. The order is held clauses followed by the deduplicated grid corpus. Every trial stores the three arms in hybrid, prompt-only, verified order. Each event is five little-endian int64 values for the input name, relation code, output name, priority bits and decision. A, N and R have codes 0, 1 and 2 respectively. The separate direct and cut records include enough information to check decisions without the original weights. JSON and gzipped JSON lines preserve full precision. The two compressed CSV outputs contain clause predictions and branch outcomes.
