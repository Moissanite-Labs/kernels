# Router development protocol

Compare the dilated MLP and three two-layer RF9 models on 768 new episodes per seed with validation filler and three writes plus a query. Keep the prior window router as the reference.

Select the RF9 model with the most episodes with all four exact events, then most exact events, then source order. Same frozen model, initialization, examples, draw schedule and final update as the full fits. No final retrieval scores in selection. Refit the selected architecture with matched controls before the final sweep.

## Candidate architectures

| Model | Parameters | Description |
| --- | --- | --- |
| Prior window | 22,825 | Single-layer pointer over a 5-word window |
| Seven offsets | 23,369 | Dilated MLP with offsets at -4,-2,-1,0,1,2,4 |
| Two layers | 19,689 | Two 5-word conv layers, 120→40 then 200→40 |
| Two layers + unit norm | 19,689 | Same with L2 normalization between layers |
| Local contrast | 19,689 | Two layers with neighbor-difference contrast |

## Selection criterion

Each seed runs 768 independent episodes with new pseudowords, new sentence compositions and WikiText validation filler. An episode scores when all four gold events (three writes and one query) are present. Ties break on total exact events, then source order. The selected architecture is refit with matched controls (bare features, mixed features, masked context at three radii) before the final evaluation sweep.

Per-seed development records are in [DEVELOPMENT.csv](DEVELOPMENT.csv).
