# ETMA-SR

Source-only checkpoint selection for cross-event multimodal building damage assessment via eventwise training-maturity analysis.

Jin Dai and Xin Wang

## Quick start

Python 3.10+ and NumPy are required. Selection runs on cached validation statistics without a GPU.

~~~bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
~~~

Run the xBD-S12 example:

~~~bash
python demo.py --input data/source_examples/xbd_source.json --expected data/source_examples/xbd_expected.json
~~~

Save a selection:

~~~bash
python demo.py --output results/bright_selection.json
~~~

## Contents

| Path | Purpose |
| --- | --- |
| src/ | ETMA-SR, comparison rules and metrics |
| configs/config.yaml | Frozen method parameters |
| data/source_examples/ | Two complete 100-checkpoint source-validation examples and expected outputs |
| data/archived_selections/ | Archived baseline selections |
| data/paper_results/ | 3,402 BRIGHT evaluation records |
| data/target_diagnostics/ | Separate target-evaluation example |
| tests/ | Regression tests |
| assets/ | Five Hawaii imagery, label and prediction panels |
| docs/INPUTS.md | Input schema and evaluation conventions |

## Selection

Rank-Anchor combines ranks of four-view event-mean mIoU, EventRisk and critical-class lower-tail evidence. ETMA constructs E/T/M/A candidates; source-event votes, five risk margins and the ordered g_T and g_slope corrections select one checkpoint.

~~~python
from src.etma_sr import load_config, load_source, select_checkpoint

config = load_config("configs/config.yaml")
source = load_source("data/source_examples/bright_source.json", config)
decision = select_checkpoint(source, config)
print(decision["selected_update"])
~~~

The input schema is etma-sr-source-v1. Metrics use percentages; arrays contain checkpoint-by-event mIoU, four-class IoU and integer confusion counts. Confusion rows are reference classes and columns are predicted classes: background, intact, damaged and destroyed. Augmented statistics use aligned, averaged four-view logits. See [input conventions](docs/INPUTS.md).

The BRIGHT example uses DamageFormer, seed 2025, with Derna held out (13 source events). The xBD-S12 example uses SiamCRNN, seed 2026 (11 source events). Both include 100 checkpoints at 500-update intervals. Configuration uses JSON syntax compatible with YAML 1.2. Invalid candidate ordering raises an error.

## Comparison and evaluation

The implementation computes 23 comparison rules from source statistics. EventRank, LOEO-Vote and Plateau5 replay archived selections for an identical source fingerprint. The BRIGHT example includes all 26 comparisons; xBD-S12 uses the six fixed rules evaluated in the paper.

mIoU averages four class IoUs; Rare-IoU averages damaged and destroyed. Zero-union classes receive IoU=0. Target diagnostics and the 3,402-row results CSV are retrospective evaluation records and do not enter selection. The included caches cover two example runs; repeating all selections requires the remaining source caches.

## Visual example

SiamCRNN example from BRIGHT (Chen et al., 2025), sample hawaii-wildfire_00000027.

| File in assets/ | Content |
| --- | --- |
| [pre_event_optical.png](assets/pre_event_optical.png) | Pre-event optical imagery |
| [post_event_sar.png](assets/post_event_sar.png) | Post-event SAR |
| [reference_labels.png](assets/reference_labels.png) | Reference damage labels |
| [within0_5_prediction.png](assets/within0_5_prediction.png) | Within0.5 prediction |
| [etma_sr_prediction.png](assets/etma_sr_prediction.png) | ETMA-SR prediction |

Images are 716 × 716 RGB display panels, not raw sensor files or class-index masks.

## Data and attribution

- [BRIGHT](https://zenodo.org/records/14619797)
- [xBD](https://xview2.org/dataset)
- [xBD-S12](https://zenodo.org/records/18960454)

Expected outputs contain reference diagnostics and archived selections. Archived baseline records cover 126 BRIGHT runs; the paper CSV contains 126 event–run evaluations × 27 rules = 3,402 records. The target diagnostic contains a separate 100-checkpoint BRIGHT confusion trajectory.

All 3,402 checkpoint choices were checked against the manuscript: ETMA-SR and 23 comparison rules were recomputed; three archived rules were replayed.

Cite the manuscript and relevant dataset publications. Imagery and annotations retain their providers' terms.

## License

Copyright 2026 Jin Dai and Xin Wang. All rights reserved. See LICENSE.
