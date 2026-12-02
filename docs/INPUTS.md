# Input conventions

Source schema: etma-sr-source-v1. N denotes checkpoints and K source events.

| Field | Shape or meaning |
| --- | --- |
| schema | etma-sr-source-v1 |
| metric_units | percent |
| metadata | Dataset, model, seed and optional held-out event |
| updates | N optimizer-update counts |
| events | K aligned, distinct event identifiers |
| clean_miou, augmented_miou | N × K |
| clean_iou, augmented_iou | N × K × 4 |
| clean_confusion, augmented_confusion | N × K × 4 × 4 integer counts |

Defaults: N=100 and updates=500,1000,...,50000. BRIGHT uses K=13; the custom xBD-S12 protocol uses K=11. Class order is background, intact, damaged, destroyed. Confusion rows are reference classes and columns are predicted classes. Ignore-label pixels are excluded.

Four-view statistics derive from predictions after logits are realigned and averaged. Input validation checks dimensions, counts, IoU consistency and fixed reference support. Target metrics are rejected as selector inputs.

Source events without reference support for either critical class are excluded from the critical-class rank component; other source statistics retain them. This applies to Mexico in the xBD-S12 example.

## Comparison rules

Computed: Pooled, EventMacro, WorstClass, EventRisk, MeanMinusSD, Mean-1.645SE, CVaR-Clean, QRM-Clean, MAD-Proxy, PrincipledProxy, ClusterVal-Proxy, AugVal, Aug-Risk, CVaR-Aug, Aug-Median, CleanAug, QRM-Aug, Shift-Mean, Shift-Tail, Rolling5, Last, Within0.5 and Rank-Anchor.

EventRank, LOEO-Vote and Plateau5 require archived selections matched by source fingerprint. xBD-S12 comparisons are Pooled, EventMacro, EventRisk, MeanMinusSD, Within0.5 and Rank-Anchor.

EventRisk/Aug-Risk use population SD with coefficient 0.5; MeanMinusSD uses sample SD. Mean-1.645SE uses sample SE. Tail means use four events; quantiles use linear interpolation. PrincipledProxy weights are 0.50/0.25/0.15/0.10, with constant normalized components set to 1. ClusterVal-Proxy groups events by SHA-256(name) modulo 3. Rolling5 starts at checkpoint five. Score ties select the earliest checkpoint.

## Target evaluation

Regret is trajectory-maximum target mIoU minus selected-checkpoint target mIoU, in percentage points. Mean Regret averages run means; Worst Regret averages each run's maximum event regret. Target statistics are evaluated after the source-only choice is locked.
