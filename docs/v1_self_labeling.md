# v1: prototype self-labeling

## Question
Can unlabeled soundscapes help, and is agreement between a local prototype head and global head a better trust rule than confidence?

## Implementation
Frozen APN features feed bird prototypes, a separate no-bird output and a global classifier. A0 adapts on human labels. All later branches start from A0. A uses human labels, B uses confidence weights `abs(2q-1)`, C uses agreement weights `1-abs(p_local-p_global)`, and D also moves prototypes toward weighted matched patches with an EMA update.

The code uses soft targets and continuous loss weights; it does not hard-filter all pseudo-labels by a threshold. Local and global heads share a backbone and are not statistically independent views. The separate no-bird output does not directly suppress bird logits.

## Evaluation
Soundscapes use train/dev/test groups based on site and date. Unlabeled files from held-out groups are excluded. Focal files are split before windows, with rare classes retained for training. ROC-AUC is bootstrapped over whole recordings.

## Provenance limitation
The supplied notebook has no saved execution results and is an early implementation. It uses a linear global head, averaged local/global final scores and prototype learning rate 0.05. Later chat changes describe an MLP, local-only prediction and 0.005. `results/v1/recorded.csv` belongs to the later reported run and must not be attributed to a fresh execution of this original source.

The small self-labeling gains did not beat published APN on the reported soundscape test. This motivated wider evaluation in v2. The Python workflow intentionally preserves the original v1 algorithm rather than silently reconstructing undocumented revisions.
