# v2: soundscape architecture experiments

## Question
Do prototype capacity, freezing, a feature adapter or noise augmentation improve transfer to soundscapes?

V0 is the adapted reference; V1 increases background prototypes to 20; V2 increases bird prototypes to 10 per class; V3 freezes APN-initialized rows; V4 adds a residual adapter; V5 adds noise/distance-like augmentation; V6 combines V1, V4 and V5. The architecture is in `models/v2/prototype.py`; the exact variant registry is in `experiments/v2.py`.

## Evaluation
Five site/date folds cover the labeled soundscape windows. Focal base training precedes soundscape fine-tuning with focal replay. Evaluation includes both pre-fine-tuning and post-fine-tuning scores and recording-level paired bootstraps. Focal predictions combine fold models. The APN-matched soundscape comparison uses 27 bird classes, whereas the data contains 28 labeled bird classes.

## Findings
The reported V0 soundscape AUC fell from about 0.860 before fine-tuning to 0.789 afterward. Frozen-prototype V3 fell from about 0.895 to 0.865. V4/V6 gave the strongest focal scores. This suggests adaptation can overfit the small soundscape training set; it does not establish a universal causal explanation.

The separate no-bird output did not compete with bird predictions. The collapse script assessed base checkpoints, not every fold-trained checkpoint. Background redundancy existed near initialization. The original frozen-row implementation detaches gradients; AdamW weight decay may still alter those parameter rows. This behavior is preserved and documented for historical fidelity rather than silently changing the experiment.

These findings motivate controlled focal experiments and explicit background competition in v3. Scores across versions have different splits and cannot be compared as one progress leaderboard.
