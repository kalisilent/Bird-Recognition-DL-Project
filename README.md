# Improving Prototype-Based Bird Recognition

BirdCLEF+ 2026 research project: understanding the data, testing self-labeling, investigating soundscape adaptation, and studying **Squeeze-and-Excitation (SE) and Slot Attention** for focal bird recognition.

**Reporting metric: macro ROC-AUC.** The selected v3 architectures are SE and Slot Attention (BGS and SLOT). V0 is an internal reference. AudioProtoPNet and Perch are external references. BEST is not a selected architecture in this repository.

## 1. Problem and literature

Focal recordings often foreground a particular animal. Soundscapes contain overlapping calls, distant birds and environmental sounds. Performance on focal recordings does not establish performance on soundscapes.

The review follows the presentation's structure: **what the researchers did, what remains unresolved for our setting, and how the work informed our experiments**. A limitation here is a question for our project, not necessarily a flaw in the original paper.

### Bird sound models and comp etition context

| Paper | What they did | Gap / limitation for our project | Why it matters to us |
|---|---|---|---|
| **AudioProtoPNet** — Heinrich et al. ([paper](https://arxiv.org/abs/2404.10420)) | Combined ConvNeXt features with learned vocalization prototypes to support interpretable bird classification. | Published results do not establish how our adapted heads behave on the focal-to-soundscape shift. | Supplies the frozen backbone, prototype initialization and a published reference throughout v1–v3. |
| **Perch 2.0** — van Merriënboer et al. ([paper](https://arxiv.org/abs/2508.04665)) | Produced pretrained multi-taxa species scores and embeddings for bioacoustic transfer learning. | General benchmarks do not answer whether our APN-head changes improve this focal split or transfer to forest audio. | Provides an external v3 reference on matched recordings and classes. |
| **Can Tokens Compete?** — Miyaguchi et al. (2026; [paper](https://arxiv.org/abs/2607.14474)) | Ensembled frozen Perch v2, HGNetV2-B0 sound-event detection and non-bird prototypes; reported a **0.936 private leaderboard score**. Also compared token-based representations with specialist models. | An ensemble does not isolate our individual prototype-head changes. Its multi-taxa soundscape leaderboard score is not directly comparable with bird-only focal ROC-AUC. | Establishes BirdCLEF+ 2026 context and motivates controlled experiments with explicit class coverage. |

### Methods behind our experiments

| Paper | What they did | Gap / limitation for our project | Why it matters to us |
|---|---|---|---|
| **Noisy Student** — Xie et al. (CVPR 2020; [paper](https://arxiv.org/abs/1911.04252)) | Trained a student on human and teacher-generated labels, injecting noise during student training and iterating the process. | Incorrect pseudo-labels can reinforce mistakes; image-domain results do not establish gains on our soundscapes. | Motivates **v1** confidence weighting, agreement weighting and prototype self-updates. Our v1 adapts self-training rather than reproducing the full Noisy Student recipe. |
| **Squeeze-and-Excitation** — Hu et al. (CVPR 2018; [paper](https://arxiv.org/abs/1709.01507)) | Learned channel-dependent weights to recalibrate CNN feature responses. | Image-network improvements do not guarantee better bird-audio prototype matching. | Motivates the final **v3 SE** head: reweight frozen APN features before prototype matching. |
| **Slot Attention** — Locatello et al. (NeurIPS 2020; [paper](https://arxiv.org/abs/2006.15055)) | Used iterative competitive attention to form task-dependent slots from visual features. | Audio slots need not specialize into distinct sound patterns; our BGS run showed low effective slot usage. | Motivates the final **v3 Slot Attention** family: BGS for background representations and SLOT for classifying slot representations. |

**Research question:** can self-labeling, feature reweighting or dynamic slot representations improve prototype-based bird recognition, and under which evaluation conditions?

The literature led to **v1 self-labeling**, then **v2 controlled architecture and soundscape experiments**, and finally **v3 SE and Slot Attention**. These methods are established; our contribution is their implementation and experimental analysis in this setting. See the [detailed literature review and connection to each version](docs/literature_review.md).

## 2. Dataset and EDA

The supplied EDA recorded 234 target classes (162 birds), 35,549 focal recordings, and 10,658 soundscapes. Of the soundscapes, 66 had annotations and 10,592 were unlabeled. The 1,478 annotation rows reduced to 739 unique labeled five-second windows.

The saved EDA report adds that only **0.578% of soundscape time is labeled**, **28 categories have no focal examples**, and **89.45% of labeled clips are multilabel**. Fifty of the 75 soundscape-labeled categories occur at only one labeled site. Its candidate grouped validation split supports ROC-AUC for only 49 of 234 categories; this is an EDA proposal, not the final experimental split. The [extracted EDA results](results/eda/README.md) include all 234 category-support rows, 13 original figures, and page-referenced findings.

The EDA code audits schemas, duplicates, label coverage, class imbalance, recording sources, site/time patterns, audio headers, acoustic features, and candidate grouped splits. It exports tables and plots. It samples acoustic features rather than claiming to analyze every waveform. [EDA details](docs/dataset_and_eda.md)

## 3. v1: self-labeling

We adapted bird prototypes and added a local prototype head and global head. Starting from A0, experiments compared extra human-label training (A), confidence-weighted pseudo-labels (B), agreement-weighted pseudo-labels (C), and agreement plus prototype updates (D).

Reported soundscape ROC-AUC was about 0.877 for the adapted model, 0.879 for confidence, 0.878 for agreement, and 0.879 with updates, compared with 0.910 for published APN. The new rules did not close the soundscape gap.

**Source qualification:** the supplied v1 notebook is the early implementation (linear global head, averaged final predictions, prototype learning rate 0.05). Later reported results followed changes described in the chat (MLP, local-only final prediction, 0.005). The archived code and later results are explicitly distinguished. [v1 details](docs/v1_self_labeling.md)

## 4. v2: stronger evaluation and architecture changes

Five-fold evaluation groups soundscapes by site and date. Each held-out fold is predicted by a model adapted on the other folds. V0-V6 test background capacity, bird prototype count, freezing, an adapter, augmentation and a combination.

| Variant | Change | Soundscape ROC-AUC | Focal ROC-AUC |
|---|---|---:|---:|
| APN | Published reference | 0.892 | 0.976 |
| V0 | Adapted prototypes | 0.789 | 0.980 |
| V1 | 20 background prototypes | 0.791 | 0.980 |
| V2 | 10 prototypes per bird | 0.801 | 0.981 |
| V3 | Freeze APN prototype rows | 0.865 | 0.975 |
| V4 | Feature adapter | 0.816 | 0.984 |
| V5 | Noise augmentation | 0.809 | 0.979 |
| V6 | Background capacity + adapter + augmentation | 0.840 | 0.984 |

These are rounded historical results. More adaptation helped focal recordings but soundscape fine-tuning reduced scores in the reported run. The independent no-bird output did not directly compete with bird scores. [v2 details](docs/v2_architecture_experiments.md)

## 5. v3: SE and Slot Attention

All selected variants use the frozen AudioProtoPNet backbone. Training uses focal recordings and the experiment evaluates held-out focal clips. Split whole recordings before constructing five-second windows.

### Final architecture

[![Final v3 architecture: frozen AudioProtoPNet audio encoder, SE channel reweighting, and the BGS and SLOT implementations of Slot Attention, with independent clip ROC-AUC evaluation.](docs/assets/v3_architecture.png)](docs/assets/v3_architecture.svg)

**Figure 1.** Our two final architecture families: **SE** and **Slot Attention**. Panel A shows the shared frozen encoder. Panel B shows SE before prototype matching. Panels C1 and C2 show the two Slot Attention implementations: BGS generates competing background representations, while SLOT classifies dynamic slot representations. Each variant produces its own predictions and is evaluated independently using macro ROC-AUC.

Blue identifies the input and frozen encoder; teal and purple identify the trainable heads. The feature shape is the observed **1024 × 8 × 19**, giving **152 patches**. Audio and feature illustrations are schematic, not extracted explanations of a trained model.

[View the full-resolution PNG](docs/assets/v3_architecture.png) · [Editable vector SVG](docs/assets/v3_architecture.svg) · [Figure source](scripts/draw_architecture.py)

The supplied prototype notebook evaluates 3,565 held-out recordings (14,205 windows). Its printed main comparison uses a reported 160-bird mask; Perch coverage was not independently verified in this run.

| Model | Role | Recorded focal clip ROC-AUC | Printed 95% CI |
|---|---|---:|---|
| V0 | Internal reference | 0.9828 | [0.980, 0.986] |
| **SE** | Channel reweighting before prototype matching | **0.9858** | [0.983, 0.988] |
| **BGS** | Adapter and dynamic background slots | **0.9802** | [0.977, 0.983] |
| **SLOT** | Slot representations with matching and reconstruction losses | **0.9668** | [0.962, 0.971] |

![Recorded v3 ROC-AUC comparison](results/v3/recorded_roc_auc.png)

SE has the highest recorded ROC-AUC among the selected variants. Its paired gain over V0 is +0.0030 (95% CI [+0.0014, +0.0047]). BGS has a printed paired difference of -0.0027 ([-0.0054, +0.0003]), while SLOT has -0.0159 ([-0.0199, -0.0120]). Neither slot variant improves ROC-AUC over V0 in this run; the BGS interval includes zero. BGS used 1.15 of 6 slots per clip, while SLOT used 6.00 of 6, using a threshold of more than 5% of patches. This diagnostic does not establish semantic separation.

The newly supplied **baseline notebook used a different, smaller saved split: 376 test recordings**, despite printing `pilot=false`. Its published APN and Perch scores are **0.9829** and **0.9812**, respectively, on 160 common bird classes. These are separate-run results, not matched comparisons with the prototype table. The earlier secondary-source scores (0.9815 and 0.9795) are preserved in `results/v3/previous_reported.csv`. The prototype run lacked attached baseline outputs, so paired external comparisons remain unavailable. [Full extracted results and provenance](docs/v3_se_and_slot_attention.md#saved-notebook-results)

## 6. Run the project

Python 3.10+; a CUDA GPU is recommended for real training. Install an appropriate PyTorch build for your machine. Dependencies and model weights are not bundled.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
# Only for Perch baseline extraction:
python -m pip install -r requirements-perch.txt
```

Download the competition data through your authorized Kaggle account. The dataset folder must contain train.csv, taxonomy.csv, sample_submission.csv, train_soundscapes_labels.csv, train_audio/ and train_soundscapes/.

```bash
python main.py eda --data data/birdclef-2026
python main.py train --version v1 --data data/birdclef-2026 --output outputs/v1_original
python main.py train --version v2 --data data/birdclef-2026 --output outputs/v2
python main.py baselines --data data/birdclef-2026 --output outputs/baselines
python main.py train --version v3 --data data/birdclef-2026 --step1 outputs/baselines --output outputs/v3
```

Use `--pilot` for a small diagnostic run and a separate output directory. Use `--variant SE`, `--variant BGS` or `--variant SLOT` to run one final variant; use a separate output directory for each configuration. With step 1 attached, v3 reuses its split, including a full split if that is what step 1 contains. `--dry-run` checks input paths and prints the configuration without loading models. Full training has not been reproduced locally.

To resume, rerun the same command with the same output and configuration. Conflicting configurations are rejected, never automatically deleted. Run one workflow per process. Defaults use zero data-loader workers for portability of the notebook-derived workflows.

## 7. Repository guide

- `src/birdclef/models/`: commented model definitions for v1, v2 and selected v3 architectures.
- `src/birdclef/experiments/`: ordered notebook-derived training and baseline workflows.
- `src/birdclef/eda/`: original EDA analysis converted into callable stages.
- `src/birdclef/evaluation/`: shared ROC-AUC and recording-bootstrap reporting.
- `configs/`: JSON configuration overrides.
- `results/`: historical tables with provenance; never mixed with newly generated outputs.
- `docs/`: detailed research progression and implementation notes.
- `notebooks/original/`: unchanged source notebooks and SHA-256 manifest.
- `tests/`: model, metric and workflow checks.

Original notebooks retain their historical contents, including unselected variants and metrics. Executable v3 selection and its generated report are restricted to the agreed scope. Dataset audio, checkpoints, caches, private conversations and virtual environments are excluded from Git.

## Limitations and next steps

The early v1 source does not reproduce the final v1 run unchanged. New training may differ from historical results due to library versions and stochastic execution. Prototype matching and illustrative vector diagrams do not establish human-interpretable sound semantics by themselves. Possible pretrained-data overlap is unresolved. Focal results do not establish soundscape or competition leaderboard improvements.

The next research steps are paired baseline comparisons, investigating slot collapse, and evaluating selected architectures on soundscapes. These are future experiments, not completed results. See [implementation and validation notes](docs/implementation.md).
