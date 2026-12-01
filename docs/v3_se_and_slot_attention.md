# v3: SE and Slot Attention

## Architecture figure

[![Shared APN encoder and the independent SE, BGS and SLOT model paths](assets/v3_architecture.png)](assets/v3_architecture.svg)

The figure follows the executable models below. It distinguishes the shared frozen encoder from the trainable heads and shows the training objectives separately from inference. SE and Slot Attention are the two selected families; BGS and SLOT are separate implementations within the Slot Attention family.

Regenerate the PNG and editable SVG with `python scripts/draw_architecture.py` from the repository root. Only NumPy and Matplotlib are needed. Waveform, spectrogram and feature glyphs are illustrative; the dimensions and operations describe the default v3 implementation. Click the figure for the vector version.

## Common setup
Frozen APN ConvNeXt features; five-second audio at 32 kHz; log-mel with FFT 2048, hop 256 and 256 mel bins. The observed feature map is `[1024, 8, 19]`, or 152 patches. Teaching diagrams that say 160 patches are not the source of shape assumptions in code.

Train/test splits keep whole recordings together. Focal classes with at least two files retain a held-out example; singleton classes remain in training. Primary labels supervise training; secondary labels are masked at window level and included for clip evaluation. The historical full run used 3,565 test recordings. Some training outputs cover all target classes, while the main reporting mask selects birds.

## SE
`models/v3/se.py`: average over patches, use a small network and sigmoid to learn channel weights, multiply the original feature map, then match prototypes. Initial weights are approximately sigmoid(3), or 0.95. There is no manual assignment of channels to wind, pitch or bird species.

## BGS: background slots
`models/v3/prototype.py` uses an adapter and `models/v3/slot_attention.py`. Slots are generated per recording and projected into feature space. At each patch, bird similarity is multiplied by `sigmoid((bird_similarity - best_background_similarity) / tau)`. This creates direct competition, unlike v1/v2's independent no-bird score.

## SLOT: bird-pattern slots
`models/v3/bird_slots.py`: slots are compared with learned class vectors plus a background class. Training assigns the best fitting slot to the primary species and others to background, with a feature reconstruction loss. This is not the same classifier as BGS and does not begin with the APN bird prototypes.

## ROC-AUC findings
SE 0.9858, BGS 0.9802, SLOT 0.9668, compared with internal V0 0.9828. SE improves the reported focal AUC; the slot variants do not. The saved outputs report BGS slot usage of 1.15 of 6 and SLOT usage of 6.00 of 6 (share greater than 5% of patches per clip). SLOT should not be described as having the same measured collapse just because it also uses attention slots.

Only V0, SE, BGS and SLOT are executable v3 variants here. Baseline predictions are matched by row indices, filenames and class order. Without baseline output, the report explicitly marks Perch coverage unverified. Paired external comparisons require actual aligned arrays; recorded scalar scores cannot supply them.

AUC measures per-species ranking across recordings, not classification accuracy. Results are focal recognition results, not a soundscape leaderboard score. BEST and other archived v3 ablations remain in the original notebooks and raw extracted results for provenance, outside the selected architecture comparison.

## Saved notebook results

Imported from the user-supplied [prototype notebook](../notebooks/original/birdclef2026-focal-prototypes-8v3b.ipynb) and [baseline notebook](../notebooks/original/birdclef2026-focal-baselines-v3a.ipynb). Values are copied from saved outputs, not recomputed or locally reproduced. The unchanged notebooks and SHA-256 hashes are retained in `notebooks/original/manifest.json`. Cell indices below are zero-based.

### Prototype run: 3,565 test recordings

Cell 20 reports the following clip macro ROC-AUC on the notebook's reported 160-bird comparison mask. Training used 31,984 recordings / 59,249 windows; evaluation used 3,565 recordings / 14,205 windows. Seed 42, five training epochs and 1,000 bootstrap resamples were configured. The run did not load baseline outputs; its claim of common Perch coverage remains unverified.

| Model | Clip ROC-AUC | Printed 95% CI | Paired difference vs V0 | Paired 95% CI |
|---|---:|---|---:|---|
| V0 | 0.9828 | [0.980, 0.986] | — | — |
| SE | 0.9858 | [0.983, 0.988] | +0.0030 | [+0.0014, +0.0047] |
| BGS | 0.9802 | [0.977, 0.983] | -0.0027 | [-0.0054, +0.0003] |
| SLOT | 0.9668 | [0.962, 0.971] | -0.0159 | [-0.0199, -0.0120] |

The paired intervals support an SE improvement and a SLOT reduction relative to V0 in this run; BGS's interval includes zero. Differences are preserved exactly as printed and can differ from subtraction of rounded scalar scores. All-bird clip AUC was V0 0.9828, SE 0.9856, BGS 0.9798 and SLOT 0.9666.

### Baseline run: 376 test recordings

Cell 9 reused saved split `0bf03d0e1fad`: 1,162 training recordings and 376 test recordings (259 Xeno-canto, 117 iNaturalist). Cell 10 reports 2,147 training and 1,563 test windows. These observed counts take precedence over the printed `pilot=false` configuration; this is not the full prototype split. APN covers 160 of 162 birds, Perch covers 162, and the baseline comparison uses 160 common birds.

| Baseline | Clip ROC-AUC | Printed 95% CI |
|---|---:|---|
| AudioProtoPNet as published | 0.9829 | [0.976, 0.989] |
| AudioProtoPNet + linear probe | 0.8907 | [0.872, 0.906] |
| AudioProtoPNet mean prototypes | 0.9658 | [0.954, 0.976] |
| Perch v2 as published | 0.9812 | [0.973, 0.988] |
| Perch v2 + linear probe | 0.9150 | [0.899, 0.929] |
| Perch v2 mean prototypes | 0.9449 | [0.929, 0.956] |

These values come from cell 17. Do not rank the full-run prototype models against these smaller-split baselines or infer paired significance across notebooks. Earlier secondary-source baseline values (APN 0.9815, Perch 0.9795) remain archived separately and are not replaced as if they were measurements from the same run. Some baseline stage timings differ between intermediate output and the final summary; the raw outputs preserve both.

### Extracted artifacts

- [Selected prototype scores](../results/v3/recorded.csv), [paired comparisons](../results/v3/paired_vs_v0.csv), and [baseline scores](../results/v3/baselines_recorded.csv).
- [Prototype table](../results/v3/prototypes_notebook_table.json) and [baseline table](../results/v3/baselines_notebook_table.json) retain every printed main-table row, including historical ablations. Non-AUC columns are retained as printed text.
- [Prototype outputs](../results/v3/prototypes_notebook_outputs.json) and [baseline outputs](../results/v3/baselines_notebook_outputs.json) retain saved textual outputs with cell indices, including source-specific metrics, other paired comparisons, kNN results, diagnostics and timings.
- [Provenance](../results/v3/provenance.json) records source hashes, split sizes and limitations. Earlier values and their provenance are in `previous_reported.csv` and `previous_provenance.json`.

Re-import with `python scripts/import_v3_notebook_results.py <directory-containing-both-notebooks>`. This reads JSON outputs without executing any notebook cells. Executable model selection remains V0, SE, BGS and SLOT.
