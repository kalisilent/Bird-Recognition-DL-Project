# Validation

Checks use generated data and CPU execution. They do not reproduce BirdCLEF scientific results.

- All extracted Python modules compile.
- Seven unit tests passed: model parity against original notebook definitions for SE, BGS and SLOT, finite gradients, ROC-AUC with ties and undefined classes, paired bootstrap identity, invalid score rejection and incompatible-run protection.
- v1: completed A0 and A/B/C/D, pseudo-label updates, prediction, ROC-AUC evaluation and plots with a stand-in APN backbone.
- v2: completed all seven variants, soundscape folds, focal prediction and ROC-AUC reports with a stand-in APN backbone.
- Baselines: completed APN and Perch extraction with stand-in models and ROC-only reporting.
- v3: completed V0, SE, BGS and SLOT, prediction, slot diagnostics and ROC-only output. Also verified checkpoint resume after an integration fix.
- EDA: completed on synthetic audio, exporting 42 CSV tables, 21 PNG charts, summary and ZIP.
- Linked baseline-to-v3 run: verified reuse of the split, published baseline loading, shared coverage mask and paired ROC-AUC CSV output.
- CLI help works without ML dependencies. Models are imported only when training starts.

The synthetic dataset has 48 focal recordings, 15 soundscapes, four target classes and random waveforms. Its audio uses WAV headers under competition-like filenames for quick generation; SoundFile reads the headers. Synthetic score values have no research meaning and are not published under results/.

The local package snapshot is in validation-environment.txt. Actual pretrained APN loading, Perch backends, CUDA execution and full competition training remain unverified. The real audio and trained prediction arrays were not supplied locally. The early v1 source/result mismatch remains documented.

The later supplied v3 notebooks provide saved real-run outputs, now extracted under `results/v3/` with source hashes and cell indices. This is an import of recorded results, not local scientific reproduction. The baseline notebook used 376 test recordings and the prototype notebook used 3,565, so no paired external comparison is established by this import. See [the saved-notebook results](v3_se_and_slot_attention.md#saved-notebook-results).

The supplied 28-page EDA PDF is archived under `results/eda/` with its SHA-256, page text, structured findings, 234 category-support rows and 13 original figures. Import checks reconcile the unique category codes, taxon totals, 35,549 primary files, 7,383 secondary mentions and focal/soundscape category overlap. This verifies extraction consistency, not the original audio analysis. The PDF's unfinished quality, listening and split-design checks remain unfinished; its 49-category candidate validation coverage is not a model score.

Reproduce unit checks with `python -m pip install pytest` then `python -m pytest -q`. For integration checks, `python tests/make_synthetic_data.py` creates ignored fixtures and small configuration files. Set `BIRDCLEF_FAKE_APN=1` for stand-in training checks; never set it for a scientific run.
