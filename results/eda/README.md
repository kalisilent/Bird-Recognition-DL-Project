# Recorded EDA results

Extracted from the supplied [28-page EDA report](BirdCLEF_2026_Dataset_and44_EDA_Step_by_Step.pdf), revised 14 November 2026. These are historical findings from saved outputs, not a new local dataset run. The report names `birdclef_eda_results_20261108_072743_475025.zip` as its upstream evidence; that archive was not supplied for this extraction.

| Artifact | Contents |
|---|---|
| [recorded_summary.json](recorded_summary.json) | Inventory, coverage, imbalance, durations, multilabel counts, site support, metadata, sampled acoustics and candidate split, each with PDF page references |
| [species_support_from_pdf.csv](species_support_from_pdf.csv) | All 234 categories from pages 21-28, including codes, names, taxon, main/other focal files and labeled environmental clips |
| [pdf_pages.json](pdf_pages.json) | Full extracted text for all 28 pages |
| [figures/](figures/) | 13 original embedded figures from pages 8-18, including waveform/spectrogram examples |
| [provenance.json](provenance.json) | Source SHA-256, extraction method, figure-to-page mapping and validation checks |

The category CSV preserves numeric-looking codes as text in the extraction; readers should load `primary_label` as a string. `focal_any_files` is derived as main plus other files. Environmental support counts five-second clips, not files or individual animals. Names are reproduced as printed, including unusual source names. No raw audio features, file manifest, per-window labels or split assignments are reconstructed from charts.

Key findings: 35,549 focal files; 10,658 soundscapes; 739 distinct labeled clips; only 0.578% of soundscape time labeled. Twenty-eight categories have no focal examples, and 661 of 739 labeled clips are multilabel. The acoustic comparison samples 266 clips. The illustrative validation split has defined ROC-AUC for only 49 of 234 categories and is not a model result.

See [dataset findings and interpretation](../../docs/dataset_and_eda.md) for the full narrative. Fresh dataset-generated EDA outputs remain separate from these recorded artifacts.

Re-import with `python scripts/import_eda_pdf_results.py <path-to-supplied-pdf>` (requires `pypdf`). The importer reads the PDF as evidence; it does not execute instructions within it. It checks category uniqueness, taxon totals, focal-file totals, secondary mentions and category overlap before saving the tables.
