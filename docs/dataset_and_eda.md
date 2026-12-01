# Dataset and EDA

Workflow source: `notebooks/original/eda.ipynb`. Recorded findings below come from the supplied [EDA PDF](../results/eda/BirdCLEF_2026_Dataset_and44_EDA_Step_by_Step.pdf), revised 14 November 2026. Its results, source hash and original figures are preserved in [results/eda](../results/eda/README.md). They are historical outputs, not locally recomputed measurements. The Python workflow retains the complete analysis, not just the plots shown in the report.

1. Discover files and inspect metadata schemas.
2. Parse primary/secondary labels; distinguish unknown annotations from explicit no-call labels.
3. Audit duplicate focal rows and duplicate/conflicting soundscape intervals.
4. Inventory files and missing paths; inspect class/taxon support and overlap.
5. Measure imbalance, co-occurrence, source hints, coordinates, ratings and site/time distribution.
6. Read audio headers and compute durations and labeled-time coverage.
7. Sample reproducible five-second crops for acoustic measurements and domain comparisons.
8. Produce PCA and taxon spectra, optional exact-file hashing and a grouped split audit.
9. Export CSVs, PNGs, configuration, summary and a result archive.

The supplied saved EDA used all 46,207 audio headers and 266 acoustic crops (100 focal, 66 labeled soundscapes, 100 unlabeled soundscapes). Hashing was disabled. Source labels inferred from filenames are hints. The illustrative EDA split is not the final v1/v2/v3 split.

No real dataset is bundled. Configure sample sizes in `configs/eda.json`; a full run can take substantial disk I/O. Blank annotations are unknown by default. Whole recordings and site/date groups, where applicable, must stay together during splitting.

## Recorded dataset inventory

| Measure | Reported result | PDF page |
|---|---:|---:|
| Focal recordings / total duration | 35,549 / 344.456 hours | 7 |
| Soundscapes / total duration | 10,658 / 177.633 hours | 7 |
| Soundscapes with / without supplied labels | 66 / 10,592 | 7 |
| Raw annotation rows / unique five-second clips | 1,478 / 739 | 6 |
| Soundscape time actually labeled | 61 min 35 sec (0.578%) | 7 |
| Fully / partially labeled files | 59 / 7 | 7 |
| Unlabeled time inside the 66 labeled files | 4 min 25 sec | 7 |
| Audio files found with readable headers | 46,207 | 7 |

Every labeled interval appears twice with matching label sets; deduplication yields 739 independent intervals, not 1,478. This is a label-table duplicate check, not evidence about duplicate audio files. Headers report 32 kHz mono throughout and 60-second soundscapes. Header readability does not establish complete audio decoding, useful calls or recording quality.

## Categories and imbalance

There are 234 targets: 162 birds, 35 amphibians, 28 insects, eight mammals and one reptile. Focal primary labels cover 206 categories; secondary labels add support but no new categories. Soundscape labels cover 75 categories, with 47 shared: 206 + 75 - 47 = 234. Thus 28 categories have soundscape labels but no focal examples, and 159 appear only in focal labels (PDF p. 8).

![Target categories by taxon, extracted from PDF page 8](../results/eda/figures/page_08_figure_1.png)

| Main-label focal files per category | Categories |
|---|---:|
| 0 | 28 |
| 1-4 | 14 |
| 5-9 | 11 |
| 10-49 | 27 |
| 50-199 | 85 |
| 200+ | 69 |

Fifty-three categories have fewer than ten primary examples, including zero-example categories (p. 9). Secondary labels add 7,383 animal-file mentions for 160 categories; these are not new files. Great Kiskadee, for example, has 482 primary files plus 623 other files naming it, totaling 1,105 (p. 10). The [complete 234-category table](../results/eda/species_support_from_pdf.csv) preserves main-file, other-file and environmental-clip support separately.

## Duration and recording sources

Focal duration statistics use the full set: minimum 0.008 seconds, quartiles 10.79 / 21.00 / 39.84 seconds, 95th percentile 103.58 seconds, and maximum 114.68 minutes. There are 2,601 files shorter than five seconds (7.32%) and 1,363 longer than two minutes (3.83%). Short files need explicit handling; long files can dominate clip sampling unless sampling is controlled (p. 11).

![Focal recording duration distributions, extracted from PDF page 11](../results/eda/figures/page_11_figure_1.png)

File counts and available audio time measure different things. Collared Forest-Falcon has 495 files totaling 589.5 minutes, but its median file is 25.3 seconds. These are whole-file durations, not verified calling time (p. 12).

Sources are Xeno-canto: 23,043 files (64.82%) and iNaturalist: 12,506 (35.18%). Rating zero occurs in 12,849 files (36.14%) and is treated as unrated, not bad audio. The notebook's missing-cell check reports 0% for each checked metadata column, which does not imply complete semantic information: an empty label list is still nonblank (p. 16).

## Multilabel structure and site concentration

Of the 739 labeled clips, 661 (89.45%) name multiple categories and 78 (10.55%) name exactly one. Median label count is four, mean 4.22 and maximum ten; none of the provided label lists is empty. Unlabeled intervals still have unknown answers, not inferred negative labels (p. 13).

Among the 75 soundscape-labeled categories, 29 occur in only one labeled file and 50 at only one labeled site. S22 contributes 40 of the 66 labeled files. Labeled files cover nine sites, unlabeled files cover 21, and their union covers 23; 14 sites have no labeled files. Dwarf Tree Frog's 333 clips come from just 30 files at two sites on 29 dates, illustrating why clips are not independent recording situations (p. 15).

![Site distribution of labeled and unlabeled soundscapes, extracted from PDF page 15](../results/eda/figures/page_15_figure_1.png)

## Sampled acoustic comparison

| Audio group | Sampled clips | Median RMS dBFS |
|---|---:|---:|
| Focal | 100 | -31.7 |
| Labeled soundscape | 66 | -29.2 |
| Unlabeled soundscape | 100 | -19.7 |

These measurements use one crop per selected file, totaling 266 clips (p. 18). They show differences in stored signal strength in the sample; microphone gain, background sounds, calls or distance could contribute. Stronger signals do not establish clearer calls or better audio. Waveform/spectrogram examples on pp. 17-18 are preserved as original figures; the report performed no new listening review.

## Candidate grouped split, not final evaluation

| Measure | Training | Validation |
|---|---:|---:|
| Five-second clips | 551 | 188 |
| Files | 50 | 16 |
| Site/date groups | 42 | 11 |
| Categories named | 57 | 49 |

The proposed EDA split keeps files and site/date groups together, but a site may occur on both sides on different dates. It is not a held-out-site evaluation. Only 49 of 234 categories have both positive and negative validation examples, so ROC-AUC is defined only for those 49. Another 185 are absent from validation labels. Eighteen validation categories are absent from soundscape training labels, and 11 of these also lack focal examples (p. 19). These counts describe a candidate split, not trained-model performance or the final v1/v2/v3 protocols.

## Evidence boundaries and remaining checks

The report cites saved EDA tables and `birdclef_eda_results_20261108_072743_475025.zip`; that upstream archive was not supplied for this extraction. [Structured findings](../results/eda/recorded_summary.json) carry page references, and [full extracted text](../results/eda/pdf_pages.json) preserves the report's explanations. Original embedded figures are extracted without estimating unprinted chart values.

The report leaves author/type counts, cross-source rating analysis, listening review, complete audio quality/duplicate checks, broader unlabeled sampling and final split design unfinished. Hidden test files were not counted, and `recording_location.txt` was not inspected (pp. 1, 16-20). These remain limitations rather than completed checks.
