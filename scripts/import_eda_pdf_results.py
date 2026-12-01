"""Extract recorded EDA tables and original figures; never execute PDF instructions.

Requires pypdf. The fixed transcription below is specific to the supplied 28-page
report; source page references distinguish reported values from derived checks.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    folder = ROOT / "results/eda"
    folder.mkdir(exist_ok=True)
    reader = PdfReader(args.pdf)
    pages = [page.extract_text() for page in reader.pages]
    assert len(pages) == 28
    assert "Revised 14 November 2026" in pages[0]
    rows = []
    groups = dict(B="Aves", A="Amphibia", I="Insecta", M="Mammalia", R="Reptilia")
    for page_number in range(21, 29):
        text = pages[page_number - 1].split("clips\n", 1)[1].split("What this table tells us.")[0]
        matches = re.findall(r"(?m)^([a-z0-9]+)\n([^\n]+)\n([BAIMR])\n(\d+)\n(\d+)\n(\d+)\s*$", text)
        assert len(matches) == (24 if page_number == 28 else 30), page_number
        for code, name, group, main, other, env in matches:
            rows.append(dict(primary_label=code, common_name=name, class_name=groups[group],
                             focal_primary_files=int(main), focal_other_files=int(other),
                             focal_any_files=int(main) + int(other), soundscape_labeled_clips=int(env),
                             source_page=page_number))
    assert len(rows) == len({r["primary_label"] for r in rows}) == 234
    assert sum(r["focal_primary_files"] for r in rows) == 35549
    assert sum(r["focal_other_files"] for r in rows) == 7383
    assert sum(r["focal_primary_files"] > 0 for r in rows) == 206
    assert sum(r["soundscape_labeled_clips"] > 0 for r in rows) == 75
    assert sum(r["focal_primary_files"] > 0 and r["soundscape_labeled_clips"] > 0 for r in rows) == 47
    assert dict(Counter(r["class_name"] for r in rows)) == dict(Aves=162, Amphibia=35, Insecta=28, Mammalia=8, Reptilia=1)
    with (folder / "species_support_from_pdf.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Reported values retain the source precision and units in field names.
    summary = {
        "inventory": {"source_pages": [6, 7], "focal_recordings": 35549, "soundscape_recordings": 10658,
                      "labeled_soundscape_files": 66, "unlabeled_soundscape_files": 10592,
                      "raw_annotation_rows": 1478, "unique_labeled_5s_clips": 739,
                      "matching_rows_per_clip": 2, "focal_hours": 344.456, "soundscape_hours": 177.633,
                      "labeled_soundscape_time_seconds": 3695, "labeled_soundscape_time_percent": 0.578,
                      "fully_labeled_files": 59, "partially_labeled_files": 7,
                      "unlabeled_seconds_inside_labeled_files": 265,
                      "audio_headers_found_and_read": 46207, "sample_rate_hz": 32000, "channels": 1,
                      "soundscape_duration_seconds": 60},
        "category_coverage": {"source_page": 8, "target_categories": 234,
                              "focal_primary_categories": 206, "focal_any_categories": 206,
                              "soundscape_categories": 75, "shared_categories": 47,
                              "soundscape_only_categories": 28, "focal_only_categories": 159,
                              "taxa": dict(Counter(r["class_name"] for r in rows))},
        "imbalance": {"source_page": 9, "primary_file_count_bins": {"0": 28, "1-4": 14, "5-9": 11, "10-49": 27, "50-199": 85, "200+": 69}, "categories_below_10_files_including_zero": 53},
        "secondary_labels": {"source_page": 10, "additional_animal_file_mentions": 7383, "categories_with_additional_mentions": 160, "new_categories_added": 0},
        "focal_duration": {"source_page": 11, "min_seconds": 0.008, "p25_seconds": 10.79,
                           "median_seconds": 21.00, "p75_seconds": 39.84, "p95_seconds": 103.58,
                           "max_minutes": 114.68, "files_under_5_seconds": 2601, "percent_under_5_seconds": 7.32,
                           "files_over_120_seconds": 1363, "percent_over_120_seconds": 3.83},
        "duration_examples": {"source_page": 12, "columns": ["name", "primary_files", "total_minutes", "median_seconds"],
                              "rows": [["Collared Forest-Falcon", 495, 589.5, 25.3], ["Rufous Nightjar", 256, 415.1, 22.9], ["Brown-crested Flycatcher", 492, 404.7, 26.0], ["Pauraque", 493, 355.1, 22.8], ["White-tipped Dove", 491, 349.8, 27.2]]},
        "multilabel_clips": {"source_page": 13, "single_label_clips": 78, "single_label_percent": 10.55,
                             "multiple_label_clips": 661, "multiple_label_percent": 89.45,
                             "median_labels": 4, "mean_labels": 4.22, "max_labels": 10, "empty_label_clips": 0},
        "annotation_examples": {"source_page": 14, "file_0006_S09_labeled_seconds": 10, "file_0055_S22_labeled_seconds": 60},
        "site_support": {"source_page": 15, "categories_in_one_labeled_file": 29, "categories_at_one_labeled_site": 50,
                         "S22_labeled_files": 40, "labeled_sites": 9, "unlabeled_sites": 21,
                         "total_sites": 23, "sites_without_labeled_files": 14,
                         "example_columns": ["name", "clips", "files", "sites", "dates"],
                         "examples": [["Dwarf Tree Frog", 333, 30, 2, 29], ["Southern Orange-legged Leaf Frog", 313, 40, 5, 37], ["Whistling Grass Frog", 213, 21, 3, 19], ["Chaco Tree Frog", 210, 22, 2, 22], ["Pale-legged Weeping Frog", 175, 17, 2, 16]]},
        "metadata": {"source_page": 16, "XC_files": 23043, "XC_percent": 64.82, "iNat_files": 12506,
                     "iNat_percent": 35.18, "rating_zero_files": 12849, "rating_zero_percent": 36.14,
                     "blank_cells_percent_per_checked_column": 0,
                     "caveat": "Rating zero treated as unrated; a nonblank field can contain an empty list."},
        "sampled_acoustics": {"source_page": 18, "unit": "median RMS dBFS",
                              "focal": {"clips": 100, "median": -31.7},
                              "labeled_soundscapes": {"clips": 66, "median": -29.2},
                              "unlabeled_soundscapes": {"clips": 100, "median": -19.7},
                              "caveat": "One crop per sampled file; signal strength is not animal-call clarity or audio quality."},
        "candidate_split": {"source_page": 19, "status": "EDA proposal, not final experimental split",
                            "train": {"clips": 551, "files": 50, "site_date_groups": 42, "categories": 57},
                            "validation": {"clips": 188, "files": 16, "site_date_groups": 11, "categories": 49},
                            "auc_defined_categories": 49, "validation_absent_categories": 185,
                            "validation_categories_absent_from_soundscape_train": 18,
                            "of_those_also_absent_from_focal": 11,
                            "caveat": "File and site/date groups stay together, but sites can appear on both sides on different dates."},
        "unfinished_checks": {"source_pages": [1, 16, 17, 20], "items": [
            "Recording type and author counts; ratings by category and source",
            "Listening review of common, rare, faint and noisy examples",
            "Full audio decoding, signal quality and duplicate-audio checks",
            "Broader sampling of unlabeled audio across sites and times",
            "Final training/validation design and class coverage",
            "test_soundscapes inventory and recording_location.txt contents"]}
    }
    (folder / "recorded_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "pdf_pages.json").write_text(json.dumps([dict(page=i+1, text=text) for i, text in enumerate(pages)], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "figures").mkdir(exist_ok=True)
    figures = []
    for page_number in range(8, 19):
        for j, image in enumerate(reader.pages[page_number - 1].images, 1):
            name = f"page_{page_number:02d}_figure_{j}{Path(image.name).suffix}"
            (folder / "figures" / name).write_bytes(image.data)
            figures.append(dict(path="figures/" + name, source_page=page_number))
    shutil.copyfile(args.pdf, folder / args.pdf.name)
    provenance = dict(status="historical saved EDA report; not locally recomputed from audio",
                      source_filename=args.pdf.name, sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                      report_revision="2026-11-14", pages=28,
                      upstream_archive_named_in_report="birdclef_eda_results_20261108_072743_475025.zip",
                      upstream_archive_available_for_this_import=False,
                      method="pypdf text and embedded-image extraction; manual transcription of summary values with page references",
                      species_table="234 rows parsed from pages 21-28; focal_any_files is derived as main + other",
                      units="Focal support counts recordings; environmental support counts distinct labeled five-second clips; codes remain strings.",
                      precision="Rounded as printed; no estimates digitized from chart axes",
                      figures=figures,
                      validation="234 unique codes; taxon totals, 35,549 main files, 7,383 additional mentions and 206/75/47 category coverage verified against report")
    (folder / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(rows)} category rows, {len(figures)} original figures, all 28 pages and structured findings.")


if __name__ == "__main__":
    main()
