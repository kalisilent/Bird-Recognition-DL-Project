import importlib
"""Notebook-derived workflow. Models live in models/; stages retain original execution order.
See docs/implementation.md for provenance and runtime limitations.
"""

def stage_04():
    global ACOUSTIC_FILES_PER_DOMAIN, ANALYSIS_SR, Audio, CHECK_FILE_HASHES, Counter, DATA_ROOT, DISPLAY_NAMES, DOMAINS, EMPTY_ANNOTATION_IS_NOCALL, FIGS, FileLink, GroupShuffleSplit, HASH_MAX_CANDIDATES, HEADER_LIMIT_PER_DOMAIN, Markdown, OUT, OUTPUT_BASE, PALETTE, PCA, PLAY_AUDIO, Path, RUN_ID, SEED, START_TIME, StandardScaler, TABLES, TAXA_TO_COMPARE, TAXON_FILES_PER_GROUP, VALIDATION_FRACTION, WINDOW_SECONDS, ast, datetime, display, finish, hashlib, json, librosa, math, np, pd, plt, re, resample_poly, saved_tables, sf, sns, table, time, timezone, warnings, zipfile
    from pathlib import Path
    from collections import Counter
    from datetime import datetime, timezone
    import ast, hashlib, json, math, re, time, warnings, zipfile
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import soundfile as sf
    import librosa, librosa.display
    from scipy.signal import resample_poly
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.model_selection import GroupShuffleSplit
    from IPython.display import display, Markdown, Audio, FileLink

    DATA_ROOT = __import__("os").environ.get("BIRDCLEF_DATA")               # e.g. '/kaggle/input/competitions/birdclef-2026'
    OUTPUT_BASE = Path(__import__("os").environ["BIRDCLEF_OUT"])
    SEED = 42
    WINDOW_SECONDS = 5.0
    ANALYSIS_SR = 32000
    HEADER_LIMIT_PER_DOMAIN = None # None = all headers; use 500 for a fast trial.
    ACOUSTIC_FILES_PER_DOMAIN = 100
    TAXON_FILES_PER_GROUP = 40      # sampled focal clips; P1 used 80 per taxon.
    TAXA_TO_COMPARE = ['Aves', 'Amphibia', 'Insecta']
    PLAY_AUDIO = False             # True displays up to three audio players.
    CHECK_FILE_HASHES = False      # Optional; may read many GB. False is faster.
    HASH_MAX_CANDIDATES = 500
    VALIDATION_FRACTION = 0.2       # Illustrative split audit, not a finalized test set.
    # Leave None unless the dataset documentation explicitly defines an empty
    # annotation as no-call. Blank fields are unknown by default.
    EMPTY_ANNOTATION_IS_NOCALL = False

    globals().update(json.loads(__import__("os").environ.get("BIRDCLEF_CFG", "{}")))
    START_TIME = time.perf_counter()
    RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    OUT = OUTPUT_BASE / RUN_ID
    FIGS, TABLES = OUT / 'figures', OUT / 'tables'
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', context='notebook')
    plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 160})
    DOMAINS = ['focal', 'annotated_soundscape_file', 'unlabeled_soundscape_file']
    PALETTE = dict(zip(DOMAINS, ['#2563eb', '#0d9488', '#e87924']))
    DISPLAY_NAMES = {
        'focal': 'Focal clips', 'focal_clip': 'Focal clips', 'annotated_window': 'Labeled windows',
        'annotated_soundscape_file': 'Labeled soundscapes',
        'unlabeled_soundscape_file': 'Unlabeled soundscapes',
        'rms_dbfs': 'Average signal level (dBFS)', 'centroid_hz': 'Spectral centre (Hz)',
        'rolloff85_hz': '85% spectral rolloff (Hz)', 'zero_crossing_rate': 'Zero-crossing rate',
        'low_energy_frame_fraction': 'Low-energy frame fraction',
        'near_fullscale_fraction': 'Near-full-scale sample fraction',
    }
    saved_tables = []

    def table(df, name, preview=12):
        df.to_csv(TABLES / f'{name}.csv', index=False)
        saved_tables.append(name)
        display(df.head(preview))
        if len(df) > preview:
            print(f'{len(df):,} rows in the saved CSV; showing {preview}.')
        return df

    def finish(fig, name):
        # Keep exported plots readable without knowing the internal CSV column names.
        for ax in fig.axes:
            xt = [label.get_text() for label in ax.get_xticklabels()]
            if any(t in DISPLAY_NAMES for t in xt):
                ax.set_xticks(ax.get_xticks(), labels=[DISPLAY_NAMES.get(t,t) for t in xt])
            for get_name, set_name in [('get_xlabel','set_xlabel'), ('get_ylabel','set_ylabel'), ('get_title','set_title')]:
                value = getattr(ax,get_name)()
                if value in DISPLAY_NAMES: getattr(ax,set_name)(DISPLAY_NAMES[value])
            legend = ax.get_legend()
            if legend:
                for label in legend.get_texts():
                    label.set_text(DISPLAY_NAMES.get(label.get_text(),label.get_text()))
        fig.tight_layout()
        fig.savefig(FIGS / f'{name}.png', bbox_inches='tight')
        plt.close()
        plt.close(fig)

    print('Output folder:', OUT.resolve())

# ## 3. Locate files and inspect their columns
# 
# Expected inputs are `train.csv`, `taxonomy.csv`, `sample_submission.csv`, `train_audio/`, `train_soundscapes/` and, when provided, `train_soundscapes_labels.csv`. `sample_submission.csv` determines target order, including classes with no focal recordings. The code stops if the dataset is ambiguous rather than selecting an arbitrary competition.
# 
# An absent optional column means that specific chart is skipped. Missing required label columns raise an explanation. The notebook never downloads or analyzes the hidden competition test set.
def stage_06():
    global ROOT, TARGET_SET, ann_raw, common_col, find_root, name_map, read_optional, schema, submission, target_column, targets, taxon_col, taxon_map, taxonomy, train_raw
    def find_root():
        if DATA_ROOT:
            root = Path(DATA_ROOT).expanduser().resolve()
            if not (root / 'train.csv').is_file():
                raise FileNotFoundError(f'No train.csv at {root}. Point DATA_ROOT to the dataset folder.')
            return root
        bases = [Path('/kaggle/input'), Path.cwd()]
        found = set()
        for base in bases:
            if not base.exists():
                continue
            for pattern in ['train.csv', '*/train.csv', '*/*/train.csv', '*/*/*/train.csv']:
                for p in base.glob(pattern):
                    if 'birdclef' in str(p.parent).lower() and (p.parent / 'taxonomy.csv').exists():
                        found.add(p.parent.resolve())
        if len(found) != 1:
            raise ValueError(f'Found {len(found)} possible datasets: {sorted(map(str, found))}. Set DATA_ROOT explicitly.')
        return found.pop()

    ROOT = find_root()
    def read_optional(name):
        path = ROOT / name
        return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()

    train_raw = read_optional('train.csv')
    taxonomy = read_optional('taxonomy.csv')
    submission = read_optional('sample_submission.csv')
    ann_raw = read_optional('train_soundscapes_labels.csv')
    if not {'filename', 'primary_label'}.issubset(train_raw.columns):
        raise ValueError('train.csv must contain filename and primary_label. Inspect the downloaded dataset version.')
    target_column = next((c for c in ['primary_label', 'species_code', 'label'] if c in taxonomy), None)
    if not submission.empty or len(submission.columns):
        targets = [str(c) for c in submission.columns if c != 'row_id']
    elif target_column:
        targets = taxonomy[target_column].drop_duplicates().astype(str).tolist()
        warnings.warn('No sample submission: target order comes from taxonomy.')
    else:
        raise ValueError('Need sample_submission.csv or a taxonomy label column to identify all targets.')
    if not targets or len(targets) != len(set(targets)):
        raise ValueError('Target list is empty or contains duplicate labels.')
    TARGET_SET = set(targets)
    if len(targets) != 234:
        warnings.warn(f'Found {len(targets)} targets; P1 describes 234 for 2026. All analyses use YOUR files.')
    taxon_col = next((c for c in ['class_name', 'class', 'taxonomic_class'] if c in taxonomy), None)
    if target_column and taxonomy[target_column].duplicated().any():
        raise ValueError('Duplicate taxonomy codes: inspect taxonomy.csv before continuing.')
    taxon_map = taxonomy.set_index(target_column)[taxon_col].to_dict() if target_column and taxon_col else {}
    common_col = next((c for c in ['common_name', 'scientific_name'] if c in taxonomy), None)
    name_map = taxonomy.set_index(target_column)[common_col].to_dict() if target_column and common_col else {}
    print('Dataset:', ROOT, '| Targets:', len(targets))
    schema = pd.DataFrame([{'file': n, 'rows': len(d), 'columns': ', '.join(d.columns)}
        for n, d in [('train.csv', train_raw), ('taxonomy.csv', taxonomy),
                     ('sample_submission.csv', submission), ('train_soundscapes_labels.csv', ann_raw)]])
    table(schema, '01_input_schema')
    display(train_raw.head(3))
    display(ann_raw.head(3))

# ## 4. Audit labels before counting them — additional check
# 
# One soundscape interval can appear in several CSV rows. Counting rows as separate examples can inflate the dataset. We group by **filename + start + end**, report repeated rows and conflicting label sets, and use their **union only for descriptive counts**. This is not an automatic training-label correction: differing sets can be separate annotations or disagreement and need review. Conflicting windows are excluded from the later split demonstration.
# 
# Secondary labels can be incomplete. A blank secondary list does not prove that no other species is audible. Blank soundscape annotations remain **unknown** unless explicitly configured otherwise. Explicit `nocall`/`no_call`/`no call`/`[]` annotations are handled separately. Invalid times and unrecognized labels are exported for inspection.
def stage_08():
    global NO_CALL, a, alias, ann, ann_file_lookup, ann_lengths, duplicate_focal, ec, end, fc, fn, g, grouped, info, labels, lc, norm_filename, parse_issues, parse_labels, parsed, parsed_secondary, sc, seconds, sets, start, train, unknown_primary, windows
    parse_issues = []
    NO_CALL = {'nocall', 'no_call', 'no call', '[]'}
    def parse_labels(value, field, row):
        s = str(value).strip()
        if not s:
            return [], (field == 'secondary_labels' or EMPTY_ANNOTATION_IS_NOCALL)
        if s.lower() in NO_CALL:
            return [], True
        try:
            if s.startswith('['):
                parsed = ast.literal_eval(s)
                if not isinstance(parsed, (list, tuple)):
                    raise ValueError('Expected a list')
                labels = [str(x).strip() for x in parsed]
            else:
                labels = [x.strip() for x in re.split(r'[;,]', s) if x.strip()]
            unknown = sorted(set(labels) - TARGET_SET)
            if unknown:
                parse_issues.append({'row': row, 'field': field, 'value': s, 'issue': f'Unknown labels: {unknown}'})
            return sorted(set(labels) & TARGET_SET), not bool(unknown)
        except (ValueError, SyntaxError) as e:
            parse_issues.append({'row': row, 'field': field, 'value': s, 'issue': str(e)})
            return [], False

    def norm_filename(x):
        return str(x).strip().replace('\\', '/')

    train = train_raw.copy()
    train['filename'] = train.filename.map(norm_filename)
    train['primary_label'] = train.primary_label.str.strip()
    if train.filename.eq('').any():
        raise ValueError('train.csv contains blank filenames; resolve them before counting recordings.')
    duplicate_focal = train[train.filename.duplicated(keep=False)].copy()
    table(duplicate_focal, '02_repeated_focal_metadata')
    if len(duplicate_focal) and duplicate_focal.groupby('filename').primary_label.nunique().max() > 1:
        raise ValueError('A focal filename has conflicting primary labels. See 02_repeated_focal_metadata.csv.')
    # Same-file metadata rows count once; original duplicate rows are exported above.
    train = train.drop_duplicates('filename').copy()
    train['secondary_labels'] = train.get('secondary_labels', pd.Series('', index=train.index))
    parsed_secondary = [parse_labels(v, 'secondary_labels', i) for i, v in train.secondary_labels.items()]
    train['secondary_list'] = [x[0] for x in parsed_secondary]
    train['secondary_parse_ok'] = [x[1] for x in parsed_secondary]
    unknown_primary = train[~train.primary_label.isin(targets)]
    table(unknown_primary[['filename', 'primary_label']], '03_unknown_primary_labels')
    train['all_labels'] = [sorted(({p} if p in TARGET_SET else set()) | set(s))
                           for p, s in zip(train.primary_label, train.secondary_list)]
    train['taxon'] = train.primary_label.map(taxon_map).fillna('Unknown')

    def seconds(value):
        s = str(value).strip()
        if not s:
            return np.nan
        try:
            return pd.to_timedelta(s).total_seconds() if ':' in s else float(s)
        except (ValueError, TypeError, OverflowError):
            return np.nan

    ann = pd.DataFrame(columns=['filename', 'start_s', 'end_s', 'labels', 'known', 'valid_time'])
    if len(ann_raw):
        a = ann_raw.copy()
        def alias(options):
            return next((c for c in options if c in a), None)
        fc, sc, ec, lc = (alias(x) for x in [
            ['filename', 'file'], ['start', 'start_time', 'start_seconds'],
            ['end', 'end_time', 'end_seconds'], ['primary_label', 'labels', 'label']])
        if None in (fc, sc, ec, lc):
            raise ValueError(f'Unknown annotation schema {a.columns.tolist()}; expected filename/start/end/primary_label.')
        parsed = [parse_labels(v, 'soundscape_label', i) for i, v in a[lc].items()]
        ann = pd.DataFrame({'filename': a[fc].map(lambda v: Path(norm_filename(v)).name),
            'start_s': a[sc].map(seconds), 'end_s': a[ec].map(seconds),
            'labels': [x[0] for x in parsed], 'known': [x[1] for x in parsed]})
        ann['valid_time'] = np.isfinite(ann.start_s) & np.isfinite(ann.end_s) & (ann.start_s >= 0) & (ann.end_s > ann.start_s)
        ann['valid_time'] &= ann.filename.ne('')
        # Check the small annotated-file subset now, before any species counts.
        # Unknown/missing headers are flagged; they are not treated as zero length.
        ann_file_lookup = {p.name: p for p in (ROOT / 'train_soundscapes').rglob('*') if p.is_file()}
        ann_lengths = {}
        for fn in ann.filename.unique():
            if fn in ann_file_lookup:
                try:
                    info = sf.info(ann_file_lookup[fn])
                    ann_lengths[fn] = info.frames/info.samplerate
                except Exception as e:
                    warnings.warn(f'Cannot validate annotation boundary for {fn}: {e}')
        ann['file_duration_s'] = ann.filename.map(ann_lengths)
        ann['header_checked'] = ann.file_duration_s.notna()
        ann['within_audio'] = ann.file_duration_s.isna() | ann.end_s.le(ann.file_duration_s+.02)
        ann['valid_time'] &= ann.within_audio
    table(ann[~ann.valid_time.astype(bool)], '04_invalid_annotation_intervals')
    grouped = []
    for (fn, start, end), g in ann[ann.valid_time.astype(bool)].groupby(['filename', 'start_s', 'end_s'], sort=True):
        sets = {tuple(x) for x in g.labels}
        labels = sorted(set().union(*map(set, g.labels)))
        grouped.append({'filename': fn, 'start_s': start, 'end_s': end,
            'labels': labels, 'known': bool(g.known.all()), 'annotation_rows': len(g),
            'label_set_variants': len(sets), 'needs_review': len(sets) > 1 or not g.known.all(),
            'duration_s': end-start, 'species_count': len(labels)})
    windows = pd.DataFrame(grouped, columns=['filename', 'start_s', 'end_s', 'labels', 'known',
        'annotation_rows', 'label_set_variants', 'needs_review', 'duration_s', 'species_count'])
    table(windows, '05_unique_annotation_windows')
    table(windows[windows.annotation_rows.gt(1) | windows.needs_review.astype(bool)], '06_annotation_review')
    table(pd.DataFrame(parse_issues, columns=['row', 'field', 'value', 'issue']), '07_label_parse_issues')
    print(f'{len(ann_raw):,} annotation rows → {len(windows):,} unique usable-time intervals (checked against available headers).')
    print('Intervals requiring label review:', int(windows.needs_review.sum()))

# ## 5. Inventory and missing metadata — P1/P2-inspired
# 
# The table separates files from annotated intervals. A file listed anywhere in the annotation CSV is excluded from the fully unlabeled-file pool, even if some of its intervals are unannotated. A separate coverage calculation later measures unannotated time inside partially labeled files.
# 
# **Read the plot:** longer bars mean more missing entries. This is a check of metadata completeness, not recording quality. A zero recording-quality rating is kept separate from ratings 1–5: in the cited 2025 documentation, zero means unrated.
def stage_10():
    global AUDIO_EXTENSIONS, annotated_names, ax, fig, focal_path, inventory, manifest, missing, sc_lookup, sc_paths
    AUDIO_EXTENSIONS = {'.ogg', '.wav', '.flac', '.mp3'}
    sc_paths = sorted(p for p in (ROOT / 'train_soundscapes').rglob('*') if p.suffix.lower() in AUDIO_EXTENSIONS) if (ROOT / 'train_soundscapes').exists() else []
    if len({p.name for p in sc_paths}) != len(sc_paths):
        raise ValueError('Soundscape filenames are not unique across folders; resolve paths explicitly.')
    sc_lookup = {p.name: p for p in sc_paths}
    annotated_names = set(ann.filename) - {''}
    def focal_path(fn):
        rel = Path(fn)
        choices = [ROOT / rel, ROOT / 'train_audio' / rel]
        return next((p for p in choices if p.is_file()), choices[-1])

    manifest = pd.DataFrame([
        {'domain': 'focal', 'filename': row.filename, 'path': str(focal_path(row.filename)),
         'primary_label': row.primary_label, 'taxon': row.taxon}
        for row in train.itertuples()
    ] + [
        {'domain': 'annotated_soundscape_file' if p.name in annotated_names else 'unlabeled_soundscape_file',
         'filename': p.name, 'path': str(p), 'primary_label': '', 'taxon': ''} for p in sc_paths
    ])
    manifest['exists'] = manifest.path.map(lambda p: Path(p).is_file())
    manifest['bytes'] = manifest.path.map(lambda p: Path(p).stat().st_size if Path(p).is_file() else np.nan)
    table(manifest.drop(columns='path'), '08_audio_manifest', 5)
    table(manifest[~manifest.exists].drop(columns='path'), '09_missing_audio')
    table(pd.DataFrame({'missing_soundscape_filename': sorted(annotated_names - set(sc_lookup))}), '10_annotations_without_audio')
    inventory = manifest.groupby('domain').agg(files=('filename', 'size'), available=('exists', 'sum'), bytes=('bytes', 'sum')).reset_index()
    inventory['size_GiB'] = inventory.bytes / 1024**3
    table(inventory.drop(columns='bytes'), '11_dataset_inventory')
    missing = train_raw.replace(r'^\s*$', np.nan, regex=True).isna().mean().mul(100).sort_values(ascending=False)
    table(missing.rename('missing_percent').rename_axis('column').reset_index(), '12_missing_metadata')
    fig, ax = plt.subplots(figsize=(9, 4))
    missing.plot.barh(ax=ax, color='#2563eb')
    ax.set(xlabel='Missing entries (%)', ylabel='', title='Focal metadata completeness', xlim=(0, 100))
    finish(fig, '01_missing_metadata')

# ## 6. How uneven are the species counts? — P2/P3-inspired
# 
# Counts below use unique focal filenames. **Primary** counts measure the designated species; **any listed label** includes secondary labels and still counts each species at most once per file. Neither is a count of individual animals.
# 
# The ranked chart shows whether a small number of species dominate. The cumulative curve shows the fraction of labeled recordings accounted for by the most common species. The rare-class table includes targets with **zero** focal examples; these are easy to miss if we count only labels appearing in `train.csv`.
def stage_12():
    global any_counts, ax, axes, counts, fig, primary_counts, ranked, sc_count, support, top_n, top_share
    primary_counts = train.primary_label.value_counts().reindex(targets, fill_value=0)
    any_counts = pd.Series(Counter(c for labels in train.all_labels for c in labels), dtype='int64').reindex(targets, fill_value=0)
    sc_count = pd.Series(Counter(c for labels in windows.loc[windows.known.astype(bool), 'labels'] for c in labels), dtype='int64').reindex(targets, fill_value=0)
    counts = pd.DataFrame({'label': targets, 'primary_recordings': primary_counts.values,
        'any_listed_focal_recordings': any_counts.values, 'annotated_windows': sc_count.values})
    counts['name'] = counts.label.map(name_map).fillna('')
    counts['taxon'] = counts.label.map(taxon_map).fillna('Unknown')
    counts['focal_support_band'] = pd.cut(counts.primary_recordings,
        bins=[-1, 0, 4, 9, 49, 199, np.inf], labels=['0', '1–4', '5–9', '10–49', '50–199', '200+'])
    table(counts.sort_values('primary_recordings'), '13_species_support')
    support = counts.focal_support_band.value_counts(sort=False).rename('species').rename_axis('primary_recordings_per_species').reset_index()
    table(support, '14_rare_species_bins')
    ranked = primary_counts.sort_values(ascending=False)
    top_n = max(1, math.ceil(len(ranked) * .1))
    top_share = ranked.iloc[:top_n].sum() / max(1, ranked.sum())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(np.arange(1, len(ranked)+1), ranked, color='#2563eb')
    axes[0].set(xlabel='Species rank (most to least examples)', ylabel='Unique focal recordings', title='Class imbalance')
    axes[1].plot(np.arange(1, len(ranked)+1)/len(ranked)*100, ranked.cumsum()/max(1, ranked.sum())*100, lw=2)
    axes[1].plot([0, 100], [0, 100], '--', color='gray', label='Equal counts')
    axes[1].set(xlabel='Most common target species (%)', ylabel='Cumulative primary recordings (%)', title=f'Top {top_n} species account for {top_share:.1%}')
    axes[1].legend()
    finish(fig, '02_class_imbalance')
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    ranked.head(20).iloc[::-1].plot.barh(ax=axes[0], color='#2563eb', title='20 most represented targets')
    ranked.tail(20).iloc[::-1].plot.barh(ax=axes[1], color='#e87924', title='20 least represented targets (including zero)')
    for ax in axes: ax.set(xlabel='Primary focal recordings', ylabel='Species code')
    finish(fig, '03_top_bottom_species')

# ## 7. Compare labeled sources and animal groups — P1 Table 1-inspired
# 
# This is a particularly relevant comparison for our project. A model can perform well on the common focal species while lacking examples of soundscape species.
# 
# **Different denominators:** focal percentages use all unique focal recordings and their primary label. Soundscape percentages use unique known-label intervals and count a window once for each taxonomic group present. Therefore soundscape percentages can sum above 100%. Counts include the descriptive union for conflicting annotations; inspect `06_annotation_review.csv` before using them as training targets.
# 
# The source-coverage table lists targets with no focal labels, no annotated-window positives, or neither. “Not annotated here” does not mean “absent from the unlabeled audio.”
def stage_14():
    global ax, composition, coverage, coverage_summary, fig, focal_mask, group_labels, known_windows, taxon, win_mask
    known_windows = windows[windows.known.astype(bool)].copy()
    composition = []
    for taxon in sorted(set(counts.taxon)):
        group_labels = set(counts.loc[counts.taxon.eq(taxon), 'label'])
        focal_mask = train.primary_label.isin(group_labels)
        win_mask = known_windows.labels.map(lambda ls: bool(group_labels.intersection(ls)))
        composition.append({'taxon': taxon, 'target_species': len(group_labels),
            'focal_primary_species': train.loc[focal_mask, 'primary_label'].nunique(),
            'focal_recordings': int(focal_mask.sum()), 'focal_percent': 100*focal_mask.mean() if len(train) else np.nan,
            'soundscape_positive_species': int(((counts.label.isin(group_labels)) & counts.annotated_windows.gt(0)).sum()),
            'positive_annotated_windows': int(win_mask.sum()),
            'soundscape_window_percent': 100*win_mask.mean() if len(known_windows) else np.nan})
    composition = pd.DataFrame(composition)
    table(composition, '15_taxonomic_composition')
    fig, ax = plt.subplots(figsize=(10, 4))
    composition.set_index('taxon')[['focal_percent', 'soundscape_window_percent']].plot.bar(ax=ax, color=['#2563eb', '#0d9488'])
    ax.set(xlabel='Animal group', ylabel='Examples with this group (%)', title='Different class composition in the two labeled sources')
    ax.legend(['Focal primary labels', 'Annotated soundscape windows'])
    finish(fig, '04_taxonomic_composition')
    coverage = counts.assign(has_focal=counts.any_listed_focal_recordings.gt(0), has_soundscape=counts.annotated_windows.gt(0))
    table(coverage[~coverage.has_focal | ~coverage.has_soundscape], '16_targets_missing_from_labeled_sources')
    coverage_summary = pd.crosstab(coverage.has_focal, coverage.has_soundscape).reindex(index=[False, True], columns=[False, True], fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(coverage_summary, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set(xlabel='Has annotated soundscape positives', ylabel='Has a listed focal label', title='Number of target species')
    finish(fig, '05_species_source_coverage')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(counts.primary_recordings, counts.annotated_windows, alpha=.65)
    ax.set(xscale='symlog', yscale='symlog', xlabel='Primary focal recordings (symlog)', ylabel='Annotated soundscape windows (symlog)', title='Support differs between labeled sources')
    finish(fig, '06_focal_soundscape_support')

# ## 8. Several species in one example — P3-inspired, with added co-occurrence
# 
# Compare the number of listed species per focal clip with the number per annotated soundscape window. These units have different durations and annotation procedures; the comparison describes available labels, not a controlled ecological comparison.
# 
# The heatmaps show the 15 most frequently annotated species. Raw counts answer “how often are they listed in the same interval?” Jaccard overlap divides joint positives by intervals containing either species, reducing the dominance of frequent species. Co-occurrence in a five-second window is not proof of simultaneous calls or an ecological interaction.
def stage_16():
    global X, Y, ax, axes, cmap, fig, i, jaccard, joint, label, labels, ls, multilabel, target_index, title, top, union, values
    multilabel = pd.DataFrame({'domain': ['focal_clip']*len(train) + ['annotated_window']*len(known_windows),
        'listed_species': train.all_labels.map(len).tolist() + known_windows.species_count.tolist()})
    table(multilabel.groupby(['domain', 'listed_species']).size().rename('examples').reset_index(), '17_species_per_example')
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(multilabel, x='listed_species', hue='domain', discrete=True, stat='probability', common_norm=False, multiple='dodge', ax=ax)
    ax.set(xlabel='Listed species per example', ylabel='Fraction within source', title='Multi-label structure of human annotations')
    finish(fig, '07_species_per_example')
    Y = np.zeros((len(known_windows), len(targets)), dtype=np.int64)
    target_index = {label: i for i, label in enumerate(targets)}
    for i, ls in enumerate(known_windows.labels):
        for label in ls: Y[i, target_index[label]] = 1
    if Y.size and Y.sum():
        top = np.argsort(Y.sum(axis=0))[::-1][:min(15, int((Y.sum(axis=0)>0).sum()))]
        X = Y[:, top]
        joint = X.T @ X
        union = X.sum(axis=0)[:, None] + X.sum(axis=0)[None, :] - joint
        jaccard = np.divide(joint, union, out=np.zeros_like(joint, dtype=float), where=union>0)
        labels = [targets[j] for j in top]
        table(pd.DataFrame(joint, columns=labels).assign(label=labels), '18_cooccurrence_counts')
        table(pd.DataFrame(jaccard, columns=labels).assign(label=labels), '19_cooccurrence_jaccard')
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, values, title, cmap in zip(axes, [joint, jaccard], ['Joint annotated-window count', 'Jaccard overlap'], ['Blues', 'YlGnBu']):
            sns.heatmap(values, xticklabels=labels, yticklabels=labels, cmap=cmap, ax=ax)
            ax.set_title(title)
        finish(fig, '08_species_cooccurrence')
    else:
        print('No positive soundscape annotations; co-occurrence plots skipped.')

# ## 9. Source, rating and recording location — P2/P3-inspired
# 
# These checks can reveal collection bias. When `collection` is absent, a filename prefix is used only as a **source hint**, not confirmed provenance. The map is a simple scatterplot of supplied coordinates; it is not a map of all places where the species exists. Unknown, invalid or absent coordinates are reported separately. Do not interpret recording counts as animal abundance.
def stage_18():
    global ax, fig, lat, lon, rating, rating_table, source_hint, sources, valid_coords
    def source_hint(fn):
        s = Path(fn).name.lower()
        return 'XC (filename hint)' if s.startswith('xc') else 'iNat (filename hint)' if s.startswith('inat') else 'CSA (filename hint)' if s.startswith('csa') else 'Unknown'
    train['source'] = train['collection'].replace('', 'Unknown') if 'collection' in train else train.filename.map(source_hint)
    sources = train.source.value_counts().rename('recordings').rename_axis('source').reset_index()
    table(sources, '20_recording_sources')
    fig, ax = plt.subplots(figsize=(8, 3))
    sns.barplot(sources, x='recordings', y='source', color='#2563eb', ax=ax)
    ax.set_title('Focal recording sources')
    finish(fig, '09_recording_sources')
    if 'rating' in train:
        rating = pd.to_numeric(train.rating, errors='coerce')
        rating_table = rating.value_counts(dropna=False).sort_index().rename('recordings').rename_axis('rating').reset_index()
        table(rating_table, '21_quality_ratings')
        fig, ax = plt.subplots(figsize=(7, 3))
        sns.countplot(x=rating.fillna(-1).astype(str), color='#0d9488', ax=ax)
        ax.set(xlabel='Rating (0 = unrated in cited documentation; -1 = missing)', ylabel='Recordings', title='Supplied ratings, not measured acoustic quality')
        finish(fig, '10_quality_ratings')
    if {'latitude', 'longitude'}.issubset(train.columns):
        lat, lon = pd.to_numeric(train.latitude, errors='coerce'), pd.to_numeric(train.longitude, errors='coerce')
        valid_coords = lat.between(-90, 90) & lon.between(-180, 180)
        print(f'Valid coordinate pairs: {valid_coords.sum():,}/{len(train):,}; missing or invalid: {(~valid_coords).sum():,}')
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(lon[valid_coords], lat[valid_coords], s=8, alpha=.25, color='#2563eb')
        ax.set(xlabel='Longitude', ylabel='Latitude', title='Provided focal-recording coordinates', xlim=(-180,180), ylim=(-90,90))
        finish(fig, '11_recording_coordinates')
    else:
        print('Latitude/longitude not supplied; location scatterplot skipped.')

# ## 10. Which sites and times have labels? — additional EDA
# 
# For filenames such as `BC2026_Train_0039_S22_20211231_201500.ogg`, extract site, date and clock time. Unmatched filenames are reported. The time zone is not inferred. Counts here are **files**, not species occurrences.
# 
# Compare the annotated-file and fully unlabeled-file pools. If unlabeled audio covers sites or hours with few annotations, pseudo-labeling will need validation under that change. More recordings at one hour can also reflect the sampling schedule.
def stage_20():
    global ax, axes, domain, fig, h, heat, parse_soundscape_name, parsed_names, sc_meta, site_counts, valid_sites
    def parse_soundscape_name(filename):
        m = re.search(r'(?P<site>S\d+)_(?P<date>\d{8})_(?P<clock>\d{6})(?:\.[^.]+)?$', filename)
        if not m: return {'site': None, 'date': None, 'hour': np.nan}
        timestamp = pd.to_datetime(m['date'] + m['clock'], format='%Y%m%d%H%M%S', errors='coerce')
        if pd.isna(timestamp): return {'site': None, 'date': None, 'hour': np.nan}
        return {'site': m['site'], 'date': timestamp.strftime('%Y-%m-%d'), 'hour': timestamp.hour}

    sc_meta = manifest[manifest.domain.ne('focal')].copy()
    parsed_names = pd.DataFrame([parse_soundscape_name(fn) for fn in sc_meta.filename], index=sc_meta.index, columns=['site','date','hour'])
    sc_meta = pd.concat([sc_meta, parsed_names], axis=1)
    sc_meta['session'] = sc_meta.site.fillna('Unknown') + '_' + sc_meta.date.fillna('Unknown')
    table(sc_meta.drop(columns='path'), '22_soundscape_site_time_metadata', 6)
    table(sc_meta[sc_meta.site.isna()][['filename']], '23_unparsed_soundscape_filenames')
    valid_sites = sc_meta.dropna(subset=['site', 'hour'])
    if len(valid_sites):
        site_counts = pd.crosstab(valid_sites.site, valid_sites.domain).reindex(columns=DOMAINS[1:], fill_value=0)
        table(site_counts.reset_index(), '24_site_label_coverage')
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        site_counts.plot.bar(stacked=True, ax=axes[0], color=[PALETTE[d] for d in DOMAINS[1:]])
        axes[0].set(xlabel='Site', ylabel='Files', title='Soundscape coverage by site')
        axes[0].legend(['Has annotation rows', 'No annotation rows'], fontsize=8)
        for domain in DOMAINS[1:]:
            h = valid_sites.loc[valid_sites.domain.eq(domain), 'hour'].value_counts().reindex(range(24), fill_value=0)
            axes[1].plot(h.index, h/max(1, h.sum()), marker='.', label=domain, color=PALETTE[domain])
        axes[1].set(xlabel='Filename clock hour (timezone unverified)', ylabel='Fraction within file pool', title='Recording-time coverage')
        axes[1].legend(fontsize=7)
        finish(fig, '12_site_and_hour_coverage')
        heat = pd.crosstab(valid_sites.site, valid_sites.hour).reindex(columns=range(24), fill_value=0)
        fig, ax = plt.subplots(figsize=(12, max(3, .3*len(heat))))
        sns.heatmap(heat, cmap='Blues', ax=ax, cbar_kws={'label':'Soundscape files'})
        ax.set(xlabel='Filename clock hour', ylabel='Site', title='Available soundscapes: site × hour')
        finish(fig, '13_site_hour_heatmap')
        table(valid_sites.groupby(['domain', 'date']).size().rename('files').reset_index(), '25_date_coverage')
    else:
        print('No recognized site/time filenames; site charts skipped.')

# ## 11. Audio duration, sample rate and channels — P1/P2-inspired
# 
# Reading a header is usually much cheaper than decoding the entire waveform. The default reads every available audio header once. Set `HEADER_LIMIT_PER_DOMAIN = 500` for a quick trial; sampled totals will then be labeled **sample totals**, not dataset duration estimates. Corrupt or unsupported files are logged, not counted as zero-duration audio.
# 
# Duration helps select crop length and estimate data-loading work. Sample rate and channel counts tell us what preprocessing is needed. A five-second crop from a long, weakly labeled focal clip may not contain its named species.
def stage_22():
    global available, axes, domain, duration_summary, fig, g, good_headers, header_parts, header_plan, header_rows, header_start, headers, i, info, n, result, row, total_files
    header_start = time.perf_counter()
    available = manifest[manifest.exists].copy()
    header_parts = []
    for domain, g in available.groupby('domain', sort=True):
        n = len(g) if HEADER_LIMIT_PER_DOMAIN is None else min(len(g), int(HEADER_LIMIT_PER_DOMAIN))
        header_parts.append(g.sample(n=n, random_state=SEED).sort_values('filename'))
    header_plan = pd.concat(header_parts, ignore_index=True) if header_parts else available.iloc[:0]
    header_rows = []
    for i, row in enumerate(header_plan.itertuples(), 1):
        result = {'domain': row.domain, 'filename': row.filename, 'path': row.path, 'status': 'ok', 'error': ''}
        try:
            info = sf.info(row.path)
            result.update(duration_s=info.frames/info.samplerate, sample_rate=info.samplerate,
                          channels=info.channels, frames=info.frames, subtype=info.subtype)
            if info.frames <= 0: raise ValueError('Audio has no frames')
        except Exception as e:
            result.update(status='error', error=f'{type(e).__name__}: {e}')
        header_rows.append(result)
        if i % 2000 == 0: print(f'Headers checked: {i:,}/{len(header_plan):,}')
    headers = pd.DataFrame(header_rows, columns=['domain','filename','path','status','error','duration_s','sample_rate','channels','frames','subtype'])
    table(headers.drop(columns='path'), '26_audio_headers', 6)
    table(headers[headers.status.ne('ok')].drop(columns='path'), '27_audio_header_errors')
    good_headers = headers[headers.status.eq('ok')].copy()
    duration_summary = []
    for domain in DOMAINS:
        g = good_headers[good_headers.domain.eq(domain)]
        total_files = int(manifest.domain.eq(domain).sum())
        duration_summary.append({'domain': domain, 'manifest_files': total_files, 'readable_headers': len(g),
            'complete_for_manifest': len(g)==total_files and total_files>0,
            'observed_hours': g.duration_s.sum()/3600,
            'median_s': g.duration_s.median(), 'p95_s': g.duration_s.quantile(.95),
            'min_s': g.duration_s.min(), 'max_s': g.duration_s.max()})
    duration_summary = pd.DataFrame(duration_summary)
    table(duration_summary, '28_duration_summary')
    print(f'Header scan took {(time.perf_counter()-header_start)/60:.2f} minutes.')
    if len(good_headers):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(good_headers, x='duration_s', hue='domain', element='step', fill=False, bins=50, palette=PALETTE, ax=axes[0])
        axes[0].set(xlabel='Duration (seconds)', title='Distribution of checked durations')
        sns.boxplot(good_headers, x='domain', y='duration_s', showfliers=False, color='#93c5fd', ax=axes[1])
        axes[1].set(xlabel='', ylabel='Duration (seconds)', title='Duration spread (outlier points hidden)')
        axes[1].tick_params(axis='x', rotation=20)
        finish(fig, '14_audio_durations')
        table(good_headers.groupby(['domain','sample_rate','channels']).size().rename('files').reset_index(), '29_sample_rates_channels')

# ## 12. How much soundscape time is actually annotated? — additional audit
# 
# We merge overlapping intervals before adding their durations, preventing double counting. Blank or unrecognized-label windows are excluded from **known-label time**. Duplicate rows can still have differing label sets, so we report review counts separately. Annotation intervals extending beyond the file are invalid and are excluded from later soundscape analyses where the header was checked.
# 
# “Fully annotated” below means **known-label intervals cover the file duration**; it does not certify annotation correctness. With incomplete header scans, the table describes only checked files. Remaining time is **unannotated**, not silent.
def stage_24():
    global ax, coverage_rows, covered, fig, g, hours, merged_seconds, row, sc_duration_map, sc_headers, time_coverage
    def merged_seconds(intervals):
        ordered = sorted(intervals)
        if not ordered: return 0.0
        total, start, end = 0.0, ordered[0][0], ordered[0][1]
        for a, b in ordered[1:]:
            if a <= end: end = max(end, b)
            else: total, start, end = total+(end-start), a, b
        return total + end-start

    sc_headers = good_headers[good_headers.domain.ne('focal')]
    sc_duration_map = sc_headers.set_index('filename').duration_s.to_dict()
    windows['header_checked'] = windows.filename.isin(sc_duration_map)
    windows['within_file'] = [e <= sc_duration_map[fn]+.02 if fn in sc_duration_map else True
                              for fn, e in zip(windows.filename, windows.end_s)]
    table(windows[~windows.within_file], '30_annotations_outside_file')
    coverage_rows = []
    for row in sc_headers.itertuples():
        g = windows[windows.filename.eq(row.filename) & windows.known.astype(bool) & windows.within_file]
        covered = merged_seconds(list(zip(g.start_s, g.end_s)))
        coverage_rows.append({'filename': row.filename, 'domain': row.domain, 'duration_s': row.duration_s,
            'known_annotated_s': covered, 'unannotated_s': max(0, row.duration_s-covered),
            'fully_covered': covered >= row.duration_s-.02, 'unique_intervals': len(g),
            'review_intervals': int(g.needs_review.sum())})
    time_coverage = pd.DataFrame(coverage_rows, columns=['filename','domain','duration_s','known_annotated_s','unannotated_s','fully_covered','unique_intervals','review_intervals'])
    table(time_coverage, '31_soundscape_time_coverage')
    print('Files fully covered by known-label intervals:', int(time_coverage.fully_covered.sum()))
    print('Intervals differing from 5 seconds:', int((windows.duration_s.sub(WINDOW_SECONDS).abs()>.02).sum()))
    if len(time_coverage):
        fig, ax = plt.subplots(figsize=(7, 3))
        hours = time_coverage[['known_annotated_s','unannotated_s']].sum()/3600
        hours.index = ['Known annotated time', 'Unannotated time']
        hours.plot.barh(color=['#0d9488','#e87924'], ax=ax)
        ax.set(xlabel='Hours across checked soundscape files', title='Label coverage: time, not CSV rows')
        finish(fig, '15_soundscape_annotation_hours')

# ## 13. Compare local data statistics with the 2026 paper
# 
# These are **dataset-description reference values, not model-performance benchmarks**. P1 Section 3 reports 234 targets, 206 focal species, 66 labeled files, 739 unique five-second windows, approximately 344.5 focal hours and 177.6 soundscape hours. Differences can result from dataset versions, duplicate handling or incomplete local audio. Report a discrepancy; do not force your counts to match.
# 
# The paper's remaining unlabeled hours include unannotated time. They must not be equated with the duration of files having no annotation rows at all.
def stage_26():
    global full_focal, full_sc, reference_table, references
    full_focal = bool(duration_summary.loc[duration_summary.domain.eq('focal'), 'complete_for_manifest'].iloc[0])
    full_sc = (len(sc_headers) == len(sc_meta) and len(sc_meta)>0)
    references = [
        ('Target species', 234, len(targets), 'target list'),
        ('Focal primary species', 206, int(primary_counts.gt(0).sum()), 'unique primary species'),
        ('Files listed in annotations', 66, len(annotated_names), 'regardless of audio availability'),
        ('Unique valid-time annotation intervals', 739, len(windows), 'review duplicate/conflicting labels'),
        ('Focal hours', 344.5, good_headers.loc[good_headers.domain.eq('focal'), 'duration_s'].sum()/3600 if full_focal else np.nan, 'only populated after a complete scan'),
        ('All soundscape hours', 177.6, sc_headers.duration_s.sum()/3600 if full_sc else np.nan, 'only populated after a complete scan'),
    ]
    reference_table = pd.DataFrame(references, columns=['statistic','paper_reference','local_value','interpretation'])
    reference_table['difference'] = reference_table.local_value-reference_table.paper_reference
    table(reference_table, '32_paper_data_reference_comparison')

# ## 14. Sample five-second crops reproducibly
# 
# For each domain, choose files uniformly using the fixed seed. For focal and fully unlabeled files, choose one random valid crop per file. For annotated files, choose one valid known-label interval in that file. This is a **file-balanced sample**, not a species-balanced or time-weighted estimate of the full dataset.
# 
# Short recordings are zero-padded only for a fixed-size spectrogram; numerical acoustic summaries use the real samples. Stereo is averaged to mono and crops are resampled to 32 kHz. The sample table records every filename and crop start, so examples can be reproduced. An extra sample by taxonomic group is used only in Section 17; it is not mixed into the domain PCA.
def stage_28():
    global _, acoustic_features, choices, domain, dur, f, feature_rows, features, group, i, info_for, label_note, near, peak, plan_rows, read_crop, rng, row, sample_errors, sample_plan, start, usable, win, y
    rng = np.random.default_rng(SEED)
    def info_for(path):
        info = sf.info(path)
        return info.frames/info.samplerate

    plan_rows, sample_errors = [], []
    for domain, group in available.groupby('domain', sort=True):
        if domain == 'annotated_soundscape_file':
            usable = windows[windows.known.astype(bool) & windows.within_file & ~windows.needs_review.astype(bool) & windows.duration_s.ge(WINDOW_SECONDS-.02)]
            group = group[group.filename.isin(usable.filename)]
        group = group.sample(n=min(ACOUSTIC_FILES_PER_DOMAIN, len(group)), random_state=SEED)
        for row in group.itertuples():
            try:
                dur = info_for(row.path)
                if dur <= 0: raise ValueError('Empty audio')
                if domain == 'annotated_soundscape_file':
                    choices = usable[usable.filename.eq(row.filename) & usable.end_s.le(dur+.02)]
                    if choices.empty: raise ValueError('No known valid interval fits audio duration')
                    win = choices.iloc[int(rng.integers(len(choices)))]
                    start = float(win.start_s)
                    label_note = ';'.join(win.labels) or 'explicit no-call'
                else:
                    start = float(rng.uniform(0, max(0, dur-WINDOW_SECONDS)))
                    label_note = row.primary_label if domain == 'focal' else 'unknown'
                plan_rows.append({'domain': domain, 'filename': row.filename, 'path': row.path,
                                  'start_s': start, 'file_duration_s': dur, 'label_note': label_note, 'taxon': row.taxon})
            except Exception as e:
                sample_errors.append({'filename': row.filename, 'error': str(e)})
    sample_plan = pd.DataFrame(plan_rows, columns=['domain','filename','path','start_s','file_duration_s','label_note','taxon'])
    table(sample_plan.drop(columns='path'), '33_acoustic_sample_plan', 6)

    def read_crop(path, start_s, seconds_to_read=WINDOW_SECONDS):
        with sf.SoundFile(path) as f:
            native_sr = f.samplerate
            f.seek(min(int(round(start_s*native_sr)), len(f)))
            x = f.read(int(round(seconds_to_read*native_sr)), dtype='float32', always_2d=True)
        if not len(x): raise ValueError('Selected crop has no samples')
        y = x.mean(axis=1)
        if not np.isfinite(y).all(): raise ValueError('Audio contains NaN or infinite samples')
        native_peak = float(np.abs(x).max())
        near_fullscale = float((np.abs(x) >= .999).mean())
        if native_sr != ANALYSIS_SR:
            divisor = math.gcd(int(native_sr), ANALYSIS_SR)
            y = resample_poly(y, ANALYSIS_SR//divisor, int(native_sr)//divisor).astype('float32')
        return y, native_peak, near_fullscale

    def acoustic_features(y, native_peak, near_fullscale):
        rms = float(np.sqrt(np.mean(y.astype('float64')**2)))
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=320))
        frame_rms = librosa.feature.rms(S=S, frame_length=2048, hop_length=320)[0]
        psd = np.mean(S**2, axis=1)
        peak_hz = float(librosa.fft_frequencies(sr=ANALYSIS_SR, n_fft=2048)[np.argmax(psd)]) if psd.sum()>0 else np.nan
        result = {
            'actual_crop_s': len(y)/ANALYSIS_SR, 'rms_dbfs': 20*np.log10(max(rms,1e-12)),
            'native_peak_absolute': native_peak, 'near_fullscale_fraction': near_fullscale,
            'low_energy_frame_fraction': float((20*np.log10(np.maximum(frame_rms,1e-12)) < -50).mean()),
            'centroid_hz': float(librosa.feature.spectral_centroid(S=S, sr=ANALYSIS_SR).mean()),
            'bandwidth_hz': float(librosa.feature.spectral_bandwidth(S=S, sr=ANALYSIS_SR).mean()),
            'rolloff85_hz': float(librosa.feature.spectral_rolloff(S=S, sr=ANALYSIS_SR, roll_percent=.85).mean()),
            'zero_crossing_rate': float(librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=320).mean()),
            'peak_frequency_hz': peak_hz}
        return result, psd/(psd.sum()+1e-12)

    feature_rows = []
    for i, row in enumerate(sample_plan.itertuples(), 1):
        try:
            y, peak, near = read_crop(row.path, row.start_s)
            f, _ = acoustic_features(y, peak, near)
            feature_rows.append({**row._asdict(), **f})
        except Exception as e:
            sample_errors.append({'filename': row.filename, 'error': str(e)})
        if i % 50 == 0: print(f'Acoustic crops analyzed: {i}/{len(sample_plan)}')
    features = pd.DataFrame(feature_rows)
    if len(features): table(features.drop(columns=['path','Index'], errors='ignore'), '34_acoustic_features', 6)
    table(pd.DataFrame(sample_errors, columns=['filename','error']), '35_sample_audio_errors')

# ## 15. Listen and inspect waveform/spectrogram examples — P1/P3-inspired
# 
# The **waveform** shows amplitude over time. The **mel spectrogram** shows where energy lies in time and frequency: brighter regions have more energy. Every example uses the same mel settings and color limits. A focal label describes the original recording; it is **not guaranteed** to be audible in this random crop. Unlabeled examples are never assigned a species by this EDA.
# 
# One example cannot represent an entire domain. Re-run with another seed or listen to further crops before drawing a conclusion.
def stage_30():
    global _, axes, db, domain, fig, group, im, mel, row, y, y_plot
    if len(features):
        for domain in DOMAINS:
            group = features[features.domain.eq(domain)]
            if group.empty: continue
            row = group.iloc[0]
            y, _, _ = read_crop(row.path, row.start_s)
            y_plot = librosa.util.fix_length(y, size=int(WINDOW_SECONDS*ANALYSIS_SR))
            mel = librosa.feature.melspectrogram(y=y_plot, sr=ANALYSIS_SR, n_fft=2048, hop_length=320, n_mels=128, power=2.0)
            db = librosa.power_to_db(mel, ref=1.0, top_db=None)
            fig, axes = plt.subplots(2, 1, figsize=(11, 5), gridspec_kw={'height_ratios':[1,2]})
            axes[0].plot(np.arange(len(y_plot))/ANALYSIS_SR, y_plot, lw=.6)
            axes[0].set(xlabel='Seconds within crop', ylabel='Amplitude', ylim=(-1.1,1.1), title=f'{domain}: {row.filename} | start {row.start_s:.2f}s')
            im = librosa.display.specshow(db, sr=ANALYSIS_SR, hop_length=320, x_axis='time', y_axis='mel', ax=axes[1], cmap='magma', vmin=-80, vmax=20)
            fig.colorbar(im, ax=axes[1], label='Mel-power dB relative to 1 (not dB SPL)')
            axes[1].set_title(f'Supplied label context: {row.label_note}')
            finish(fig, f'16_example_{domain}')
            if PLAY_AUDIO:
                display(Audio(y, rate=ANALYSIS_SR, normalize=False))
    else:
        print('No successfully decoded samples; inspect the error tables.')

# ## 16. Do focal and soundscape recordings sound different? — P2/P3-inspired, PCA added
# 
# | Measurement | Simple meaning | Important limitation |
# |---|---|---|
# | RMS dBFS | Average digital signal level | Not physical loudness; microphone gain changes it. |
# | Spectral centroid | Frequency centre of the spectrum | A higher value is not automatically “more birds.” |
# | 85% rolloff | Frequency below which 85% of spectral magnitude is accumulated by this implementation | Not a boundary separating animal groups. |
# | Zero-crossing rate | How frequently the waveform changes sign | Noise and many animal sounds can both increase it. |
# | Low-energy frame fraction | Fraction below the chosen −50 dBFS threshold | A proxy for quiet frames, not silence/no-call labels. |
# | Near-full-scale fraction | Samples near digital full scale before resampling | A clipping warning proxy; lossy decoding can exceed ±1. |
# 
# PCA compresses standardized acoustic measurements into two coordinates. Nearby points have similar measured acoustic properties. These are **handcrafted audio features, not Perch embeddings**; this is not a reproduction of P1's PaCMAP embedding experiment. Separation suggests a difference worth investigating, not proof of its cause or of model failure. The scaler is for EDA only; fit any training scaler on the training partition.
def stage_32():
    global acoustic_columns, ax, axes, balanced, col, coords, ev, fig, finite, n, pca, pca_cols, scaled, summary_features
    acoustic_columns = ['rms_dbfs','centroid_hz','rolloff85_hz','zero_crossing_rate','low_energy_frame_fraction','near_fullscale_fraction']
    if len(features):
        summary_features = features.groupby('domain')[acoustic_columns].agg(['count','mean','median','std'])
        summary_features.columns = ['_'.join(x) for x in summary_features.columns]
        table(summary_features.reset_index(), '36_acoustic_summary')
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, col in zip(axes.flat, acoustic_columns):
            sns.boxplot(features, x='domain', y=col, color='#93c5fd', showfliers=False, ax=ax)
            ax.set(xlabel='', title=col)
            ax.tick_params(axis='x', rotation=25, labelsize=7)
        finish(fig, '17_acoustic_domain_comparison')
        pca_cols = ['rms_dbfs','centroid_hz','bandwidth_hz','rolloff85_hz','zero_crossing_rate','low_energy_frame_fraction']
        finite = features.replace([np.inf,-np.inf], np.nan).dropna(subset=pca_cols)
        if len(finite)>=3:
            n = int(finite.groupby('domain').size().min())
            balanced = pd.concat([g.sample(n=n, random_state=SEED) for _,g in finite.groupby('domain')]).copy()
            if len(balanced)>=3:
                scaled = StandardScaler().fit_transform(balanced[pca_cols])
                pca = PCA(n_components=2, random_state=SEED)
                coords = pca.fit_transform(scaled)
                balanced['PC1'], balanced['PC2'] = coords[:,0], coords[:,1]
                table(balanced[['domain','filename','start_s','PC1','PC2']], '37_domain_pca_coordinates', 6)
                fig, ax = plt.subplots(figsize=(8,5))
                sns.scatterplot(balanced, x='PC1', y='PC2', hue='domain', palette=PALETTE, alpha=.7, ax=ax)
                ev = np.nan_to_num(pca.explained_variance_ratio_)
                ax.set(xlabel=f'PC1 ({ev[0]:.1%} variance)', ylabel=f'PC2 ({ev[1]:.1%} variance)', title=f'Acoustic features: {n} samples per available domain')
                finish(fig, '18_acoustic_domain_pca')

# ## 17. Do animal groups occupy different frequency ranges? — P1 Appendix B-inspired
# 
# Choose up to `TAXON_FILES_PER_GROUP` focal recordings per taxonomic group, then one random five-second crop per recording. Each power spectrum is normalized to sum to one before averaging, so one loud recording does not dominate.
# 
# This adapts the paper's frequency-overlap analysis with our explicit crop/sample settings. The reference used 80 recordings per group; the faster default here is 40. Focal labels can include background sounds, and a random crop may miss the primary call. Overlapping curves suggest frequency alone may be insufficient; they do not prove that every visible frequency belongs to the primary species. Confirm representative examples by listening.
def stage_34():
    global axes, dur, f, fig, frequencies, group, near, peak, psd, row, spectra, spectra_table, start, taxon, taxon_errors, taxon_features, taxon_rng, taxon_sample, taxon_spectra, y
    taxon_spectra, taxon_features, taxon_errors = {}, [], []
    taxon_rng = np.random.default_rng(SEED+1)
    for taxon in TAXA_TO_COMPARE:
        group = available[available.domain.eq('focal') & available.taxon.eq(taxon)]
        group = group.sample(n=min(TAXON_FILES_PER_GROUP, len(group)), random_state=SEED)
        spectra = []
        for row in group.itertuples():
            try:
                dur = info_for(row.path)
                start = float(taxon_rng.uniform(0, max(0,dur-WINDOW_SECONDS)))
                y, peak, near = read_crop(row.path, start)
                f, psd = acoustic_features(y, peak, near)
                if np.sum(psd)>0:
                    spectra.append(psd)
                    taxon_features.append({'taxon': taxon,'filename': row.filename,'start_s':start,**f})
            except Exception as e:
                taxon_errors.append({'filename':row.filename,'error':str(e)})
        if spectra: taxon_spectra[taxon] = np.mean(spectra,axis=0)
    taxon_sample = pd.DataFrame(taxon_features)
    table(taxon_sample, '38_taxon_acoustic_samples', 6)
    table(pd.DataFrame(taxon_errors,columns=['filename','error']), '39_taxon_audio_errors')
    if taxon_spectra:
        frequencies = librosa.fft_frequencies(sr=ANALYSIS_SR,n_fft=2048)
        spectra_table = pd.DataFrame({'frequency_hz':frequencies, **taxon_spectra})
        table(spectra_table, '40_normalized_taxon_spectra', 3)
        fig, axes = plt.subplots(1,2,figsize=(13,4))
        for taxon, psd in taxon_spectra.items():
            axes[0].plot(frequencies, psd, label=f'{taxon} (n={taxon_sample.taxon.eq(taxon).sum()})')
        axes[0].set(xlabel='Frequency (Hz)',ylabel='Mean fraction of spectral power per bin',title='Energy-normalized spectra by primary-label group',xlim=(0,ANALYSIS_SR/2))
        axes[0].legend(fontsize=8)
        sns.boxplot(taxon_sample,x='taxon',y='peak_frequency_hz',color='#99d5ce',ax=axes[1])
        axes[1].set(xlabel='Primary-label animal group',ylabel='Peak frequency (Hz)',title='Dominant frequency varies within groups')
        finish(fig,'19_taxon_frequency_overlap')
    else:
        print('Taxon mapping or suitable audio unavailable; frequency-overlap plot skipped.')

# ## 18. Optional exact-duplicate file check — additional EDA
# 
# When enabled, this checks byte-identical files using SHA-256, first narrowing candidates to files with the same byte size. It never deletes anything. The configured cap limits work; the report records whether all candidates were checked. Different encodings of the same recording will not match, so no matches does **not** prove absence of near duplicates.
def stage_36():
    global block, candidates, checked, f, h, hash_report, hash_rows, hash_table, row
    hash_report = {'enabled': CHECK_FILE_HASHES, 'candidate_files': 0, 'checked_files': 0, 'all_candidates_checked': False}
    if CHECK_FILE_HASHES:
        candidates = available[available.bytes.duplicated(keep=False)].sort_values(['bytes','domain','filename'])
        hash_report['candidate_files'] = len(candidates)
        checked = candidates.head(HASH_MAX_CANDIDATES)
        hash_rows = []
        for row in checked.itertuples():
            h = hashlib.sha256()
            try:
                with open(row.path,'rb') as f:
                    for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
                hash_rows.append({'domain':row.domain,'filename':row.filename,'sha256':h.hexdigest()})
            except OSError as e:
                warnings.warn(f'Hash read failed: {row.filename}: {e}')
        hash_table = pd.DataFrame(hash_rows, columns=['domain','filename','sha256'])
        table(hash_table[hash_table.sha256.duplicated(keep=False)], '41_byte_identical_files')
        hash_report.update(checked_files=len(hash_table),all_candidates_checked=len(hash_table)==len(candidates))
    print(hash_report)

# ## 19. Can we build a fair validation split? — additional EDA
# 
# This cell creates a **candidate** split of clean known-label soundscape windows. All windows from the same **site + date** stay together; if the filename cannot be parsed, the whole file is kept together. This avoids a random-window split that puts neighboring parts of one recording on both sides. Conflicting-label and invalid-file intervals are excluded.
# 
# The audit counts species with positives and negatives in the candidate validation set. A species lacking either cannot have a defined ROC-AUC in that set. Some species may have no training positives. One split cannot solve these data limitations.
# 
# This candidate is a diagnostic, not a newly independent test set after you have explored its labels. For experiments, freeze a documented validation protocol and keep the final evaluation untouched. If testing generalization to unseen sites, also evaluate leave-one-site-out: site+date grouping alone does not guarantee unseen sites.
def stage_38():
    global split_audit, split_group, split_windows, splitter, tr, tr_i, train_pos, va, va_i, val_pos
    split_windows = windows[windows.known.astype(bool) & ~windows.needs_review.astype(bool) & windows.within_file & windows.filename.isin(sc_lookup)].copy()
    def split_group(fn):
        p = parse_soundscape_name(fn)
        return f"{p['site']}_{p['date']}" if p['site'] and p['date'] else 'file:'+fn
    split_windows['group'] = split_windows.filename.map(split_group)
    split_audit = pd.DataFrame()
    if len(split_windows) and split_windows.group.nunique()>=2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=SEED)
        tr_i, va_i = next(splitter.split(split_windows, groups=split_windows.group))
        split_windows['partition'] = 'train'
        split_windows.iloc[va_i, split_windows.columns.get_loc('partition')] = 'validation'
        tr, va = split_windows.iloc[tr_i], split_windows.iloc[va_i]
        assert set(tr.group).isdisjoint(va.group)
        assert set(tr.filename).isdisjoint(va.filename)
        train_pos = Counter(c for ls in tr.labels for c in ls)
        val_pos = Counter(c for ls in va.labels for c in ls)
        split_audit = pd.DataFrame({'label': targets,'train_positive_windows':[train_pos[c] for c in targets],
                                    'validation_positive_windows':[val_pos[c] for c in targets]})
        split_audit['validation_negative_windows'] = len(va)-split_audit.validation_positive_windows
        split_audit['auc_defined'] = split_audit.validation_positive_windows.gt(0) & split_audit.validation_negative_windows.gt(0)
        table(split_windows, '42_candidate_grouped_split', 6)
        table(split_audit, '43_validation_class_coverage')
        print(f'Candidate train: {len(tr)} windows / {tr.group.nunique()} groups; validation: {len(va)} windows / {va.group.nunique()} groups.')
        print(f'ROC-AUC defined for {split_audit.auc_defined.sum()}/{len(targets)} classes in this candidate validation set.')
        print('Overlapping files: 0. Overlapping site-date groups: 0.')
    else:
        print('Need at least two independent groups with usable annotations to demonstrate a grouped split.')

# ## 21. Save the measured findings and all outputs
# 
# This cell creates `EDA_findings.md`, configuration/version information and a ZIP with all charts and tables. It records **actual EDA runtime**; it does not estimate neural-network training time. No raw audio is copied into the ZIP. In Kaggle, the results are also available under the notebook's output files after saving a run.
def stage_41():
    global archive, config, elapsed, findings, md_table, p, summary, versions, z
    elapsed = time.perf_counter()-START_TIME
    summary = {
        'dataset_folder': str(ROOT), 'targets': len(targets), 'unique_focal_metadata_files': len(train),
        'annotation_rows': len(ann_raw), 'unique_valid_time_intervals': len(windows),
        'annotation_intervals_needing_review': int(windows.needs_review.sum()),
        'targets_without_primary_focal_examples': int(primary_counts.eq(0).sum()),
        'targets_without_any_listed_focal_example': int(any_counts.eq(0).sum()),
        'targets_without_annotated_soundscape_positives': int(sc_count.eq(0).sum()),
        'soundscape_files_available': len(sc_meta),
        'fully_unlabeled_soundscape_files': int(sc_meta.domain.eq('unlabeled_soundscape_file').sum()),
        'top_ten_percent_species_primary_recording_share': float(top_share),
        'successful_acoustic_domain_crops': len(features), 'eda_elapsed_seconds': elapsed,
        'header_limit_per_domain': HEADER_LIMIT_PER_DOMAIN, 'sample_seed': SEED,
    }
    versions = {m: importlib.import_module(m).__version__ for m in ['numpy','pandas','matplotlib','seaborn','scipy','sklearn','soundfile','librosa']}
    config = {'seed':SEED,'window_seconds':WINDOW_SECONDS,'analysis_sample_rate':ANALYSIS_SR,
        'header_limit_per_domain':HEADER_LIMIT_PER_DOMAIN,'acoustic_files_per_domain':ACOUSTIC_FILES_PER_DOMAIN,
        'taxon_files_per_group':TAXON_FILES_PER_GROUP,'empty_annotation_is_nocall':EMPTY_ANNOTATION_IS_NOCALL,
        'hash_audit':hash_report,'versions':versions}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT/'configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    def md_table(frame):
        # No dependency on the optional tabulate package.
        cols = list(frame.columns)
        rows = ['| '+' | '.join(map(str,cols))+' |', '| '+' | '.join(['---']*len(cols))+' |']
        for values in frame.itertuples(index=False,name=None):
            rows.append('| '+' | '.join(str(v).replace('|','/') for v in values)+' |')
        return '\n'.join(rows)
    findings = [
        '# BirdCLEF EDA — measured findings',
        f'Generated {RUN_ID}; dataset: `{ROOT}`; random seed: {SEED}.',
        '## Data inventory', md_table(inventory.drop(columns='bytes').round(3)),
        '## Key observations',
        f'- {len(targets)} targets; {primary_counts.eq(0).sum()} have no primary focal examples and {any_counts.eq(0).sum()} have no listed focal examples at all.',
        f'- The most frequent {top_n} targets account for {top_share:.1%} of primary focal labels.',
        f'- {len(ann_raw)} annotation rows become {len(windows)} unique valid-time intervals; {windows.needs_review.sum()} need label review.',
        f'- {sc_count.eq(0).sum()} targets have no positives in the available known-label soundscape annotations. This does not establish absence from unlabeled audio.',
        f'- Acoustic domain statistics use {len(features)} successfully decoded crops, not every second of the dataset.',
        '## Checked duration and coverage', md_table(duration_summary.round(3)),
        'Observed hours are complete dataset totals only where complete_for_manifest is True.',
        '## Taxonomic composition', md_table(composition.round(3)),
        'Focal and soundscape denominators differ. Soundscape group percentages can sum above 100%.',
        '## Data-description reference comparison', md_table(reference_table.round(3)),
        '## Before model training',
        '- Review duplicate/unknown labels, missing audio and out-of-file annotation intervals.',
        '- Decide a grouped validation protocol and document which classes are evaluable.',
        '- Listen to random crops and inspect whether preprocessing suppresses faint calls.',
        '- Evaluate pseudo-label quality against held-out human annotations; confidence is not ground truth.',
        f'EDA runtime: {elapsed/60:.2f} minutes. Training runtime was not measured.',
        '## Sources',
        '- P1: https://arxiv.org/pdf/2607.14474 (Section 3, Table 1, Figure 1, Appendix B).',
        '- P2: https://ceur-ws.org/Vol-4038/paper_254.pdf (Section 3, Figure 1).',
        '- P3: https://ceur-ws.org/Vol-4038/paper_256.pdf (Section 4, Figure 6).',
    ]
    (OUT/'EDA_findings.md').write_text('\n\n'.join(findings),encoding='utf-8')
    archive = OUT.parent / f'birdclef_eda_results_{RUN_ID}.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(OUT))
    display(Markdown('**Finished.** All tables and figures are saved. Read `EDA_findings.md` alongside the charts.'))
    print(f'Created {len(list(TABLES.glob("*.csv")))} CSV tables and {len(list(FIGS.glob("*.png")))} PNG charts.')
    print(f'Elapsed EDA time: {elapsed/60:.2f} minutes. Results ZIP: {archive.resolve()}')
    display(FileLink(str(archive)))

def run():
    """Run the workflow in notebook order; launch via main.py in a fresh process."""
    stage_04()
    stage_06()
    stage_08()
    stage_10()
    stage_12()
    stage_14()
    stage_16()
    stage_18()
    stage_20()
    stage_22()
    stage_24()
    stage_26()
    stage_28()
    stage_30()
    stage_32()
    stage_34()
    stage_36()
    stage_38()
    stage_41()
