# Implementation and provenance

## Code organization
Model definitions are independent Python modules with explicit runtime dimensions/configuration. Their tensor operations were extracted from the supplied notebook definitions. Training, splitting and preprocessing remain ordered notebook-derived stage functions in each experiment module. These stages deliberately share module-level runtime state to retain the original calculations and execution order. They are not yet a general-purpose stateless training library; launch one workflow per fresh process through `main.py`.

The EDA workflow similarly preserves its complete cell logic as callable stages. Original explanatory markdown becomes comments beside the stages. No notebook execution engine, dynamic exec or notebook file is required at runtime. Configurations use JSON so CLI configuration requires no extra YAML dependency.

CLI overrides apply before pilot defaults, fixing the original ordering issue. The CLI checks output configuration before loading any cached result and rejects incompatible reuse. It does not erase experiments. Default data-loader workers are zero because the notebook-derived Dataset classes use runtime state and are not portable under multiprocessing spawn.

v3 and baseline output reporting uses a shared ROC-only module. Archived notebooks retain their original metrics. The baseline extraction retains probe embeddings for historical compatibility, but the final report includes only published references. The original collapse-check script is archived for reference and retains its original path assumptions.

## Historical results
`results/` contains manually transcribed, rounded values from supplied reports and chat export. Each table has a provenance file. These are not locally reproduced runs. Output from new execution goes to ignored `outputs/`. The original notebooks are byte-for-byte archived with SHA-256 hashes. PDF reports and private chat exports are not copied into the public repository.

## Known limits
- The original v1 source predates reported fixes and should not be described as the final v1 implementation.
- Existing pretrained checkpoints and Perch backends require downloads and compatible dependencies. Remote APN model code is loaded by the upstream loader.
- Some inherited audio readers substitute silence on decode failure and print an error. Real-run logs need to be checked before interpreting scores.
- v2 frozen-row AdamW behavior is preserved; correcting it constitutes a new experiment.
- The supplied full dataset, trained checkpoints and saved baseline prediction arrays are not available here.
- Dependencies are listed separately from the validation environment snapshot. GPU and Perch execution require their own validation.

See `validation.md` for checks actually performed.
