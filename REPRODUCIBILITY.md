# Reproduction routes and limits

**v1.0.0 finalized local assets.** First-party licenses are applied within LICENSE.md scope; actual publication will be performed manually by the author. No written institutional approval is claimed.

## Static route

Run: python -B scripts/verify_archive.py . Python3.10+ standard library only. The verifier reads hashes, original ledgers and AST syntax; it never imports model code or runs training, inference, bootstrap computations or test scoring. Some archived modules execute work at import time. AST success does not establish successful imports, compatible dependencies or complete end-to-end reproduction.

## Saved scalars and figures

results/training_ledger_300.csv retains 300 formal fits; results/training_ledger_228.csv and results/task031/task031_training_ledger.csv retain the228+72 components. Top-level historical/prospective CSVs, results/historical/, results/prospective/, results/task031/ and results/v19_scalar_inputs/ retain original scientific values.

For a later independent authorized saved-scalar plot run, install compatible requirements-plotting.txt dependencies and separately licensed Times New Roman (STIX math), then run: python -B plotting/figures30.py . It reads plotting_inputs/ and writes reproduced_figures/. No figures were redrawn during packaging. Compare scientific inputs to results/frozen_figures/; fonts/platforms can alter output bytes. Historical M4-Moment denotes kappa=0, not a positive-kappa variant.

## Historical/prospective experiments

Legacy source remains in src/legacy_project/. Task013 includes engine/preparation source; upstream_preprocessing_reference.py is a reference excerpt, not a complete replacement pipeline. Task023 requires old standardized Task013 arrays and timeline masks. Task024 is frozen-model stress testing; Tasks025/026 are matched-training and selection studies, with native CoIFNet separate. Task027 is prospective ETTm2 prefix-controlled confirmation; its selections/access records must not be retuned on test data.

DATA_SOURCES.md and frozen configs distinguish historical timeline masks from later window-local masks. Undefined repeat-mask variance at deterministic locations remains undefined. H1/H2/RQ-X/RQ-G/RQ-D remain unchanged.

## Exact Traffic settings

Authoritative protocol: results/task031/task031_protocol.json and results/task031/task031_preregistration.md. Other frozen records: configs/task031/protocol_initial_freeze.json, training_entry_freeze.json, train_validation_mask_manifest.json, test_mask_manifest.json, selection_frozen.json and all_training_and_selection_frozen.json.

Original implementations: src/legacy_project/experiments/task031/make_masks31.py, core31.py, bootstrap31.py, train31.py and evaluate31.py. Preserve fixed data/hash, source-declared hourly sequence without row timestamps, shape17544x862, L=H=96, original splits and1008/70/143 origins, deletion counts29/48/67 and original fixed early/middle/late intervals. Initialization seeds2301/2302/2303, batch32, exact mask seed/offset rules and bootstrap replicate/block-length/seed settings are reproduced verbatim in provenance/traffic_settings_excerpt.json (an exact copy of protocol values, not a new protocol). No bootstrap computation or scoring was performed here. Task031 matched training must not be conflated with Task024 historical stress testing.

Fixed intervals are half-open:

| Deleted count | Early | Middle | Late |
|---|---|---|---|
| 29 | [0,29) | [34,63) | [67,96) |
| 48 | [0,48) | [24,72) | [48,96) |
| 67 | [0,67) | [14,81) | [29,96) |

Mask seed = 3100000 + model_seed + roleoffset + deleted_count*1000; roleoffset is train0, validation100000, test200000. NumPy default_rng generates point then block masks within chunks32; methods share identical packed CPU banks. Original mask_bank describes exact-count sampling and block construction. Batch size is32. The bootstrap uses200 draws, moving blocks of8 temporal origins, seed310031 and quantiles0.025/0.975, with the same sampled origin indices across paired methods/paths/rates/seeds for length143. It is pointwise conditional temporal-origin uncertainty, not a simultaneous or cross-domain interval.

## Missing prerequisites and portability

Raw/processed data, masks, predictions, targets and checkpoints are absent. Scripts expect the legacy project-relative tree described in DATA_SOURCES.md. Task031 expects vendor/DLinear.py, while the preserved upstream snapshot resides at task005/vendor/dlinear/models/DLinear.py. A future independent reproduction must lawfully reconstruct prerequisites, resolve that layout against the same source hash and validate results in an isolated writable copy. Do not silently edit archived science code or overwrite frozen results.

configs/observed_environment_versions.json and requirements.txt are historical observations, not a tested lock. Windows memory APIs, CUDA, local dependencies, wheel availability and byte-identical array/mask reconstruction remain unverified portability limits. No package installation or runtime scientific validation was performed. SOURCE_MANIFEST.json remains historical evidence, while FILE_HASHES.json is the current package integrity authority.
