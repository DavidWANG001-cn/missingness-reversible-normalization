# Missing observations and reversible normalization

Research code, frozen protocols, and scalar results for *How Missing Observations Affect Reversible Normalization in Time Series Forecasting: A Mechanistic and Empirical Study*.

**Author:** Dawei Wang, School of International Education, Guizhou Normal University.  
**Asset version:** v1.0.0; scientific snapshot: V19.0.  
**Repository:** [missingness-reversible-normalization](https://github.com/DavidWANG001-cn/missingness-reversible-normalization), public. The accompanying manuscript is unpublished. The frozen v1.0.0 software archive is available at [Zenodo](https://doi.org/10.5281/zenodo.24969288), published 8 December 2026; see the [GitHub release](https://github.com/DavidWANG001-cn/missingness-reversible-normalization/releases/tag/v1.0.0).

## Study scope

The study examines how missing observations affect the statistics used in reversible normalization, how errors propagate and cancel between normalization paths, and how these effects relate to final forecast risk. Deployment statistics are distinguished from offline complete-history diagnostics, and frozen-model stress tests from matched-training comparisons.

Four datasets cover three domains: ETTh1 and ETTm2 (electricity transformer temperature), Weather (meteorology), and Traffic (road occupancy). The two controlled backbone families are DLinear and lightweight PatchTST; Traffic uses DLinear only. Native CoIFNet is a separate historical comparator. The [training ledger](results/training_ledger_300.csv) contains 300 formal fits: 228 historical and 72 Traffic. Fit counts describe workload, not independent statistical replicates.

## Repository contents

| Directory | Contents |
|---|---|
| [results](results) | Frozen ledgers, historical/prospective/Traffic scalars, mechanism records, and seven scientific figures |
| [configs](configs) | Experimental configurations, frozen protocols, selections, source hashes, and environment observations |
| [src](src) | Archived experimental code and attributed model snapshots |
| [plotting](plotting), [plotting_inputs](plotting_inputs) | Saved-scalar figure scripts and their inputs |
| [provenance](provenance) | Scientific file hashes, data-source evidence, exact Traffic settings, and exclusions |
| [LICENSES](LICENSES) | First-party licenses and original third-party notices |

## Verification and reproduction

From the repository root, run the standard-library-only check with Python 3.10+:

    python -B scripts/verify_archive.py

The verifier checks file hashes, the ledger, Python syntax, license notices, and local README links without importing experimental modules or running models.

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) describes the saved-scalar plotting route, exact Traffic settings, and historical experiment dependencies. Historical experiments used a Windows/CUDA environment; [requirements.txt](requirements.txt) records observed versions rather than a tested portable lockfile.

**Complete end-to-end reproduction has not been demonstrated.** Full reruns require lawful data acquisition, reconstruction of absent preprocessing/mask prerequisites, legacy path adaptation, and independent runtime validation. Some archived modules execute work when imported.

## Data and licenses

See [DATA_SOURCES.md](DATA_SOURCES.md) for the actual data sources, fixed hashes, access terms, and reconstruction layout. Raw/processed benchmark sequences, prediction/target/mask arrays, and model weights are not distributed.

First-party code is licensed under MIT. First-party scalar results, ledgers, protocols, documentation, and figures are licensed under CC BY 4.0 within the author's rights. Vendor Apache-2.0/MIT licenses and RevIN attribution retain their own scopes. See [LICENSE.md](LICENSE.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and the [file manifest](public_release_manifest.csv).

## Citation

Use [CITATION.cff](CITATION.cff) to cite these v1.0.0 research assets. The manuscript remains unpublished. Cite the version-specific software archive DOI [10.5281/zenodo.24969288](https://doi.org/10.5281/zenodo.24969288), rather than the concept DOI, for the frozen v1.0.0 research assets.

## AI assistance

ChatGPT and OpenAI Codex assisted research planning, mathematical derivation, code development, data analysis, visualization, and manuscript preparation.

The disclosed assistance does not establish completed independent author academic review. The scientific results and historical protocols remain frozen.
