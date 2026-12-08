# Missingness and reversible normalization in time series forecasting

**v1.0.0 — finalized local research-asset package, awaiting author review and manual publication.** First-party code is licensed under MIT; first-party scalars, ledgers, protocols, documentation and figures under CC BY 4.0, limited to the author-confirmed rights. Third-party terms remain separate. See [release status](RELEASE_STATUS.md) and [license scope](LICENSE.md).

Research assets accompanying the unpublished manuscript *How Missing Observations Affect Reversible Normalization in Time Series Forecasting: A Mechanistic and Empirical Study*, by Dawei Wang, School of International Education, Guizhou Normal University. V19.0 science is frozen; asset version v1.0.0 is not a new scientific version. No acceptance, publication, study DOI or actual public repository URL is claimed.

## Research background and scope

Missing observations can corrupt the statistics used for reversible normalization. The study examines propagation through statistical paths, cancellation between normalization and denormalization errors, and final forecast risk. It distinguishes deployment statistics from complete-history diagnostics, historical frozen-model stress tests (Task024) from matched training (including Task031), and historical M4-Moment (kappa=0) from positive-kappa candidates and validation selection. Packaging does not change hypotheses, research questions or scientific conclusions.

Four datasets span three domains: ETTh1 and ETTm2 (electricity transformer temperature), Weather (meteorology) and Traffic (road occupancy). DLinear and lightweight PatchTST are the two controlled backbone families. Native CoIFNet is a separate historical comparator; Traffic uses DLinear only. The [formal ledger](results/training_ledger_300.csv) has 300 fits: 228 historical and 72 Traffic. These are recorded workloads, not 300 independent statistical replicates.

## Files and evidence

- [results](results): original ledgers, historical/prospective/Traffic scalars, mechanisms, equation/table inputs and seven frozen scientific figures (PDF/SVG).
- [configs](configs): source/environment evidence, frozen protocols, selections and test-access records.
- [src](src): experiment/model-related source and attributed upstream vendor snapshots.
- [plotting](plotting) and [plotting_inputs](plotting_inputs): saved-scalar figure scripts and inputs.
- [provenance](provenance): decisions for all 240 original files, exclusions and unchanged-byte records.
- [LICENSES](LICENSES), [license scope](LICENSE.md) and [third-party notices](THIRD_PARTY_NOTICES.md): first-party license instruments and retained upstream rights.
- [manifest](public_release_manifest.csv), [hash map](FILE_HASHES.json) and [static verifier](scripts/verify_archive.py): release integrity and boundaries.

## Dependencies and lawful data access

Static verification uses Python 3.10+ and its standard library only. Historical experiments recorded Python 3.13.9, PyTorch 2.14.1+cu130 and CUDA 13.0 on Windows. [requirements.txt](requirements.txt) records observations, not a tested portable lockfile; wheel availability and CUDA compatibility were not validated. See [environment evidence](configs/observed_environment_versions.json) and [plotting dependencies](requirements-plotting.txt). Install packages/fonts separately under their licenses.

Acquire datasets from the attributed original sources under their actual terms in [DATA_SOURCES.md](DATA_SOURCES.md). No raw/processed sequences, predictions, targets, masks, weights or checkpoints are bundled. Source links are not a redistribution grant. An existing Monash source DOI is not a DOI for this study.

## Reproduction steps and limitations

1. Read the release status and file-specific license boundaries before reuse or redistribution.
2. From this directory run: python -B scripts/verify_archive.py . It checks hashes, saved ledgers and Python syntax without importing experimental code or running scientific computations.
3. Inspect original scalar CSVs, protocols and selection/access records using [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
4. A later independent user may consider the documented saved-scalar plotting route with a compatible environment. No frozen figure was redrawn here. Full training requires lawful data acquisition, absent private prerequisites, legacy layout repair and independent validation.

This package does not establish complete end-to-end reproducibility. Some legacy modules execute work at import time; an import is not a safe static check. Historical helper source does not imply additional evaluated backbones or new competition methods.

## Citation, licenses and AI disclosure

[CITATION.cff](CITATION.cff) supplies the author, unpublished title and asset version v1.0.0; there is no study/archive DOI or actual repository URL. Add only genuine identifiers after authorized publication.

MIT applies to the author-confirmed first-party experimental/plotting code; CC BY 4.0 applies to the author-confirmed first-party scalars, ledgers, protocols, documents and figures. Copyright (c) 2026 Dawei Wang for those contributions. Vendor Apache-2.0/MIT, component RevIN notices and original data-license references retain their own scopes. The file-level manifest makes these boundaries explicit.

AI assisted source/document preparation and local packaging/static-audit code. Existing scientific-process disclosures remain in the frozen manuscript, intentionally excluded from this research-asset package. This packaging produced no new training, inference, test score or scientific image and makes no claim of completed independent author academic review.


The author reports oral school advice that no related IP review procedure is required; a consultation email to the Science and Technology Office remains unanswered. No written institutional approval is claimed. This package applies licenses only within the author's confirmed rights; it does not certify institutional policy or extend those rights. The [release status](RELEASE_STATUS.json) records this distinction and the absence of an actual upload/DOI.
