# Provenance and hash boundaries — v1.0.0

source_decisions.csv accounts for all 240 original V19 archive files against the prior PRE categories and original SHA256. The original 200 first-party/26 third-party candidates were not accepted as unconditional permission. This unchanged table and excluded_assets_manifest.csv describe the preceding candidate-stage decisions, not current license status. Candidate/proposed/hold wording inside historical records is retained as historical evidence. Current license scope is LICENSE.md plus public_release_manifest.csv, and current publication status is RELEASE_STATUS.json.

frozen_assets.json maps 214 unchanged original scientific/source files. Historical SOURCE_MANIFEST.json and source/model manifests can reference original inputs/vendor files that are intentionally absent. They do not prove those paths exist in this package.

public_release_manifest.csv covers every payload except itself and FILE_HASHES.json to avoid recursive hashes. FILE_HASHES.json covers that manifest and all remaining files except itself. The external delivery_SHA256_final.csv anchors FILE_HASHES.json, the ZIP and reports. The finalization report outside this repository records all changes from the 244-file source candidate. No frozen scientific file was rewritten.
