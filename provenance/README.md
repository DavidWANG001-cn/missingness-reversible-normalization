# Scientific provenance

- frozen_assets.json records SHA256 values for 214 frozen scientific/source assets.
- traffic_settings_excerpt.json preserves exact values from the frozen Traffic protocol; the original protocol remains authoritative.
- data_source_evidence.json records attributed source links and evidence hashes without redistributing full webpages.
- withheld_adaptation.json and excluded_asset_classes.md explain excluded material and substantive license limits.

Historical SOURCE_MANIFEST.json and model/source manifests may refer to inputs or vendor files that are not distributed. Their original records are preserved; they do not establish that every referenced path exists here.

The root public_release_manifest.csv covers all payload files except itself and FILE_HASHES.json. FILE_HASHES.json covers that manifest and every other repository file except itself, avoiding recursive hashes. The external ZIP and delivery manifest provide an additional integrity reference.
