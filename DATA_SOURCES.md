# Data sources, permissions and private reconstruction

## ETT

Official source: https://github.com/zhouhaoyi/ETDataset ; ETTh1: https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv ; ETTm2: https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv . Obtain the original CSVs yourself and verify source hashes against the frozen source manifests/configurations. Original license: https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/LICENSE (CC BY-ND 4.0; full saved terms in LICENSES/ETT_CC_BY_ND_4_0.txt). A mirror license card cannot override these original terms. No original or processed ETT arrays are redistributed. This is a targeted exclusion pending rights review of adapted arrays, not a claim that unmodified original ETT files can never be shared under their license.

## Weather

Fixed benchmark source: https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/weather/weather.csv . Original Jena roof-station source: https://www.bgc-jena.mpg.de/wetter/ . Source/mirror terms were recorded as CC BY 4.0; retain attribution and identify changes before any redistribution. Raw and processed Weather data are not duplicated in this candidate; unlike ETT ND, this is not asserted to be a blanket prohibition on licensed reuse.

## Processing and roles used in the paper

Read the CSV date column as timestamps and all remaining numeric fields without reordering. ETTh1 has 7 channels; Weather has 21. Retain the sample-index clock, including the Weather repeated timestamp and 6000-second gap; do not resample or interpolate them away. The mirror field OT corresponds to CO2 (ppm). Map the Weather -9999 sentinel to invalid values and exclude history/target windows touching nonfinite entries. The documented original mirror rows correspond to official 2020a/2020b measurements; do not replace them with a new year of weather data.

Global per-channel mean and population standard deviation are fitted on original training rows only, with upstream standard deviation bounded below by 1e-8. Frozen ETTh1 boundaries are [8640,10080,12600,14160,17420]; Weather boundaries [36887,39521,44800,47400,52696]. The historical exploration interval is the final two boundaries; it was repeatedly examined. H=96 and L=96. Task023 training stride is 4 for ETTh1 and 12 for Weather; validation/exploration stride24. Complete training-window standard deviations supply the q10 floor, bounded by sqrt(1e-5). The upstream Task013 mask function excerpt is preserved, and Task023 maps old seeds2027/2028/2029 to2301/2302/2303 for historical timeline masks. These differ from later window-local matched masks; do not reinterpret them.

Matched Task025/026 inputs use six conditions, 29 deleted positions per channel and 67 retained values, early[0,29), middle[34,63), late[67,96), exact-count point/block deletion and window-local causal LOCF. Their masks/locf implementations remain in src/legacy_project/experiments/task025/core25.py. Training-standardized zero is the local leading-gap fallback. Preserve original masks and initialization pairing.

ETTm2 roles are [0,34560), [34560,46080), [46080,57600), with training stride12 and validation/test stride24. The unused tail is excluded. Task027 core27.py parses only the legal prefix at each stage; config records show selections were frozen before opening the test prefix. Future targets never enter deployment statistics. Offline complete-history references remain explicitly diagnostic. Do not run the parsing/preparation code during this packaging task.

## Private path map

For a later authorized reconstruction, original scripts expect raw ETTh1 at datasets/task004/ETTh1.csv, Weather at datasets/task005/Weather.csv, and ETTm2 at experiments/task013/confirmation_reserved/ETTm2.csv within an isolated legacy_project copy. Task023 additionally expects upstream standardized arrays and timeline masks under experiments/task013/ and their frozen source records. Those private binary files are intentionally absent. The archive provides source/configuration evidence and exact processing descriptions; it has not verified recreation of these prerequisite files or end-to-end model reproduction.


## Traffic: actual fixed source and disclosure boundary

Actual study file: https://github.com/laiguokun/multivariate-time-series-data/blob/7f402f185cc2435b5e66aed13a3b560ed142e023/traffic/traffic.txt.gz .
Frozen SHA256: c7be5a00519d344a5ec0eabdbfec5ea0c7dd1eed5f9b1a3843a93bb88086a56d. Shape17544 x 862, road occupancy. The hourly interval is source-declared; the file has no per-row timestamps, so calendar endpoints are not inferred.

Original role indices [0,12280), [12280,14035), [14035,17544), L=H=96, and origin counts1008/70/143 are preserved in results/task031/task031_protocol.json. Preserve original strides, positions, seed rules and mask manifests.

PeMS: https://pems.dot.ca.gov/ . Related Monash provenance: https://zenodo.org/records/4656132 . The study used the fixed GitHub file, not a replacement Monash file. The Monash record license does not automatically license the actual file used. PASS_LIMITED_LOCAL_RESEARCH in frozen gate records concerns local study use, not public redistribution approval.

Raw/processed Traffic, ETT and Weather, private predictions/targets/masks and weights are excluded by scope; derivative-data rights and authorization require separate review. This does not assert licensed unmodified source files can never be shared. Acquire originals independently under applicable provider terms.

## Withheld evidence

Full Caltrans/PeMS/Monash/CC webpages, their receipts and the verbatim LSTNet README are withheld. provenance/data_source_evidence.json retains original evidence hashes and attributed links. Standard license instruments are separately preserved for notice/reference purposes. No private account credentials, caches or third-party paper PDFs are included.
