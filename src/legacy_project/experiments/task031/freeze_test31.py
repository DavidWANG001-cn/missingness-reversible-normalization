from core31 import *
import shutil
assert not (R/'test_opened.json').exists();assert load(R/'training_complete.json')['fits']==72;assert load(R/'gate3_preflight.json')['eight_batch_calls']==8;assert load(R/'first_fit_calibration.json')['passes'];assert (R/'selection_frozen.json').exists() and (R/'reliability_summary.json').exists()
check_budget();sel=load(R/'selection_frozen.json');recs=sel['records'];assert len(recs)==72
assert len({r['fit_id'] for r in recs})==72
for seed in SEEDS:assert len({r['initial_base_SHA256'] for r in recs if r['seed']==seed})==1
for r in recs:assert sha(R/'runs'/str(r['deleted_count'])/str(r['seed'])/r['method']/'best.pt')==r['checkpoint_SHA256']
shutil.copy2(O/'task031_experiment_matrix.csv',R/'experiment_matrix_PREREGISTERED.csv')
files=[O/'task031_protocol.json',O/'task031_preregistration.md',R/'experiment_matrix_PREREGISTERED.csv',R/'core31.py',R/'evaluate31.py',R/'analyse31.py',R/'select31.py',R/'reliability31.py',R/'train31.py',R/'preflight31.py',R/'selection_frozen.json',R/'train_validation_mask_manifest.json',R/'vendor/DLinear.py',D/'train_stats.npz']
frozen={'UTC':stamp(),'protocol_SHA256':sha(O/'task031_protocol.json'),'files':{p.relative_to(P).as_posix():sha(p) for p in files},'checkpoints':recs,'selection':sel['selection'],'test_SEALED_bytes_sha256':sha(D/'test_SEALED.txt'),'test_values_ever_numerically_parsed':False,'fit_count':72,'no_extra_fits':True,'analysis':'predeclared descriptive effect families, no significance tests; bootstrap200 block8 seed310031; all3rates retained','caps':load(O/'task031_protocol.json')['caps']};save(R/'all_training_and_selection_frozen.json',frozen);print('FINAL_TEST_ENTRY_FROZEN',frozen['UTC'],sha(R/'all_training_and_selection_frozen.json'),flush=True)
