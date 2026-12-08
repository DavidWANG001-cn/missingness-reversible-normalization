from pathlib import Path
p=Path(__file__).resolve().parent
s=(p.parent/'task026/validate.py').read_text(encoding='utf8').split('files=sorted',1)[0]
s=s.replace('from core26 import','from core27 import')
a=s.index('names=');b=s.index('\nbooks=',a)
s=s[:a]+"names=['task027_frozen_protocol.md','independent_dataset_permission_validation.json','independent_confirmation_results.xlsx','horizon_and_backbone_validation.xlsx','final_mechanism_and_claim_analysis.md','manuscript_v17_4.md','verified_references.bib','final_paper_claim_evidence_matrix.md','task027_execution_report.md']"+s[b:]
s=s.replace('manuscript_v17_2_snapshot','manuscript_v17_3_snapshot').replace('results/task025/manuscript_v17_2.md','results/task026/manuscript_v17_3.md')
(p/'validate.py').write_text(s,encoding='utf8')
print('VALIDATION_PREFIX_READY')

