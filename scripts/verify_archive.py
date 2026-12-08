"""Read-only standard-library verification; no experimental imports."""
from pathlib import Path
import ast,csv,hashlib,json,re,sys
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(n):
 with (R/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
checks={};failures=[]
def check(n,ok,detail):
 checks[n]={'pass':bool(ok),'detail':detail}
 if not ok:failures.append(n)
files={p.relative_to(R).as_posix():p for p in R.rglob('*') if p.is_file() and '.git' not in p.relative_to(R).parts}
hashes=json.loads((R/'FILE_HASHES.json').read_text(encoding='utf-8'))['files']
bad=[n for n,h in hashes.items() if n not in files or sha(files[n])!=h]
check('file_SHA256',not bad and set(hashes)==set(files)-{'FILE_HASHES.json'},{'hashed_files':len(hashes),'missing_or_mismatch':bad})
manifest=rows('public_release_manifest.csv')
check('manifest_scope',set(x['file'] for x in manifest)==set(files)-{'FILE_HASHES.json','public_release_manifest.csv'} and all(x['file'] in files and sha(files[x['file']])==x['SHA256'] and x['license_scope'] and x['release_condition'] for x in manifest),{'payload_rows':len(manifest),'recursive_hash_exclusions':['FILE_HASHES.json','public_release_manifest.csv']})
frozen=json.loads((R/'provenance/frozen_assets.json').read_text(encoding='utf-8'))['files']
check('frozen_scientific_source_bytes',all(x['file'] in files and sha(files[x['file']])==x['sha256'] for x in frozen),{'unchanged_files':len(frozen)})
ledger=rows('results/training_ledger_300.csv');old=rows('results/training_ledger_228.csv');traffic=rows('results/task031/task031_training_ledger.csv')
ids=[x['fit_id'] for x in ledger];oi={x['fit_id'] for x in old};ni={'task031-'+x['fit_id'] for x in traffic}
indexed={x['fit_id']:x for x in ledger};field_mismatches=[]
for source,prefix in [(old,''),(traffic,'task031-')]:
 for x in source:
  target=indexed.get(prefix+x['fit_id'],{})
  if any(target.get(k)!=v for k,v in x.items() if k!='fit_id'):field_mismatches.append(prefix+x['fit_id'])
check('unique_300_training_IDs',len(ledger)==300 and len(set(ids))==300 and all(ids) and len(old)==228 and len(traffic)==72 and not oi&ni and oi|ni==set(ids) and not field_mismatches,{'all':len(ledger),'unique':len(set(ids)),'historical':len(old),'Traffic':len(traffic),'Traffic_integrated_ID_prefix':'task031-','original_field_mismatches':field_mismatches})
syntax=[];py=[]
for n,p in files.items():
 if p.suffix=='.py':
  py.append(n)
  try:ast.parse(p.read_text(encoding='utf-8-sig'),filename=n)
  except (SyntaxError,UnicodeError) as e:syntax.append({'file':n,'error':str(e)})
check('Python_static_syntax',not syntax,{'files':len(py),'errors':syntax,'experimental_modules_imported':0})
suffixes={'.npy','.npz','.pt','.pth','.ckpt','.pkl','.pickle','.parquet','.h5','.hdf5','.gz','.zip','.html','.htm','.docx','.pem','.key'}
badfiles=[n for n,p in files.items() if p.suffix.lower() in suffixes or p.name.lower() in {'traffic.txt','etth1.csv','ettm2.csv','weather.csv'} or any(s.lower() in {'checkpoints','datasets','.cache','__pycache__'} for s in p.relative_to(R).parts)]
check('raw_data_weights_private_payload_exclusion',not badfiles,{'prohibited_payloads':badfiles})
patterns={
 'Windows_private_user_path':r'(?i)[a-z]:[\\/]+Users[\\/]+[^\s"<>]+',
 'POSIX_private_home':r'/(?:home|Users)/[A-Za-z0-9_.-]+/',
 'personal_mobile_number':r'(?<![\w.])1[3-9][0-9]{9}(?![\w.])',
 'absolute_drive_path':r'(?i)\b[a-z]:[\\/]',
 'OpenAI_style_key':r'\bsk-[A-Za-z0-9_-]{20,}\b',
 'private_key':r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
 'GitHub_token':r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b',
 'AWS_access_key':r'\bAKIA[0-9A-Z]{16}\b',
 'assigned_secret':r'''(?i)(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*["'][A-Za-z0-9_+/=-]{16,}["']'''}
findings=[];emails=set();scanned=0
for n,p in files.items():
 if p.suffix.lower()=='.pdf':continue
 try:s=p.read_text(encoding='utf-8-sig')
 except UnicodeError:continue
 scanned+=1
 # This source defines detection strings; those definitions are not secrets.
 if n!='scripts/verify_archive.py':
  for label,pat in patterns.items():
   if re.search(pat,s):findings.append({'file':n,'pattern':label})
 for e in re.findall(r'[A-Za-z0-9_.+%-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}',s):emails.add(e)
check('private_path_secret_scan',not findings,{'text_files_scanned':scanned,'findings':findings,'email_strings_for_attribution_review':sorted(emails),'limits':'Pattern screening is not legal/privacy certainty; public upstream attribution may include original author contacts.'})
readme=(R/'README.md').read_text(encoding='utf-8');broken=[]
for link in re.findall(r'\]\(([^)]+)\)',readme):
 if '://' not in link and not link.startswith('#') and not (R/link.split('#')[0]).exists():broken.append(link)
check('README_local_links',not broken,{'broken':broken})
status=json.loads((R/'RELEASE_STATUS.json').read_text(encoding='utf-8'))
check('release_metadata',status['status']=='PUBLIC_RESEARCH_ARCHIVE' and status['version']=='v1.0.0' and status['repository_URL']=='https://github.com/DavidWANG001-cn/missingness-reversible-normalization' and status['repository_visibility']=='public' and status['repository_public'] is True and status['archive_DOI']=='10.5281/zenodo.24969288' and status['manuscript_status']=='unpublished' and status['end_to_end_reproduction_demonstrated'] is False, status)
required={'LICENSE.md','THIRD_PARTY_NOTICES.md','LICENSES/MIT.txt','LICENSES/CC-BY-4.0.txt','LICENSES/Apache-2.0_DLinear.txt','LICENSES/Apache-2.0_PatchTST.txt','LICENSES/MIT_CoIFNet.txt','LICENSES/MIT_RevIN_ETRI.txt'}
notice=(R/'THIRD_PARTY_NOTICES.md').read_text(encoding='utf-8')
check('licenses_notices',required<=set(files) and all(s in notice for s in ['114c964945cbd1a1b1791ca403d08f827e3c9fe4','7f402f185cc2435b5e66aed13a3b560ed142e023','ETRI','Apache-2.0']),{'required_present':sorted(required&set(files)),'first_party_grants':'MIT / CC-BY-4.0 applied within author-confirmed rights'})
snap=json.loads((R/'configs/third_party_model_snapshots.json').read_text(encoding='utf-8'))
verified=[];absent=[];mismatch=[]
for x in snap:
 n='src/legacy_project/'+x['file'].replace('\\','/')
 if n not in files:absent.append(n)
 elif sha(files[n])!=x['sha256']:mismatch.append(n)
 else:verified.append(n)
check('vendor_snapshot_hashes',not mismatch,{'verified_included':verified,'historical_records_not_bundled':absent,'mismatch':mismatch})
coif=json.loads((R/'src/legacy_project/experiments/task026/competitors/source_manifest.json').read_text(encoding='utf-8'))
base='src/legacy_project/experiments/task026/competitors/vendor/'
coif_bad=[x['name'] for x in coif['files'] if base+x['name'] not in files or sha(files[base+x['name']])!=x['SHA256']]
check('CoIFNet_fixed_commit_files',coif['commit']=='114c964945cbd1a1b1791ca403d08f827e3c9fe4' and not coif_bad,{'files':len(coif['files']),'mismatch':coif_bad,'commit':coif['commit']})
license_pairs={'LICENSES/Apache-2.0_DLinear.txt':base.replace('task026/competitors/vendor/','task005/vendor/dlinear/')+'LICENSE','LICENSES/Apache-2.0_PatchTST.txt':base.replace('task026/competitors/vendor/','task005/vendor/patchtst/')+'LICENSE','LICENSES/MIT_CoIFNet.txt':base+'LICENSE','LICENSES/MIT_RevIN_ETRI.txt':'LICENSES/RevIN_MIT_License.txt','LICENSES/ETT_CC-BY-ND-4.0_reference.txt':'LICENSES/ETT_CC_BY_ND_4_0.txt'}
check('original_license_bytes',all(sha(R/a)==sha(R/b) for a,b in license_pairs.items()),{'unchanged_notice_copies':len(license_pairs)})

active_docs=['README.md','LICENSE.md','RELEASE_STATUS.md','RELEASE_STATUS.json','REPRODUCIBILITY.md','V19_REPRODUCIBILITY.md','CITATION.cff','zenodo_metadata.json','THIRD_PARTY_NOTICES.md','LICENSES/MIT.txt','LICENSES/CC-BY-4.0.txt']
stale=[]
for n in active_docs:
 text=(R/n).read_text(encoding='utf-8')
 if any(s in text for s in ['DO NOT PUBLISH','PROPOSED, NOT APPLIED','1.0.0-candidate','DRAFT APPLICATION','NOT AN EFFECTIVE FIRST-PARTY LICENSE GRANT']):stale.append(n)
check('active_final_metadata',not stale and not any('CANDIDATE' in n for n in files if n.startswith('LICENSES/')),{'stale_candidate_statements':stale,'version':'v1.0.0'})
excluded=['src/legacy_project/experiments/task013/cosa_core.py','results/manuscript_v19_0_neurocomputing.tex','scripts/build_v19_candidate.py','configs/task031/sources/lstnet_README.md']
check('continued_exclusions',all(n not in files for n in excluded),{'excluded_named_files':excluded,'photo_conflict_statement_submission_payloads':'not included'})
check('applied_first_party_license_texts','Copyright (c) 2026 Dawei Wang' in (R/'LICENSES/MIT.txt').read_text(encoding='utf-8') and 'Permission is hereby granted' in (R/'LICENSES/MIT.txt').read_text(encoding='utf-8') and 'are licensed under Creative Commons Attribution 4.0 International' in (R/'LICENSES/CC-BY-4.0.txt').read_text(encoding='utf-8'),{'MIT':'LICENSES/MIT.txt','CC-BY-4.0':'LICENSES/CC-BY-4.0.txt','scope':'author-confirmed material only'})


disclosure=(R/'README.md').read_text(encoding='utf-8')
ai_terms=['ChatGPT','OpenAI Codex','research planning','mathematical derivation','code development','data analysis','visualization','manuscript preparation']
check('AI_scope_disclosed',all(x in disclosure for x in ai_terms),{'tools':['ChatGPT','OpenAI Codex'],'scope_terms_present':all(x in disclosure for x in ai_terms),'completed_author_review_claimed':False})
public_docs=['README.md','RELEASE_STATUS.md','RELEASE_STATUS.json','LICENSE.md','REPRODUCIBILITY.md','CITATION.cff','zenodo_metadata.json']
internal_terms=[]
for n in public_docs:
 if re.search(r'(?i)\boral\b|\bconsultation\b|\binstitutional_context\b',(R/n).read_text(encoding='utf-8')):internal_terms.append(n)
check('public_documentation_scope',not internal_terms,{'administrative_process_matches':internal_terms})

report={'overall':'PASS_STATIC_FINAL_LOCAL_RELEASE' if not failures else 'FAIL','checks':checks,'failures':failures,'no_training_inference_or_test_scoring':True}
print(json.dumps(report,ensure_ascii=False,indent=2));sys.exit(bool(failures))
