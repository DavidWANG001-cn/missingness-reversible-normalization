import pathlib,os,json,hashlib,sys
R=pathlib.Path(__file__).resolve().parents[2];L=R/'logs/task013'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
if 'verify' in sys.argv:
 a=json.loads((L/'readonly_baseline.json').read_text());bad=[n for n,s in a.items() if not (R/n).is_file() or sha(R/n)!=s];out=dict(files=len(a),passed=not bad,changed_or_missing=bad);(L/'readonly_verification.json').write_text(json.dumps(out,indent=2));print(out)
else:
 a={}
 for base,dirs,files in os.walk(R):
  dirs[:]=[d for d in dirs if d not in ['task013','node_modules']]
  for f in files:
   p=pathlib.Path(base)/f;a[str(p.relative_to(R))]=sha(p)
 (L/'readonly_baseline.json').write_text(json.dumps(a),encoding='utf-8');print('baseline',len(a),flush=True)

