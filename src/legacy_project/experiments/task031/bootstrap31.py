from pathlib import Path
import json,hashlib,datetime,shutil,urllib.request,time
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task031';O.mkdir(parents=True,exist_ok=True);(R/'sources').mkdir(exist_ok=True)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
if not (R/'task_start.json').exists():save(R/'task_start.json',{'UTC':stamp(),'monotonic':time.monotonic(),'author_request':'Task031 conditional Plan B, 72 DLinear fits only','max_elapsed_hours':72,'rights_gate_max_hours':24})
if not (R/'history_before.json').exists():
 old=json.loads((P/'results/submission_001/internal/history_before.json').read_text(encoding='utf8'))
 for root in ['results/task030_r','results/task030_r_final_check','results/submission_001','results/task031_pre']:
  for p in (P/root).rglob('*'):
   if p.is_file():old[p.relative_to(P).as_posix()]=sha(p)
 save(R/'history_before.json',old)
for name,url in [('pems_current.html','https://pems.dot.ca.gov/'),('caltrans_conditions.html','https://dot.ca.gov/conditions-of-use'),('monash_traffic_record.html','https://zenodo.org/records/4656132'),('cc_by4_legalcode.html','https://creativecommons.org/licenses/by/4.0/legalcode.en')]:
 t=time.perf_counter()
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SCI-TimeSeries-research-source-audit'}),timeout=40) as q:b=q.read();final=q.url
  f=R/'sources'/name;f.write_bytes(b);record={'url':url,'resolved_url':final,'UTC':stamp(),'bytes':len(b),'sha256':sha(f),'wall_s':time.perf_counter()-t,'success':True}
 except Exception as e:record={'url':url,'UTC':stamp(),'error':str(e),'success':False}
 save(R/'sources'/(name+'.json'),record);print(name,record.get('bytes'),record.get('error'),flush=True)
