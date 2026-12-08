from pathlib import Path
import json,hashlib,datetime,time,urllib.request,gzip,numpy as np
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task031';D=R/'data';D.mkdir(exist_ok=True)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
assert 'Gate 1决定：通过本地研究使用' in (O/'task031_data_rights_audit.md').read_text(encoding='utf8')
if not (R/'gate1_rights_pass.json').exists():save(R/'gate1_rights_pass.json',{'UTC':stamp(),'decision':'PASS_LIMITED_LOCAL_RESEARCH','audit_SHA256':sha(O/'task031_data_rights_audit.md'),'raw_or_derived_public_redistribution_authorized':False,'dataset_values_downloaded_before_decision':False})
f=D/'traffic.txt.gz';url='https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/7f402f185cc2435b5e66aed13a3b560ed142e023/traffic/traffic.txt.gz'
t=time.perf_counter()
if not f.exists():
 with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SCI-TimeSeries-research'}),timeout=90) as q,f.open('xb') as w:
  while b:=q.read(2**20):w.write(b)
assert f.stat().st_size==29310512
git=hashlib.sha1(b'blob '+str(f.stat().st_size).encode()+b'\0'+f.read_bytes()).hexdigest();assert git=='63ddb74bf7602568f36056a0b1a47aa407f0a6fe'
# Numeric conversion is inside this fixed-size prefix loop only. The separate
# remainder loop cannot call NumPy parsing or append to any numerical array.
rows=0;field_counts=set();test_lines=0;raw=np.empty((14035,862),dtype=np.float64)
with gzip.open(f,'rb') as s,(D/'test_SEALED.txt').open('wb') as test:
 for i in range(14035):
  line=next(s);fields=line.rstrip(b'\r\n').split(b',');field_counts.add(len(fields));assert len(fields)==862
  raw[i,:]=[float(value) for value in fields];rows+=1
 for line in s:
  field_counts.add(line.count(b',')+1);rows+=1
  test.write(line);test_lines+=1
assert rows==17544 and field_counts=={862} and test_lines==3509,(rows,field_counts)
assert raw.shape==(14035,862)
tr=raw[:12280];finite=np.isfinite(tr);bad=bool((~finite).any());sd=tr.std(0);constant=np.flatnonzero(sd==0).tolist()
save(R/'data_access_manifest.json',{'UTC':stamp(),'url':url,'bytes':f.stat().st_size,'SHA256':sha(f),'git_blob_SHA1':git,'shape_metadata':[rows,862],'numerical_rows_parsed':14035,'test_rows_sealed':test_lines,'test_values_numerically_parsed':False,'train_finite':not bad,'train_nonfinite_count':int((~finite).sum()),'train_zero_values':int((tr==0).sum()),'zeros_are_observed':True,'constant_train_channels':constant,'timestamp_column':False,'time_axis':'Publisher-declared hourly row sequence, independent timestamp audit unavailable; no reindex or resampling','wall_s':time.perf_counter()-t})
assert not bad and not constant,'STOP data-quality rule requires pretest protocol revision; no silent changes'
assert np.isfinite(raw).all(),'STOP nonfinite validation values; need explicit masks'
mu=tr.mean(0);z=((raw-mu)/sd).astype(np.float32);np.save(D/'train_validation_scaled.npy',z);np.savez(D/'train_stats.npz',raw_mean=mu,raw_std=sd,train_mu=z[:12280].mean(0,dtype=np.float64),train_second=np.mean(z[:12280].astype(np.float64)**2,0))
print('DATA_META_AND_PREFIX_VERIFIED',rows,raw.shape,'train finite; constants',len(constant),'test SEALED',flush=True)
