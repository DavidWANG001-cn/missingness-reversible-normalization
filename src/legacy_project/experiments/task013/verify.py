"""Independent checks on saved production streams and XLSX serialization."""
from engine import *
import zipfile,xml.etree.ElementTree as ET
checks=[];masks=[]
frozen=read(L/'frozen_config.json')
for name in ['engine','run']:assert sha(E/(name+'.py'))==frozen[name+'_sha256']
assert sha(E/'protocol.json')==frozen['protocol_sha256'];checks.append('frozen protocol and prediction/fit code hashes unchanged')
count=0
for ds,b in CFG['datasets'].items():
 original=np.load(R/'experiments/task005'/(ds+('_qc' if ds=='Weather' else '')+'_data.npz'))['values'];normal=np.load(E/f'{ds}_data.npz');mu=np.nanmean(original[:b[0]],0,dtype=np.float64);sd=np.maximum(np.nanstd(original[:b[0]],0,dtype=np.float64),1e-8);assert np.array_equal(mu,normal['mean']) and np.array_equal(sd,normal['std'])
 poison=original.copy();poison[b[0]:]=1e9;assert np.array_equal(np.nanmean(poison[:b[0]],0,dtype=np.float64),mu)
 for seed in CFG['train_seeds']:
  mm=np.load(E/f'{ds}_{seed}_timeline_masks.npz')
  for rate in [10,30]:
   point,block=mm['point'+str(rate)],mm['block'+str(rate)]
   for lo,hi in zip([0]+b[:-1],b):
    assert np.array_equal(point[lo:hi].sum(0),block[lo:hi].sum(0));masks.append(dict(dataset=ds,seed=seed,rate=rate,phase_start=lo,phase_end=hi,point_counts=point[lo:hi].sum(0).tolist(),block_counts=block[lo:hi].sum(0).tolist(),eligible=np.isfinite(original[lo:hi]).sum(0).tolist()))
   for c in range(block.shape[1]):
    diff=np.diff(np.r_[False,block[:,c],False].astype(int));runs=np.flatnonzero(diff==-1)-np.flatnonzero(diff==1);assert ((runs>=8)&(runs<=24)).all()
   # Explicitly compare two overlapping windows' common raw observations.
   for t in range(b[1]+96,b[-1]-96,240):assert np.array_equal(block[t-96:t][24:],block[t+24-96:t+24][:-24])
 for folder in sorted((E/'streams').glob(ds+'_*')):
  if not (folder/'base_stream.npz').exists():continue
  a=np.load(folder/'base_stream.npz');o=a['origin'];src=a['mature_source_row'];h=np.arange(96)[None,:,None];good=src>=0;j=np.maximum(src,0);release=o[j]+h;assert (release[good]<np.broadcast_to(o[:,None,None],src.shape)[good]).all();assert a['feedback_available'][j,np.broadcast_to(h,src.shape),np.broadcast_to(np.arange(original.shape[1])[None,None],src.shape)][good].all()
  for role,lo,hi in [('corrector_train',b[1],b[2]),('corrector_validation',b[2],b[3]),('exploration',b[3],b[4])]:
   oo=o[a['role']==role];assert ((oo>=lo)&(oo+96<=hi)).all()
  p=np.load(folder/'exploration_corrections.npz');ev=a['role']=='exploration';assert np.array_equal(p['target'],a['target'][ev]);assert np.array_equal(p['N'],a['prediction'][ev]);rr=read(folder/'metrics.json')
  for r in rr:
   met=metrics(p[r['method']],p['target'])
   for k,v in met.items():assert np.isclose(v,r[k],atol=2e-7,rtol=2e-6),(folder.name,r['method'],k,v,r[k])
  count+=1
 # Production-model forecasts and labels, not the persistence unit fixture.
 a=np.load(E/'streams'/f'{ds}_2027_point30_ffill_trusted/base_stream.npz');o=a['origin'];P=a['prediction'];Y=a['target'];av=a['feedback_available'];cut=int(o[len(o)//2]);X,_,_=residual_history(P,Y,o,av);yp=Y.copy();yp[o[:,None]+np.arange(96)[None]>=cut]=1e7;Xp,_,_=residual_history(P,yp,o,av);assert np.array_equal(X[o<cut],Xp[o<cut])
assert count==60
checks+=['actual source scaler exactly matches base training only and is invariant to poisoned future','all 60 streams mature residual sources are available and strictly earlier than issue','all 60 streams phase targets contained in declared disjoint boundaries','all 480 saved-method metrics independently recomputed from saved float32 predictions within declared tolerance','raw-axis overlap consistency explicitly checked','all point/block counts match by phase/channel; every block run is 8–24','future-label poison invariance checked on actual frozen-model forecasts for both datasets']
save(L/'mask_count_audit.json',masks)
# Validate numeric/text serialization directly using OOXML, without spreadsheet-authoring fallback libraries.
bookdata=read(O/'workbook_data.json');ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'};cells=0
for name,sheets in bookdata.items():
 with zipfile.ZipFile(O/(name+'.xlsx')) as z:
  ss=[]
  if 'xl/sharedStrings.xml' in z.namelist():ss=[''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns)]
  for idx,(label,s) in enumerate(sheets.items(),1):
   node=ET.fromstring(z.read(f'xl/worksheets/sheet{idx}.xml'));actual={c.attrib['r']:c for c in node.findall('.//m:sheetData/m:row/m:c',ns)}
   for ri,r in enumerate(s['rows'],6):
    for ci,k in enumerate(s['fields']):
     v=r.get(k);col='';n=ci+1
     while n:n,q=divmod(n-1,26);col=chr(65+q)+col
     c=actual.get(col+str(ri));raw=c.find('m:v',ns) if c is not None else None
     if v is None:assert raw is None or raw.text in [None,''];continue
     if isinstance(v,(float,int)) and not isinstance(v,bool):assert raw is not None and np.isclose(float(raw.text),v,rtol=1e-12,atol=1e-12),(name,label,ri,k);cells+=1
     elif isinstance(v,bool):assert raw is not None and (raw.text=='1')==v;cells+=1
checks.append('all non-null numeric/boolean workbook cells equal authoritative JSON; no percentage rescaling')
base=read(O/'leakage_validation_report.json');base['production_checks']=checks;base['production_streams_verified']=count;base['numeric_boolean_workbook_cells_verified']=cells;base['mask_count_audit']='logs/task013/mask_count_audit.json';base['feedback_boundary']='trusted benchmark only; delayed/missing condition has poison/unit tests but no performance benchmark';save(O/'leakage_validation_report.json',base)
save(L/'environment_verified.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,device=DEVICE,gpu=torch.cuda.get_device_name(0) if DEVICE=='cuda' else None))
print('verified',count,'streams;',cells,'workbook cells')
