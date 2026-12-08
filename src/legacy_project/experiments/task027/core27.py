from pathlib import Path
import sys,os,json,time,hashlib,csv,datetime
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task027';sys.path.insert(0,str(P/'experiments/task025'))
from core25 import Model,masks,locf,predict,model_statistics,state_sha,sync,CONDS,np,torch
import core as historical_core
sys.path[:0]=[str(P/'experiments/task026/competitors/dependencies'),str(P/'experiments/task026/competitors/vendor')]
from model.CoIFNetTask import CoIFNetTask
from omegaconf import OmegaConf
sys.path.insert(0,str(P/'experiments/task023'));from process_memory import memory
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
def load(f):return json.loads(Path(f).read_text(encoding='utf8'))
def save(f,v):Path(f).parent.mkdir(parents=True,exist_ok=True);Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item() if isinstance(a,np.generic) else str(a)),encoding='utf8')
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as s:
  for b in iter(lambda:s.read(2**20),b''):h.update(b)
 return h.hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
SOURCE=P/'experiments/task013/confirmation_reserved/ETTm2.csv'
def parse_prefix(end):
 vals=[];dates=[]
 with SOURCE.open(encoding='utf8',newline='') as f:
  reader=csv.reader(f);header=next(reader);assert len(header)==8
  for _ in range(end):
   r=next(reader);dates.append(datetime.datetime.fromisoformat(r[0]));vals.append([float(v) for v in r[1:]])
 a=np.array(vals,dtype=np.float64);assert np.isfinite(a).all();assert all((dates[i]-dates[i-1]).total_seconds()==900 for i in range(1,end));return a,np.array([[d.month,d.weekday(),d.hour,d.minute] for d in dates],np.float32),header
def prepare(test=False):
 assert sha(R/'protocol.json')==(R/'protocol.sha256').read_text().strip()
 if test:assert (R/'all_training_and_selection_frozen.json').exists() and not (R/'test_opened.json').exists()
 else:
  q=next(q for q in load(P/'logs/task013/retrieval.json') if q['file'].endswith('ETTm2.csv'));assert sha(SOURCE)==q['sha256'];assert SOURCE.stat().st_size==q['bytes']
  save(O/'independent_dataset_permission_validation.json',{'source':q,'historical_roles':load(P/'experiments/task013/protocol.json')['independent_confirmation'],'license':'CC BY-ND4.0; non-shared local research adaptation; no raw/derived series redistribution','license_source':'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/LICENSE','license_local_SHA256':sha(P/'literature/processed/task013/ett_license.txt'),'passed':True,'protocol_SHA256':sha(R/'protocol.json'),'hash_verified_after_protocol_freeze':True,'test_values_opened':False})
 if test:save(R/'test_opened.json',{'UTC':stamp(),'selection_SHA256':sha(R/'all_training_and_selection_frozen.json'),'test_start':46080,'test_end':57600,'single_unified_phase':True})
 raw,cal,head=parse_prefix(57600 if test else 46080)
 if test:
  a=np.load(R/'prepared.npz');mu=a['raw_train_mean'];sd=a['raw_train_std'];floor=a['scale_floor']
 else:
  mu=raw[:34560].mean(0);sd=raw[:34560].std(0);assert (sd>0).all()
 z=((raw-mu)/sd).astype(np.float32)
 if not test:
  trainorig=np.arange(96,34560-96+1,12);xx=np.stack([z[t-96:t] for t in trainorig]);floor=np.maximum(np.quantile(xx.std(1),.1,axis=0),np.sqrt(1e-5)).astype(np.float32);np.savez_compressed(R/'prepared.npz',scaled_train_validation=z,calendar=cal,raw_train_mean=mu,raw_train_std=sd,scale_floor=floor,train_mu=z[:34560].mean(0,dtype=np.float64),train_second=np.mean(z[:34560].astype(np.float64)**2,axis=0))
 for role,start,end,stride,offset in ([('test',46080,57600,24,20000)] if test else [('train',96,34560,12,0),('validation',34560,46080,24,10000)]):
  origins=np.arange(start,end-96+1,stride);clean=np.stack([z[t-96:t] for t in origins]);times=np.stack([cal[t-96:t] for t in origins])
  for seed in [2301,2302,2303]:
   mm=masks(clean.shape,250000+seed+offset);shared={'origins':origins,'clean':clean,'time_x':times}
   for k,c in enumerate(CONDS):shared[f'x{k}']=locf(clean,mm[c]);shared[f'm{k}']=mm[c];assert np.all(mm[c].sum(1)==(96 if k==0 else 67))
   for H in [96,192]:
    ix=origins+H<=end;o=origins[ix];v={k:a[ix] for k,a in shared.items()};v['targets']=np.stack([z[t:t+H] for t in o]);v['time_y']=np.stack([cal[t:t+H] for t in o]);assert o.min()>=start and np.max(o+H)<=end;f=R/'data'/str(H)/f'{seed}_{role}.npz';f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,**v)
 save(R/('test_data_manifest.json' if test else 'train_validation_manifest.json'),{'UTC':stamp(),'parsed_rows':len(raw),'unused_tail_parsed':False,'roles':['test'] if test else ['train','validation'],'columns':head,'training_stats_only_rows':[0,34560],'floor_train_q10':floor,'private_local_assets':True})
def bank(H,seed,role):
 with np.load(R/'data'/str(H)/f'{seed}_{role}.npz') as a:return {k:a[k] for k in a.files}
class Log:
 def info(self,*a):pass
 def info_with_flag(self,*a):pass
def model(bone,H,method):
 a=np.load(R/'prepared.npz')
 if bone=='CoIFNet':
  cfg=OmegaConf.create({'model':OmegaConf.to_container(OmegaConf.load(P/'experiments/task026/competitors/vendor/conf/model/CoIFNet.yaml')),'dataset':{'channels':7},'device':'cuda'});cfg.model.seq_len=96;cfg.model.pred_len=H;cfg.model.loss_type='l1';return CoIFNetTask(cfg,Log()).cuda()
 historical_core.H=H;m=method.split('_')[0];kap=int(method.split('_')[1]) if '_' in method else 0
 return Model(bone,7,m,a['scale_floor'],a['train_mu'],a['train_second'],kap).cuda()
def nativebatch(v,ix,k):
 mask=v[f'm{k}'][ix];x=np.where(mask,v[f'x{k}'][ix],0)
 return {key:torch.as_tensor(a,device='cuda') for key,a in {'input_x':x,'input_y':v['targets'][ix],'mask_x':mask.astype(np.float32),'mask_y':np.ones_like(v['targets'][ix]),'time_feat_x':v['time_x'][ix],'time_feat_y':v['time_y'][ix]}.items()}
@torch.inference_mode()
def forecast(m,bone,v,k):
 if bone!='CoIFNet':return predict(m,v[f'x{k}'],v[f'm{k}'],'cuda')
 m.eval();out=[]
 for j in range(0,len(v['targets']),64):_,p=m(nativebatch(v,np.arange(j,min(j+64,len(v['targets']))),k));out.append(p.cpu().numpy())
 return np.concatenate(out)
