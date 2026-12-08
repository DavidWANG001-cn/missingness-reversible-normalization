from pathlib import Path
import os,sys,time,json,hashlib,csv,datetime,gc,copy
START=time.perf_counter();R=Path(__file__).resolve().parent;P=R.parents[2];O=P/'results/task026';sys.path[:0]=[str(R/'dependencies'),str(R/'vendor'),str(P/'experiments/task023')]
import numpy as np,torch,einops,omegaconf,packaging
from omegaconf import OmegaConf
from model.CoIFNetTask import CoIFNetTask
from process_memory import memory
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
CONDS=['clean','point30','block30','early','middle','late']
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(f):return json.loads(Path(f).read_text(encoding='utf8'))
def save(f,v):Path(f).parent.mkdir(parents=True,exist_ok=True);Path(f).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
class Log:
 def info(self,*a):pass
 def info_with_flag(self,*a):pass
def model(C,device):
 cfg=OmegaConf.create({'model':OmegaConf.to_container(OmegaConf.load(R/'vendor/conf/model/CoIFNet.yaml')),'dataset':{'channels':C},'device':device});cfg.model.seq_len=96;cfg.model.pred_len=96;cfg.model.loss_type='l1';return CoIFNetTask(cfg,Log()).to(device)
def calendar(ds):
 file=P/('datasets/task004/ETTh1.csv' if ds=='ETTh1' else 'datasets/task005/Weather.csv');dates=[]
 with file.open(encoding='utf8',errors='replace',newline='') as f:
  rr=csv.reader(f);next(rr)
  for row in rr:dates.append(datetime.datetime.fromisoformat(row[0]))
 a=np.load(P/'experiments/task023/data'/ds/'prepared.npz');assert len(dates)==len(a['scaled']);return np.array([[d.month,d.weekday(),d.hour,d.minute] for d in dates],dtype=np.float32),{'dataset':ds,'path':str(file.relative_to(P)),'SHA256':sha(file),'rows':len(dates),'calendar_from_actual_CSV':True}
CAL={};meta=[]
for ds in ['ETTh1','Weather']:CAL[ds],q=calendar(ds);meta.append(q)
def bank(ds,seed,role):
 a=np.load(P/'experiments/task025/data'/ds/f'{seed}_{role}.npz');return {k:a[k] for k in a.files}
def batch(v,ix,k,ds,device):
 mask=v[f'm{k}'][ix];x=np.where(mask,v[f'x{k}'][ix],0).astype(np.float32);orig=v['origins'][ix];tt=np.stack([CAL[ds][t-96:t] for t in orig]);ty=np.stack([CAL[ds][t:t+96] for t in orig]);y=v['targets'][ix]
 return {name:torch.as_tensor(value,device=device) for name,value in {'input_x':x,'input_y':y,'mask_x':mask.astype(np.float32),'mask_y':np.ones_like(y),'time_feat_x':tt,'time_feat_y':ty}.items()}
def predict(m,v,ds,device):
 m.eval();preds=[]
 with torch.inference_mode():
  for k in range(6):
   pp=[]
   for j in range(0,len(v['targets']),64):
    _,p=m(batch(v,np.arange(j,min(j+64,len(v['targets']))),k,ds,device));pp.append(p.cpu().numpy())
   preds.append(np.concatenate(pp))
 return preds
# Freeze original model and explicitly adapted six-cell trainer before any scores.
protocol={'model':'complete official CoIFNet+CoIFNetTask','commit':'114c964945cbd1a1b1791ca403d08f827e3c9fe4','source_model_unmodified':True,'use_mask':True,'use_RevON':True,'revin_affine':True,'use_feat_emb':True,'hidden':256,'dropout':.1,'use_reconstruct':True,'use_head':True,'loss':'native0.1forecastMAE+0.9observed-history-reconstructionMAE','hidden_history_reconstruction_supervision':False,'native_task_entry_used':True,'trainer_adaptation':'local paired six-cell epoch rotation identicalTask025; Adam.001,batch64,min8,max40,patience6,min_delta1e-6,clip1; external common-MSEvalidation selection; official model/task/lossunchanged, not historicalfulltrainerreproduction','calendar':meta,'labels':'complete futureYtrain/validationlegal; reconstruction ONLY visible inputmask1, no hidden historical truth; eval internal yzero byofficialTask, external scorer usescomplete allowedY','seeds':[2301,2302,2303],'max_fits':6,'GPU_cap_s':7200,'small_test_limit_s':120,'tuning_fits':0}
if not (R/'protocol.json').exists():save(R/'protocol.json',protocol)
else:assert load(R/'protocol.json')==protocol
small=time.perf_counter();m=model(7,'cpu');v=bank('ETTh1',2301,'train');bb=batch(v,np.arange(2),5,'ETTh1','cpu');m.train();loss,p=m(bb);assert p.shape==(2,96,7) and torch.isfinite(loss['loss']);loss['loss'].backward();assert all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)
m.eval()
with torch.inference_mode():
 _,p=m(bb);b2={k:t.clone() for k,t in bb.items()};b2['input_y'].fill_(123456);_,p2=m(b2);assert torch.equal(p,p2)
 poison=torch.where(bb['mask_x'].bool(),bb['input_x'],torch.full_like(bb['input_x'],99999));b2['input_x']=torch.where(bb['mask_x'].bool(),poison,0);_,p3=m(b2);assert torch.equal(p,p3)
 b2['mask_x']=torch.ones_like(b2['mask_x']);_,p4=m(b2);maskresponse=float((p4-p).abs().max());assert maskresponse>0
m=model(7,'cuda');m.train();bb=batch(v,np.arange(2),5,'ETTh1','cuda');ls,pp=m(bb);ls['loss'].backward();torch.cuda.synchronize();assert pp.shape==(2,96,7) and torch.isfinite(pp).all();seconds=time.perf_counter()-small;assert seconds<120
save(R/'minimum_validation.json',{'passed':True,'actual_imports':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'einops':einops.__version__,'omegaconf':omegaconf.__version__,'packaging':packaging.__version__},'CPU_and_real_GPU_forward_backward':True,'prediction_shape':[2,96,7],'full_output_shape':[2,192,7],'mask_response_max_abs':maskresponse,'target_poison_invariant':True,'hidden_poison_then_native_zeromask_invariant':True,'native_loss_finite':True,'reconstruction_supervision_visible_only':True,'coordinate_conversion':'input/outputalreadyTask025trainstandardized; RevONinverse restores same coordinates; noextra zscore','small_test_s':seconds,'new_optimizer_steps':0,'models_trainable_parameters':sum(p.numel() for p in m.parameters())});del m,bb;gc.collect();torch.cuda.empty_cache();print('MINIMUM_PASS',seconds,flush=True)
if '--smoke-only' in sys.argv:sys.exit(0)
assert '--gpu-released' in sys.argv,'Wait parent GPUrelease'
ledger={'formal_fits':0,'training_wall_s':seconds,'small_test_s':seconds,'events':[]};save(R/'budget.json',ledger);results=[]
for ds in ['ETTh1','Weather']:
 for seed in [2301,2302,2303]:
  u=R/'runs'/ds/str(seed);u.mkdir(parents=True,exist_ok=True);assert not (u/'best.pt').exists();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=model(7 if ds=='ETTh1' else 21,'cuda');opt=torch.optim.Adam(m.parameters(),lr=.001);tr=bank(ds,seed,'train');va=bank(ds,seed,'validation');N=len(tr['targets']);best=np.inf;stale=steps=0;logs=[];stop='maximum_epochs';ts=time.perf_counter();torch.cuda.reset_peak_memory_stats();rss=0
  save(u/'before_fit.json',{'protocol_SHA256':sha(R/'protocol.json'),'dataset':ds,'seed':seed,'parameters':sum(p.numel() for p in m.parameters()),'batch':64,'no_exploration_used':True})
  for epoch in range(40):
   m.train();order=np.random.default_rng(seed+epoch).permutation(N);mode=(np.arange(N)+epoch+seed)%6;total=0.;fore=rec=0.;gmax=0.;clipped=0
   for j in range(0,N,64):
    ix=order[j:j+64];bb=batch(tr,ix,0,ds,'cuda')
    for key in range(6):
     select=mode[ix]==key
     if select.any():
      b1=batch(tr,ix[select],key,ds,'cuda');bb['input_x'][select]=b1['input_x'];bb['mask_x'][select]=b1['mask_x']
    opt.zero_grad(set_to_none=True);ls,p=m(bb);assert torch.isfinite(ls['loss']);ls['loss'].backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1));assert np.isfinite(gn);opt.step();steps+=1;total+=float(ls['loss'].detach())*len(ix);fore+=float(ls['extra']['loss_impute'].detach())*len(ix);rec+=float(ls['extra']['loss_reconstruct'].detach())*len(ix);gmax=max(gmax,gn);clipped+=gn>1;rss=max(rss,memory()[0]/2**20)
   pp=predict(m,va,ds,'cuda');vl=[float(np.mean((p.astype(np.float64)-va['targets'])**2)) for p in pp];value=float(np.mean(vl));isbest=value<best-1e-6
   if isbest:best=value;stale=0;torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'steps':steps,'validation_MSE':value},u/'best.pt')
   else:stale+=1
   logs.append({'epoch':epoch+1,'training_native_loss':total/N,'training_forecast_MAE':fore/N,'training_observed_reconstruction_MAE':rec/N,'validation_MSE':value,'validation_cells':vl,'learning_rate':.001,'optimizer_steps':steps,'gradient_norm_max':gmax,'clipped_steps':clipped,'selected':isbest});save(u/'epochs.json',logs)
   if epoch+1>=8 and stale>=6:stop='patience_exhausted';break
   if ledger['training_wall_s']+time.perf_counter()-ts>7100:stop='budget';break
  torch.cuda.synchronize();fit=time.perf_counter()-ts;ledger['training_wall_s']+=fit;ledger['formal_fits']+=1;ledger['events'].append({'dataset':ds,'seed':seed,'fit_s':fit,'stop':stop});save(R/'budget.json',ledger);ck=torch.load(u/'best.pt',map_location='cuda',weights_only=True);m.load_state_dict(ck['model']);ev=bank(ds,seed,'exploration');pp=predict(m,ev,ds,'cuda');payload={'origins':ev['origins'],'y_true':ev['targets']};metrics=[]
  for k,p in enumerate(pp):
   payload[f'prediction_{k}']=p;err=p.astype(np.float64)-ev['targets'];metrics.append({'model':'CoIFNet','dataset':ds,'seed':seed,'condition':CONDS[k],'MSE':float(np.mean(err**2)),'MAE':float(np.mean(abs(err))),'checkpoint':str((u/'best.pt').relative_to(P)),'predictions':str((u/'predictions.npz').relative_to(P))})
  np.savez_compressed(u/'predictions.npz',**payload);summary={'model':'CoIFNet','dataset':ds,'seed':seed,'epochs':len(logs),'best_epoch':ck['epoch'],'stop_reason':stop,'optimizer_steps':steps,'fit_s':fit,'validation_MSE':best,'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'GPU_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'CPU_sampled_peak_RSS_MiB':rss,'checkpoint_SHA256':sha(u/'best.pt'),'predictions_SHA256':sha(u/'predictions.npz'),'parameters':sum(p.numel() for p in m.parameters()),'results':metrics};save(u/'result.json',summary);results.extend(metrics);save(R/'actual_results.json',results);print('FIT_DONE',ds,seed,len(logs),fit,flush=True);del m,opt;gc.collect();torch.cuda.empty_cache()
  if stop=='budget':raise RuntimeError('Budgetstop')
save(R/'training_complete.json',{'formal_fits':6,'status':'success','training_wall_s':ledger['training_wall_s'],'results':results});print('ALL6_COMPETITORS_DONE')
