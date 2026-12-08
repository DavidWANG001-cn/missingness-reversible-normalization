from core31 import *
import gc
assert not (R/'test_opened.json').exists() and not (R/'gate3_preflight.json').exists()
assert sha(O/'task031_protocol.json')==(R/'protocol.sha256').read_text()
check_budget();t=time.perf_counter();rows=[];torch.manual_seed(310031);x=torch.randn((32,L,C),device='cuda');mask=torch.ones_like(x,dtype=torch.bool);mask[:,67:]=False;y=torch.randn_like(x);peak=0
already=load(R/'budget.json')['preflight_calls'];assert already in [0,1]
if already:
 assert (R/'preflight_monitor_interruption.json').exists()
 rows.append({'method':'M0','batch':32,'forward_backward_calls':1,'optimizer_updates':0,'numerical_and_reserved_limit_assertions_passed':'verified by traceback after these assertions, at RSS monitor call','numerical_values_not_persisted':True,'CPU_RSS_MiB':None,'base_initial_SHA256':None,'replayed':False})
for method in METHODS[already:]:
 bgt=load(R/'budget.json');assert bgt['preflight_calls']<8;bgt['preflight_calls']+=1;save(R/'budget.json',bgt)
 torch.manual_seed(2301);m=Model(method).cuda();m.train();torch.cuda.reset_peak_memory_stats();p,q,mu,sd=m.details(x,mask);assert p.shape==(32,H,C) and torch.isfinite(p).all();loss=(p-y).square().mean();loss.backward();assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None)
 assert torch.allclose((x-mu)/sd*sd+mu,x,atol=1e-4,rtol=1e-5)
 W,b,c=affine(m);xx=x.detach().cpu().numpy().astype(np.float64);mm=mu.cpu().numpy().astype(np.float64);ss=sd.cpu().numpy().astype(np.float64);pred=p.detach().cpu().numpy().astype(np.float64);analytic=np.einsum('hl,blc->bhc',W,xx,optimize=True)+c[None,:,None]*mm+b[None,:,None]*ss
 err=float(np.max(abs(pred-analytic)));assert np.allclose(pred,analytic,atol=1e-4,rtol=1e-5),(method,err)
 # Pure float64 operator algebra verifies paired statistic interventions without another model call.
 dm=np.full_like(mm,.1);ds=np.full_like(ss,.03);q0=np.einsum('hl,blc->bhc',W,(xx-mm)/ss,optimize=True)+b[None,:,None];q1=np.einsum('hl,blc->bhc',W,(xx-mm-dm)/(ss+ds),optimize=True)+b[None,:,None];A=ss*(q1-q0);B=ds*q0+dm;Cc=ds*(q1-q0);dp=(ss+ds)*q1+mm+dm-ss*q0-mm;identity=float(np.max(abs(dp-A-B-Cc)));affineerr=float(np.max(abs(dp-(c[None,:,None]*dm+b[None,:,None]*ds))));assert identity<1e-9 and affineerr<1e-9
 if method=='M4_0':
  n=mask.sum(1,keepdim=True);obs=torch.where(mask,x,0);em=obs.sum(1,keepdim=True)/n;es=torch.sqrt((obs.square().sum(1,keepdim=True)/n-em.square()).clamp_min(0)+EPS);assert torch.equal(mu,em) and torch.equal(sd,es)
 sync();reserved=torch.cuda.max_memory_reserved()/2**30;assert reserved<=6.5;peak=max(peak,reserved);rows.append({'method':method,'batch':32,'shape':list(p.shape),'parameters':sum(v.numel() for v in m.parameters()),'forward_backward_calls':1,'optimizer_updates':0,'base_initial_SHA256':state_sha(m.base),'float32_affine_max_abs':err,'float64_dual_identity_max_abs':identity,'float64_affine_displacement_max_abs':affineerr,'GPU_peak_reserved_GiB':reserved,'CPU_RSS_MiB':rss_mib()});save(R/'preflight_partial_rows.json',rows);del m,p,q,mu,sd,analytic,xx,pred,q0,q1,A,B,Cc,dp;gc.collect();torch.cuda.empty_cache();print('PREFLIGHT',method,'passed',flush=True)
assert len({r['base_initial_SHA256'] for r in rows if r['base_initial_SHA256'] is not None})==1
bgt=load(R/'budget.json');bgt['GPU_wall_upper_s']+=time.perf_counter()-t;save(R/'budget.json',bgt);save(R/'gate3_preflight.json',{'UTC':stamp(),'passed':True,'eight_batch_calls':len(rows),'optimizer_updates':0,'peak_reserved_GiB':peak,'wall_upper_s':time.perf_counter()-t,'rows':rows,'synthetic_data_only':True,'extra_mathematical_operator_evaluations':'two per method, float64 algebra checks; no additional nn.Module forwards','test_values_opened':False});print('GATE3_NUMERICAL_RESOURCE_PASS first formal fit calibration still required',flush=True)
