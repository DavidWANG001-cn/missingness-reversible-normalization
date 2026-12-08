"""Final read-only scientific-accounting and file audit; no model imports or scoring."""
from pathlib import Path
import json,csv,hashlib,datetime,collections
import numpy as np
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task031';D=R/'data'
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def csvrows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
frozen=load(R/'all_training_and_selection_frozen.json');opened=load(R/'test_opened.json');complete=load(R/'test_complete.json');budget=load(R/'budget.json');ledger=csvrows(O/'task031_training_ledger.csv');matrix=csvrows(O/'task031_experiment_matrix.csv');deploy=csvrows(O/'task031_all_deployable_metrics.csv');mech=csvrows(O/'task031_all_mechanism_metrics.csv');assert len(ledger)==len(matrix)==72;assert len(deploy)==588 and len(mech)==45;assert complete['all_cells']==budget['test_cells']==723
assert budget['fits_started']==budget['fits_completed']==72 and budget['preflight_calls']==8 and budget['preflight_optimizer_updates']==0
assert budget['test_kinds']=={'matched_deploy':378,'frozen_deploy':210,'matched_offline_extra':81,'frozen_offline_extra':54},budget['test_kinds']
assert all(v<=6.5*1024 for v in [float(r['GPU_peak_reserved_MiB']) for r in ledger]) and budget['GPU_wall_upper_s']<=43200
for name,h in frozen['files'].items():assert sha(P/name)==h,name
assert datetime.datetime.fromisoformat(frozen['UTC'])<datetime.datetime.fromisoformat(opened['UTC'])<datetime.datetime.fromisoformat(complete['UTC'])
assert len({r['fit_id'] for r in ledger})==72
for seed in ['2301','2302','2303']:assert len({r['initial_base_SHA256'] for r in ledger if r['seed']==seed})==1
assert sum(r['test_status']=='NOT_EVALUATED_UNSELECTED_KAPPA' for r in matrix)==9
for r in ledger:
 u=R/'runs'/r['deleted_count']/r['seed']/r['method'];assert sha(u/'best.pt')==r['checkpoint_SHA256'];logs=load(u/'epochs.json');best=logs[int(r['best_epoch'])-1];assert abs(sum(best['validation_cells'])/6-float(r['validation_MSE']))<1e-12;assert len(logs)==int(r['epochs'])
test_masks=[]
for p in D.glob('masks_test_*.npy'):
 parts=p.stem.split('_');seed,d=int(parts[2]),int(parts[3]);a=np.load(p,mmap_mode='r');assert a.shape==(143,862,12);assert np.all(np.unpackbits(a,axis=2).sum(2)==96-d);test_masks.append({'path':p.relative_to(P).as_posix(),'seed':seed,'deleted_count':d,'observed_per_window_channel':96-d,'sha256':sha(p)})
assert len(test_masks)==18;save(R/'test_mask_manifest.json',{'files':test_masks,'exact_counts_verified':True,'same_role_seed_rate_file_shared_across_training_rates':True})
assert all(row['within_window_mu_variance'] is None and row['within_window_scale_variance'] is None for row in load(R/'reliability_summary.json')['rows'] if row['condition'] in ['early','middle','late'])
v=load(R/'final_validation.json');assert not v['history_changed_or_missing'] and v['CSV_and_arrays_match']
# Conservative total-time accounting includes the earlier source searches, before
# the first filesystem bootstrap. This is an upper-bound convention, not a fake stopwatch start.
start=datetime.datetime.fromisoformat(load(R/'task_start.json')['UTC']);conservative=start.replace(minute=0,second=0,microsecond=0);now=datetime.datetime.now(datetime.timezone.utc);hours=(now-conservative).total_seconds()/3600;assert hours<72
note=f'\n\n## 最终资源补充核验\n\n测试期采样主存RSS峰值{budget.get("evaluation_CPU_sampled_peak_RSS_MiB",0):.3f}MiB，测试期GPU reserved峰值{budget.get("evaluation_GPU_peak_reserved_MiB",0):.3f}MiB。为把文件任务建立前的资料检索也纳入3日预算，另采用任务UTC开始时刻向下取整至小时的保守起点{conservative.isoformat()}；截至最终核验约{hours:.3f}小时。该起点是预算上界约定，不伪称真实秒表起始时间。CPU统计/文件核查不增加模型训练、推理或评分。\n'
resource=O/'task031_resource_usage.md';text=resource.read_text(encoding='utf8');assert '## 最终资源补充核验' not in text;resource.write_text(text+note,encoding='utf8')
report=O/'task031_execution_report.md';report.write_text(report.read_text(encoding='utf8')+'\n本轮实验代码、自动化执行与报告由Codex辅助完成，研究决策及约束来自作者批准的任务；不声明作者已完成最终人工学术审阅。最终独立账本核验确认378/81/210/54四类cell均按批准上限完成，9个未选正κ检查点未作测试。\n',encoding='utf8')
assessment=O/'task031_scientific_contribution_assessment.md'
assessment.write_text(assessment.read_text(encoding='utf8')+'\n## 实际结果对贡献强度的约束\n\n交通主端点d29/M2末端相对额外损失均值约0.633%，三个seed均为正，但不能写成原H1的2%标准已经在交通通过。匹配M2三率均值依次约0.633%、3.201%、2.156%，呈非单调变化；统计可靠性下降不能直接推出末端预测损害单调增加。\n\n验证选中的全局策略相对M0的平均配对损失依次约+0.558%、+2.600%、+0.138%，整体均值没有显示优于M0的部署收益；同时保留逐seed范围，不能把这三项均值冒称显著劣势。Moment选择均为κ8，Forecast选择96/96/32，目标选择不同也没有自动转为测试优势。\n\n所选M4的末端相对离线参考额外损失约−0.555%、+0.418%、−1.375%，完整历史统计并非在每种模型/率下都产生更小最终损失。冻结/匹配比较也依方法而异，例如高率M1的匹配收益明显，而50% M0的平均配对结果未改善；完整表保留这些边界，不以单格收益主导结论。\n\n因此，本轮最适合支持的是有边界的跨领域机制证据及部署/目标依赖的正负结果，而不是更强通用效应、普遍单调梯度或更优新归一化策略。建议作者审阅时将这些限制和新增证据一起考虑；Task031完成不等于自动批准改稿或投稿。\n',encoding='utf8')
v.update(final_accounting_verified=True,test_mask_files_verified=18,all_72_validation_best_epochs_verified=True,unselected_kappa_fits_not_scored=9,conservative_total_hours=hours,conservative_budget_start_UTC=conservative.isoformat(),evaluation_CPU_sampled_peak_RSS_MiB=budget.get('evaluation_CPU_sampled_peak_RSS_MiB'),evaluation_GPU_peak_reserved_MiB=budget.get('evaluation_GPU_peak_reserved_MiB'),no_additional_model_calls_in_final_QA=True,deliverables={n:sha(O/n) for n in v['deliverables']});save(R/'final_validation.json',v)
manifest={p.relative_to(P).as_posix():sha(p) for p in R.rglob('*') if p.is_file() and p.name not in ['FINAL_SHA256.json']};manifest.update({p.relative_to(P).as_posix():sha(p) for p in O.rglob('*') if p.is_file()});save(R/'FINAL_SHA256.json',manifest)
print(json.dumps({'fits':72,'test_cells':723,'deployable_rows':588,'mechanism_rows':45,'unselected_kappa_not_scored':9,'historical_files_unchanged':v['history_files_unchanged'],'GPU_wall_upper_s':budget['GPU_wall_upper_s'],'conservative_total_hours':hours,'complete':True},indent=2))
