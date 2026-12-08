from pathlib import Path
import json,csv,hashlib,statistics,datetime,collections,math
import numpy as np
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task031'
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(n,s):(O/n).write_text(s.strip()+'\n',encoding='utf8')
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def export(n,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with (O/n).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def desc(values):return {'mean':statistics.mean(values),'SD':statistics.stdev(values) if len(values)>1 else None,'min':min(values),'max':max(values)}
def fmt(d,nd=4):return f"{d['mean']:.{nd}f} ± {d['SD']:.{nd}f} [{d['min']:.{nd}f}, {d['max']:.{nd}f}]"
assert (R/'test_complete.json').exists();frozen=load(R/'all_training_and_selection_frozen.json')
for name,h in frozen['files'].items():assert sha(P/name)==h,name
rows=load(R/'all_deployable_metrics.json');mech=load(R/'all_mechanism_metrics.json');selections=load(R/'selection_frozen.json')['selection'];reliability=load(R/'reliability_summary.json');budget=load(R/'budget.json');complete=load(R/'test_complete.json');ledger=[load(p) for p in (R/'runs').rglob('result.json')]
assert len(ledger)==72 and len(mech)==45 and complete['all_cells']==len(rows)+3*len(mech)<=723
assert budget['test_cells']==complete['all_cells']
for r in rows:
 u=R/'scores'/str(r['training_deleted_count'])/str(r['seed'])/r['method']/str(r['evaluation_deleted_count'])/r['condition'];a=np.load(u/'losses.npz');assert sha(u/'losses.npz')==r['loss_array_SHA256'];assert abs(a['MSE_perorigin'].mean()-r['MSE'])<1e-12;assert abs(a['MAE_perorigin'].mean()-r['MAE'])<1e-12
export('task031_all_deployable_metrics.csv',rows);export('task031_all_mechanism_metrics.csv',mech)
export('task031_training_ledger.csv',sorted(ledger,key=lambda x:(x['deleted_count'],x['seed'],x['method'])))
matrix=[]
for q in ledger:
 sel=next(s for s in selections if s['deleted_count']==q['deleted_count']);matrix.append({'fit_id':q['fit_id'],'dataset':'LSTNet Traffic','backbone':'DLinear','L':96,'H':96,'deleted_count':q['deleted_count'],'seed':q['seed'],'method':q['method'],'training_status':q['status'],'test_status':'EVALUATED_PRESELECTED' if q['method'] in sel['deployment_checkpoint_methods'] else 'NOT_EVALUATED_UNSELECTED_KAPPA','epochs':q['epochs'],'best_epoch':q['best_epoch'],'checkpoint_SHA256':q['checkpoint_SHA256']})
export('task031_experiment_matrix.csv',matrix)
groups=collections.defaultdict(list)
for r in rows:
 if r['training_deleted_count']==r['evaluation_deleted_count']:groups[(r['training_deleted_count'],r['seed'],r['method'])].append(r)
seed_summaries=[]
for (d,seed,method),rr in groups.items():
 assert len(rr)==6;bb={r['condition']:r for r in groups[(d,seed,'M0')]};relative=[100*(r['MSE']/bb[r['condition']]['MSE']-1) for r in rr];raw=statistics.mean(r['MSE'] for r in rr);base=statistics.mean(r['MSE'] for r in bb.values());clean=next(r for r in rr if r['condition']=='clean');seed_summaries.append({'deleted_count':d,'seed':seed,'method':method,'equal6_MSE':raw,'equal6_MAE':statistics.mean(r['MAE'] for r in rr),'mean_paired_relative_loss_pct':statistics.mean(relative),'ratio_of_equal6_MSE_pct':100*(raw/base-1),'worst_condition_MSE':max(r['MSE'] for r in rr),'worst_condition':max(rr,key=lambda r:r['MSE'])['condition'],'clean_MSE':clean['MSE'],'clean_cost_vs_M0_pct':100*(clean['MSE']/bb['clean']['MSE']-1),'condition_relative_loss_sample_SD_pct':statistics.stdev(relative)})
export('task031_deployable_seed_summary.csv',seed_summaries)
overall=[]
for d,method in sorted({(r['deleted_count'],r['method']) for r in seed_summaries}):
 rr=[r for r in seed_summaries if r['deleted_count']==d and r['method']==method];overall.append({'deleted_count':d,'method':method,**{k:desc([r[k] for r in rr]) for k in ['equal6_MSE','equal6_MAE','mean_paired_relative_loss_pct','ratio_of_equal6_MSE_pct','worst_condition_MSE','clean_cost_vs_M0_pct']}})
save(R/'deployable_summaries.json',{'seed':seed_summaries,'group':overall})
globalrows=[]
for s in selections:
 d=s['deleted_count'];g=next(r for r in overall if r['deleted_count']==d and r['method']==s['global_selected_method']);globalrows.append(g|{'M4_Moment_kappa':s['M4_Moment_kappa'],'M4_Forecast_kappa':s['M4_Forecast_kappa']})
table='| 删除数/比例 | 验证选择方法 | 六条件MSE均值±SD[范围] | 平均配对相对损失% | 平均MSE比值变化% | Clean代价% |\n|---|---|---|---|---|---|\n'
for r in globalrows:table+=f"| {r['deleted_count']}/96 ({100*r['deleted_count']/96:.3f}%) | {r['method']} | {fmt(r['equal6_MSE'],6)} | {fmt(r['mean_paired_relative_loss_pct'])} | {fmt(r['ratio_of_equal6_MSE_pct'])} | {fmt(r['clean_cost_vs_M0_pct'])} |\n"
alltable='| 删除数 | 方法 | 六条件MSE均值±SD[范围] | 相对M0平均配对损失% | 每seed最坏条件MSE摘要 |\n|---|---|---|---|---|\n'
for r in overall:alltable+=f"| {r['deleted_count']} | {r['method']} | {fmt(r['equal6_MSE'],6)} | {fmt(r['mean_paired_relative_loss_pct'])} | {fmt(r['worst_condition_MSE'],6)} |\n"
choices='\n'.join(f"- d={s['deleted_count']}：Moment κ={s['M4_Moment_kappa']}；Forecast κ={s['M4_Forecast_kappa']}；全局方法{s['global_selected_method']}。" for s in selections)
write('task031_deployable_selection_analysis.md',f'''# Task031可部署归一化器选择与实际风险

选择仅使用训练/验证，先于首次测试开放。全部72fit与选择冻结于{frozen['UTC']}；测试开放{load(R/'test_opened.json')['UTC']}。全局方法没有按测试赢家重选。

{choices}

## 事前选择策略的完整三率主终点

{table}

表内均为3个训练seed的均值、样本SD与范围。平均配对相对损失先算同seed/同形态的MSE方法/M0−1再等权六条件；MSE比值列先在同seed等权六条件求平均后相除，再给seed摘要，两列不可混用。负值为较小预测损失，正值为较大损失，零值若为同checkpoint别名则是真实零，不是缺失填0。

## 全部实际部署方法

{alltable}

逐seed六条件MAE、最坏风险、clean及每种缺失形态均在task031_all_deployable_metrics.csv和task031_deployable_seed_summary.csv；这里不只展示选择后的方法。每seed最大条件MSE的均值与“先平均seed后取最坏条件”不是同一量，上表采用前者。所有候选验证值、best epoch及选择依据在selection_frozen.json，没有将未选正κ补测试。

M4-Moment、M4-Forecast、M4-κ0同属方法族。若κ相同就是同一checkpoint/别名，复用预测，不充作额外独立方法。M2与M4-κ0保留不同数值实现与训练轨迹，不因接近就合并。

部署前提是率场景预先给定、固定候选检查点及合法验证记录可用。本研究没有验证未知缺失率动态路由，也没有依据已看测试设计新规则；没有报告不可部署的测试最优方法为策略收益。选择效果不必为正，所有三率、seed和条件保留。Bootstrap若另引用，只条件于本源/拟合模型；SD不是跨领域泛化区间。''')
mt='| 训练d | 评价d | 方法 | 角色 | 相对末端额外MSE%：均值±SD[范围] | 预测位移RMSE均值 | signed extra均值 |\n|---|---|---|---|---|---|\n'
for td,ed,method in sorted({(m['training_deleted_count'],m['evaluation_deleted_count'],m['method']) for m in mech}):
 rr=[m for m in mech if (m['training_deleted_count'],m['evaluation_deleted_count'],m['method'])==(td,ed,method)];mt+=f"| {td} | {ed} | {method} | {'匹配' if td==ed else '30冻结外推'} | {fmt(desc([100*m['relative_extra_MSE'] for m in rr]))} | {statistics.mean(m['prediction_displacement_RMSE'] for m in rr):.6g} | {statistics.mean(m['extra_MSE'] for m in rr):.6g} |\n"
rt='| 角色 | d | Point均值估计方差 | Block均值估计方差 | Block/Point |\n|---|---|---:|---:|---:|\n'
for role in ['train','validation']:
 for d in [29,48,67]:
  aa=next(r for r in reliability['rows'] if r['role']==role and r['deleted_count']==d and r['condition']=='point');bb=next(r for r in reliability['rows'] if r['role']==role and r['deleted_count']==d and r['condition']=='block');ratio=bb['within_window_mu_variance']/aa['within_window_mu_variance'];rt+=f"| {role} | {d} | {aa['within_window_mu_variance']:.6g} | {bb['within_window_mu_variance']:.6g} | {ratio:.4f} |\n"
comparisons=[]
for d in [48,67]:
 for method in ['M0','M1','M2','M3','M4_0']:
  for seed in [2301,2302,2303]:
   fr=[r for r in rows if (r['training_deleted_count'],r['evaluation_deleted_count'],r['seed'],r['method'])==(29,d,seed,method)];ma=[r for r in rows if (r['training_deleted_count'],r['evaluation_deleted_count'],r['seed'],r['method'])==(d,d,seed,method) and r['condition']!='clean'];assert len(fr)==len(ma)==5;fval=statistics.mean(r['MSE'] for r in fr);mval=statistics.mean(r['MSE'] for r in ma);comparisons.append({'evaluation_deleted_count':d,'seed':seed,'method':method,'frozen30_five_missing_MSE':fval,'matched_five_missing_MSE':mval,'matched_relative_loss_vs_frozen_pct':100*(mval/fval-1),'same_evaluation_windows_and_mask':True})
export('task031_frozen_vs_matched.csv',comparisons)
ft='| 评价d | 同名方法 | 匹配训练相对冻结30的五条件损失%：均值±SD[范围] |\n|---|---|---|\n'
for d in [48,67]:
 for method in ['M0','M1','M2','M3','M4_0']:
  rr=[r for r in comparisons if r['evaluation_deleted_count']==d and r['method']==method];ft+=f"| {d} | {method} | {fmt(desc([r['matched_relative_loss_vs_frozen_pct'] for r in rr]))} |\n"
write('task031_gradient_analysis.md',f'''# Task031统一窗口缺失率梯度与机制

三率d=29/48/67，实际30.208/50/69.792%；每方法训练/验证六条件匹配。30模型的高率诊断使用与对应高率模型完全相同的143原点、mask和目标。独立率mask银行不是嵌套删除实验，结论不能写成保持所有删除位置不变的缺失率单因素因果效应。

## 全部Late机制结果

{mt}

每组3seed，表内相对额外MSE分母是同模型完整历史统计的离线参考MSE，不是M0。正值为该统计路径干预增加损失，负值为减损；零效应同样保留。M4-Forecast每个训练率的κ取自该率验证，若不同率选不同κ，跨率结果是所选pipeline差异，不能只归因训练缺失率。

## 统计可靠性

{rt}

首64训练/32验证历史，Point/Block各12重复；方差在同窗口通道的mask重复维度计算后再汇总。均值/尺度估计MSE和尺度方差完整保存在reliability_summary.json及PRIVATE数组。固定Early/Middle/Late只有一个mask，其重复方差为null，不写0。统计量更准确是否带来较小预测风险，应对照全部部署风险与signed loss；没有根据相关性方向选择性报告。

## 冻结30与匹配高率的实际比较

{ft}

负数表示匹配训练MSE小于冻结模型；这张表仅比较始终有成绩的同名M0–M3及M4-κ0。不同率的M4-Forecast选择可能不同，不把不同κ伪装为只改变训练率。未选κ没有为了补表新增测试。完整细胞保存在部署CSV，所有正/负/零均保留。

机制同时记录mu/sd误差、观测位置归一化表示RMSE、q变化、最终预测位移、三分量及抵消、误差交互。ΔMSE=位移能量+2×参考误差与位移内积；内部位移或较好矩风险不单独决定最终loss。四路径数组保留q0/q1与统计、mean-only/scale-only预测和每原点loss；预测可由这些值和固定输入/权重重建。float64三分量恒等式与float32预测反变换误差分开记录，不为提取更整齐的数值更改实验。未重画七图或制作新科学图。

这是与Task024不同的统一窗口协议和高率匹配训练证据，不将旧时间轴压力测试重新标成新确认。''')
primary=[m for m in mech if m['training_deleted_count']==29 and m['evaluation_deleted_count']==29 and m['method']=='M2'];primary_pct=desc([100*m['relative_extra_MSE'] for m in primary]);positive=sum(m['extra_MSE']>0 for m in primary)
write('task031_cross_domain_analysis.md',f'''# Task031交通新源证据

唯一新源是LSTNet Traffic道路占有率，862变量/17544个来源声明小时步，与电力变压器ETT及气象Weather不同领域。不是UCI PEMS-SF，不自动换源；固定原文件SHA和研究使用依据见task031_data_rights_audit.md。

事前RQ-X主机制端点d29匹配DLinear/M2 Late：相对离线参考的额外MSE百分比为 **{fmt(primary_pct)}**；3seed中{positive}个为正、{3-positive}个为非正。逐seed为{[round(100*m['relative_extra_MSE'],6) for m in sorted(primary,key=lambda m:m['seed'])]}%。这是新源上本协议的直接观察，不套用原H1/H2的2%通过规则，也不将“正”自动变成显著或跨领域总体定律。

高率与部署结果由全部三率报告补充，不从中挑最好结果挽救主终点。原ETTm2参数未重新选择、旧测试未数值打开；原228fit的H1支持/H2未稳定确认结论原样保留。

外推边界仍包括：一个交通加工来源、共享DLinear一个骨干、L/H96、3seed、人工缺失、特定窗口LOCF、来源未提供逐行时间戳及上游插补标志。数据无NaN不等于原始检测器从未缺失；PeMS可能先做质量处理。本结果不能声称真实缺失泛化、所有预测骨干普遍成立或新的更优归一化算法。跨源增加提高了证据范围，但一个新数据源不是领域总体抽样，时间块Bootstrap不代表跨域置信区间。''')
fit_total=sum(r['fit_s'] for r in ledger);peak_alloc=max(r['GPU_peak_allocated_MiB'] for r in ledger);peak_res=max(r['GPU_peak_reserved_MiB'] for r in ledger);rss=max(r['CPU_sampled_peak_RSS_MiB'] for r in ledger);elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(load(R/'task_start.json')['UTC'])).total_seconds();cpu_masks=load(R/'train_validation_mask_manifest.json')['wall_s']
sourcebytes=sum(p.stat().st_size for p in R.rglob('*') if p.is_file())
write('task031_resource_usage.md',f'''# Task031真实资源与计算账本

正式fit **72**，无额外调参fit；预检神经网络前后向批数 **{budget['preflight_calls']}**、优化器更新0。首正式fit {load(R/'first_fit_calibration.json')['fit_s']:.3f}s，计入72。共享DLinear参数18,624。训练环境沿用原虚拟环境，仅以-B只读使用，未安装/升级依赖，独立代码和结果写入Task031目录。

- 72fit总墙钟（含其训练、逐轮六条件验证及checkpoint I/O）：**{fit_total:.3f}s**。
- 训练总epoch数：{sum(r['epochs'] for r in ledger)}；优化器更新：{sum(r['optimizer_steps'] for r in ledger)}；逐轮验证完整cells={sum(r['epochs'] for r in ledger)*6}。每epoch32训练批、验证每cell3批；日志含LR、梯度及clip、早停原因。未以达到40epoch判断全局收敛。
- 正式测试部署cells：**{len(rows)}**；离线额外路径cells：**{3*len(mech)}**；总 **{complete['all_cells']}≤723**；机制case{len(mech)}；实际测试batch forwards={budget['test_batch_forwards']}。种类计数：{budget.get('test_kinds',{})}。
- 测试阶段保守墙钟：{budget.get('evaluation_wall_upper_s',0):.3f}s，包含模型推理、统计、压缩数组和I/O，并非纯GPU核时间。
- 总GPU计算保守上界：**{budget['GPU_wall_upper_s']:.3f}s / 43200s**。包括预检中断从初始协议到监测修复的整段保守预留，故明显高于纯GPU运行时间，没有扣掉失败/中断成本。
- 训练峰值allocated {peak_alloc:.3f}MiB、reserved {peak_res:.3f}MiB；reserved硬界6656MiB。预检其余7批已保存峰值约{load(R/'gate3_preflight.json')['peak_reserved_GiB']:.6f}GiB；首M0批数值/显存断言通过后监测异常，其具体峰值未保存，未编造。
- 训练采样主存RSS峰值{rss:.3f}MiB；CPU打包mask生成{cpu_masks:.3f}s；训练/验证可靠性{reliability['wall_s']:.3f}s。未全GPU预加载高维条件银行，按窗口/小批读输入，CPU packed masks。
- 本报告生成时总已用墙钟约{elapsed/3600:.3f}小时（资料审核及准备计入），低于72小时；本地Task031实验资产约{sourcebytes/2**30:.3f}GiB。原始数据、模型权重、PRIVATE结果数组未上传。

数值QA：最大float64三分量身份残差{max(m['dual_float64_identity_max_abs'] for m in mech):.6g}；最大loss分解残差{max(m['loss_identity_max_abs'] for m in mech):.6g}；最大DLinear仿射位移误差{max(m['affine_displacement_max_abs'] for m in mech):.6g}；最大加权loss误差{max(m['weighted_loss_identity_error'] for m in mech):.6g}。采用事前绝对+相对float32容差，未按测试改阈值。

初次自动审批拒绝担心整序列数值解析，命令未执行；改为固定前缀循环后获批，测试字节先封存。首次预检的Win32监测签名异常被保留，修复监测后只执行剩余7批，不重复已执行批、不增加8批上限。科学协议未为此改变。日志和异常记录均本地保留。''')
write('task031_scientific_contribution_assessment.md',f'''# Task031科学贡献评估

## 已增加的真实证据

1. 在唯一交通新源和同一受控DLinear上完成72个匹配fit，覆盖三档精确删除量、六种条件及3seed；与原ETT/Weather形成新的领域覆盖，不是原历史曲线换名。
2. 同一高率评价银行下比较30冻结外推与50/70匹配训练，区分分布不匹配诊断和匹配后的统计路径；完整同名方法成绩及负向/零结果保留。
3. 依据验证选择的M4及全局部署规则在一次测试阶段评价，实际预测风险先于离线解释，所有三率均报告。部署选择为{[s['global_selected_method'] for s in selections]}，不能据测试再选。
4. 可靠性、位移/抵消、有符号loss及误差交互形成同一冻结协议下证据链；DLinear的普通仿射恒等式仅作数值机制解释，不包装为新理论。

## 尚不能支持的主张

未增加骨干、NoRIN/CRIB、seed数或可学习模块；不能称新的最佳归一化算法、全部模型普遍规律、真实缺失泛化、部署实时性已测或所有领域稳健。矩目标与预测目标的关系应按已选κ、风险与signed effects解释，即使不一致也不是必然预测收益。原H1/H2及2%判据未改，新问题不挽救原H2。

## 是否值得后续整合

值得交作者审阅的增量是新领域、统一高率匹配、部署风险与冻结/匹配分离；是否整合或如何有限修订应依据全部结果与剩余限制，不能以是否为正作报告/整合的开关。当前不写V19、不改V18.3、不重绘七图。论文科学结论与方法贡献上限仍须作者独立审阅，不预测期刊拒稿/录用概率或保证2027-06-30前收录。''')
write('task031_final_go_nogo.md',f'''# Task031最终GO/NO-GO

**本次获批的Plan B执行完成，结果可交作者审阅；后续改稿/扩展/公开/投稿均未获自动启动。**

- Gate1：本地研究使用通过，新增PeMS官方所有权条款及同源存档证据；没有把代码许可或UCI PEMS-SF许可套给数据。公开再分发未进行。
- Gate2：协议、72fit矩阵、统计终点/选择及数据角色先冻结；所有checkpoint和Moment/Forecast/全局方法、评价源码在首次测试前统一哈希冻结。
- Gate3：8批预检、0optimizer更新；首fit校准通过；reserved峰值及GPU/总时间均在硬预算内。日志监测技术中断已保存并限制在剩余批数内完成，没有调整数学/资源门槛。
- 正式执行：72fit；{complete['all_cells']}完整预测/评分cells（部署{len(rows)}、额外离线{3*len(mech)}），原点/形态/seed全保留；不利或零结果未触发续训。
- 技术校验：结果数组均值与CSV一致、机制恒等式通过、源代码/选择冻结先于测试；历史文件保护见final_validation.json。
- 科学范围：只有一个交通源、DLinear、3seed与人工缺失，保留时轴/上游加工限制；原H1/H2不改，不能把新增结果改称旧假设通过。

审阅优先：task031_cross_domain_analysis.md、task031_deployable_selection_analysis.md、task031_gradient_analysis.md及全部机器可读成绩。是否生成V19另由作者审阅后决定。到此停止，不启动Task032、训练/推理追加、论文修改、图重绘、研究公开或投稿。''')
write('task031_execution_report.md',f'''# Task031执行报告

执行日2026-12-07，唯一批准Plan B完成。新增正式训练 **72**，保留原228次训练不改；新正式测试{complete['all_cells']}完整cells，另记训练、逐epoch验证及8批预检。没有iTransformer/TimesNet/标准PatchTST新增训练、NoRIN/CRIB、额外seed或新模块。

## 实际门槛与时间顺序

Gate1：限定本地科研使用通过，原始权利页面、固定LSTNet commit/文件哈希及同源存档证据保存。初始自动审批拒绝未执行命令；显式前缀加载器获批后只解析14035行，3509行测试封存，元信息形状17544×862通过。原始文件没有真实时间列，训练零值保留，无常量/非有限通道。

Gate2：初始协议冻结{load(R/'protocol_initial_freeze.json')['UTC']}；后续训练入口冻结、72fit及选择完成。最终测试入口冻结{frozen['UTC']}，首次开放{load(R/'test_opened.json')['UTC']}，测试结束{complete['UTC']}。测试前未读取数值测试区间，评估阶段未调参、重新选择或追加训练。

Gate3：8批前后向，0更新；首批在数学/显存断言后主存监测错误，未重复该批，后续只完成7批；具体未保存的数值保留空缺。首正式fit纳入72，预算校准通过。总GPU保守墙钟{budget['GPU_wall_upper_s']:.3f}s；训练{fit_total:.3f}s；总执行耗时在72h内。

## 结果及交付

全部三率选择：\n{choices}

RQ-X主端点d29/M2 Late相对额外损失%：{fmt(primary_pct)}；不按原H1/H2判据重命名。全局部署主结果：\n\n{table}

72fit均完成，epochs、best epoch、梯度/clip、LR、验证6条件、checkpoint及初始化哈希保留。共{len(rows)}部署cells、45机制case、{3*len(mech)}额外离线路径cells，未选κ不测试，同checkpoint别名不重复。全部负/零/正成绩保留。额外的seed摘要/冻结-匹配比较CSV是保存标量的预定义汇总，不是新增模型评分。

14项指定交付文件全部位于results/task031/；必要源码、来源页、环境、冻结清单、模型与PRIVATE数组在experiments/task031/，没有对外上传。完整成绩分别为task031_all_deployable_metrics.csv与task031_all_mechanism_metrics.csv；资源和科学上限另有专门报告。

V18.3、Submission-001、Task031-PRE、历史实验协议/数据/模型/预测及七图原样保护；不修改正文、不生成V19、不重绘、不公开、不投稿、不启动Task032。历史SHA结果及14交付文件哈希见experiments/task031/final_validation.json。作者最终学术审阅未被宣称完成。
''')
# Integrity-only audit of every protected file; no parsing of old ETTm2 data or outcomes.
before=load(R/'history_before.json');bad=[name for name,h in before.items() if not (P/name).is_file() or sha(P/name)!=h];assert not bad,bad
expected=['task031_execution_report.md','task031_data_rights_audit.md','task031_preregistration.md','task031_protocol.json','task031_experiment_matrix.csv','task031_training_ledger.csv','task031_all_deployable_metrics.csv','task031_all_mechanism_metrics.csv','task031_gradient_analysis.md','task031_deployable_selection_analysis.md','task031_cross_domain_analysis.md','task031_resource_usage.md','task031_scientific_contribution_assessment.md','task031_final_go_nogo.md'];assert all((O/n).is_file() and (O/n).stat().st_size for n in expected)
manifest={p.relative_to(P).as_posix():sha(p) for p in R.rglob('*') if p.is_file() and p.name not in ['final_validation.json','FINAL_SHA256.json']};manifest.update({p.relative_to(P).as_posix():sha(p) for p in O.rglob('*') if p.is_file()});save(R/'FINAL_SHA256.json',manifest)
save(R/'final_validation.json',{'UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'formal_fits':72,'original_formal_fits_unchanged':228,'preflight_batches':8,'preflight_optimizer_updates':0,'test_deployable_cells':len(rows),'mechanism_cases':45,'extra_offline_cells':3*len(mech),'all_test_cells':complete['all_cells'],'protocol_frozen_before_test':True,'numeric_identity_checks_passed':True,'CSV_and_arrays_match':True,'history_files_unchanged':len(before),'history_changed_or_missing':bad,'GPU_wall_upper_s':budget['GPU_wall_upper_s'],'peak_reserved_MiB':peak_res,'elapsed_hours':elapsed/3600,'deliverables':{n:sha(O/n) for n in expected},'V18_3_modified':False,'Submission_001_modified':False,'Task031_PRE_modified':False,'new_scientific_version_generated':False,'public_uploads':0,'paper_submitted':False,'Task032_started':False})
print('TASK031_DELIVERED',len(expected),'files; fits72; cells',complete['all_cells'],'history unchanged',len(before),flush=True)
