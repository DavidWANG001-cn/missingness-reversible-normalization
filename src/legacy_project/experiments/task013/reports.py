"""Expand the frozen protocol and executed results into reviewable Chinese reports."""
from engine import *
S=read(O/'summary.json');inter=read(O/'interaction_summary.json');gate=read(O/'screening_gate.json');base=read(L/'base_training.json');eff=read(O/'efficiency_audited.json');frozen=read(L/'frozen_config.json')
def md(p,s):p.write_text(s.strip()+'\n',encoding='utf-8')
def m(ds,method):
 a=[r for r in S if r['dataset']==ds and r['method']==method];return float(np.mean([r['MSE'] for r in a])),float(np.mean([r['relative_MSE_reduction'] for r in a]))
table='| 数据源 | N MSE | A MSE | B MSE | C MSE | D MSE | D相对N降低 | 历史均值 MSE | RLS MSE |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for ds in CFG['datasets']:
 table+='| '+ds+' | '+' | '.join(f'{m(ds,k)[0]:.6f}' for k in ['N','A','B','C','D'])+f' | {m(ds,"D")[1]:.3f}% | {m(ds,"historical_mean")[0]:.6f} | {m(ds,"RLS")[0]:.6f} |\n'
md(O/'mvp_research_protocol.md',f'''
# Task013 MVP研究协议与冻结记录

日期：2026-11-28。候选方向：Lightweight Observation-Quality-Aware Residual Correction for Robust Time Series Forecasting。尚未确立原创选题。本Markdown是执行后对**执行前冻结JSON**的展开说明，不冒称本文件预注册。

权威配置：`experiments/task013/protocol.json`，SHA256 `{frozen['protocol_sha256']}`。执行前代码哈希见 `logs/task013/frozen_config.json`；生产引擎与运行器保持该版本。Task001—011已有资产只读；未发现Task012成果，不声称已完成。

## 资产审计

- Task004/005的ETTh1、Weather原始CSV、QC数组、缺失生成与DLinear/PatchTST资产均只读复用或审查；本轮不把旧检查点的选择当作独立确认。Weather使用旧QC去除非法值后的数组，不重新把哨兵值解释为真实观测。
- Task007的严格标签时钟、因果填补、残差构造是参考；本轮独立实现且不导入会写旧目录的公共脚本。
- Task011 WISDM的修复依赖分类语义及记录连续块；重复/非正时间戳根因未确定，不能推出尖峰/漂移，也不能自动成为规则连续预测数据。本轮无WISDM预测实验。
- DLinear官方已审查源码见旧vendor路径；PatchTST已有实现、检查点仅审查，未执行新增训练。全部旧数据结果属于探索。

## 划分与任务

索引均为原始QC数组的0起始行；左闭右开。历史96、预测96；发出原点为o，输入[o−96,o)，标签[o,o+96)。

| 数据集 | 基础训练终点 | 基础验证终点 | 校正训练终点 | 校正验证终点 | 探索终点 |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 8640 | 10080 | 12600 | 14160 | 17420 |
| Weather | 36887 | 39521 | 44800 | 47400 | 52696 |

每一角色的**标签区间**必须完全落入其阶段；跨阶段96步标签窗口作为buffer，不用于校正拟合/选参/评分。历史可以回看前一阶段已观测数据。保留自然顺序，不随机分割重叠窗。含原始QC无效值的完整历史/目标窗排除，各角色实际origin和role保存在每个base_stream.npz。探索stride24，窗间重叠，不是独立重复。

归一化均值/标准差仅在基础训练原始行拟合。报告指标在该标准化尺度计算，跨变量先等权、再合并预测lead/原点；不称原始物理单位效果。新增ETTm2源、许可核实后封存，不评分；预定34560/46080/57600三个边界，后续需在任何独立评分前补充预注册。其许可为官方CC BY-ND4.0，不是MIT，不对外发布修改数据。

## 基础与校正模型

基础DLinear：共享变量线性分支，18,624参数，完整观测训练，Adam lr0.001，batch128，最多20轮、至少5轮、patience4，仅基础验证MSE选最佳检查点。ETTh1训练stride4、Weather12。三个训练种子2027/2028/2029；与三个掩码种子13027/13028/13029一一配对，不能独立分解训练/扰动方差。基础训练完冻结，所有组共享完全相同的P。

N无校正；A上下文8维；B上下文+质量11维；C上下文+成熟残差13维；D联合16维。每组有截距，实际参数9/12/14/17。特征及目标、样本、alpha网格相同规则，但有效容量不同，不声称严格容量匹配。每组只选alpha∈{{1,10,100}}，校正训练特征标准化，校正验证MSE选参，修正clip±3。普通历史均值、EWMA(alpha0.2)、AR1-RLS(遗忘0.99、初始协方差10I)同用已释放残差。

## 信息与合成扰动

完整、10%/30%随机点缺失、等量块缺失8—24，共5条件；训练均值填补与全局因果前填2种。每个数据源/种子在原始时间轴生成掩码；每阶段每变量随机/块数量严格相同，**不保证每个96点窗口缺失量相同**。无尖峰、漂移模型输入或结果。

主基准为合成假设：输入缺失，但真实目标可经独立可信渠道在原始时刻s获得；预测时仅使用s<o的反馈。第二设置定义目标缺失与延迟96，只做隐藏/未来标签污染测试，未做性能基准。不能把主基准称真实传感器部署验证。

## 研究判据与统计边界

执行前冻结的描述性筛查：每个数据源至少一个预定缺失条件/填补组合，D在≥2/3配对种子优于B和C，且平均I=EB+EC−EA−ED>0；同时至少一半该源条件/填补组合中D在≥2/3种子优于N。两源都通过才考虑PatchTST、MLP或延迟扩展。该门槛是有界MVP止损规则，没有应用可接受误差依据，不是统计显著性或实际重要性阈值。

固定输出MSE/MAE/RMSE/P90/P95、相对降低、每变量/lead/输入质量分组、最差条件与退化比例；三种子描述，不把预测点当独立样本，不做IID置信区间或显著性声明。完整输入同源重复在两个填补条件仅作为匹配参照，汇总中权重相同，不当新增独立数据。

GPU训练≤3小时，6GiB软峰值；不安装依赖、修改驱动或付费。按实测值报告效率；计时口径与缓存限制见执行报告。
''')
md(O/'corruption_protocol.md','''
# 原始时间轴扰动与权限协议

实际代码：`engine.py:mask/fill/quality`；掩码：`experiments/task013/{dataset}_{seed}_timeline_masks.npz`。原始SHA见dataset_inventory.xlsx及Task007原始来源JSON。掩码种子=13000+训练种子−2000；保存布尔位置本身，不仅保存随机种子。

点缺失按每个阶段/变量的有限观测数量round(rate*n)无放回抽取。块缺失在相同阶段按8—24连续行放置，不跨阶段、不覆盖原始无效值，块之间留间隔避免合并超过24；剩余不足8的情况事先调整上一长度。阶段内逐变量精确等量；窗口内数量可能不同，所以块/点差异同时包含局部集中程度，不能声称严格控制每窗缺失数。实际计数、原始有效数见logs/task013/mask_count_audit.json。

均值填补为源训练标准化后的0。因果前填沿完整原始轴向前，首次有效值前为0；不会从未来或另一个预测窗倒填。所有重叠窗对同一原始行共享状态。窗口质量为该变量历史96步的缺失率、最长连续缺失/96、末尾缺失连续长度/96；最后一项是窗口内截断的最近有效距离，不追溯超过96的精确距离。

本轮掩码仅代表人工缺失，不是工业故障。输入端没有尖峰或漂移，因此不存在把它们的生成器位置提供给模型的实验。可信反馈主基准与输入损坏通道分离：原始标签s在s时释放且仅s<发出时刻可用。第二定义：目标可用掩码为~M，标签释放延迟96；隐藏标签即使原文件可读也不可构造残差；仅单元测试运行，无性能填数。

首次块生成器在训练前因尾部长度断言失败；失败日志initial_mask_failure.log保留。修正剩余长度分配后通过随机/块等量与8—24步检查，再冻结生产配置并训练。没有按模型性能重新生成掩码。

原始QC无效值在构造窗时筛除，不能把这些值当成合成掩码可恢复的真值。缺失机制未知/非随机缺失、原始尖峰、真实漂移均未验证。ETTm2不生成扰动、不预测；Weather原始上游单独许可仍未充分核实。
''')
md(O/'prototype_method_description.md',r'''
# 普通线性诊断原型：未确认为原创方法

基础预测P[o,h,c]由冻结DLinear产生。目标残差R=Y−P。对组g的特征x先仅在校正训练标量样本上拟合μg、σg；对中心化残差拟合

βg=(XgᵀXg+αI)⁻¹Xgᵀ(R−r̄)，δg=clip(βgᵀ((x−μg)/σg)+r̄,−3,3)，最终预测P+δg。

样本按原点×lead×变量堆叠，系数共享，不是每窗口拟合一个模型。alpha仅在校正验证阶段从1/10/100选择。目标数据均未用于基础拟合；源均值/尺度仅基础训练拟合。系数、网格验证分数、特征尺度见每个流correctors_locked.json。输出截断不是风险保证。

| 组 | 输入 | 有效维度 | 含截距参数 |
|---|---|---:|---:|
| N | 无校正 | 0 | 0 |
| A | 预测值、lead/96、最后填充值、窗口均值/标准差、首末24均值差/72、日内sin/cos | 8 | 9 |
| B | A+输入质量三特征 | 11 | 12 |
| C | A+最近成熟残差、EWMA、最近3项均值、可用指示、成熟信息年龄/96 | 13 | 14 |
| D | A+质量+成熟残差 | 16 | 17 |

质量是已观测缺失掩码的函数，没有隐藏完整输入。成熟信息分别按lead/变量维护：来自原点j的h(0起始)分量仅在j+h+delay<o且可用掩码为真时进入状态；不提前读取同一预测窗尚未到达的分量。每个分量的原点索引与揭示时刻均保存。反馈可用但尚无历史时状态置0并有has标志。RLS使用当初预测发出时的残差状态作为回归输入，不把当时尚未成熟的标签回填为历史特征。

I=EB+EC−EA−ED；质量条件收益=EC−ED；残差条件收益=EB−ED。D为加性线性模型，没有质量×残差乘积项；I不是该模型的函数交互系数。正I只是相对A的超加性MSE下降，不能剔除容量变化、非线性选参及时间状态混杂。此MVP不能排除尚未提出的非线性条件机制，但目前没有足够证据支持开发它。没有提出新的损失、估计定理或风险界；把普通岭回归改名不能成为贡献。

廉价参照：所有成熟残差累计均值、EWMA0.2、AR1-RLS遗忘0.99，输出同样clip±3。RLS是普通参照，绝不是EFC。COSA_core为单独、受限适配诊断，具体改动见文献审计；不与完整COSA等同。主基准只训练DLinear及普通线性校正器，不增加MLP或PatchTST，因为冻结筛查未通过。
''')
md(O/'research_go_no_go_decision.md',f'''
# Task013研究决策：不进入正式原创算法开发

两个已查看数据源的DLinear最小实验完成。**当前“质量特征+成熟残差+普通岭回归”原创构想NO-GO**；保留代码和范围受限观察，不自动扩展其他领域或重新挑选有利子集。不是断言这一领域无研究价值。

{table}

以上是每源5条件×2填补方式的等权汇总，先对3配对训练/掩码种子平均；相对降低为各单元比例的平均，不能由汇总MSE直接反推完全相同百分比。不是独立受试者或应用收益估计。

## 八项问题的实证回答

1. **质量是否有残差之外价值？** 有个别预定条件的正条件收益，但整体不稳定。十个单元平均EC−ED：ETTh1 {np.mean([r['quality_given_residual_gain'] for r in inter if r['dataset']=='ETTh1']):.8f}；Weather {np.mean([r['quality_given_residual_gain'] for r in inter if r['dataset']=='Weather']):.8f}。负值表示加质量后更差。相关性仅描述；未证明独立机制或因果贡献。
2. **联合是否优于单独？** 两源汇总均略逊于C。ETTh1只有block30+均值填补、Weather只有block10+均值填补满足预定的“≥2/3种子D同时优于B/C且均值I>0”；ETTh1该单元平均EC−ED仍为负，反映个别种子损失幅度不能由多数计数掩盖。不据这些单元事后定义普遍优势。完整输入下质量特征恒为零，B=A、D=C，完整输入退化不应归因于质量特征的额外影响。
3. **普通方法能否解释全部收益？** 主要改善已由普通线性、历史残差方法取得；ETTh1历史均值/RLS在此汇总优于D，Weather C优于D。不能声称数学上解释所有收益，也没有完整EFC/COSA/CRC公平排名。
4. **何处有效/失效？** ETTh1 D相对N在均值填补point30、block30和前填block30改善，多数其他条件退化，完整输入平均退化3.52%。Weather所有预定条件的种子平均改善，约11.7%—30.9%；同样并未证明质量带来必要性。D退化比例：ETTh1均值填补60%、前填80%；Weather两者0%。分母各为5条件×3种子，含重复完整参照，不当独立概率。延迟/目标缺失失效边界没有性能实验，结论未知。
5. **泄漏与权限？** 当前测试未发现未来/隐藏标签进入特征、跨阶段标签拟合或滑窗掩码矛盾。见leakage_validation_report.json与生产流复核。主反馈是强合成假设；旧数据反复查看、重叠窗、不同容量、配对种子、Weather许可局限仍保留；测试通过不是无泄漏绝对证明。
6. **最接近竞争？** EFC的因果错误反馈+岭回归、CRC的冻结预测后岭回归与选择性部署、COSA的上下文轻量输出适配，以及Algorithms质量条件残差组合都构成实质邻近。COSA核心适配仅6例1种子，不是完整官方复现，不据其负结果宣称竞争方法不足。
7. **有明确新机制吗？** 没有。质量、残差、上下文拼接没有新增可证数学性质或稳定条件增益；可靠门控/防退化本身也已有研究。没有为填补贡献要求命名第二个新模块。
8. **值得进入论文算法阶段吗？** 当前不建议。ETTh1预定D>N单元比例仅30%，Weather100%，必须两源通过的筛查失败。没有应用阈值、第二骨干独立证据或可区分直接竞争的机制。ETTm2已封存，尚不能称确认成功。

## 教师可具体指导的问题

- 若应用中存在独立可信标签通道，其真实成本与延迟是什么？若不存在，主合成设置是否值得研究？尚无应用证据支持把任意百分比定义为重大收益。
- 在不新增泛化模块的前提下，是否有可证识别的“给定残差历史后质量仍有信息”条件？当前C−D负均值与容量差异使其证据不足。
- 在开发任何候选估计量前，如何区分填补偏差、日内状态、标签通道可靠性与有效维度增加？哪些应用条件能支持新的数学假设？这些是待专家讨论问题，不是已成立新方法。
- 只有在外部给出具体新假设和应用需求后，才另行冻结独立ETTm2及第二骨干确认计划；不能利用封存数据试错。

不承诺录用、发表或2027年6月30日前SCIE检索；停止当前构想不影响已有可复用实验资产。
''')
md(O/'task013_execution_report.md',f'''
# Task013执行报告

2026-11-28。执行了用户MVP，未确认原创方法；研究决策NO-GO。Task012未发现，不伪称完成。

## 实际执行

- 两源、DLinear 96→96、3训练种子：6次新基础拟合；每源5条件×2填补×3种子，共60真实流、8普通方法、480汇总指标行。每流所有预测/标签/角色/origin/质量/成熟残差来源索引保存；6基础检查点、训练逐轮日志保留。
- 主GPU拟合墙钟累计{sum(r['fit_seconds'] for r in base):.6f}秒，包括验证、同步和检查点保存。微型共享DLinear仅18,624参数，因此不是遗漏大型网络训练时间；实际epochs与更新数在base子目录。主完整运行墙钟{read(L/'run_summary.json')['wall_seconds']:.3f}秒，包含CPU残差状态、统计和磁盘保存；不把两者混同。
- 实测峰值GPU allocated={max(r['peak_gpu_bytes'] for r in base)/2**20:.3f}MiB，未触发6GiB软限制；不是GPU整卡总占用或显存reserved峰值。校正A/B/C/D参数9/12/14/17，总DLinear+D参数18,641，部署基础可训练0、校正拟合17。
- 完整CPU岭拟合/3点选参/全流输出计时复核240次，系数及alpha与原结果一致；累计{sum(r['end_to_end_cpu_fit_seconds'] for r in read(L/'ridge_training_time_audit.json')):.3f}秒。原始corrector_fit_seconds只含求解后阶段，不能当总训练；efficiency_benchmark的Ridge timing audit为保守完整口径，仍不含特征提取。
- COSA核心数学与因果全成熟时钟适配运行6例：两源×clean/point30/block30、ffill、seed2027。更新CPU执行，耗时见cosa_core_results.json；非官方完整复现，不拿其表现为原创证据。
- 生产泄漏检查、真实结果重算、原始轴掩码等量、8—24步块长度、OOXML数值检查以及39,419旧文件SHA复核单独保存。

## 系统效率口径

同硬件batch64；基础float32 GPU、线性校正float64 CPU，混合精度事实明确。预热5次、重复20次、GPU前后同步，基础计时含输出CPU转移。实测基础批中位延迟范围{min(r['base_median_ms'] for r in eff):.3f}—{max(r['base_median_ms'] for r in eff):.3f}ms；缓存特征D矩阵{min(r['D_matrix_median_ms'] for r in eff):.3f}—{max(r['D_matrix_median_ms'] for r in eff):.3f}ms；准备后组合流程{min(r['pipeline_median_ms'] for r in eff):.3f}—{max(r['pipeline_median_ms'] for r in eff):.3f}ms。校正器延迟并非可忽略且高于微型基础某些批次。

组合微基准包含基础推理、context重建、拼接、标准化、矩阵运算，**缓存Q及成熟残差状态**；不含读盘、原始数据填补、实时状态维护，因此不是端到端部署延迟。状态计算另报告每原点摊销{min(r['history_state_amortized_ms'] for r in eff):.3f}—{max(r['history_state_amortized_ms'] for r in eff):.3f}ms；该函数同时计算5残差特征及3普通参照，不能简单加到D作为其独占成本。没有严格等CPU/GPU同精度对照，不据微基准声称高于既有方法的系统优势。

## 实际未执行

PatchTST、MLP、额外24步训练、目标缺失/延迟的性能评估、尖峰、漂移、WISDM连续预测、ETTm2评分：未运行，无占位性能数。第二反馈仅定义及污染测试；PatchTST/反馈扩展因冻结描述门槛失败而停止。EFC/CRC/TAFAS等未完整复现，不声称性能不足。

## 文件与重跑

14个正式输出均在results/task013：mvp_research_protocol.md、focused_novelty_audit.md、dataset_inventory.xlsx、corruption_protocol.md、leakage_validation_report.json、baseline_forecasting_results.xlsx、quality_residual_coupling_analysis.xlsx、correction_ablation_results.xlsx、interaction_effect_analysis.xlsx、robustness_boundary_analysis.xlsx、efficiency_benchmark.xlsx、prototype_method_description.md、research_go_no_go_decision.md、task013_execution_report.md。

`experiments/task013`含冻结JSON、engine.py、run.py、cosa_core.py、timing_audit.py、analyze.py、plots.py、export.mjs、reports.py、verify.py、integrity.py、数据/掩码/流/检查点与封存资源；`logs/task013`含完整执行、失败、抓取、冻结、计时与核验；`literature/processed/task013`含两篇新增重点文献证据、官方COSA代码快照及来源；`figures/task013`含5组真实图各PNG/SVG/PDF及绘图CSV。

已查看的两个探索集不重新命名为确认集。ETTm2只下载/哈希/读表头，未输出模型预测。旧资产SHA复核文件logs/task013/readonly_verification.json。无需重装任何依赖；使用已有environments/sci-tsf/Scripts/python.exe，始终-B -X utf8。重跑会写task013本身，执行前应另建新任务目录保留本轮冻结结果。

## 失败与证据局限

块掩码初版断言失败发生于训练前，原日志保留，修复后冻结。GitHub API403/main分支404、MDPI直接下载403均记录；COSA官方masterZIP和质量论文官方网页可读，未绕过限制。TimeRouter沿用正文未取得的证据边界。Python每次启动有“Failed to find real location”环境提示，但有效退出与实际输出单独核验，不把提示当成功或失败依据。

结果图与工作表已按真实值生成；误差指标不包含统计显著性推断。ACF字段residual_ACF_lag24_origins实际是相邻预测原点的lag1，即24原始时间步，不是24个origin。三种子同时改变训练与掩码，不能归因方差；所有窗口重叠，数据是探索、反馈为合成强假设，应用重要性未建立。
''')
md(E/'README.md',r'''
# Task013 reproducibility

Run only inside project root, existing `environments/sci-tsf/Scripts/python.exe -B -X utf8`.
Production source and protocol hashes are locked in logs/task013/frozen_config.json.
Sequence used: integrity.py baseline → retrieve.py / reviewed source retrieval → run.py → cosa_core.py → timing_audit.py → analyze.py → plots.py → reports.py → node export.mjs → verify.py → integrity.py verify.
Do not overwrite this completed run for a new experiment; fork all output roots first.

Trusted synthetic feedback is the ONLY performance benchmark. Delayed/missing feedback has tests only. ETTh1/Weather are exploratory. ETTm2 is not scored. Main feedback data are normalized QC truth and must not be confused with deployment-accessible sensor values.

Authoritative raw result JSON is converted by artifact-tool into seven workbooks; numeric values independently audited using OOXML. Export uses existing bundled runtime junction, no install. Actual fit models and evaluation arrays remain available, not only figures or spreadsheet summaries.
''')
print('Chinese protocol, corruption, prototype, decision and execution reports generated')
