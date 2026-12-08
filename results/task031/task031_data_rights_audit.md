# Task031数据来源与权利审核

核查日：2026-12-07。范围仅为作者指定的LSTNet Traffic（862变量、17544小时步）；不换候选数据，不以代码许可替代数据许可。

## Gate 1决定：通过本地研究使用，公开再分发另行保留

证据链：Caltrans PeMS州交通传感器 → Lai等LSTNet公开研究数据处理版 → 本任务固定原仓库文件。原仓库README明确提供数据用于多变量时间序列研究；PeMS现行站点OWNERSHIP及Caltrans官方条件说明，其自行产生且未另标权利的信息一般作为公共领域信息，可依法复制/分发，同时保留第三方权利例外。LSTNet所述占有率来自Caltrans道路检测器，未发现该历史文件标注另行商业/第三方数据限制。另有Monash/Zenodo独立存档，明确指向Lai原仓库及PeMS，并明确标注同一862条2015—2016小时占有率数据集为CC BY 4.0。此证据较Task031-PRE新增，足以支持本轮限定的本地非商业科研使用及必要的数值处理。

这里没有将UCI PEMS-SF许可挪用给Traffic，也没有把Zenodo加工存档的CC BY字样直接重写到GitHub原文件上。GitHub原文件未见独立SPDX许可证；正式的逐站选取、缺口处理及聚合脚本仍不完整。研究用途的支持证据不等于本任务已批准向公众发布原始/处理数据、预测数组或权重。本轮这些文件仅本地保存；后续如公开原文件/派生序列，仍应另审处理版权利、完整署名与任何第三方例外。

## 已保存原证据及固定版本

- [PeMS当前官方页面及OWNERSHIP](https://pems.dot.ca.gov/)，本地sources/pems_current.html。该站现处升级阶段，公开5分钟下载；不能继续把旧“账号审批”页面当成当前唯一入口。此次没有下载新5分钟数据替代历史Traffic。
- [Caltrans Conditions of Use](https://dot.ca.gov/conditions-of-use)，本地sources/caltrans_conditions.html；OWNERSHIP含一般公共领域说明及第三方例外。
- [Monash/Zenodo Traffic Hourly v3](https://zenodo.org/records/4656132)，DOI 10.5281/zenodo.4656132；本地sources/monash_traffic_record.html。862条小时占有率，2015—2016，引用原LSTNet仓库与PeMS，CC BY 4.0。这是真实既有数据DOI，不是为本研究新申请的DOI。
- [CC BY 4.0法律文本](https://creativecommons.org/licenses/by/4.0/legalcode.en)，本地sources/cc_by4_legalcode.html；该存档使用时应保留创作者、来源、许可链接和更改说明。它不是给本项目所有资产统一套许可的理由。
- 原仓库固定commit：**7f402f185cc2435b5e66aed13a3b560ed142e023**，2017-04-09；[README](https://github.com/laiguokun/multivariate-time-series-data/blob/7f402f185cc2435b5e66aed13a3b560ed142e023/README.md)，保存sources/lstnet_README.md。
- 唯一拟获取文件：traffic/traffic.txt.gz，Git blob **63ddb74bf7602568f36056a0b1a47aa407f0a6fe**，元信息字节数29,310,512；目录API内容已保存sources/lstnet_traffic_directory.json。文件SHA-256在获取后另记，不捏造数据哈希。

网页原始字节、核查UTC时间、来源URL及SHA-256均在experiments/task031/sources/*.json。本审核决定发生在原始Traffic文件获取之前。

## 署名与数据解释边界

实验记录和后续论文若整合，应同时引用Caltrans PeMS、Lai等LSTNet论文/固定数据仓库；若实际使用Monash文件还需引用其创作者与DOI。本任务只下载LSTNet固定文件，Monash记录用于同源及权利支持，不替换实际文件。

原README“48 months (2015–2016)”有内部时长矛盾，保留原文；同源存档及预期17544小时对应的两年元信息提供独立支持，但不能假造缺失的逐行时间戳或聚合过程。获取后若T/C/行格式不符，则停止；没有时间列时只允许称来源声明的小时级样本顺序，不声称本轮独立验证实际时钟间隔/夏令时。不得默默截取、补齐或拼接。

道路占有率零值正常，不当作缺失。PeMS原始站点含observed/imputed标志，但该CSV加工版是否保留此信息必须据实记录；本轮仍为人工缺失，不宣称天然缺失泛化。
