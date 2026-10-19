# Factor 准备内部估值快照的分段诊断

2026-10-19。一次132请求诊断完成；主线程独立复跑功能测试与离线分析，四rank原生计数/区间对账通过。服务和GPU4–7已释放。未优化回收策略、成本模型、State planner或运行调度，未提交代码。

## 结论

本轮准备内快照的最大单项是前缀身份SHA-256计算，随后是记录校验/冻结整理、树事实构建。四个rank的前三项排序完全一致。rank0这三项合计247.386ms，占分段快照时间61.21%。需求成本行整体为34.943ms、8.65%，并非本轮最大项。

本轮120次目标快照，原生snapshot累计416.427ms；probe内层时钟404.161ms。两者相差12.267ms，其中已记录的probe读计数/组装事件等外层工作11.523ms，剩余边界差0.744ms。probe内部计时本身也有开销，保留在各时钟及剩余项中，没有将其凭空扣除。

上一轮522.354ms来自121次快照、全量host/Nsight观测；本轮关闭全量观测和nsys、只测快照。不能把416.427对522.354的变化当成优化效果，也不能把本轮百分比按比例填回旧数据。

## rank0 可相加拆分

范围为业务Factor prepare内部 `_capture`，不含另外50次其他入口快照。单位ms，百分比分母为404.161ms；所有项目互不重叠。

|环节|累计ms|比例|
|---|---:|---:|
|前缀身份SHA-256计算|95.706|23.68%|
|记录校验、冻结对象获取和整理|85.262|21.10%|
|树事实构建/复用与动态校验|66.418|16.43%|
|覆盖查询与局部覆盖维护合计|41.809|10.34%|
|需求成本行获取/复用/重算|34.943|8.65%|
|READY inventory获取|14.510|3.59%|
|需求获取/更新|13.731|3.40%|
|从树查询已有前缀identity|9.835|2.43%|
|成本校准对象获取、context清理、group保留|4.225|1.05%|
|未覆盖主体/装配及探针内部边界开销|37.724|9.33%|
|总计|404.161|100%|

覆盖合计包括matching_lengths23.243、local.build8.455、local.prepare7.330、local.summary1.437、local.get1.343ms。ordered_matches和inline service_fallback本轮均未调用，不能因此说group_rows中没有service查询。需求获取调用120次，但不意味着需求每次重建。

## 最大三项具体含义

### 前缀身份哈希

对应 `_capture_snapshot` 的 `_identity(prefix[:position])` 调用，用于核对READY State是否与需求group在该位置具有相同内容。先检查已有identity缓存，再尝试从树事实借用现成identity；无法获得时才计算SHA-256。

本轮准备内132次新hash，与原生`identity_hashes=132`及`tree_fact_identity_fallbacks=132`一致；已有identity缓存命中10021次。不是完全没有缓存，而是剩余132次长前缀重算仍累计95.706ms。

132次集中在15/120个capture中；114次与需求重捕获发生在同一次capture，18次没有需求更新。新scope本身不会清空identity缓存；新增/重新出现的READY位置、prefix变化或此前未使用而被移出缓存的键，都可能导致需要重算。这里只记录了聚合计数，不能将这些相关性当作逐次miss原因。

树事实的 `prefix_identity()` 主要借用已有Factor记录的终点identity；没有对应终点或不能确认匹配时返回None。新计算在Python中逐token转8字节并更新SHA-256。这个步骤属于State匹配所需的内容校验，不是Factor发布hash，也不是State planner的求解。

计时只包住 `_identity` 调用。实参 `prefix[:position]` 的切片在计时调用前求值，属于主体剩余；没有将切片时间错误计入95.706ms。现有日志没有逐次记录miss原因，不能将全部132次都认定为某一种树边界或prefix对象变化。

95.706ms包含Python逐token转换、digest.update、摘要初始化和字符串构造，不是纯SHA-256底层算法时间。identity_lookup也可能触发树匹配遍历，并与后续coverage_query共享缓存，不能将它理解为纯字典查询。

### 记录校验与整理

准备内8828次记录有效性校验，RecordSnapshot复用8627次、新建201次。对象复用命中仍需检查binding、slots、generation、fact validity以及新的证明容器；没有因复用冻结对象就跳过动态校验。

这85.262ms是整个 `_capture_records` 边界，包含排序、检查、冻结对象复用或构造、结果容器和校验信息整理。尚未分开排序、对象分配和各字段检查，不能把全部耗时称为`new`或分配成本。

### 树事实

准备内120次capture中31次完整构建、89次复用；30次结构复用回退原因是record_set_changed，unsupported为0。即便复用静态结构，仍需要确认当前记录、祖先关系及动态事实。

这66.418ms表示从树构造本轮估值所需事实，不是另造一棵长期语义树；后续优化应围绕未变化事实的复用与失效粒度，而不是默认引入新树。

## 代表批次不完全同分布

|批次|内部快照总计ms|前三个较大子项|
|---|---:|---|
|req4/5/6/7，2次capture|8.705|calibration3.328；records2.701；identity_hash0.965|
|req8/9，3次capture|8.059|identity_hash2.826；records2.654；identity_lookup0.750|
|req18/19，12次capture|12.998|records3.424；tree_facts2.592；identity_hash2.133|
|本轮req106/107，3次capture|11.044|tree_facts3.326；records2.558；主体剩余1.342|

第一批的calibration主要是首次构造，整轮该阶段仅3.487ms，不能因为首批较高就优先重构成本表。批次表均为整批，不给每个请求重复记账。本轮req106/107批形不同于上一nsys诊断，保留原始成员。

## 四rank一致性

|rank|目标capture次数|内层wall ms|identity_hash ms|records ms|tree_facts ms|
|---|---:|---:|---:|---:|---:|
|0|120|404.161|95.706|85.262|66.418|
|1|120|518.991|120.353|113.101|84.033|
|2|120|469.744|109.176|100.770|77.500|
|3|120|520.029|119.705|112.384|85.001|

四rank分别与各自factor_aware_rankN.json里的prepare/refresh区间、snapshot增量对账，未将其他入口混入。每rank capture/phase/dropped错误计数为0，未知估值原因为空。时间不跨卡相加；rank差异原因未在本轮进一步追查。

## 观测方法与行为验证

原有细分observer会包装若干业务方法，但当前缓存检查这些方法的身份。直接套用可能禁用原生缓存。因此本轮采用受控AST调用点插桩：从原 `_capture_snapshot` 源码生成带计时调用点的诊断函数，校验固定source hash、调用结构与逆变换AST相等；所有helper/service/hash/calibration函数身份保持原样。没有复制维护一套手写快照算法。

仅在hooks.ENABLED且业务Factor prepare内启用，每次capture汇总一行，stop/flush时落盘。不调用GPU同步，不启用全量host spans、nsys、worker clocks或cProfile。READY/需求/records等计时包含缓存命中时的调用开销；未覆盖循环和最终组装如实留在剩余项，不强行归类。

主线程独立验证：

- probe6项真实CPU事务测试通过，whole/tail结果、原生整数计数、缓存命中、最终状态一致；包括函数身份保护、异常清理及spawn导入。
- runner10项测试通过，24个subtests；仅launcher变化，配置/源码冻结及旧输出保护。
- analyzer16项测试通过，10个subtests；四rank原生对账、阶段缺失/双计/丢尾行拒绝。
- 主线程与子agent各自运行分析，summary SHA256一致：`7305903b7c0f69c34c52ed1c9ef0688a7059156040d840365685d63c53e226e0`。

scope首次冷校验的合法receipt_mismatch仍存在；测试验证两侧均为2、等于测试scope数，而不是错误地要求一切fallback都为0。线上也保留所有原生回退计数，不把合法新鲜性检查伪装成异常。

## 配置、性能与数据边界

Qwen3.5-35B-A3B、TP4、A100 GPU4–7，ToolMind四family132请求、rate8、arrival seed25402、server seed42、KV524288、max-running8，8K图、AR32、State planner272/local4、shared272/Factor34816重叠容量、linear hull异步、tail prior2、leftsnap、lazy、reuse_candidates_eligible，原9组warmup后flush。

相对上一nsys诊断的业务源码无变化，只新增本轮3个runtime实验入口/模块；旧诊断测试文件不再纳入runtime清单的差异也记录在manifest中。相对10月17日历史plain仍有早先已知的active维护优化差异，不能称历史源码纯复跑。

132请求完成，输入元数据与到达序列保持。相对上一nsys诊断，req109/116缓存长度分别增加438/176token，其余不变；132条输出token序列一致。此项不等于全面数值认证。

|系统|mean TTFT ms|P99 ms|来源|
|---|---:|---:|---|
|SPC272 baseline|139.432|438.525|历史plain三轮|
|上一版Deferix shared16|138.233|543.292|历史plain三轮|
|Deferix shared272|132.533|524.119|历史plain三轮|
|上一轮Deferix全量观测＋nsys|180.446|576.465|诊断单轮|
|本轮Deferix快照分段观测|151.730|548.080|诊断单轮|

历史shared272均值相对SPC改善4.95%、相对shared16改善4.12%；P99相对SPC差19.52%、相对shared16改善3.53%。本轮仅定位内部开销，不宣称性能优化，也不替换plain基线。

## 后续讨论依据

总体优先考虑前缀identity计算如何复用已有内容身份或增量结果，同时保留严格内容校验。第二项是记录校验/整理与树事实中重复扫描、证明的共享。需求成本行约8.65%，READY获取约3.59%，现阶段不应把主要精力押在这两项。若聚焦特定长尾，则参考实际batch子表，而非统一套用全局比例。

本轮到诊断交付为止，没有实施上述优化。

## 文件与复现

- [详细分段报告](../snapshot_phase_measure_20261019_analysis/report.md)
- [全部四rank数据与计数对账](../snapshot_phase_measure_20261019_analysis/summary.json)
- [执行验收](posthoc_execution_validation.json)
- 原始记录：`rate8/full_factor_r1/state_plain/snapshot_phases_rank0.jsonl`及其他rank。
- 新模块：`snapshot_phase_probe.py`、`launch_snapshot_phase_probe.py`、`run_snapshot_phase_measurement.py`、`analyze_snapshot_phase_measurement.py`，均在`codex_coding/src/v0.1.20.62`。

实际命令在command.json；所有CPU命令使用cachem环境、`CUDA_VISIBLE_DEVICES=''`、单线程限制及`PYTHONDONTWRITEBYTECODE=1`。GPU服务由冻结模板明确使用4–7。

```bash
python -B codex_coding/src/v0.1.20.62/run_snapshot_phase_measurement.py --tag snapshot_phase_measure_20261019 --prepare-only
python -B codex_coding/src/v0.1.20.62/run_snapshot_phase_measurement.py --tag snapshot_phase_measure_20261019
python -B codex_coding/src/v0.1.20.62/run_snapshot_phase_measurement.py --tag snapshot_phase_measure_20261019 --verify-captured
python -B codex_coding/src/v0.1.20.62/analyze_snapshot_phase_measurement.py --run-root codex_coding/results/v0.1.20.62/snapshot_phase_measure_20261019 --output-dir NEW_OUTPUT_DIRECTORY
```

已存在目录不覆盖；重新采集需要新tag。
