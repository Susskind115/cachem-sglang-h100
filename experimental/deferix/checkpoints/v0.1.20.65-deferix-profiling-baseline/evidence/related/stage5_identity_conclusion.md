# 第五步：快照前缀身份编码的独立CPU候选

日期：2026-10-19。范围：核对六步计划对profiling热点的覆盖，推进第五步一个最小候选及CPU验证；没有推进第六步、启动GPU/服务或更换正式默认版本。

## 结论

六步计划瞄准了已测Factor管理热点，但不能称为已经解决。前四步已有机制位于最新诊断路径中；第五步对应identity，6a对应记录校验，6b对应树事实。三者在该次快照内部累计占61.21%，这是热点覆盖率，不是可兑现的性能收益。

本轮候选只将快照 `_identity` 的逐token编码改为精确批量编码。19项新测试通过，原版P、候选C与完整重建参照在所测CPU状态上的快照、loss、候选顺序、回收动作及最终payload一致。

固定压力事务三轮均略快，配对改善中位数3.908%；未达到预设10%筛选线，配对节省中位数0.356ms也小于预定波动尺度0.746ms。结论为**正确性通过，完整事务收益未达到晋级条件**。不宣布线上优化成功，也不为争取通过放大前缀、容量或重复次数。

候选保留为显式安装的实验模块；既有业务源码及默认启动入口未修改。后续第六步以P5为明确父版，不自动叠加本候选。完整restore/promotion场景B仍缺测，本轮不能闭合第五步的全面性能验收。

## 与六步计划及profiling的关系

计划：[六步计划](../../../../docx/plans/2026-10-18_full_factor_incremental_management_and_minimal_validation_plan.md)。
诊断：[snapshot profiling结论](../../v0.1.20.62/snapshot_phase_measure_20261019/conclusion.md)。

| 步骤 | 减少什么工作 | 当前证据边界 |
| --- | --- | --- |
| 1 先判结构叶子 | 非叶子无须先做物理页扫描 | 已在最新诊断路径中 |
| 2 维护叶子frontier | 重复发现合法结构候选 | 已在最新诊断路径中 |
| 3 物理变化事件及资格缓存 | 重复扫描owner、reader和页资格 | 已在最新诊断路径中 |
| 4 分层复用 | 静态构造、成本查询及候选端证明重复计算 | 4a/b/c已有实现，动态增量部分未完成 |
| 5 身份编码/重算 | 快照中identity累计95.706ms，23.68% | 本轮仅验证编码候选，缓存规则不变 |
| 6 记录与树事实局部更新 | records85.262ms、tree facts66.418ms，合计37.53% | 尚未实施；承接第四步未完成目标 |

上述时间为诊断rank0、prepare内120次capture的累计值。内部分段总计404.161ms；原生快照416.427ms包含观测外围工作。此前522.354ms属于另一轮，不能据此声称优化降低到了416ms。

这些步骤不覆盖异步planner结果消费、调度等待、GPU恢复和通信，也不承诺消除全部长尾。发布及实际split/retire的进一步优化仍单列。

## 5a：为什么本轮不再加缓存

只读复核与子agent审查确认：

- `_capture_demand` 对同group内容相等的前缀保留旧tuple。
- `_capture_snapshot` 保留仍在使用的 `(group, position)` 身份；新scope本身不清空 `_hashes`。
- 身份缺失时已尝试借用树中匹配终点的identity；树内位置不能凭相邻端点摘要推算SHA-256。
- 前缀变化、首次位置、READY重现及未保留条目等仍可能引起重算。现有线上日志没有逐key和长度证据，不能分配132次miss各自的原因。

因此暂未找到无需新增依赖证明即可直接复用的明显漏项。选择计划允许的另一分支：只降低编码成本，不同时改变缓存生命周期。

历史发布fast hash已有独立实验，publish计数时间下降但TTFT/P99并未形成可接受整体优势；本轮不重新启用发布安装器，也不把其历史局部收益当作当前验收。

## 实现与版本身份

- P5：当前 `.62` 业务源码，包含尚未整体性能验收的步骤1–3及4a/b/c；关闭snapshot probe、nsys和全量观测。
- C：P5加 [snapshot_identity_candidate.py](../../../src/v0.1.20.64/snapshot_identity_candidate.py)。仅显式替换已导入的 `factor_reclaim_value._identity`；复用 `.62/factor_management_candidate.py` 的编码函数，不调用其发布安装函数。
- 精确语义：unsigned64 little-endian token字节、SHA-256、`sha256:`字符串；异常/特殊输入回原函数。无新缓存，无评分/State/Factor生命周期变更。
- 安装幂等、卸载恢复原函数；遇到其他写入者改变别名时拒绝覆盖。安装/卸载仅用于无并发写入的实验入口。
- B0仍指原四步之前Full272，未重置为P5；本轮没有B0/C累计测量。正式SPC和旧版Deferix也未测，不用不同口径的历史TTFT填表。

P5相关业务源码在实现前保存为 `parent/sources.tar.gz`，SHA256为 `bdc655a7797607effbee656d066261469f16bb3778476ee48d51177e23c5721d`。同目录保留诊断配置、prefill/restore成本表与核心dirty patch；核心HEAD为 `a914880beda96f1e49cd56fa768031f6b115ebc6`。这些是实验身份材料，不是新正式归档或commit。

计时依赖源码副本位于 `measurement/sources/`，前后清单完全相同。与诊断记录有交集的475份源码哈希一致，详见 `measurement/diagnostic_source_check.json`。新测试和候选不在原诊断清单中；不能将475份交集核验写成整个仓库均已比对。

## 正确性

主agent运行新测试集合：19 tests，全部通过，原始输出见 [tests.log](tests.log)。另独立复测历史编码器13 tests通过。

覆盖：字节/digest一致、uint64边界、空输入、非法值及转换异常、特殊迭代器、安装/卸载隔离、相同内容新对象、前缀extend/fork/shrink、READY退出/重现、clear、namespace切换及混合namespace回退。未新增缓存；沿用原缓存范围/失效机制，不宣称新增缓存容量策略已经验证。

真实CPU树/页池上，P/C/完整重建参照比较快照全部字段、loss、稳定候选顺序、whole/tail、owner、释放页及最终payload。仅对独立fixture的对象地址和分配名称做显式语义映射，不隐藏版本、内容或顺序差异。两次压力取消分别为2 whole+1 tail、3 whole+1 tail，各释放11页；候选触发24次真实identity hash。测试恢复原生service callable以保留生产guard，未伪造新鲜性证明。

GPU算术、设备在途reader及服务输出token精度不属于本轮CPU验收。

## 固定CPU事务结果

脚本：[benchmark_snapshot_identity.py](../../../src/v0.1.20.64/benchmark_snapshot_identity.py)。配置在计时前写入 [contract.json](measurement/contract.json)。

沿用6组/12分支、128-token前缀、128页、缺口19页、tail headroom8、seed20261016的最小fixture；添加32/80/112的合成READY端点使真实哈希路径被触发。成本为既有synthetic linear B1 fixture，非线上成本表重放。无模型、无到达速率、无GPU。

A为页不足的完整prepare加取消，C为容量充足的相同入口。scope建立/退出、首次快照和取消计入；fixture构造、收据读取、独立诊断及文件I/O不计入。每臂每轮全新fixture，第二轮反转次序，无哈希/成本诊断wrapper进入纯计时。

| 场景/轮次 | P wall ms | C wall ms | 配对改善 |
| --- | ---: | ---: | ---: |
| A 1 | 9.008735 | 8.857032 | 1.684% |
| A 2 | 9.754554 | 9.203745 | 5.647% |
| A 3 | 9.114683 | 8.758497 | 3.908% |
| 无压力C 1 | 0.165392 | 0.186614 | -12.831% |
| 无压力C 2 | 0.169276 | 0.160706 | 5.063% |
| 无压力C 3 | 0.159917 | 0.164017 | -2.564% |

A两臂各自中位数为9.114683与8.857032ms；配对百分比中位数为3.908%，与“各自中位数的比值”是不同统计量。配对绝对节省为0.151703、0.550809、0.356186ms；预定义波动尺度为两臂各自极差的较大值0.745819ms。故未通过10%且超出波动的筛选要求。

无压力路径未进入快照/哈希，最大配对绝对变化0.021222ms，小于该场景波动尺度0.025908ms；不足以判定有管理开销回退，也不能宣称零回退。thread CPU原始值保存在 `measurement/samples.json`。

单独观测两臂A均为36次哈希、2688 token/21504字节、5次快照和5次回收，净释放20页；C无回收/快照/hash。该候选降低每次编码工作，不减少调用或处理字节数。观测收据与所有计时收据一致，保护路径没有unsupported/missing-proof回退。

128-token合成状态的结果不能外推线上长前缀；没有逐key线上输入，不还原132次miss，也不估算95.706ms能削掉多少。缺少B完整restore/promotion事务，因此 `stage_promotion=false` 无条件保留。本轮没有启动E2E。

## 复现命令

测试：

```bash
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /home/wuhang/miniconda3/envs/cachem/bin/python -B -m unittest discover \
  -s codex_coding/src/v0.1.20.64 -p 'test_snapshot_identity*.py' -v
```

本轮实际计时命令如下。脚本拒绝覆盖已存在的measurement目录合同，未来重新测量必须指定新目录，保留本轮原始值。

```bash
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /home/wuhang/miniconda3/envs/cachem/bin/python -B \
  codex_coding/src/v0.1.20.64/benchmark_snapshot_identity.py \
  --output-dir codex_coding/results/v0.1.20.64/snapshot_identity_stage5_20261019/measurement
```

## 下一步

本候选阶段到此结束：保留实现和负/未分辨证据，不替换默认父版、不启动额外计时或端到端。按计划，下一项应从P5进入6a，列清记录字段的写入者和可信变化事件，优先减少快照生产端重复的记录校验；6b树事实另行验证。第五步“减少hash miss”的更强方案仍需依赖证据，不因本次编码候选未晋级而视为问题已经消失。
