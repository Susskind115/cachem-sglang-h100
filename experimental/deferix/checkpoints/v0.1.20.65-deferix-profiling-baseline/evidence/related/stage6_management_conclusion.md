# 第六步：记录证明与树拓扑局部更新

日期：2026-10-19。目标是完成第六步的6a、6b、6c最小验证，回答它们是否能降低快照生产端的重复工作。结果包括正确性、CPU事务和明确的未触发/未晋级结论；没有启动GPU、服务或端到端实验。

## 结论

第六步的两个机制候选均通过了边界正确性验证，但没有形成可采用的性能候选：

1. **6a记录输入证明：** 同一次树事实构建产生一次性记录证明，后续记录整理消费它。19项专门测试、10项树事实回归、4项三方生命周期差分通过；但A压力事务三轮改善为 **-5.22%、-4.19%、-2.94%**，S连续回收三轮也全部为负。因此证明生产和严格保护检查的成本超过了省下的重复整理工作。
2. **6b拓扑追加：** 仅允许“新增叶子且父节点已在保存拓扑中”的有限追加，所有旧活跃节点仍完整复核，未知情况回退。13项拓扑测试和树事实回归通过；但固定A/B/C/S生产事务中 `reclaim_tree_delta_attempts=0`，候选没有被实际路径触发。此前的 topology_timing 只测到了候选开关下的普通回退路径，不能作为6b性能结果。修正后的harness会在候选未实际触发时直接失败，避免误报。
3. **6c组合：** 不执行。6a没有通过性能筛选，6b在既定事务中没有触发；没有合法的两个父版可以组合比较。

所以，第六步“工作完成”，但“性能候选成功”不成立。默认路径保持关闭新增机制；没有替换正式父版，也没有进行E2E。

## 计划与范围

计划：[2026-10-18_full_factor_incremental_management_and_minimal_validation_plan.md](../../../../docx/plans/2026-10-18_full_factor_incremental_management_and_minimal_validation_plan.md)。
本轮合同：[contract.md](contract.md)。

P6沿用步骤1–3及4a/4b/4c的当前工作源码；第五步批量hash候选没有叠加。B0、SPC和线上TTFT不属于本轮CPU对照。B使用真实CPU host管理链，但恢复算子、CUDA Event和transfer提交是同步替身，不能证明GPU异步安全。

## 机制实现

### 6a：同次树事实的记录输入证明

相关文件：

- `codex_coding/src/v0.1.20.62/factor_reclaim_value.py`
- `codex_coding/src/v0.1.20.62/tree_factor_facts.py`
- `codex_coding/src/v0.1.20.62/reclaim_validation.py`
- `codex_coding/src/v0.1.20.65/test_record_input_proof.py`

证明只在同一adapter、store、TreeFactorFacts、capture token内消费一次。它冻结合法的binding标量、generation、tokens、namespace和tree引用，但仍保留slots长度、`stop == len(tokens)`、合法token、FULL驻留、fresh validity、READY读取、物理资格和执行前复核。证明缺失、类型不对、producer被包装、scope嵌套、clear、取消或输入被替换时回到原路径。

证明不是跨scope缓存，也不是用object identity代替可变字段校验。默认 `use_record_input_proof=False`，因此不改变既有生产路径。

### 6b：有限拓扑追加

相关文件：

- `codex_coding/src/v0.1.20.62/reclaim_topology_delta.py`
- `codex_coding/src/v0.1.20.62/tree_factor_facts.py`
- `codex_coding/src/v0.1.20.62/reclaim_tree_facts.py`
- `codex_coding/src/v0.1.20.65/test_topology_delta.py`

追加条件同时要求：store/tree/core/namespace相同；新记录是canonical Record；新节点是叶子；父节点属于保存拓扑；key、边界、token内容、endpoint和producer receipt全部符合；完整needed闭包中的旧节点重新检查；保存边和dormant边总数不超过`2 * limits.records + 1`。新拓扑只在临时结构全部通过后接纳，不保留dynamic validity；失败回到完整builder。

已有13项测试直接调用该helper，覆盖真实tail split、dormant旧child、FULL hole、reader变化、owner替换、活跃reparent、新父链、publish、边界和异常。它证明了机制的局部安全性，但不证明线上或固定事务会进入该分支。

## 结果

### 6a记录证明计时

脚本：[benchmark_snapshot_local.py](../../../src/v0.1.20.65/benchmark_snapshot_local.py)。原始结果：[records_timing](records_timing)。

固定A/B/C/S四个CPU场景，每臂三轮配对，第二轮反转顺序；配置为6组、4行、128页、缺口19页、tail headroom8、seed20261016、READY端点32/80/112。A是一次压力prepare＋取消；B是完整CPU host restore/promotion；C是容量充足；S是同fixture两次连续prepare＋取消。

| 场景 | P中位数 wall ms | C中位数 wall ms | 三轮配对改善 | 判断 |
|---|---:|---:|---:|---|
| A | 8.993 | 9.370 | -5.216%、-4.190%、-2.942% | 负收益 |
| B | 1.485 | 1.478 | -2.552%、-0.040%、+0.548% | 未分辨 |
| C | 0.193 | 0.196 | +3.824%、-1.656%、-1.827% | 未分辨 |
| S | 16.647 | 17.084 | -2.674%、-8.652%、-1.614% | 负收益 |

A是6a主筛选场景，未达到10%改善、三轮全正且节省超过波动尺度的门槛。A的候选没有减少快照次数；它只是把记录输入读取从原检查路径拆成了证明生成加证明消费，因此增加的保护和proof对象成本可见。

### 6b拓扑候选实际触发检查

第一次 topology_timing 的完整结果保留在 [topology_timing](topology_timing)，但它是在harness尚未检查“候选是否实际触发”时得到的，不能作为6b收益证据。其观察记录中所有压力/restore/连续回收场景均为：

```text
reclaim_tree_delta_attempts = 0
reclaim_tree_delta_success = 0
```

这说明固定事务中的变化没有形成6b要求的“保存拓扑仍在、当前owner新增叶子、父节点已保存”的窄情况，或者变化发生在该入口之外并直接导致完整路径。修正后的 activation guard 已验证会因候选未触发而失败，原始失败输出见执行记录；今后不能再用普通P/C差异解释6b。

6b因此只得到“helper正确性通过、当前事务覆盖不足”的负结论。下一步若要评估它，需要先从真实日志/生命周期构造一个确实在同一reclaim scope内触发 `record_set_changed` 的最小生产入口，再单独跑三轮；这属于新的测量合同，不能把当前A/B/C/S数值当作它的性能结果。

## 验证证据

- `test_record_input_proof.py`：19 tests，全部通过。
- `test_reclaim_tree_facts.py`：10 tests，全部通过。
- `test_snapshot_local_integration.py --candidate records`：4 tests，全部通过，包含P/C/reference快照、loss、whole/tail、页owner、payload和B host restore生命周期。
- `test_topology_delta.py`：13 tests，全部通过。
- `test_stage6_restore.py`：3 tests，全部通过。
- `test_stage6_harness.py`：8 tests，全部通过。
- `benchmark_snapshot_local.py --candidate records --run-timing`：24个样本，原始三轮值在`records_timing`。
- topology激活保护命令按预期以候选未触发断言失败；这是一项有效的负验证，不是实验崩溃。

所有CPU实验使用`CUDA_VISIBLE_DEVICES=''`、单线程设置和独立fixture。没有修改核心库、没有commit、没有启动GPU或服务。

## 最终判断与下一步

第六步本身已经完成了机制实现、边界验证、完整CPU主机事务尝试和候选触发性审计。性能上：6a暂不采用；6b尚不能判定快慢，因为固定事务没有进入分支；6c阻塞，不组合负/未触发候选。

下一步应先回到profiling目标，决定是否值得为6b补一个真实触发的最小事件序列，或者转向仍未处理的Factor发布成本。当前证据不支持启动端到端实验，也不支持把6a/6b写入正式默认配置。
