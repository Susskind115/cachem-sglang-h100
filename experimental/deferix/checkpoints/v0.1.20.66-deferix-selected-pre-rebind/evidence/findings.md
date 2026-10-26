# 最近修改前版本复测与冻结版本计数疑问

日期2026-10-23，开发编号保持v0.1.20.65。用户授权一次重测历史100.404 ms版本，同时要求解释先前冻结版本计数变化。

## 本轮结果

沿用`group_rows_key_rebind_e2e_20261023_r1/baseline`实际启动器、全部参数和环境，关闭五行key rebind，保持cross-transaction GroupRows、withdraw count fix及其父优化开启。
一次有效无细分探针E2E完成132条请求，平均TTFT107.620 ms，P50为75.211 ms，P99为510.393 ms。

| 对照 | 平均TTFT ms | 相对本轮的数值比较 |
|---|---:|---|
| 历史最近修改前 | 100.404 | 本轮慢7.19% |
| 历史最近修改后 | 108.952 | 本轮低1.22% |
| 较早冻结版刚完成的复测 | 116.085 | 本轮低7.29% |
| 较早冻结版历史最低轮 | 93.339 | 本轮慢15.30% |
| 同配置同期SPC State-only | 缺失 | 不代用其他预算数据 |

所有对照都是不同运行，不能解释为确定的优化因果收益或稳定版本排名。此前116.085 ms与本轮107.620 ms虽为邻近复测，也各只有一轮。

模型Qwen3.5-35B-A3B，路径`/data/shared/wuhang/models/Qwen3.5-35B-A3B`；ToolMind132、rate8、arrival seed25402、server seed42；TP4/GPU4-7、shared272、Factor34816、local4、max-running8；原chunk8192和graph桶、预热/flush及stream生成1token口径。
历史清单3516项当前字节及冻结副本均匹配；新清单只增加本轮runner及其离线分析依赖两个脚本。所有业务配置保持原样。
每rank start/stop证明有效GroupRows方法仍来自修补前SHA256 `6e8b3c55465aea6aafafaecad8b3730be9ee310deae60d325fedf486a91aed97`，rebind关闭；完整输入、模型元数据、配置、来源和输出记录校验通过。
没有新增服务端加载器、业务检查、计时探针或缓存机制。源代码未回滚、未改变默认模式、未commit。

相对100.404 ms历史轮，31条请求更快、101条更慢；1条cached-token差异，1条输出差异（req36，`[248046] -> [198]`）。相对刚完成的116.085 ms复测，101条更快、31条更慢，9条缓存长度差异，输出全部一致。保留这些差异，不展开精度排查或声称数值认证。

## 计数变化不等于换了源码

先前93.339 ms版本重跑为116.085 ms，其四rank的8份start/stop记录均指向同一套已认证冻结模块。
实现方式是：三个已变化模块从冻结副本执行，其余历史清单来源继续使用哈希一致的当前文件；并不是回滚整个工作区。SGLang HEAD和tracked patch也一致。
因此，已核查的业务源码相同，但不能把这一点扩大为整个conda环境、系统或进程调度的完全冻结。

快照计数是在`FactorReclaimValueAdapter._refresh`发布快照后累加；未标脏且epoch未变会直接跳过。
GroupRows重算计数只在`calculate_group_rows`实际执行后累加，已有结果能复用时不增加。
这两个计数取决于合批、结果接受、覆盖变化、READY状态和事务边界，不是固定为每请求一次。

从两份原始日志已独立核对到：

| 事件 | 历史93.339 ms轮 | 冻结复测116.085 ms轮 |
|---|---|---|
| 按记录序列比较的首个不同restore批次 | req18 | req18和req19合批 |
| revision=19 | accepted=True，age_requests=0 | accepted=False，age_requests=1，coverage_stale |
| req19 cached_tokens | 4928 | 5184 |
| 接受/拒绝总数 | 50/11 | 50/11 |

原始定位：历史`factor_aware_rank0.json`的`/timeline_events/67`、`/planner_events/35`；复测的`/timeline_events/127`、`/planner_events/36`。
接受总数相同并不意味着接受的revision和时间相同。复测revision19、20拒绝，21才接受；后续State/覆盖/估值输入因而可以走不同轨迹。
这证明轨迹确实变化，不是仅凭“系统异步”猜测。但尚不能逐项对应少掉的10次快照、33次GroupRows重算，也不能解释全部TTFT差距或判定最初的时序差异由什么引起。

| 计数口径 | 历史冻结轮 | 冻结复测 |
|---|---:|---:|
| 完成64请求时snapshot | 84 | 85 |
| 完成64请求时GroupRows重算 | 180 | 181 |
| stop时snapshot | 181 | 171 |
| stop时GroupRows重算 | 493 | 460 |

两个目标字段在start记录中缺失，严格stop-start仍保留null，没有擅自填0。
快照另有完整refresh事件轨迹证明从0累计至181/171；GroupRows没有同粒度的逐次重算轨迹。四rank的stop计数一致。
离线证据：`../../frozen_execution_counts_20261023/evidence.json`；脚本：`codex_coding/src/v0.1.20.65/analyze_frozen_execution_counts.py`。

## 本轮同一原启动器也有计数差异

| 指标 | 历史100.404 ms轮 | 本轮107.620 ms |
|---|---:|---:|
| snapshot stop计数 | 180 | 181 |
| GroupRows重算stop计数 | 345 | 350 |
| GroupRows命中stop计数 | 936 | 937 |
| withdraw GroupRows快路stop计数 | 311 | 372 |
| prepare累计ms | 680.536 | 859.059 |
| restore累计ms | 273.571 | 333.217 |
| publish累计ms | 164.222 | 225.595 |
| reclaim累计ms | 700.762 | 881.983 |
| candidate maintenance累计ms | 556.001 | 698.590 |
| snapshot累计ms | 372.547 | 464.448 |

时间为rank0的stop-start，存在嵌套，不相加、不跨rank相加。计数标注为stop端点。
本次使用原来已经实际跑过的启动器，仍出现计数差异，进一步说明不能把事件计数当作版本指纹。

## 验收与复现

CPU prepare-only全量配置/清单核验通过，独立静态审查未发现启动阻塞；随后一次有效GPU运行完成。
全部服务和GPU4-7资源已释放。没有自动开展下一阶段profiling，也未因为数值不理想追加运行。

```bash
PATH=/home/wuhang/miniconda3/envs/cachem/bin:$PATH PYTHONPATH=main_lib/sglang/python \
/home/wuhang/miniconda3/envs/cachem/bin/python -B \
codex_coding/src/v0.1.20.65/run_pre_rebind_replay.py \
--tag pre_rebind_replay_e2e_20261023_r1

/home/wuhang/miniconda3/envs/cachem/bin/python -B \
codex_coding/src/v0.1.20.65/run_pre_rebind_replay.py \
--tag pre_rebind_replay_e2e_20261023_r1 --analyze-only
```

已有tag不可覆盖。完整参数、源代码清单、原始请求、实际方法记录及资源记录在上级`baseline`目录，派生分析保存在本目录的`summary.json`、`report.md`、`request_deltas.csv`。
