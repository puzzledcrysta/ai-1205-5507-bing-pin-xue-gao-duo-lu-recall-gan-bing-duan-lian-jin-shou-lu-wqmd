# 系统设计文档 · 冰品雪糕多路召回与干冰断链禁售履约联动（`icecream_chain_recall`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：融合稠密意图向量、规格别名归一 BM25 与冷柜共现图三路异构召回；通过 Welford 在线 Z-Score 与 RRF 校准融合后，联动 SQLite WAL 乐观锁控制的干冰断链超温禁售门禁执行确定性优先级拦截、IPS 曝光纠偏与版本哈希缓存失效，并出具可配送与拦截守恒凭证。
- 使用者与场景：即时零售冷冻前置仓在夏季高温履约期间检索可配送冰品并拦截干冰耗尽/超温融化 SKU。
- **业务对象与输出**：对象：即时零售冰品补货检索意图与极寒干冰断链状态；结果：校准多路融合可配送冰品池与超温融化禁售拦截单
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 冰品意图向量 (`frozen_intent_embed`) | 生成 48 维字符 n-gram 与温区标签 L2 单位向量并执行余弦召回 | 模块门面 `service.py` | `src/icecream_chain_recall/frozen_intent_embed/contracts.py` `src/icecream_chain_recall/frozen_intent_embed/intent_vectorizer.py` `src/icecream_chain_recall/frozen_intent_embed/service.py` | `tests/test_frozen_intent_embed.py` |
| 风味词法召回 (`flavor_bm25_channel`) | 基于顺序无关并查集实现包装规格别名归一及 Okapi BM25 词法召回 | 模块门面 `service.py` | `src/icecream_chain_recall/flavor_bm25_channel/contracts.py` `src/icecream_chain_recall/flavor_bm25_channel/bm25_retriever.py` `src/icecream_chain_recall/flavor_bm25_channel/service.py` | `tests/test_flavor_bm25_channel.py` |
| 冷柜共现图谱 (`cold_coop_graph`) | 构建补货共现与同品牌邻接图并执行二跳个性化游走召回 | 模块门面 `service.py` | `src/icecream_chain_recall/cold_coop_graph/contracts.py` `src/icecream_chain_recall/cold_coop_graph/cooccurrence_walker.py` `src/icecream_chain_recall/cold_coop_graph/service.py` | `tests/test_cold_coop_graph.py` |
| 干冰融化门禁 (`dryice_melt_guard`) | 依据确定性优先级格评估冷链遥测，通过 SQLite WAL 乐观锁发布禁售版次与配置哈希 | 模块门面 `service.py` | `src/icecream_chain_recall/dryice_melt_guard/contracts.py` `src/icecream_chain_recall/dryice_melt_guard/melt_veto_engine.py` `src/icecream_chain_recall/dryice_melt_guard/service.py` | `tests/test_dryice_melt_guard.py` |
| 异构融合校准 (`chill_score_fuser`) | Welford 单趟 Z-Score 标准化、RRF 秩融合、LogSumExp 稳定 Softmax 与哈希缓存失效 | 模块门面 `service.py` | `src/icecream_chain_recall/chill_score_fuser/contracts.py` `src/icecream_chain_recall/chill_score_fuser/hetero_fuser.py` `src/icecream_chain_recall/chill_score_fuser/service.py` | `tests/test_chill_score_fuser.py` |
| 曝光位置纠偏 (`route_bias_corrector`) | 执行禁售剔除、截断 IPS 逆倾向位置纠偏、空池安全指标评估与哈希缓存失效 | 模块门面 `service.py` | `src/icecream_chain_recall/route_bias_corrector/contracts.py` `src/icecream_chain_recall/route_bias_corrector/ips_debiaser.py` `src/icecream_chain_recall/route_bias_corrector/service.py` | `tests/test_route_bias_corrector.py` |
| 召回拦截凭证 (`ice_recall_receipt`) | 核验禁售前后候选守恒与禁售 SKU 零泄露，持久化 WAL 凭证与原子 JSON 快照 | 模块门面 `service.py` | `src/icecream_chain_recall/ice_recall_receipt/contracts.py` `src/icecream_chain_recall/ice_recall_receipt/receipt_journal.py` `src/icecream_chain_recall/ice_recall_receipt/service.py` | `tests/test_ice_recall_receipt.py` |
| 实验回放与补货结论 (`experiment_replay`) | 按截止快照回放 A/B 实验，幂等归因、证据完整度裁定结论版本与回切范围、迟到归因跨线留痕、版本化索引样本/特征对齐 | 模块门面 `service.py` | `src/icecream_chain_recall/experiment_replay/contracts.py` `src/icecream_chain_recall/experiment_replay/index_registry.py` `src/icecream_chain_recall/experiment_replay/conclusion_engine.py` `src/icecream_chain_recall/experiment_replay/service.py` | `tests/test_experiment_replay.py` `tests/test_versioned_index_registry.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 (M4) | 同一 SKU 同时触发超温、干冰不足与冷柜离线时主拦截原因码随规则书写顺序变化；常见误区：按条件遍历先后覆盖原因码导致不可预测归因 | 按预设优先级格 `TEMP_BREACH > DRYICE_EXHAUSTED > FREEZER_OFFLINE > PACK_DAMAGE` 排序确定主码 | `src/icecream_chain_recall/dryice_melt_guard/melt_veto_engine.py:48` | `tests/test_dryice_melt_guard.py::TestDryIceMeltGuard::test_veto_precedence_independent_of_rule_order` |
| 实体等价类归并一致性 (M2) | `冷柜单支`、`单支装`、`家庭分享装`、`桶装家庭装` 因合并顺序不同映射出不同规格代表元；常见误区：依赖首次出现顺序做 dict 映射导致打乱顺序后召回失效 | 使用 `AliasUnionFind` 以全类字典序最小项为代表元实现顺序无关等价类归一 | `src/icecream_chain_recall/flavor_bm25_channel/bm25_retriever.py:15` | `tests/test_flavor_bm25_channel.py::TestFlavorBm25Channel::test_alias_canonicalization_order_invariance` |
| 并发更新乐观锁冲突拦截 (M4) | 并发发布干冰断链禁售与恢复任务时后提交覆盖较新禁售版本；常见误区：不检查版本锁直接写入 `ban_pointer` 导致超温 SKU 复活 | 在 SQLite WAL `BEGIN IMMEDIATE` 中校对 `expected_lock_seq` 并拒绝陈旧提交 | `src/icecream_chain_recall/dryice_melt_guard/melt_veto_engine.py:82` | `tests/test_dryice_melt_guard.py::TestDryIceMeltGuard::test_optimistic_lock_rejects_stale_ban_revision` |
| 极端得分数值溢出稳定性 (M5) | 融合打分落入极端值（±500）时 Softmax 上溢 `inf` 或全零除零；常见误区：直接 `exp(x)` 求和导致 `NaN` | 使用 LogSumExp 稳定 Softmax 并在高精度 Decimal 误差 `<1e-6` | `src/icecream_chain_recall/chill_score_fuser/hetero_fuser.py:33` | `tests/test_chill_score_fuser.py::TestChillScoreFuser::test_logsumexp_softmax_extreme_logits` |
| 单趟方差归约与零方差保护 (M5) | 高偏置分数（`1e5 + delta`）或全常数通道分引发方差灾难性抵消与零方差除零；常见误区：使用 `E[x^2]-E[x]^2` 出现负方差或除以 `std=0` 崩溃 | 单趟 Welford 在线算法并将 `eps` 置于 `sqrt(max(var, 0) + eps)` 内 | `src/icecream_chain_recall/chill_score_fuser/hetero_fuser.py:14` | `tests/test_chill_score_fuser.py::TestChillScoreFuser::test_welford_large_offset_and_constant_vector_guard` |
| 空集与零正样本安全评测 (M6) | 全仓超温禁售导致交付池为空时 NDCG/Recall/MRR 发生除零崩溃；常见误区：未区分空池状态直接用命中数除以零 | 显式统计 `empty_post_veto_count` 并返回 `EMPTY_POST_VETO_POOL` 安全状态 | `src/icecream_chain_recall/route_bias_corrector/ips_debiaser.py:77` | `tests/test_route_bias_corrector.py::TestRouteBiasCorrector::test_empty_post_veto_pool_safe_metrics` |
| 多路异构分数融合与位置纠偏 (M5 / M6) | BM25 分数与余弦分数直接相加导致某路垄断，且首屏高曝光低质品压制尾部高毛利冰品；常见误区：未标准化直接相加且未做 IPS 曝光位置纠偏 | 采用 RRF 秩融合 + Welford 校准（放大500倍不变）与截断 IPS 位置纠偏 | `src/icecream_chain_recall/route_bias_corrector/ips_debiaser.py:17` | `tests/test_route_bias_corrector.py::TestRouteBiasCorrector::test_ips_debiasing_lifts_underexposed_high_margin_tail_sku` |
| 版本与参数变更缓存自动失效 (M5 / M6) | 干冰断链禁售升级新 `ban_version` 后，下游融合或纠偏模块仍返回旧缓存结果；常见误区：缓存键缺少禁售版本 `config_hash` 导致超温雪糕漏出 | 下游检测到 `config_hash` 变更即刻清空池缓存并重算可配送列表 | `src/icecream_chain_recall/chill_score_fuser/service.py:26` | `tests/test_chill_score_fuser.py::TestChillScoreFuser::test_ban_config_hash_invalidates_fusion_cache` |
| 截止快照结论可复现与迟到归因裁定 (M8) | 当天要交活动结论，但点击归因会晚到；等齐再判可能错过补货窗口，按截止快照发布又要防止迟到数据回灌改写历史 | 结论固定按 `cutoff_ts` 快照计数，同一快照幂等键去重；证据完整度裁定结论版本与回切范围；迟到跨线仅留痕不改写已执行动作 | `src/icecream_chain_recall/experiment_replay/service.py` `src/icecream_chain_recall/experiment_replay/conclusion_engine.py` | `tests/test_experiment_replay.py::TestExperimentReplayConclusions::test_identical_rerun_after_late_ingestion_is_not_recounted` `tests/test_experiment_replay.py::TestExperimentReplayConclusions::test_late_attribution_crossing_win_loss_line_keeps_executed_actions` |
| 同次实验重跑/并发重发不重复计数与陈旧覆盖 (M8) | 重跑回放或并发重发会把同一结论计数翻倍，旧任务晚提交会覆盖后来成功的结果 | 归因 `record_id` 幂等、结论 `dedup_key` 唯一约束 + `BEGIN IMMEDIATE` 串行；`(cutoff_ts, issued_ts)` 单调，过期发布报 `STALE_CONCLUSION_REVISION` | `src/icecream_chain_recall/experiment_replay/service.py` | `tests/test_experiment_replay.py::TestExperimentReplayConclusions::test_concurrent_duplicate_resends_collapse_to_one_count` `tests/test_experiment_replay.py::TestExperimentReplayConclusions::test_concurrent_stale_publish_never_overwrites_newer_winner` |
| 索引切换失败回退与样本/特征同版本 (M8) | 切换新索引失败后仍需用旧版；查询与回放若分别读样本、特征可能取到不同版本造成混版统计 | 样本/特征按 `(sample_version, feature_version)` 同存同读、`fetch_samples`/`fetch_features` 拒绝错配；切换失败不触碰指针并返回 `FALLBACK_OLD_VERSION` | `src/icecream_chain_recall/experiment_replay/index_registry.py` | `tests/test_versioned_index_registry.py::TestVersionedIndexRegistry::test_failed_switch_keeps_old_version_active` `tests/test_versioned_index_registry.py::TestVersionedIndexRegistry::test_samples_and_features_cannot_be_read_from_a_mismatched_pair` |

## 4. 核心不变式与一致性约束

- **版本与缓存一致性**：每次策略、词典、特征契约或权限配置发生发布或回滚，均生成确定性配置指纹并同步失效关联子系统缓存。
- **并发写原子性**：所有状态切换均在 SQLite WAL 事务内执行版本校验与原子落盘，过期提交直接拒绝并保留错误码。
- **数值与边界稳定性**：概率归一化、方差归约与空集指标计算均经过极端值保护，确保无 `NaN` / `Inf` 或除零异常。

## 5. 运行边界与非目标范围

- 本系统定位为单机离线自足的检索/推荐核心引擎（CLI + 标准库 HTTP 服务），不依赖外部消息队列、分布式向量库或第三方 Python 运行时包。
- 持久化状态默认写入本地 SQLite WAL 数据库与原子 JSON 快照文件；容器部署支持纯标准库跨架构（`arm64` / `amd64`）无网运行。
