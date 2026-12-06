# 架构与核心设计 · 冰品雪糕多路召回与干冰断链禁售履约联动 (`icecream_chain_recall`)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：融合稠密意图向量、规格别名归一 BM25 与冷柜共现图三路异构召回；通过 Welford 在线 Z-Score 与 RRF 校准融合后，联动 SQLite WAL 乐观锁控制的干冰断链超温禁售门禁执行确定性优先级拦截、IPS 曝光纠偏与版本哈希缓存失效，并出具可配送与拦截守恒凭证。
- **业务场景**：即时零售冷冻前置仓在夏季高温履约期间检索可配送冰品并拦截干冰耗尽/超温融化 SKU。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 冰品意图向量 (`frozen_intent_embed`) | 生成 48 维字符 n-gram 与温区标签 L2 单位向量并执行余弦召回 | `src/icecream_chain_recall/frozen_intent_embed/contracts.py` `src/icecream_chain_recall/frozen_intent_embed/intent_vectorizer.py` `src/icecream_chain_recall/frozen_intent_embed/service.py` | `tests/test_frozen_intent_embed.py` |
| 风味词法召回 (`flavor_bm25_channel`) | 基于顺序无关并查集实现包装规格别名归一及 Okapi BM25 词法召回 | `src/icecream_chain_recall/flavor_bm25_channel/contracts.py` `src/icecream_chain_recall/flavor_bm25_channel/bm25_retriever.py` `src/icecream_chain_recall/flavor_bm25_channel/service.py` | `tests/test_flavor_bm25_channel.py` |
| 冷柜共现图谱 (`cold_coop_graph`) | 构建补货共现与同品牌邻接图并执行二跳个性化游走召回 | `src/icecream_chain_recall/cold_coop_graph/contracts.py` `src/icecream_chain_recall/cold_coop_graph/cooccurrence_walker.py` `src/icecream_chain_recall/cold_coop_graph/service.py` | `tests/test_cold_coop_graph.py` |
| 干冰融化门禁 (`dryice_melt_guard`) | 依据确定性优先级格评估冷链遥测，通过 SQLite WAL 乐观锁发布禁售版次与配置哈希 | `src/icecream_chain_recall/dryice_melt_guard/contracts.py` `src/icecream_chain_recall/dryice_melt_guard/melt_veto_engine.py` `src/icecream_chain_recall/dryice_melt_guard/service.py` | `tests/test_dryice_melt_guard.py` |
| 异构融合校准 (`chill_score_fuser`) | Welford 单趟 Z-Score 标准化、RRF 秩融合、LogSumExp 稳定 Softmax 与哈希缓存失效 | `src/icecream_chain_recall/chill_score_fuser/contracts.py` `src/icecream_chain_recall/chill_score_fuser/hetero_fuser.py` `src/icecream_chain_recall/chill_score_fuser/service.py` | `tests/test_chill_score_fuser.py` |
| 曝光位置纠偏 (`route_bias_corrector`) | 执行禁售剔除、截断 IPS 逆倾向位置纠偏、空池安全指标评估与哈希缓存失效 | `src/icecream_chain_recall/route_bias_corrector/contracts.py` `src/icecream_chain_recall/route_bias_corrector/ips_debiaser.py` `src/icecream_chain_recall/route_bias_corrector/service.py` | `tests/test_route_bias_corrector.py` |
| 召回拦截凭证 (`ice_recall_receipt`) | 核验禁售前后候选守恒与禁售 SKU 零泄露，持久化 WAL 凭证与原子 JSON 快照 | `src/icecream_chain_recall/ice_recall_receipt/contracts.py` `src/icecream_chain_recall/ice_recall_receipt/receipt_journal.py` `src/icecream_chain_recall/ice_recall_receipt/service.py` | `tests/test_ice_recall_receipt.py` |
| 实验回放与补货结论 (`experiment_replay`) | 截止快照回放实验、证据完整度裁定结论版本/回切、迟到归因留痕、版本化索引样本特征对齐 | `src/icecream_chain_recall/experiment_replay/contracts.py` `src/icecream_chain_recall/experiment_replay/index_registry.py` `src/icecream_chain_recall/experiment_replay/conclusion_engine.py` `src/icecream_chain_recall/experiment_replay/service.py` | `tests/test_experiment_replay.py` `tests/test_versioned_index_registry.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | M4：同一 SKU 同时触发超温、干冰不足与冷柜离线时主拦截原因码随规则书写顺序变化：按预设优先级格 `TEMP_BREACH > DRYICE_EXHAUSTED > FREEZER_OFFLINE > PACK_DAMAGE` 排序确定主码 | `src/icecream_chain_recall/dryice_melt_guard/melt_veto_engine.py:48` | `tests/test_dryice_melt_guard.py::TestDryIceMeltGuard::test_veto_precedence_independent_of_rule_order` |
| INV-02 | M2：`冷柜单支`、`单支装`、`家庭分享装`、`桶装家庭装` 因合并顺序不同映射出不同规格代表元：使用 `AliasUnionFind` 以全类字典序最小项为代表元实现顺序无关等价类归一 | `src/icecream_chain_recall/flavor_bm25_channel/bm25_retriever.py:15` | `tests/test_flavor_bm25_channel.py::TestFlavorBm25Channel::test_alias_canonicalization_order_invariance` |
| INV-03 | M4：并发发布干冰断链禁售与恢复任务时后提交覆盖较新禁售版本：在 SQLite WAL `BEGIN IMMEDIATE` 中校对 `expected_lock_seq` 并拒绝陈旧提交 | `src/icecream_chain_recall/dryice_melt_guard/melt_veto_engine.py:82` | `tests/test_dryice_melt_guard.py::TestDryIceMeltGuard::test_optimistic_lock_rejects_stale_ban_revision` |
| INV-04 | M5：融合打分落入极端值（±500）时 Softmax 上溢 `inf` 或全零除零：使用 LogSumExp 稳定 Softmax 并在高精度 Decimal 误差 `<1e-6` | `src/icecream_chain_recall/chill_score_fuser/hetero_fuser.py:33` | `tests/test_chill_score_fuser.py::TestChillScoreFuser::test_logsumexp_softmax_extreme_logits` |
| INV-05 | M5：高偏置分数（`1e5 + delta`）或全常数通道分引发方差灾难性抵消与零方差除零：单趟 Welford 在线算法并将 `eps` 置于 `sqrt(max(var, 0) + eps)` 内 | `src/icecream_chain_recall/chill_score_fuser/hetero_fuser.py:14` | `tests/test_chill_score_fuser.py::TestChillScoreFuser::test_welford_large_offset_and_constant_vector_guard` |
| INV-06 | M6：全仓超温禁售导致交付池为空时 NDCG/Recall/MRR 发生除零崩溃：显式统计 `empty_post_veto_count` 并返回 `EMPTY_POST_VETO_POOL` 安全状态 | `src/icecream_chain_recall/route_bias_corrector/ips_debiaser.py:77` | `tests/test_route_bias_corrector.py::TestRouteBiasCorrector::test_empty_post_veto_pool_safe_metrics` |
| INV-07 | M5 / M6：BM25 分数与余弦分数直接相加导致某路垄断，且首屏高曝光低质品压制尾部高毛利冰品：采用 RRF 秩融合 + Welford 校准（放大500倍不变）与截断 IPS 位置纠偏 | `src/icecream_chain_recall/route_bias_corrector/ips_debiaser.py:17` | `tests/test_route_bias_corrector.py::TestRouteBiasCorrector::test_ips_debiasing_lifts_underexposed_high_margin_tail_sku` |
| INV-08 | M5 / M6：干冰断链禁售升级新 `ban_version` 后，下游融合或纠偏模块仍返回旧缓存结果：下游检测到 `config_hash` 变更即刻清空池缓存并重算可配送列表 | `src/icecream_chain_recall/chill_score_fuser/service.py:26` | `tests/test_chill_score_fuser.py::TestChillScoreFuser::test_ban_config_hash_invalidates_fusion_cache` |
| INV-09 | M8：迟到归因改写已执行的补货结论：结论固定按截止快照计数，证据完整度裁定版本与回切，跨线迟到归因仅留痕，已执行动作保持原 `criterion_hash` 不改写 | `src/icecream_chain_recall/experiment_replay/service.py` | `tests/test_experiment_replay.py::TestExperimentReplayConclusions::test_late_attribution_crossing_win_loss_line_keeps_executed_actions` |
| INV-10 | M8：同次实验重跑/并发重发重复计数、旧任务覆盖新结果：`record_id` 幂等、`dedup_key` 唯一约束 + `BEGIN IMMEDIATE` 串行、`(cutoff_ts, issued_ts)` 单调拒绝过期提交 | `src/icecream_chain_recall/experiment_replay/service.py` | `tests/test_experiment_replay.py::TestExperimentReplayConclusions::test_concurrent_duplicate_resends_collapse_to_one_count` `tests/test_experiment_replay.py::TestExperimentReplayConclusions::test_concurrent_stale_publish_never_overwrites_newer_winner` |
| INV-11 | M8：索引切换失败后仍用旧版，样本/特征须同版本：按 `(sample_version, feature_version)` 同存同读并拒绝错配读取，切换失败回退旧指针 | `src/icecream_chain_recall/experiment_replay/index_registry.py` | `tests/test_versioned_index_registry.py::TestVersionedIndexRegistry::test_failed_switch_keeps_old_version_active` `tests/test_versioned_index_registry.py::TestVersionedIndexRegistry::test_samples_and_features_cannot_be_read_from_a_mismatched_pair` |
