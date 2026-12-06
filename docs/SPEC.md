# 技术规格契约 (`icecream_chain_recall`)

## 1. 三路异构召回与规格别名契约

- **意图向量路 (`frozen_intent_embed`)**：基于 1/2/3-gram 字符哈希与冷链温区标签构造 48 维 L2 归一化稠密向量，输出余弦相似度排序。
- **风味词法路 (`flavor_bm25_channel`)**：通过并查集等价类将 `冷柜单支`、`单支装`、`retail_single` 或 `家庭分享装`、`桶装家庭装` 映射至字典序最小代表元，避免输入顺序差异导致过滤漏召。
- **冷柜共现图路 (`cold_coop_graph`)**：在同品牌与门店共现邻接图上执行二跳个性化随机游走（`alpha=0.65`），无种子词时按毛利权重结构度退化。

## 2. 干冰超温禁售与版本传播契约

- **确定性禁售优先级**：多规则并发命中时严格按 `TEMP_BREACH > DRYICE_EXHAUSTED > FREEZER_OFFLINE > PACK_DAMAGE` 裁决主原因码，不受规则评估顺序影响。
- **SQLite WAL 乐观锁**：每次发布 `ban_version` 在 `BEGIN IMMEDIATE` 中比对 `expected_lock_seq == lock_seq` 并生成 SHA-256 `config_hash`。
- **下游缓存失效**：`chill_score_fuser` 与 `route_bias_corrector` 均绑定 `config_hash`，禁售版次升版后自动清空旧缓存池。

## 3. Welford 标准化、RRF 融合与 IPS 纠偏公式

- **Welford 在线 Z-Score**：单趟累计均值与平方和 `M2`，分母使用 `sqrt(max(M2/N, 0) + eps)`，保证大偏置（`1e5 + delta`）与零方差常数输入稳定输出。
- **异构融合**：`logit = 100 * sum(w_c / (rrf_k + rank_c)) + 0.25 * tanh(sum(w_c * z_c))`，单路分数放大数百倍不改变融合名次。
- **IPS 位置纠偏**：`ips_weight = min(1 / max(propensity, p_min), 1 / p_min)` 并均值归一化，结合商品毛利得分提升深坑位优质尾部品类。
- **空集安全指标**：过滤后无可用商品或无相关标注时，统计 `empty_post_veto_count` 并返回 `EMPTY_POST_VETO_POOL`。

## 4. 实验回放与补货结论契约 (`experiment_replay`)

- **截止快照优先裁决**：结论固定按 `cutoff_ts` 快照计数，`attributed_ts > cutoff_ts` 的迟到点击归因不计入；同一截止快照重复回放（含迟到数据入库后）返回同一 `conclusion_id`（`duplicate=true`），不重算、不加计数。
- **证据完整度裁定版本与回切**：`evidence_completeness = min(received_clicks@cutoff / sum(expected_clicks), 1)`，按阈值裁决 `CUTOFF_SNAPSHOT < 0.60 <= PARTIAL_REFRESH < 0.95 <= FULL_EVIDENCE`；若实验臂相对提升 `< min_relative_uplift`，胜者回落为对照组，再按版本映射回切范围（`NO_ROLLBACK` / `PILOT_STORES` / `ALL_STORES`）。
- **迟到归因跨线留痕**：迟到记录跨过胜负线时，`late_attribution_shift.crossed_win_loss_line=true` 并在新版本中留痕；已执行的门店动作按原 `decided_revision` / `criterion_hash` 原样保留（`retained_action_criterion=ORIGINAL_EXECUTED_CRITERION`），不随新结论改写。
- **幂等与陈旧保护**：归因记录按 `record_id` 幂等，同 ID 同载荷计为 `duplicate`、同 ID 异载荷报 `ATTRIBUTION_RECORD_CONFLICT`；结论按 `(cutoff_ts, issued_ts)` 单调递增，过期发布会 `STALE_CONCLUSION_REVISION`。
- **索引样本/特征对齐**：`sample_version` 与 `feature_version` 作为不可分割的一对版本同存同读，`fetch_samples` / `fetch_features` 拒绝读取错配版本；切换失败（版本缺失/为空/冲突/陈旧锁）返回 `FALLBACK_OLD_VERSION` 并继续使用旧版，保证查询与回放的样本、特征同源。
