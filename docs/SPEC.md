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
