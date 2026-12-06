> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 冰品雪糕多路召回与干冰断链禁售履约联动 (`icecream_chain_recall`)

面向即时零售冷冻仓补货与冷链履约拦截的纯 Python 3.11 标准库后端系统，集成稠密意图向量召回、风味 BM25 与包装规格别名归一、冷柜共现图二跳游走三路异构召回；通过确定性干冰超温禁售门禁、Welford Z-Score 与 RRF 融合校准、IPS 曝光位置纠偏及可配送与融化拦截凭证核验，实现版本化禁售状态向召回缓存的即时传播。

## 运行环境

- Python 3.11+（纯标准库，零第三方依赖）
- 默认 HTTP 服务端口：`18507`（容器内 `8000`）

## 快速运行

```bash
# 运行三路召回、干冰断链禁售升版与缓存失效全流程演示
PYTHONPATH=src python3 -m icecream_chain_recall.cli demo

# 运行全池熔断禁售、常量向量除零防护与陈旧乐观锁退化演示
PYTHONPATH=src python3 -m icecream_chain_recall.cli degraded

# 回放冰品补货 A/B 实验：截止快照结论、迟到归因留痕与索引切换回退
PYTHONPATH=src python3 -m icecream_chain_recall.cli replay-experiment

# 启动 HTTP JSON API 服务
PYTHONPATH=src python3 -m icecream_chain_recall.server --listen 127.0.0.1 --port 18507

# 执行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## HTTP 路由说明

- `GET /healthz`：健康检查与当前 `ban_pointer` 世代指针
- `GET /routes`：查看全部已注册 API 端点
- `POST /ice/recall/query`：执行三路召回、异构融合、干冰禁售过滤与 IPS 纠偏
- `POST /ice/coldchain/ban`：提交冷链温度/干冰遥测并乐观锁发布禁售版次
- `POST /ice/coldchain/release`：发布恢复低温达标版次并清理拦截缓存
- `POST /ice/catalog/canonicalize`：重载冰品 SKU 目录并执行包装规格别名归一
- `POST /ice/metrics/evaluate`：计算禁售过滤后的召回离线指标
- `GET /ice/receipts/list`：查询持久化拦截凭证与禁售版次历史
- `POST /ice/replay/index/publish`：发布不可变的样本+特征召回索引版本
- `POST /ice/replay/index/switch`：原子切换索引绑定（失败自动回退旧版）
- `GET /ice/replay/index/active`：查看当前索引绑定与同版本对齐的样本/特征行
- `POST /ice/replay/experiment/register`：注册不可变的 A/B 实验口径
- `POST /ice/replay/attribution/ingest`：幂等写入点击归因（重复计一次、迟到保留）
- `POST /ice/replay/actions/record`：登记已执行的门店补货动作（保留原口径）
- `POST /ice/replay/conclusion/publish`：按截止快照发布补货结论（证据完整度裁定版本与回切）
- `GET /ice/replay/conclusion/latest`：读取实验最新结论版本
- `GET /ice/replay/conclusions/list`：列出实验全部结论版本
