# Routing 选路底座、O(1) 采样器与多维打分

本文档定义 `control/routing/` 的通用选路基础设施，包括策略注册分发引擎（`RoutingEngine`）、面向大集群的 `O(1)` 候选采样与熔断准入器（`PoolSampler`）以及可插拔多维负载打分器（`LoadScorer`）。本模块不包含任何具体路由策略算法（归 `strategy/`），所有策略共用同一套采样、熔断与凭证签发底座。[控制层总览](overview.md) · [Strategy 设计](strategy.md)

## 核心设计

1. **大集群热路径恒定 `O(1)`**：选路绝不遍历全量 `VariantPool`；优先从后台周期聚合的 `PoolLoadView.preferred_indices` 中无放回随机抽样 `k`（默认 2~4）台候选，读取实时原子 `InstanceLoadView` 并打分。
2. **两级池分层 + 半开恢复探测闭环**：正常流量优先在 `preferred_indices`（健康、未熔断、未超 KV/排队红线）中消化；仅当 `preferred_indices` 无可选候选时才落入 `fallback_indices`（高压节点与冷却已到期的 `Open/HalfOpen` 待探测节点），确保熔断恢复探测与高压兜底天然受控。
3. **熔断探测权原子抢占与异常零泄漏**：按打分从低到高依次尝试 `try_acquire_circuit`；若遇到并发占满的 `HalfOpen` 节点（`RejectHalfOpenBusy`）立即顺延下一候选，绝不阻塞也不把并发流量堆到同一台半开节点上；选定后立即签发 `LoadGuard` 自动回收凭证。
4. **策略注册与模型/角色解耦**：`RoutingEngine` 维护默认策略与按 `(logical_model, PoolRole)` 覆写的策略映射表，允许同一集群内不同模型、不同 P/D 角色独立选用最合适的选路策略。

```mermaid
flowchart LR
    Engine["RoutingEngine (按模型/角色查找策略)"] --> Strat["PrefillStrategy / DecodeStrategy"]
    Strat -->|"1. O(1) 抽样候选 / 指定候选评估"| Sampler["PoolSampler"]
    Sampler -->|"读快照 + PoolLoadView"| State["GatewayState"]
    Sampler -->|"2. 计算实时负载分"| Scorer["LoadScorer"]
    Sampler -->|"3. try_acquire_circuit + LoadGuard"| Inst["InstanceRuntime"]
    Sampler -->|"4. 返回 SelectedInstance"| Strat
```

## 模块分工

| 文件 | 职责 |
| --- | --- |
| `routing/mod.rs` | `RoutingEngine`、`PrefillStrategy` / `DecodeStrategy` trait、`PrefillContext` / `DecodeContext`、`RoutingConfig` 与按模型/角色绑定的策略注册表 |
| `routing/sampler.rs` | `PoolSampler`：`PoolLoadView` 版本校验、`O(1)` 无放回随机抽样、`excluded` 过滤、指定候选评估、熔断准入与 `LoadGuard` 签发 |
| `routing/scorer.rs` | `LoadScorer` trait 与默认多维打分器 `WeightedLoadScorer`（区分 Prefill/Hybrid 与 Decode 权重配置） |

## 选路接口与注册表（`routing/mod.rs`）

### 策略上下文与 Trait
- **`PrefillContext<'a>`**：携带 `logical_model`、`variant`、`pool: &VariantPool`、`pool_view: Option<&PoolLoadView>`、`session_id`、`prefix_tokens`、`excluded`、`now: ClockSnapshot`。
- **`DecodeContext<'a>`**：携带 `variant`、`pool: &VariantPool`、`pool_view: Option<&PoolLoadView>`、`ctx_len`、`excluded`、`now: ClockSnapshot`。
- **`PrefillStrategy: Send + Sync`**：`fn select(&self, ctx: &PrefillContext<'_>, env: &RoutingEnv<'_>) -> Result<SelectedInstance, GatewayError>`。
- **`DecodeStrategy: Send + Sync`**：`fn select(&self, ctx: &DecodeContext<'_>, env: &RoutingEnv<'_>) -> Result<SelectedInstance, GatewayError>`。

`RoutingEngine` 按如下顺序定位策略并执行选路：
1. 从 `GatewayState::snapshot()` 定位目标 `VariantPool`（缺失直接返回 `503 NoAvailableInstance`），读取对应 `PoolLoadView(variant, role)`；
2. 优先查找该 `logical_model` 的自定义策略，未配置则使用集群默认策略；
3. 将只读上下文与 `&RoutingEnv`（持有 `&GatewayState`、`&PoolSampler`、`&dyn LoadScorer`）传入策略，返回 `SelectedInstance`。

## 统一 `O(1)` 采样与准入器（`routing/sampler.rs`）

`PoolSampler` 提供两个核心原语，供所有策略复用：

### 1. `sample_and_acquire`（从池中 `O(1)` 选出最优可用实例）
1. **视图版本对齐**：若 `PoolLoadView` 存在且 `pool_view.snapshot_revision == snapshot.revision`，使用其 `preferred_indices` 与 `fallback_indices`；若后台刷新尚未跟上刚刚重建的拓扑快照，则直接对 `0..entries.len()` 执行无放回随机抽样（同样保持 `O(k)` 常数时间，绝不扫全池）。
2. **两阶段分级采样**：
   - 先从 `preferred_indices` 中跳过 `excluded`，用快速无锁伪随机（`xorshift64*`）无放回抽取最多 `sample_size` 个候选下标（同时结合实例权重 `weight` 做轻度加权或多抽一格）；
   - 读取各候选的 `InstanceLoadView` 并调用 `LoadScorer` 打分，按得分升序尝试 `try_acquire_circuit(now_mono_ms)`；
   - 首个通过熔断准入的候选立即调用 `acquire_load_guard(incoming_tokens)` 签发 `LoadGuard` 并返回；
   - 若 `preferred_indices` 采样全部被 `excluded` 或熔断拒绝，再对 `fallback_indices` 执行同等 `O(k)` 采样与准入；
   - 仍无可用实例时返回 `503 NoAvailableInstance`。

### 2. `try_acquire_specific`（评估并抢占指定候选，供 Session / Prefix 策略调用）
- 给定具体 `instance_id`（如 Session 绑定的 `P1` 或 Prefix 命中的 Top-K 节点）：
  1. 在当前 `VariantPool` 的目标角色切片中通过二分查找（`entries` 已按 `instance_id` 排序，耗时 `O(log N)`）定位 `InstanceEntry`；
  2. 过滤 `excluded` 与 `!load_view.metrics_healthy`；
  3. 仅评估时返回 `(entry, InstanceLoadView, load_score)`；确认选中后调用 `try_acquire_circuit` + `acquire_load_guard` 完成最终抢占。

> **为什么分离“评估”和“抢占”**：Session 迁移与 Prefix 加权需要先比较指定节点与低负载基线候选的得分，再决定选谁；只在最终赢家身上调用 `try_acquire_circuit`，避免误消耗未被选中节点的 `HalfOpen` 唯一探测权。

## 多维负载打分器（`routing/scorer.rs`）

定义统一打分 trait，允许业务按场景替换打分公式：

```rust
pub trait LoadScorer: Send + Sync {
    fn score(&self, view: &InstanceLoadView, role: PoolRole, incoming_tokens: usize, weight: u32) -> u64;
}
```

默认实现 `WeightedLoadScorer` 直接消费对接 `laoyaoInfer` `GET /load` 聚合得到的实时维度，并为 Prefill/Hybrid 与 Decode 分别配置权重组：

| 维度 | 来源 | Prefill / Hybrid 侧重 | Decode 侧重 |
| --- | --- | --- | --- |
| `effective_reqs` | `active + waiting + delta` | 中权重（排队延迟） | 中权重（并发批大小） |
| `effective_tokens + incoming_tokens` | `active_tokens + delta + 本次 token` | **高权重**（Prefill 算力与本次长 prompt 成本） | 中高权重（`ctx_len` 显存/带宽压力） |
| `kv_cache_usage_bps` | 多 DP 域 HBM 最大水位（`0..10000`） | 中高权重 | **高权重**（防 HBM 驱逐/抖动） |
| `dram_usage_bps` | 主机 DRAM KV 卸载水位（`0..10000`） | 低中权重 | 中权重（反映换出压力） |
| `ema_step_latency_us` | 多 DP 域最大步延迟 EMA | 中权重 | **高权重**（直接反映 TPOT 尾延迟） |
| `metrics_stale` | 超过 `metrics_stale_ms` 未更新 | 固定加罚（降权，优先把流量给指标新鲜的节点） | 同左 |
| `weight` | `InstanceSpec.weight`（异构算力权重，默认 100） | 按 `score * 100 / weight.max(1)` 归一化，权重越高的机器同负载下得分越低 | 同左 |
