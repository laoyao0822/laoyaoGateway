# Strategy 可插拔选路策略集

本文档定义 `control/strategy/` 中内置的可插拔选路策略实现，以及策略之间的组合与扩展方式。所有策略均为无内部可变状态的轻量策略对象，通过 `RoutingEnv` 复用 `routing/` 的 `O(1)` 采样器与多维打分器，并通过 `GatewayState` 读写跨网关亲和与前缀状态。[控制层总览](overview.md) · [Routing 设计](routing.md) · [Affinity 设计](../state/affinity.md)

## 核心设计

1. **一策略一文件，面向扩展开放**：每种选路策略独立封装在 `strategy/` 下的单一文件内，新增策略（例如长度分桶、SLO 感知、租户独占池）只需新增文件并在 `StrategyFactory` 注册，不修改既有策略或 `RoutingEngine`。
2. **跨角色复用通用策略，概念收敛**：无状态 P2C 均衡（`p2c.rs`）同时实现 `PrefillStrategy` 与 `DecodeStrategy`，可直接服务不需要亲和/前缀感知的模型或降级模式。
3. **亲和服从均衡，迁移防抖且可无缝拉取热前缀**：Session 亲和绝不做静态绑死；当原节点相对池基线显著过载且冷却期结束时触发带迟滞边界的负载均衡迁移，若旧节点仍健康存活且配置了 `transfer_addr`，自动附带 `RemoteKvHint(MODE_PREFIX_PULL)` 通知新节点通过 RDMA 拉取热前缀 KV。
4. **前缀收益与实时负载联合权衡**：Prefix 缓存命中只给候选节点提供受控的得分折抵，而非无条件把流量灌向热点节点，防止热门系统提示词打爆单台 Prefill。

```mermaid
flowchart TD
    In["Prefill / Hybrid 请求"] --> HasSess{"携带 session_id 且命中有效绑定 P1?"}
    HasSess -->|"是"| SessEval["session.rs: 对比 P1 实时分与池基线 + 红线 + 冷却期"]
    SessEval -->|"未过载或在冷却期"| Stay["原地复用 P1 (续期 TTL)"]
    SessEval -->|"过载且冷却已过"| Migrate["抽样低负载 P2 校验迟滞边界"]
    Migrate -->|"P2 显著更轻"| DoMig["迁移至 P2 + 广播 LWW + 可选 MODE_PREFIX_PULL(P1)"]
    Migrate -->|"全池均忙 (未达迟滞差)"| Stay
    HasSess -->|"否 / P1 不可用"| PrefEval["prefix.rs: 计算稀疏前缀检查点 → 查 Top-K 命中节点"]
    PrefEval -->|"有命中候选"| Joint["与 O(1) P2C 低负载候选联合打分 (负载分 - 命中折抵)"]
    PrefEval -->|"无命中或 prompt 过短"| P2C["p2c.rs: 纯 O(1) P2C 负载均衡"]
    Stay --> Write["统一回写: Session 亲和 / Prefix 索引"]
    DoMig --> Write
    Joint --> Write
    P2C --> Write
```

## 模块分工

| 文件 | 策略类型 | 适用角色 | 核心行为 |
| --- | --- | --- | --- |
| `strategy/mod.rs` | `CompositePrefillStrategy`、`StrategyConfig`、`StrategyKind` | Prefill / Hybrid / 工厂 | 策略配置枚举、按配置构造策略实例、默认 Prefill 组合编排与统一后置回写 |
| `strategy/p2c.rs` | `P2cStrategy` | Prefill / Hybrid / Decode | 纯无状态 `O(1)` P2C 负载均衡（`sample_size` 可配） |
| `strategy/session.rs` | `SessionAffinityPlanner` | Prefill / Hybrid | 动态 Session 查表、池基线过载判定、迟滞迁移、冷却期防抖与 `MODE_PREFIX_PULL` 构造 |
| `strategy/prefix.rs` | `PrefixAwareStrategy`、`resolve_prefix_pull_hint` | Prefill / Hybrid / Decode KV 源 | 链式前缀检查点计算、`PrefixIndex` Top-K 命中查询、与低负载候选联合打分，以及跨实例 `P→P` / 反向 `D→P` 统一 `MODE_PREFIX_PULL` 源推导 |
| `strategy/decode_kv.rs` | `DecodeKvStrategy` | Decode | 严格同 `ModelVariant` 约束下基于 HBM/DRAM 水位、`ctx_len` 与 EMA 步延迟的 P2C 选路 |

## 各策略决策细则

### 1. 纯负载均衡策略：`P2cStrategy`（`p2c.rs`）
- 直接委托 `PoolSampler::sample_and_acquire` 执行两级池 `O(1)` 采样与熔断准入。
- 无亲和读写开销，既可作为独立策略配置给无状态/批处理模型，也作为其他策略无命中时的兜底路径。

### 2. 动态 Session 亲和与迟滞迁移：`session.rs`

针对携带 `session_id` 的请求，执行如下判定流程：

1. **查表与可用性校验**：查询 `SessionAffinityTable::lookup(logical_model, session_id)`。若未命中、命中版本不等于当前 `variant`、或原节点 `P1` 已下线/在 `excluded` 中/指标不健康/熔断拒绝，则走新落位流程（交由下游 Prefix/P2C 选定节点后写入绑定）。
2. **过载判定（`O(1)` 对比池基线）**：读取 `P1` 的实时 `InstanceLoadView` 与 `score_p1`，结合 `PoolLoadView` 的 `p25_load_score`（无视图时跳过相对比较，仅看硬红线）：
   - **硬过载**：`P1.kv_cache_usage_bps >= migrate_hbm_bps`（如 `8800`，即 88%）或 `P1.dram_usage_bps >= migrate_dram_bps`（如 `8500`）；
   - **相对过载**：`score_p1 > p25_load_score * migrate_overload_ratio + migrate_min_delta`（例如超过池 p25 基线 `1.6x + 300`）。
3. **冷却期与迟滞迁移**：
   - 若 `P1` 未触发过载，或 `lookup.in_cooldown == true`（距上次迁移未满冷却窗口，如 30s），且未触及硬拒绝红线 → **原地抢占 `P1`** 并续期 TTL（由 `SessionAffinityTable` 自动节流跨网关广播）。
   - 若 `P1` 过载且冷却期已过 → 从池中排除 `P1` 与 `excluded` 抽样最优低负载候选 `P2`；仅当 **`score_p2 + hysteresis_margin < score_p1`** 时才确认迁移，避免全池同忙时无效来回倒腾；否则仍留在 `P1`。
4. **跨 P 热前缀拉取（`MODE_PREFIX_PULL`）**：
   - 确认 `P1 → P2` 迁移后，若 `P1` 仍在当前 `VariantPool.prefills` 且 `metrics_healthy == true` 且配置了 `P1.transfer_addr = Some(addr)`，为 `P2` 的 `SelectedInstance` 附带 `RemoteKvHint::prefix_pull(addr)`；
   - `laoyaoInfer` 收到 `MODE_PREFIX_PULL` 后会尝试通过 RDMA 从 `P1` 拉取命中的前缀 KV，拉取失败时引擎侧自动回退本地重算，保证正确性。
5. **亲和回写**：调用 `SessionAffinityTable::upsert(logical_model, session_id, variant, chosen_id, is_migration, now)`，原地续期受广播节流保护，迁移或新建立即入队经 `SyncHub` 同步给其它 Peer 网关。

### 3. 链式前缀缓存加权：`PrefixAwareStrategy`（`prefix.rs`）

1. **检查点计算**：当 `prefix_tokens.len() >= min_prefix_tokens`（默认至少 1 个完整 `kv_page_size`，如 64 tokens）时，调用 `compute_prefix_checkpoints(prefix_tokens, pool.kv_page_size, ...)` 生成确定性稀疏检查点。
2. **候选收集**：
   - 从 `PrefixIndex::match_candidates(variant, &checkpoints, top_k)` 取回最长前缀命中的 Top-K（默认 3 台）实例及各自命中 `matched_tokens`；过滤掉不在当前池、在 `excluded`、指标不健康或已超前缀复用 HBM 红线（如 `kv_cache_usage_bps >= prefix_max_hbm_bps`）的节点；
   - 同时通过 `PoolSampler` 从池中 `O(1)` 抽样 `sample_size` 台常规低负载候选作为基线对照组。
3. **联合打分与抢占**：
   - 对每个候选计算有效分：
     ```text
     prefix_bonus   = min(matched_tokens / bonus_unit_tokens * bonus_per_unit, max_prefix_bonus)
     effective_score = load_score.saturating_sub(prefix_bonus)
     ```
   - 合并去重后按 `effective_score` 升序依次尝试 `try_acquire_circuit` + `acquire_load_guard` 抢占首个成功节点。
4. **统一跨实例 `P→P` 与反向 `D→P` `PrefixPull` 推导（`resolve_prefix_pull_hint`）**：
   - 生成阶段完成后（PD 分离模式下在 Decode 实例 `D`，Hybrid 模式下在 Hybrid 实例），执行层通过 `ControlPlane::record_completed_turn` 将完整 `(prompt_tokens + emitted_tokens)` 前缀检查点写入 `PrefixIndex`（天然经 `SyncHub` 跨网关同步）；
   - 选定目标 Prefill 节点 `P_chosen` 后（无论是 Session 原地命中、Session 过载迁移，还是无状态 `PrefixAware` 避热点切到空闲 P），只要 `PrefixIndex` 中存在任意更深前缀匹配且健康暴露 `transfer_addr` 的同版本实例（`Prefill`、`Hybrid` 或 `Decode`），自动为 `SelectedInstance` 附带 `RemoteKvHint::prefix_pull(source.transfer_addr)`，统一激活 `laoyaoInfer` 的多轮 `D→P` 与跨 `P→P` RDMA 前缀拉取；
5. **前缀回写**：选定节点后，若已计算检查点则调用 `PrefixIndex::record_checkpoints` 写入本地倒排表并经 `SyncHub` 同步给其它网关。

### 4. 默认 Prefill 组合策略：`CompositePrefillStrategy`（`strategy/mod.rs`）
- 按顺序编排 **Session 动态亲和/迁移 → Prefix 缓存加权 → P2C 兜底**；
- 无论最终由哪一步选定实例，出口统一执行一次 Session 绑定更新（当携带 `session_id`）与 Prefix 检查点记录（当 prompt 足够长），保证多轮对话即使经历迁移，新节点也能立刻被后续同前缀请求感知。

### 5. Decode 显存/延迟感知均衡：`DecodeKvStrategy`（`decode_kv.rs`）
- 仅在 `ctx.variant` 对应的 `VariantPool.decodes` 中选路（绝不跨权重版本或跨 `kv_compat_id`）；
- 使用 `PoolRole::Decode` 专属打分权重（高权关注 HBM/DRAM 水位、`ema_step_latency_us` 与本次 `ctx_len` 带来的显存增量）经 `PoolSampler::sample_and_acquire` 完成 `O(1)` P2C 选路与 `LoadGuard` 签发。
