# Runtime 实例软状态、池分层视图与并发计数

本文档定义 `state/runtime/` 的单实例高频软状态、防重复计数模型、受控熔断状态机、大集群 `O(1)` 选路所需的后台池分层视图，以及准入并发计数载体。本模块全部状态仅存于本机内存，不跨网关同步，重启后经首轮探活重建。[数据层总览](overview.md)

## 核心设计

1. **双口径在途计数，消除旁路指标重复叠加**：区分“持续在途总量”与“自上次旁路拉取以来的新增间隙增量”；每次拉回最新 `laoyaoInfer` 负载指标时原子归零间隙增量，避免把同一条在途请求同时算在远端和本地两遍。
2. **熔断状态机收口为受控原子操作**：不暴露裸原子给外部拼接状态，统一处理 `Closed / Open / HalfOpen` 流转，显式兜底半开探测请求被客户端 `Cancelled` 时的令牌归还，杜绝实例永久卡死在半开态。
3. **后台低频聚合分层视图，保证大集群热路径 `O(1)`**：当推理节点扩展到数百台时，不在请求热路径扫描全池；旁路线程每 200~500ms 刷新各 `ModelVariant` 的 `PoolLoadView`（正常池 / 高压池索引 + 负载分位基线），热路径只需 `O(1)` 采样 2~4 台对比实时原子负载。
4. **并发计数与限流策略解耦**：`QuotaStore` 只维护全局及按模型/版本的原子在途计数并签发 `AdmissionPermit` 自动回收凭证，具体限额（如按活跃网关数动态均分）由 `control/` 传入。

```mermaid
flowchart TD
    Poller["workers/metrics_poller (200~500ms)"] -->|"覆写远端指标 + 归零间隙增量"| Inst["InstanceRuntime (全原子)"]
    Guard["control/ LoadGuard (每请求进出)"] -->|"原子增减 in-flight 与间隙增量"| Inst
    Outcome["control/ report_outcome"] -->|"推进熔断状态机"| Inst
    Poller -->|"聚合各池健康/红线分级与基线"| PoolView["PoolLoadView (ArcSwap)"]
    PoolView -->|"O(1) 抽 2~4 台候选 + 查基线"| Control["control/ 多策略选路"]
    Inst -->|"直读选中候选实时负载"| Control
```

## 单实例运行态：`InstanceRuntime`（`instance.rs`）

全部字段采用无锁原子类型，所有时间判断均使用 `StateClock::mono_now_ms()` 单调时钟：

| 分组 | 字段 | 写入方与语义 |
| --- | --- | --- |
| **旁路真实指标** | `remote_running_reqs`, `remote_waiting_reqs`, `remote_active_tokens`, `kv_cache_usage_bps` (`0..=10000`, 多 DP 域 HBM 最大水位), `dram_usage_bps` (`0..=10000`), `ema_step_latency_us` (多 DP 域最大步延迟), `metrics_updated_mono_ms`, `metrics_healthy` | `workers/metrics_poller` 周期拉取 `laoyaoInfer` `GET /load` JSON 覆写；`healthy=false` 或拉取失败时置 `metrics_healthy = false`；超时未更新则判定为 `stale` |
| **间隙增量（防重）** | `delta_since_poll_reqs`, `delta_since_poll_tokens` | 请求进入时由 `LoadGuard` 递增；每次成功写入旁路指标时原子归零（仅清拉取前累计增量） |
| **持续在途总量** | `local_inflight_reqs`, `local_inflight_tokens` | 由 `LoadGuard` 成对增减，旁路指标缺失或 `stale` 时作为独立回退口径 |
| **受控熔断态** | `circuit_state`, `consecutive_failures`, `open_until_mono_ms`, `half_open_probe_inflight` | 仅通过受控方法读写（见下方状态机） |

### 实时负载读取口径（`InstanceLoadView`）

调用 `runtime.load_view(now_mono_ms, stale_threshold_ms)` 一次性读出结构化快照供 `control/` 打分（不限定打分公式，支持多策略自定义权重）：
- **旁路指标新鲜且健康**：`effective_reqs = remote_running + remote_waiting + delta_since_poll_reqs`，`effective_tokens = remote_active_tokens + delta_since_poll_tokens`，附带 `kv_cache_usage_bps`（HBM）、`dram_usage_bps` 与 `ema_step_latency_us`；
- **旁路指标缺失或过期（stale）**：降级为 `local_inflight_reqs` 与 `local_inflight_tokens`，标记 `metrics_stale = true` 供策略降权处理。

### 受控熔断状态机

| 状态 | 放行规则（`try_acquire_circuit`） | 状态转换 |
| --- | --- | --- |
| **`Closed`** | 正常放行 | 连续可重试故障达阈值 `failure_threshold` → 切 **`Open`** 并设置 `open_until = now + open_duration`；任意成功清零连续失败计数 |
| **`Open`** | `now < open_until` 直接拒绝；到期后 CAS 切为 **`HalfOpen`** 并抢占唯一探测权 | — |
| **`HalfOpen`** | 通过 `half_open_probe_inflight.compare_exchange(false, true)` **仅放行 1 条探测请求**，其余并发直接跳过该节点 | 探测成功 → 切 **`Closed`** 并清零失败计数；探测失败 → 重新切 **`Open`** 延长冷却；**探测被客户端 `Cancelled` → 归还 `half_open_probe_inflight = false` 保持 `HalfOpen`**，防止永久锁死 |

`RuntimeStore` 维护 `instance_id -> Arc<InstanceRuntime>`，只在拓扑增删实例和定时 GC 时加短 `RwLock`，热路径直接经 `InstanceEntry.runtime` 解引用，零查表。

## 后台聚合池视图：`PoolLoadView`（`pool_view.rs`）

按 `(ModelVariant, PoolRole[Prefill/Decode])` 维护一份通过 `ArcSwap` 发布的轻量分层视图，由 `workers/metrics_poller`（或拓扑更新后）周期刷新：

| 字段 | 含义与用途 |
| --- | --- |
| `snapshot_revision: u64` | 对应的 `ClusterSnapshot.revision`，确保索引下标与当前快照严格一致（不匹配时安全回退） |
| `preferred_indices: Vec<usize>` | 健康、未熔断、且未触及 KV 红线（如 `< 92%`）与队列高压阈值的“正常可用节点”下标 |
| `fallback_indices: Vec<usize>` | 已触及高压红线但未熔断/未宕机的“兜底节点”下标 |
| `p25_load_score: u64` / `median_load_score: u64` | 当前池内健康节点的分位负载基线，供 `control/` 以 `O(1)` 判断某台亲和节点是否显著偏忙、需触发迁移 |
| `healthy_count: usize` / `open_circuit_count: usize` | 供准入降级与 `/metrics` 观测直接读取 |

- **大集群性能**：即使单个池内有 500 台推理实例，后台每 250ms 聚合并分桶一次耗时 `< 20μs`；请求热路径完全跳过全池扫描，直接从 `preferred_indices` 里按 P2C（或加权采样）抽取 2~4 台读取最新原子值即可。

## 准入并发计数：`QuotaStore`（`quota.rs`）

- 维护 `global_inflight: AtomicUsize` 与按 `logical_model` / `ModelVariant` 分桶的 `Arc<AtomicUsize>`。
- 提供 `try_acquire(logical_model, variant, global_limit, model_limit, variant_limit) -> Result<AdmissionPermit, QuotaReject>`：
  - 使用 CAS 循环校验并原子递增，绝不超限；
  - 任意一道限额失败时立即回滚前面已递增的计数；
  - 成功后签发自动回收凭证 `AdmissionPermit`，离开作用域时成对原子递减，杜绝异常路径名额泄漏。
- 模型或版本下线且在途计数归零后，由 `gc_stale` 从映射表中移除。
