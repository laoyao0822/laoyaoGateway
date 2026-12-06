# Affinity 可选路由亲和策略域（Session 迁移与链式 Prefix）

本文档定义 `state/affinity/` 下首批接入 `SyncDomain` 的两个可选路由亲和状态域：`SessionAffinityTable`（动态 Session 版本锁定与过载迁移）和 `PrefixIndex`（扁平链式块哈希前缀倒排表）。两者均为软路由提示，不启用亲和策略的模型或纯负载均衡场景可直接绕过，不影响扩展其他路由策略。[数据层总览](overview.md) · [多网关同步设计](sync.md)

## 核心设计

1. **动态负载落位 + 迟滞迁移，淘汰静态哈希环**：新会话首次到来时按实时负载落位而非盲目哈希；已有会话优先复用原节点 KV Cache，一旦原节点过载/熔断/摘流则平滑迁移至空闲节点并**更新映射**，后续轮次留在新节点，配合迁移冷却期杜绝乒乓抖动。
2. **按 `(logical_model, session_id)` 跨灰度锁定权重版本**：在入口 `admit_and_resolve_variant` 阶段就能查出该会话绑定的 `ModelVariant`，避免灰度分流期间同一多轮对话在 `v1`/`v2` 之间反复切换导致缓存失效与回复风格突变。
3. **扁平链式块哈希替代 RadixTree**：对齐 `laoyaoInfer` 自身的链式页哈希思想（[PrefixManager 设计](../../../../laoyaoInfer/docs/design/kv_manager/prefix-manager.md)），用固定种子递推块哈希扁平表替代树结构，零节点分裂、零树锁，天然支持有界淘汰与多网关 LWW 同步。
4. **前密后疏稀疏采样，兼容超长上下文**：对 128K/1M 长上下文不做逐页全量写入，按确定性里程碑采样将单请求检查点封顶在 `<= 64` 个，兼顾公共 System Prompt 命中精度与内存、广播带宽可控。

```mermaid
flowchart TD
    Req["Prefill 选路请求 (logical_model, session_id, prompt_tokens)"] --> HasSess{"是否携带 session_id"}
    HasSess -->|"是"| LookS["1. 查 SessionAffinityTable (O(1))"]
    LookS -->|"命中且冷却/负载正常"| HitS["直接复用 P_cur (滑动续期)"]
    LookS -->|"未命中或触发过载迁移"| PickNew["2. 查 PrefixIndex (最多 4 候选) + PoolLoadView P2C (2 候选)"]
    HasSess -->|"否"| PickNew
    PickNew --> Score["仅对 2~6 台候选综合打分择优"]
    Score --> Update["回写 Session 落位/迁移 + Prefill 后写入 Prefix 提示 (异步推 Peer)"]
```

## 动态 Session 亲和与迁移表：`SessionAffinityTable`（`session.rs`）

### 数据结构与分片隔离

采用 **16 分片短 `RwLock<HashMap>`**（纯内存微秒级操作，无外部锁依赖）：
- **Key**：`(logical_model: String, session_id: String)`
- **Value（`SessionEntry`）**：

| 字段 | 含义与作用 |
| --- | --- |
| `variant: ModelVariant` | 该会话锁定的模型与权重版本（供入口阶段优先复用同一灰度版本） |
| `instance_id: String` | 当前归属的 Prefill（或 Unified）实例 ID |
| `stamp: Stamp` | 跨网关 LWW 版本戳（`wall_ts_ms + node_hash`） |
| `expires_at_mono_ms: u64` | 本机单调时钟过期时刻（滑动续期） |
| `last_migrated_mono_ms: u64` | 上次发生迁移的单调时刻，用于 `migration_cooldown_ms` 冷却期防乒乓 |
| `last_broadcast_mono_ms: u64` | 上次向 Peer 广播的单调时刻，用于滑动续期广播节流 |

### 核心读写与生命周期规则

1. **查询与滑动续期（`lookup`）**：
   - 未过期时返回 `(variant, instance_id, in_cooldown)`；
   - 命中后顺手延长本地 `expires_at_mono_ms = now_mono + session_ttl_ms`；
   - 仅当距离 `last_broadcast_mono_ms` 超过 `session_ttl_ms / 4` 时才补发一次轻量续期广播，避免高频续期刷屏 Peer 通道。
2. **落位与迁移写入（`bind_local`）**：
   - 新会话首次落位：写入新条目并推 `SyncRecord` 到本地待广播队列；
   - 迁移覆写（`instance_id` 变更）：更新 `instance_id`、`variant`、`last_migrated_mono_ms = now_mono` 与新 `Stamp`，立刻入队广播给其他 Gateway，确保 10~20ms 内全集群同步新归属。
   - **迁移判定归 `control/`**：当原节点宕机、`Draining`、熔断或超 KV 硬红线时无视冷却期立即迁移；当原节点仅因软负载偏高（对比 `PoolLoadView.p25_load_score` 超迟滞倍数）时，仅在冷却期外才触发迁移。
3. **远端合并（`SyncDomain::apply_remote_deltas`）**：
   - 按截断后 `Stamp` 执行 LWW 比较；远端较新时覆盖本地并换算 `expires_at_mono_ms = now_mono + remaining_ttl_ms`，**绝不重新写入广播队列**。
4. **淘汰与下线清理（`gc`）**：
   - 清理过期条目、清理 `instance_id` 不在当前活跃快照中的失效绑定；超过 `max_session_entries`（如 `100_000`）时按最旧访问时间批量淘汰。

## 扁平链式块哈希表：`PrefixIndex`（`prefix.rs`）

### 链式稀疏检查点算法

为控制 128K~1M 上下文的 CPU、内存与 Peer 广播成本，采用纯函数确定性链式哈希 `compute_prefix_checkpoints(variant, prompt_tokens)`：
- 使用固定种子 64-bit 递推哈希（以 `variant` 命名空间为根），绝不使用随机种子 `DefaultHasher`，保证多台 Gateway 算出完全一致的块哈希；
- **前密后疏步进规则（默认可配）**：
  - 前 `8,192` tokens：每 `256` tokens 生成 1 个检查点（共 32 个，精细覆盖常见 System Prompt 与工具声明）；
  - `8,192 ~ 73,728` tokens：每 `2,048` tokens 生成 1 个检查点（共 32 个）；
  - 单条请求检查点总数严格封顶 `<= 64` 个，计算耗时仅数微秒。

### 存储结构与 `O(1)` 深度匹配

- **按 `ModelVariant` 分桶隔离**：外层按 `ModelVariant` 隔离，内层 16 分片 `HashMap<u64, SmallHitList>`，每块哈希最多记录最近命中的 `K = 4` 台 `(instance_id, stamp, expires_at_mono_ms)`。某个版本彻底下线时直接 `O(1)` 整桶卸载。
- **深度匹配（`match_prefix_depths`）**：拿到请求检查点序列 `[H_0, H_1, ..., H_m]` 后**从深到浅**查表；某台实例首次出现时的位置对应其估算最长前缀命中 token 数，返回少量候选实例及命中深度（最多汇总给 `control/` 与 P2C 候选合并打分）。
- **紧凑同步**：一条 Prefill 完成后写入本地，仅打包成 **1 条**紧凑 `SyncRecord`（携带 `variant + instance_id + checkpoints`）放入有界队列（满时 `Drop-Oldest`），避免写放大。

### 演进边界（对接 `laoyaoInfer` 真实 KV 事件）

- **P0 阶段（近似软提示）**：Gateway 在 Prefill 完成后登记命中并配较短 TTL（如 3~5 分钟）；因 Gateway 不感知 `laoyaoInfer` 内部 Full/SWA/KDA 混合缓存组的实时驱逐，前缀命中只作为选路加分权重，绝不压过节点过载保护。
- **后续演进（精确视图）**：若 `laoyaoInfer` 后续暴露 `BlockPublished / BlockEvicted` 事件流或接入 `laoyaoKVStore` 全局索引，只需将分块与哈希对齐 `laoyaoInfer` 的 `BlockHashChain` 并接入 `apply_evict` 删除接口，`PrefixIndex` 与上层选路接口无需重构。
