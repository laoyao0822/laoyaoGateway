# 数据层（State）总体设计

本文档定义 `laoyaoGateway` 数据层（`state/`）的职责边界、子目录结构、多网关一致性分层、双时钟规则与并发访问契约。数据层是集群全部共享状态的唯一内存底座，不做网络 I/O（归 `workers/`），也不写死具体调度策略（归 `control/`）。[核心架构](../../../coredesign.md) · [功能总览](../../features.md)

## 核心设计

数据层围绕四个核心原则组织：

1. **按一致性等级与变化频率拆分为 4 个一级子目录**：将低频强一致的控制面拓扑（`topology/`）、毫秒级高频单机运行态（`runtime/`）、跨网关同步恢复底座（`sync/`）以及首批可选路由亲和状态域（`affinity/`）彻底隔离，各域内部无环依赖。
2. **1000 RPS 热路径零全池扫描、近零锁争用**：控制面快照靠 `ArcSwap` 无锁整包读，实例负载与并发计数全原子操作；大集群节点多时通过后台聚合分层视图将单请求候选评估稳定在 `O(1)`（仅访问 1~6 台实例）。
3. **跨网关同步框架与具体策略域解耦**：`sync/` 作为一等公民提供插件化 `SyncDomain` 契约，支持运行期长连接增量互推、短时断链追平与重启流式热恢复；未来新增任意跨网关策略状态只需接入该接口，无需改动传输层。
4. **双时钟严格隔离，免疫 NTP 回拨与跨机漂移**：本机倒计时（熔断窗口、指标过期、迁移冷却、本地 TTL）一律使用进程单调时钟；墙上 UTC 时间仅用于多网关 LWW 冲突裁决，并在合入时截断异常超前偏移。

```mermaid
flowchart TD
    Workers["workers/ (etcd Watch · Infer 指标 · Peer gRPC · 定时维护)"]
    Control["control/ (准入 · 灰度 · 多策略 P/D 均衡与迁移 · 熔断)"]

    subgraph State["state/ (GatewayState 聚合总入口)"]
        Mod["mod.rs (LifecycleState · StateClock · StateStats · 统一 GC)"]
        Topo["topology/ (TopologyDraft · ClusterSnapshot · ModelAssetStore)"]
        Rt["runtime/ (InstanceRuntime · PoolLoadView · QuotaStore)"]
        Sync["sync/ (SyncHub · SyncDomain · DeltaRingBuffer)"]
        Aff["affinity/ (SessionAffinityTable · PrefixIndex)"]
    end

    Workers -->|"写入拓扑 / 指标 / 远端同步"| Mod
    Control -->|"无锁快照 · 原子计数 · 局部查表"| Mod
    Mod --> Topo
    Mod --> Rt
    Mod --> Sync
    Mod --> Aff
    Topo -->|"复用 Arc 实例软状态"| Rt
    Aff -->|"实现 SyncDomain 注册"| Sync
```

## 内部模块分工

| 子目录 / 文件 | 一致性定位 | 职责范围 | 详细设计 |
| --- | --- | --- | --- |
| **`mod.rs`** | 进程级聚合 | `GatewayState` 总入口、`LifecycleState` 启停门控、双时钟 `StateClock`、统一 GC 编排与只读观测视图 `StateStats` | 本篇 |
| **`topology/`** | 强一致真值（`etcd` 驱动） | 写侧草稿（全量/增量 + 单调 `revision`）、读侧不可变快照 `ClusterSnapshot`、模型文本资产并发单飞缓存 | [Topology 设计](topology.md) |
| **`runtime/`** | 单机高频软状态（不跨机） | 单实例实时负载与去重间隙增量、受控熔断状态机、后台聚合分层视图 `PoolLoadView`、并发准入计数 `QuotaStore` | [Runtime 设计](runtime.md) |
| **`sync/`** | 多网关最终一致底座 | `SyncDomain` 插件协议、`SyncHub` 编排、`boot_epoch/seq` 断档检测、`DeltaRingBuffer` 追平、内部 gRPC 流式恢复契约 | [Sync 设计](sync.md) |
| **`affinity/`** | 可选策略域（接入 `sync/`） | 动态 Session 版本锁定与过载迁移表、按 `ModelVariant` 分桶的扁平链式 Prefix 倒排表 | [Affinity 设计](affinity.md) |

## 并发模型与锁边界

| 子模块 | 热路径操作（1000 RPS） | 低频写 / 后台操作 | 并发机制 |
| --- | --- | --- | --- |
| **`topology/`** | `ArcSwap::load()` 读快照与挂好的资产/软状态 | `etcd` 全量/增量重建快照、异步加载新模型资产 | 读：零锁；写：`tokio::sync::Mutex` 串行 |
| **`runtime/`** | `O(1)` 读 `PoolLoadView` + 2~6 台原子负载、CAS 扣并发 | `metrics_poller` 覆写指标并刷新分层视图、GC | 全原子 + `ArcSwap`（仅拓扑增删实例时短 `RwLock`） |
| **`sync/`** | 本地变更入队（队满 `Drop-Oldest`，零阻塞） | `peer_sync` 每 15ms 打包推送、断链补拉、重启分块恢复 | 有界队列短锁 + `DeltaRingBuffer` 短 `RwLock` |
| **`affinity/`** | 查 Session / 查稀疏 Prefix 检查点、写入本地变更 | `peer_sync` 远端 LWW 合入、定时 TTL/下线清理 | 16 分片短 `RwLock`（纯内存微秒级操作） |

## 聚合入口：`GatewayState` 核心机制

### 1. 网关生命周期门控（`LifecycleState`）

通过单个原子状态控制 `/ready` 探针与准入放行，保证重启节点绝不带着空状态硬接流量：

| 状态 | `/ready` 返回 | 准入行为 | 切换时机 |
| --- | --- | --- | --- |
| **`Starting`** | `503` | 拒绝外部推理请求 | 进程启动默认态；依次完成 `etcd` 首份拓扑、模型资产加载、首轮 `laoyaoInfer` 探活、可选邻居亲和热恢复 |
| **`Ready`** | `200` | 正常承接流量 | 上述预热完成后由启动编排显式调用 `set_ready()` |
| **`Draining`** | `503` | 拒绝新请求，放行存量在途请求跑完 | 收到 `SIGTERM` 优雅停机信号时调用 `start_draining()` |

### 2. 双时钟封装（`StateClock`）

- **`mono_now_ms()`**：基于进程启动时刻 `Instant` 计算的单调递增毫秒数，用于全部本机超时与倒计时（熔断窗口、指标过期、迁移冷却、本地 TTL），免疫系统 NTP 校时回拨。
- **`wall_now_ms()`**：UTC 墙上毫秒时间戳，仅用于跨 Gateway `SyncRecord` 的 LWW 版本戳比较；同时支持测试注入可控时钟，无需在单元测试中真实 `sleep`。

### 3. 统一清理与只读观测（`gc_stale` / `StateStats`）

- **`gc_stale()`**：后台维护线程周期触发，以当前 `ClusterSnapshot` 的存活实例与活跃 `ModelVariant` 为基准，一次性联动清理 `runtime`（下线实例与废弃模型计数）、`affinity`（过期条目、下线实例绑定、废弃版本整桶卸载）和 `assets`（不再引用的旧模型资产）。
- **`StateStats`**：无锁/轻量聚合当前 `lifecycle`、拓扑 `revision`、在线 Peer 数、全局与分模型在途并发、健康/高压/熔断/`Draining` 实例数、各同步域条目数及广播丢弃计数，直接供旁路 `/metrics` 导出。

## 对外依赖与策略解耦

- **`state/` 不决定选路策略**：`control/` 可按模型与 P/D 角色自由选用纯负载均衡（仅读 `topology/` + `runtime/`）、动态 Session 亲和迁移、Prefix 加权或未来新增的自定义策略；新增跨网关策略状态只需实现 `SyncDomain` 并列挂入 `GatewayState` 即可。
