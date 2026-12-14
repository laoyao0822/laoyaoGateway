# 旁路后台线程（Workers）、配置与启停编排设计

本文档定义 `laoyaoGateway` 旁路后台线程（`workers/`）、配置层（`config/`）、主程序启停生命周期（`main.rs`）以及与 `laoyaoDaemon` 共享的 `etcd` 控制面契约。所有旁路任务均独立于请求主路径异步运行，单向或受控读写 [GatewayState](../state/overview.md)，绝不阻塞 1000 RPS 推理主链路。[核心架构](../../../coredesign.md) · [数据层设计](../state/overview.md) · [控制层设计](../control/overview.md)

## 核心设计

1. **严格 2 层扁平结构**：`workers/` 仅含 `mod.rs`（统一生命周期编排）和 4 个正交子目录（`discovery/`、`poller/`、`peer_sync/`、`maintenance/`）；`config/` 负责配置加载与启动前 Fail Fast 强校验。
2. **纯 Rust 最小依赖**：仅引入 `toml`（配置解析）与 `etcd-client`（与 `tonic 0.12` 同栈的纯 Rust 原生 etcd v3 客户端）；`laoyaoInfer` `/load` 探活、内部 `PeerSyncService` 与 Prometheus `/metrics` 全部基于现有栈零额外依赖实现。
3. **四步预热门控，拒绝“空表冷接流”**：启动默认处于 `Starting`（`/ready` 返回 `503`），必须依次完成首份拓扑与资产加载、首轮 `laoyaoInfer` 负载探活、可选邻居快照热恢复，方才切换 `Ready` 并对外放行。
4. **优雅摘流与确定性退出**：收到 `SIGTERM`/`SIGINT` 后立即切换 `Draining`（同步更新本机 etcd 租约并让 `/ready` 返回 `503`），等待存量在途并发归零（受超时上限保护）再有序终止全部后台任务并撤销租约。

```mermaid
flowchart TD
    Cfg["config/ (TOML 加载 + Fail Fast 校验)"] --> Main["main.rs 启停编排"]
    Main -->|"1. 绑定监听端口 (Starting: /ready=503)"| Net["HTTP(S) / 可选 Admin / PeerSync gRPC"]
    Main -->|"2. 预热阶段"| Warm["① 首份拓扑+资产 → ② 首轮 /load 探活 → ③ 邻居热恢复"]
    Warm -->|"3. set_ready + etcd Ready"| Ready["正式服务 (/ready=200)"]
    Main -->|"4. 常驻后台任务"| Workers

    subgraph Workers["workers/ (BackgroundWorkers)"]
        Disc["discovery/ (etcd Watch / Static · 本机租约 · 清理死连接)"]
        Poll["poller/ (并发拉取 laoyaoInfer GET /load · 刷新 PoolLoadView)"]
        Sync["peer_sync/ (内部 gRPC 15ms 推流 · 跳号追平 · 快照恢复)"]
        Maint["maintenance/ (周期 gc_stale · Prometheus /metrics)"]
    end

    Workers -->|"写入/维护"| State["state/ (GatewayState)"]
    Disc -->|"evict 下线地址"| Pool["execution/transport ChannelPool"]
```

## 模块分工

| 模块 / 文件 | 核心职责 | 详细设计 |
| --- | --- | --- |
| **`config/mod.rs` + `validate.rs`** | 根配置 `GatewayConfig`（TOML 解析 + 关键环境变量覆写）与启动前强校验（监听地址、API Key 非空、Static 与 Etcd 互斥、配额与超时合法性） | 本篇 |
| **`workers/mod.rs`** | `BackgroundWorkers` 编排器：承接冷启动预热、拉起常驻任务、通过统一 `CancellationToken` 协调停机 | 本篇 |
| **`workers/discovery/`** | `TopologySource` 抽象、`etcd` List-Then-Watch 与本机 Lease 注册、本地静态拓扑模式、拓扑变更后清理下线 `ChannelPool` 连接 | [Discovery 与 Poller](discovery_and_poller.md) |
| **`workers/poller/`** | 零依赖异步 HTTP/1.1 `GET /load` 客户端、周期并发拉取全部 `Serving/Draining` 实例负载并刷新 `PoolLoadView` | [Discovery 与 Poller](discovery_and_poller.md) |
| **`workers/peer_sync/`** | `proto/peer_sync.proto` 内部 gRPC 服务端/客户端、15ms 批量扇出、慢邻居隔离断连重连、跳号追平与重启流式热恢复 | [PeerSync 与 Maintenance](peer_sync_and_maintenance.md) |
| **`workers/maintenance/`** | 周期性 `state.gc_stale()` 资源回收，以及零依赖 Prometheus 文本格式 `/metrics` 导出 | [PeerSync 与 Maintenance](peer_sync_and_maintenance.md) |

## 与 `laoyaoDaemon` 共享的 `etcd` 控制面契约

为保证后续 `laoyaoDaemon`（Agent + Controller）与 `laoyaoGateway` 零摩擦协同，`etcd` Key 命名空间严格读写隔离：

| Key 前缀 | 写入方 | 租约策略 | 读取方 | Value（JSON Schema） |
| --- | --- | --- | --- | --- |
| `<prefix>/routes/<logical_model>` | `laoyaoDaemon Controller` | 无租约（持久） | `laoyaoGateway` Watch | `LogicalModelSpec` |
| `<prefix>/instances/<instance_id>` | `laoyaoDaemon Agent` | 实例级 Lease（如 10s TTL） | `laoyaoGateway` Watch | `InstanceSpec`（含 `grpc_addr`、`metrics_addr`、`transfer_addr`、`node_id`） |
| `<prefix>/gateways/<node_id>` | `laoyaoGateway` 自身 | 本机 Lease（如 10s TTL） | 其他 `laoyaoGateway` Watch | `PeerGateway`（含 `sync_grpc_addr`、`lifecycle`、`started_at_ms`） |
| `<prefix>/nodes/*`、`<prefix>/desired/*`、`<prefix>/leader/*` | `laoyaoDaemon` 内部私有 | — | **Gateway 不 Watch** | `laoyaoDaemon` 内部调度状态 |

> 默认 `<prefix>` 为 `/laoyao`（可通过配置自定义，支持单套 etcd 隔离多套环境）。`InstanceSpec.metrics_addr` 统一存 `laoyaoInfer --monitor.monitor_address`（纯 `host:port`，如 `10.0.0.1:9090`，不带路径）；`InstanceSpec.transfer_addr` 对齐 `--kv_transfer.advertise_address`（未启用 NIXL 时为 `null`）。

## 启动与优雅停机时序（`main.rs`）

### 冷启动序列
1. 解析 `--config <path>`（或环境变量 `LAOYAO_GATEWAY_CONFIG`），执行 `GatewayConfig::validate()`，任意非法配置立即 Fail Fast 退出。
2. 构造 `GatewayState`（初始 `Starting`）、`GatewayControlPlane`、`GrpcInferClient`、`TextRunner`、`PipelineOrchestrator`。
3. 拉起外部业务 HTTP 端口（及可选独立 `admin_listen_addr` 观测端口）和可选内部 `PeerSyncService` gRPC 端口。
4. 执行四步预热：
   - **拓扑与注册**：拉取首份 `FullTopology` 写入 `GatewayState` 并加载模型文本资产；`etcd` 模式下注册本机为 `PeerLifecycle::Starting`。
   - **首轮探活**：并发向全量实例拉取首轮 `GET /load` 并调用 `state.refresh_pool_views()`。
   - **亲和热恢复**：若存在其他 `Ready` 邻居网关，在总超时预算（默认 500ms）内从最老邻居流式 `PullSnapshot` 恢复亲和表；无邻居则 `0ms` 跳过。
   - **开放接流**：调用 `state.set_ready()` 并将本机 `etcd` 记录切换为 `PeerLifecycle::Ready`，`/ready` 立即返回 `200`。
5. 启动常驻后台 workers，等待 `SIGTERM` / `SIGINT`。

### 优雅停机序列
1. 捕获退出信号 → 立即 `state.start_draining()` 并将本机 `etcd` 置为 `PeerLifecycle::Draining`（`/ready` 立即返回 `503`，新请求被拒绝且不再发起重试）。
2. 轮询等待 `state.runtime.quotas.global_inflight() == 0`（受 `graceful_shutdown_timeout_ms` 上限保护）。
3. 触发根 `CancellationToken` 取消全部后台 workers、停止接受新 HTTP/gRPC 连接并撤销本机 `etcd` 租约。
