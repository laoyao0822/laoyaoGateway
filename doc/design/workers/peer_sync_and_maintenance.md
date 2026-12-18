# PeerSync 多网关同步与 Maintenance 维护可观测

本文档定义 `workers/peer_sync/`（基于 `proto/peer_sync.proto` 的内部 gRPC 多网关增量互推与重启热恢复）以及 `workers/maintenance/`（周期资源回收与零依赖 Prometheus `/metrics` 导出）。[Workers 总览](overview.md) · [Sync 数据底座](../state/sync.md)

## PeerSync：内部 gRPC 同步与重启热恢复（`workers/peer_sync/`）

### 模块分工
- **`proto/peer_sync.proto`**（`laoyao-proto::sync::v1`）：定义 `PeerSyncService` 三个流式 RPC：`StreamDeltas`、`PullDeltas`、`PullSnapshot`。
- **`peer_sync/codec.rs`**：`state::sync::{SyncRecord, DeltaBatch, SnapshotChunk}` 与 protobuf 报文无损互转。
- **`peer_sync/server.rs`**：`PeerSyncService` gRPC 服务端实现：
  - `StreamDeltas`：循环接收对端推来的 `DeltaBatch`，调用 `state.sync.ingest_remote_batch(&batch, state.now())` 幂等合入各 `SyncDomain`（绝不二次入队广播），并回传 `DeltaAck`（遇到 `IngestOutcome::GapDetected { expected_next_seq }` 时在 `DeltaAck.expected_next_seq` 显式上报缺口起点）；
  - `PullDeltas`：根据 `(boot_epoch, from_seq)` 查询本机 `state.sync.batches_since(boot_epoch, from_seq)`，命中环形缓冲则流式吐出缺失批次，若 `RingGap`（滑出窗口或 `boot_epoch` 不匹配）返回 `Status::out_of_range` 通知对端改拉快照；
  - `PullSnapshot`：调用 `state.sync.export_snapshot(&domains, state.now(), chunk_size)`，逐块流式下发 `SnapshotChunk`，避免单帧 OOM。
- **`peer_sync/client.rs`**：面向每台在线邻居的独立异步推送与补拉任务：
  - **15ms 封批扇出**：主循环每 `flush_interval_ms`（默认 15ms）调用一次 `state.sync.seal_next_batch(max_records)` 封批入环，向每个在线 Peer 任务对应的有界通道（容量如 64）执行非阻塞 `try_send`；**某台慢邻居通道满时只丢弃并触发该邻居重连补齐，绝不阻塞主循环和其他健康邻居**；
  - **缺口自动追平**：Peer 服务端侧检测到 `GapDetected` 时（或在连接恢复时），由接收端主动向该发送端发起 `PullDeltas(boot_epoch, expected_next_seq)` 补齐；若对端返回 `OUT_OF_RANGE` 则自动降级对该邻居发起一次 `PullSnapshot` 反熵；
  - **重启流式热恢复（`bootstrap_from_peers`）**：启动预热阶段从 `ClusterSnapshot.bootstrap_peers(&state.node_id)` 获取按 `started_at_ms` 升序排列的 `Ready` 邻居，受总超时预算（默认 `500ms`）保护依次尝试 `PullSnapshot`，边收边写入 `state.sync.import_snapshot_chunk`；无邻居时立即 `0ms` 返回。
- **`peer_sync/mod.rs`**：`PeerSyncWorker`，统筹启动内部 gRPC Server、动态跟踪 `ClusterSnapshot.peers` 增删每台邻居的独立推送任务，并在 `CancellationToken` 触发时有序停止。

## Maintenance：定时清理与可观测（`workers/maintenance/`）

### 模块分工
- **`maintenance/mod.rs`**：`MaintenanceWorker`，按 `gc_interval_ms`（默认 `15_000ms`）周期调用 `state.gc_stale()`，回收已下线实例软状态、过期/废弃版本的 Session/Prefix 条目、零并发废弃模型配额桶以及不再引用的旧模型文本资产。
- **`maintenance/metrics.rs`**：零外部框架依赖的 Prometheus 文本格式（`text/plain; version=0.0.4; charset=utf-8`）渲染器与可选独立 Admin 路由（`/health`、`/ready`、`/metrics`）：
  - 直接消费 `GatewayState::stats()` 与 `GatewayState::telemetry`（`state/telemetry.rs`）输出完整运维与业务可观测指标（对接 `tai-monitoring`）：
    - 生命周期与拓扑：`laoyao_gateway_lifecycle_state`（0=Starting / 1=Ready / 2=Draining）、`laoyao_gateway_topology_revision`、`laoyao_gateway_active_gateways`、`laoyao_gateway_inflight_requests`（全局与按 `model` 标签）
    - 实例池与同步：`laoyao_gateway_instances_total`、`laoyao_gateway_healthy_pool_entries`、`laoyao_gateway_draining_instances`、`laoyao_gateway_open_circuits`、`laoyao_gateway_cached_assets`、`laoyao_gateway_sync_*`
    - 请求延迟直方图（按 `{model, version}` 拆分）：`laoyao_gateway_ttft_seconds`、`laoyao_gateway_tpot_seconds`、`laoyao_gateway_pd_handoff_duration_seconds`
    - 缓存与用量（按 `{model, version}` 拆分）：`laoyao_gateway_prompt_tokens_total`、`laoyao_gateway_cached_tokens_total`、`laoyao_gateway_cache_write_tokens_total{ttl_tier="5m"|"1h"}`、`laoyao_gateway_completion_tokens_total`、`laoyao_gateway_cache_hit_ratio`
    - 韧性与错误码分布（按 `{model, version}` 拆分）：`laoyao_gateway_pre_first_token_retries_total`、`laoyao_gateway_requests_total{status_code,error_type}`
  - 当配置 `admin_listen_addr` 时，由独立内网端口仅暴露 `/health`、`/ready`、`/metrics`（公网端口关闭 `/metrics`）；未配置时自动挂载到主 HTTP 端口免鉴权暴露。
