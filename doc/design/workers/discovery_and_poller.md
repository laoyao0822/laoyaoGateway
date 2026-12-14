# Discovery 拓扑发现与 Poller 监控拉取

本文档定义 `workers/discovery/`（控制面拓扑同步与本机注册）与 `workers/poller/`（`laoyaoInfer` 实时负载旁路拉取）的详细机制与容错规则。[Workers 总览](overview.md)

## Discovery：拓扑同步与本机租约（`workers/discovery/`）

### 模块分工
- **`discovery/mod.rs`**：定义 `TopologySource` 抽象与 `DiscoveryWorker`，统一将远端全量/增量拓扑写入 `GatewayState`，并对 `TopologyApplyReport.removed_grpc_addrs` 调用 `ChannelPool::evict` 清理死连接。
- **`discovery/etcd.rs`**：生产 `etcd v3` 实现（List-Then-Watch + Compacted 全量重建 + 本机 Lease 保活与生命周期更新）。
- **`discovery/static_cfg.rs`**：本地开发/单机/集成测试静态源，直接将 `GatewayConfig.topology.static_topology` 编译为 `FullTopology` 写入（无外部 etcd 依赖）。

### `etcd` List-Then-Watch 与容错不变量
1. **启动全量 List**：按 `<prefix>/routes/`、`<prefix>/instances/`、`<prefix>/gateways/` 读取当前快照及权威 `header.revision`，调用 `state.replace_topology(rev, full)` 原子发布首份不可变快照。
2. **按 `start_revision = rev + 1` 建立 Watch**：持续监听上述 3 个前缀的 `PUT` / `DELETE` 事件，按 etcd `mod_revision` 汇总为 `TopologyEvent` 批次调用 `state.apply_topology_events(rev, events)`。
3. **Compacted 断档自愈**：若 Watch 因历史压缩（`canceled && compact_revision > 0`）或网络断连中断，带指数退避重连并重新执行一次全量 `List` + `replace_topology`，绝不漏事件。
4. **etcd 失联保快照**：etcd 不可用期间只记录告警并退避重试，**保留内存最后一份可用 `ClusterSnapshot` 继续服务**，不清空健康池。
5. **畸形 JSON 局部隔离**：单条 key 解析失败记录 error 日志并跳过该损坏条目，不打断同一批次其他健康实例/路由的同步。
6. **本机租约注册（`PeerGateway`）**：创建 `lease_ttl_secs`（默认 10s）租约并后台续约，写入 `<prefix>/gateways/<node_id>`；对外暴露 `update_self_lifecycle(PeerLifecycle)` 供 `main.rs` 切换 `Starting → Ready → Draining`，停机时主动 `lease_revoke`。

## Poller：`laoyaoInfer` `GET /load` 旁路拉取（`workers/poller/`）

### 模块分工
- **`poller/http_client.rs`**：基于 `tokio::net::TcpStream` 的轻量零新增依赖异步 HTTP/1.1 客户端，发送 `GET /load HTTP/1.1` + `Connection: close`，受严格连接与读写总超时（默认 `200ms`，对齐 `laoyaoInfer` `MonitorHttpServer`）约束，支持 `Content-Length` 与 EOF 收包，响应体按 `InferLoadPayload` 严格反序列化（缺字段即报错，不静默补默认值）。
- **`poller/mod.rs`**：`MetricsPollerWorker`，按 `poll_interval_ms`（默认 `250ms`）从 `ClusterSnapshot.all_instances` 取出全部带 `metrics_addr` 的 `Serving` / `Draining` 实例，使用有界并发信号量（默认并发上限 `64`）并发拉取：
  - 拉取成功：调用 `entry.runtime.apply_infer_load(&payload, now_mono_ms)`（若 `payload.healthy == false` 立即置 `metrics_healthy = false`，否则覆写多 DP 域聚合指标并归零间隙增量）；
  - 单次拉取失败：累计该实例连续失败次数，达到 `unhealthy_failure_threshold`（默认 `3` 次，防止单次偶发抖动误摘流）后调用 `entry.runtime.mark_metrics_unhealthy()`；
  - 每轮拉取结束后统一调用 `state.refresh_pool_views()` 重建各 `ModelVariant` 的 `PoolLoadView`（正常池/高压池下标与 p25/median 基线）。
