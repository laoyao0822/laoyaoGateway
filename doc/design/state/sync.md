# Sync 多网关增量同步与重启热恢复底座

本文档定义 `state/sync/` 的插件化同步协议、短时增量缓冲、重启流式热恢复机制，以及多台对等 Gateway 之间的内部 gRPC 传输契约。本模块是跨网关软状态的通用底座，与具体路由策略域彻底解耦，确保后续新增任意跨网关共享状态无需改动传输层。[数据层总览](overview.md)

## 核心设计

1. **同步通道与业务状态域彻底解耦（`SyncDomain` 插件化）**：任何需要跨 Gateway 共享的软状态（今天是 `SessionAffinityTable`、`PrefixIndex`，未来可扩展新策略状态、热点标记等）只需实现统一的 `SyncDomain` trait 并注册进 `SyncHub`，自动获得增量推送、断链补齐与重启恢复能力。
2. **复用现有 `tonic` gRPC 长连接与流式能力**：独立内部端口（不对外暴露）运行 `PeerSyncService`，借助 HTTP/2 单连接多路复用、Keepalive 保活、protobuf 紧凑编码与 Server Streaming，零新增外部依赖且大快照分块传输不 OOM。
3. **三阶段闭环（重启热恢复 + 长流增量互推 + 闪断按序号追平）**：每批次携带 `(origin_node_id, boot_epoch, seq)`，接收端自动识别邻居重启与网络跳号；发送端保留短时 `DeltaRingBuffer`，网络抖动闪断时毫秒级补拉缺口，超出窗口才按域降级拉快照反熵。
4. **严格防回环、防时钟污染、防冷启动死锁**：远端合入的数据绝不二次入队广播；记录统一传相对剩余 TTL（`remaining_ttl_ms`），LWW 墙上时间带未来偏移截断；全集群同时冷启动检测不到 `Ready` 邻居时 `0ms` 跳过，绝不互相干等。

```mermaid
flowchart LR
    subgraph GW1["Gateway-A (发送 / 快照源)"]
        DomA["SyncDomain 集合 (session / prefix / 未来扩展)"]
        HubA["SyncHub (boot_epoch + seq)"]
        RingA["DeltaRingBuffer (近几秒批次)"]
        DomA -->|"1. drain_deltas"| HubA
        HubA -->|"存入追平缓冲"| RingA
    end

    subgraph GW2["Gateway-B (接收 / 重启节点)"]
        HubB["SyncHub (PeerCursor 检跳号)"]
        DomB["SyncDomain 集合 (远端合入不回环)"]
        HubB -->|"apply_remote / import_chunk"| DomB
    end

    HubA -->|"gRPC StreamDeltas 双向长流 (10~20ms)"| HubB
    HubB -.->|"Ack 报告 seq 跳号"| HubA
    RingA -.->|"gRPC PullDeltas 闪断补齐"| HubB
    DomA -.->|"gRPC PullSnapshot 重启流式分块恢复"| HubB
```

## 插件契约与通用记录（`protocol.rs`）

### `SyncDomain` 接口

| 方法 | 调用时机 | 语义与不变量 |
| --- | --- | --- |
| `domain_id() -> &'static str` | 注册与路由分发 | 全局唯一域标识（如 `"session_affinity"`、`"prefix_index"`） |
| `drain_deltas(max_items) -> Vec<SyncRecord>` | 运行期每 15ms | 仅吐出**本机新产生**的待广播变更（队满时本域内部 `Drop-Oldest`，绝不阻塞业务热路径） |
| `apply_remote_deltas(records, clock)` | 收到远端批次 | 按各域自身幂等合并规则合入（如 LWW / Bounded-Set），**严禁写回本地广播队列** |
| `export_snapshot(clock, chunk_size) -> Vec<SnapshotChunk>` | 响应邻居重启/反熵 | 仅导出当前未过期且有效的条目，按批次切块 |
| `import_snapshot_chunk(chunk, clock)` | 重启恢复/反熵接收 | 幂等合入分块，支持与同时到达的增量乱序叠加 |

### 通用记录与时钟安全（`SyncRecord` / `Stamp`）

- **`Stamp { wall_ts_ms: u64, node_hash: u64 }`**：LWW 冲突裁决键，先比 `wall_ts_ms`，同毫秒再比 `node_hash`，保证任意两台 Gateway 以任意顺序合入得到 100% 相同结果。
- **未来时钟偏移截断**：合入远端记录前检查 `wall_ts_ms`，若超前本机墙上时间超过阈值（默认 `+3000ms`），截断至 `local_wall_ms + 3000ms` 并累加异常告警计数，防止单台 NTP 异常节点永久锁死全集群 LWW 版本。
- **相对剩余 TTL（`remaining_ttl_ms`）**：传输层不传绝对过期时刻，只传剩余有效毫秒数；接收端落地时直接换算为 `local_mono_now + remaining_ttl_ms`，彻底消除跨机时钟偏差对过期判定的影响。

## 增量缓冲与 `SyncHub` 编排（`ring.rs` / `mod.rs`）

- **`DeltaRingBuffer`（`ring.rs`）**：
  - 双重有界上限（如最多保留 `512` 批且总字节 `<= 16MB`），超限时 `Drop-Oldest` 并推进 `oldest_seq`；
  - `range_from(from_seq)`：若 `from_seq >= oldest_seq`，直接返回缺失批次列表供毫秒级追平；若已滑出窗口则返回 `Err(RingGap)`，指示接收端走按域 `PullSnapshot` 反熵。
- **`SyncHub`（`mod.rs`）**：
  - 每次进程启动生成唯一 `boot_epoch` 与从 `1` 递增的 `seq`；
  - 维护每台在线邻居的游标 `PeerCursor { boot_epoch, last_seen_seq }`：
    - `batch.boot_epoch != cursor.boot_epoch`：识别到邻居已重启，重置游标并接受当前批次；
    - `batch.seq == cursor.last_seen_seq + 1`：正常连续，直接按 `domain_id` 分发合入；
    - `batch.seq > cursor.last_seen_seq + 1`：先把当前批次幂等合入，同时在 `DeltaAck` 中上报 `expected_next_seq`，触发追平。

## 内部 gRPC 传输协议（`proto/peer_sync.proto`，由 `workers/peer_sync` 承载）

独立内部端口（如 `:9100`）提供 3 个 RPC，完全复用 HTTP/2 长连接与 Keepalive：

| RPC | 流模式 | 职责与背压/容错规则 |
| --- | --- | --- |
| `StreamDeltas` | 双向长流 | 对每台在线 Peer 维持 1 条常驻流，每 15ms（或本地写唤醒）扇出 `DeltaBatch`，收 `DeltaAck`；**某台慢邻居发送缓冲满时只断开并重连该邻居，绝不阻塞其他邻居与主路径** |
| `PullDeltas` | 服务端流 | 闪断重连或检测到 `seq` 跳号时，按 `(boot_epoch, from_seq)` 增量补拉缺失批次 |
| `PullSnapshot` | 服务端流 | 重启热恢复或追平超出缓冲窗口时，按指定 `domains` 流式拉取分块快照（每块 64~256KB） |

### 重启热恢复流程（`Starting -> Ready` 门控前执行）

1. 从 `ClusterSnapshot.peers` 过滤出 `lifecycle == Ready` 且排除自身的在线邻居，按 `started_at_ms` 升序排列（**优先选择运行最久、状态最热的老节点**）。
2. 若列表为空（全集群冷启动或单机部署），立即跳过恢复继续启动，零阻塞。
3. 依次尝试向候选邻居发起 `PullSnapshot`，边收分块边写入 `SyncHub`，受总超时预算（默认 `500ms`）保护；某邻居连接失败或超时则自动切下一个邻居重试；若单域超时仍允许其余已恢复域与本机正常上线（优雅降级）。

> **规模扩展预留**：3~4 台网关时采用 1 跳全连接星型直推（每机仅 2~3 条长连接）；未来集群扩展至数十台时，只需替换 `workers/peer_sync` 的分发策略（如 Fan-out Gossip 或外部共享存储），`state/sync/` 与全部 `SyncDomain` 无需改动。
