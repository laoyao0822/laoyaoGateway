# Topology 强一致拓扑快照与模型资产缓存

本文档定义 `state/topology/` 的写侧拓扑草稿、读侧不可变集群快照、多版本资产去重缓存，以及异常隔离与连接池摘除联动规则。本模块不直接依赖 `etcd` 客户端，统一通过内存事件接口承接静态配置或 `workers/etcd_sync` 推送。[数据层总览](overview.md)

## 核心设计

1. **写侧草稿 + 读侧不可变快照严格分离**：写路径在 `TopologyDraft` 上串行合并全量/增量事件，再整包编译出不可变 `ClusterSnapshot` 通过 `ArcSwap` 原子发布；单条请求在 Prefill 与 Decode 阶段始终读到同一份一致视图，零锁且无拓扑撕裂。
2. **单调 `revision` 校验，杜绝乱序回退**：写路径经 `tokio::sync::Mutex` 串行化，拒绝 `revision <= current_revision` 的过期更新，防止 `etcd` 重连全量拉取与增量 Watch 并发时旧版本覆盖新版本。
3. **按 `ModelVariant` 粒度部分容错**：多模型混部时，某个新模型目录或配置损坏只隔离该 `ModelVariant`（若旧快照有同指纹合法资产则沿用，否则标为不可用并上报错误），绝不阻塞其他健康模型的扩缩容与灰度发布。
4. **热路径零查表嵌入**：快照编译阶段直接把 `Arc<InstanceRuntime>` 嵌进 `InstanceEntry`、把 `Arc<ModelAssets>` 嵌进 `VariantPool`，热路径访问实例软状态与词表无需二次查全局表。

```mermaid
flowchart LR
    Etcd["workers/etcd_sync 或静态配置"] -->|"replace_all / apply_events"| Lock["写侧 Mutex + revision 校验"]
    Lock --> Draft["TopologyDraft (权威写侧表)"]
    Draft -->|"按 Variant 异步冷加载"| Assets["ModelAssetStore (Singleflight)"]
    Draft -->|"复用或新建实例软状态"| RtStore["runtime::RuntimeStore"]
    Assets --> Build["编译不可变 ClusterSnapshot"]
    RtStore --> Build
    Build -->|"ArcSwap::store"| Snap["读侧 ClusterSnapshot (零锁)"]
    Build -->|"diff 下线地址"| Report["TopologyApplyReport (通知 ChannelPool 摘除)"]
```

## 数据模型划分

### 写侧输入（`draft.rs`）

`TopologyDraft` 统一承接两种输入方式，避免 `workers/etcd_sync` 另存一份分裂状态：
- **`replace_all(revision, FullTopology)`**：启动初始化、静态文件加载或 `etcd` 遇 `Compacted` 时全量重置。
- **`apply_events(revision, Vec<TopologyEvent>)`**：消费 `etcd` Watch 增量事件（`PutRoute` / `DeleteRoute` / `PutInstance` / `DeleteInstance` / `PutPeer` / `DeletePeer`）。

| 规格对象 | 关键字段 | 语义说明 |
| --- | --- | --- |
| `LogicalModelSpec` | `logical_model`, `default_variant`, `weights: Vec<(ModelVariant, u32)>`, `allow_explicit_version`, `asset_spec`, `created` | 描述逻辑模型的灰度权重与版本路由规则 |
| `InstanceSpec` | `instance_id`, `grpc_addr`, `metrics_addr`, `transfer_addr: Option<String>`, `role(Prefill/Decode/Hybrid)`, `variant`, `status(Starting/Serving/Draining)`, `weight`, `kv_page_size` | 单个 `laoyaoInfer` 实例注册信息（`transfer_addr` 可选，供跨节点 KV 拉取使用） |
| `PeerGatewaySpec` | `node_id`, `sync_grpc_addr`, `lifecycle`, `started_at_ms` | 集群内其他在线 Gateway 节点（供 `peer_sync` 与动态配额分摊） |

### 读侧不可变快照（`snapshot.rs`）

| 结构 | 核心字段 | 不变量与约束 |
| --- | --- | --- |
| `ClusterSnapshot` | `revision`, `models`, `variants`, `all_instances`, `peers` | 发布后完全只读；`etcd` 失联时始终保留最后一份有效快照继续服务 |
| `LogicalModelRoute` | `logical_model`, `default_variant`, `weighted_variants`, `allow_explicit_version`, `created` | 仅包含有效路由；无可用实例池的版本不阻断其他版本 |
| `VariantPool` | `variant`, `mode(Hybrid/Disaggregated)`, `prefills: Vec<InstanceEntry>`, `decodes: Vec<InstanceEntry>`, `assets: Arc<ModelAssets>`, `kv_page_size` | `prefills`/`decodes` **严格只收编 `Serving` 实例**，按 `instance_id` 排序；`Draining` 与 `Starting` 绝不进入新请求池 |
| `InstanceEntry` | `instance_id`, `grpc_addr`, `metrics_addr`, `role`, `status`, `weight`, `runtime: Arc<InstanceRuntime>` | 内嵌运行态软状态引用，支持热路径直接原子读取 |

> `all_instances` 同时保留 `Serving` 与 `Draining` 实例，供 `workers/metrics_poller` 持续拉取在途水位；但新流量路由只能从 `VariantPool.prefills` / `decodes` 中选取。

## 模型资产单飞缓存（`assets.rs`）

`ModelAssetStore` 缓存并共享 `Arc<ModelAssets>`（内部封装 `laoyao-text::ModelTextAssets`：Tokenizer、ChatTemplate、StreamParser、EOS 与最大上下文）：

- **完整缓存键**：`AssetCacheKey { model_dir, overrides_digest, asset_revision }`。
  - 多权重版本（如 `v1`、`v2`）共用同一目录与覆盖配置时只加载 **1 份**词表，避免重复解析数 MB 的 `tiktoken.model` 或 `tokenizer.json`；
  - 同一目录配置了不同 `thinking_enabled` / `max_context_tokens` / `parser_kind` 时按 `overrides_digest` 自动隔离；
  - 需要热刷新磁盘模板文件（如修改 `chat_template.jinja`）时，仅需在配置里递增 `asset_revision`。
- **并发单飞（Singleflight）**：对同一个未命中缓存的 `AssetCacheKey`，用占位 `OnceCell` 确保并发请求只触发一次 `tokio::task::spawn_blocking` 读盘加载，绝不在异步 I/O 线程阻塞。
- **失败不缓存**：加载失败时立刻移除占位，不影响后续配置修复后的重试。
- **下线回收**：`gc_stale` 调用 `retain_keys(&active_keys)`，不再被任何现役快照引用的旧资产随 `Arc` 归零自动释放。

## 变更结果与连接池联动

每次 `replace_all` / `apply_events` 完成后返回 `TopologyApplyReport`：
- `applied: bool`（是否推进了 `revision`）
- `removed_grpc_addrs: Vec<String>`（对比旧快照已彻底下线的实例地址，调用方直接通知 `execution/transport/ChannelPool::remove_instance` 关闭失效 HTTP/2 连接，防止连接泄漏）
- `failed_variants: Vec<(ModelVariant, String)>`（本次资产加载失败被隔离的版本及原因，用于告警日志与监控指标）
