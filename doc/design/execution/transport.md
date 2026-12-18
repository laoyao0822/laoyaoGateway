# Transport 后端 `laoyaoInfer` 传输层

本文档定义执行层 `Transport` 子模块的连接池管理、gRPC 双向流生命周期、取消凭证语义及测试抽象边界。`Transport` 只负责与 `laoyaoInfer` 之间的可靠网络通信，不涉及外部 HTTP 协议、路由选型或文本编解码。[执行层总览](overview.md)

## 核心设计

1. **一请求一双向流，严格遵守 `laoyaoInfer` 契约**：每条推理请求在目标实例上独立开启一条 `RequestService/Run` 双向流；首帧必发 `SubmitRequest`，保持写端打开以便随时发送 `CancelRequest`，通过全局唯一且重试换新的 `request_id` 避免碰撞 `ALREADY_EXISTS`。
2. **轻量 HTTP/2 连接池 + 强制 Keepalive**：每实例按需维护 1~2 条（可配至 4 条）HTTP/2 连接避免单连接争用；全连接强制开启 HTTP/2 Keepalive，防止 Gateway 宿主机意外掉电留下半开 TCP 连接锁死后端 GPU 显存。
3. **`CancelGuard` 兜底取消 + `InferClient` 面向接口抽象**：未收到终态（`FinishReason` 或 `HandoffComplete`）提前退出时，由 `CancelGuard` 自动下发 `CancelRequest`；同时将传输层抽象为 `InferClient` 接口，支持无 GPU 环境下注入内存 Mock 跑全链路集成与压测。

```mermaid
stateDiagram-v2
    [*] --> Opening: 从连接池打开 Run 双向流
    Opening --> Streaming: 首帧发送 SubmitRequest 成功
    Opening --> Failed: 建连或发送失败 (可重试)
    Streaming --> Streaming: 读取中间 RequestEvent (增量 token)
    Streaming --> Completed: 收到 FinishReason 或 HandoffComplete
    Streaming --> Cancelling: 触发取消信号或提前释放
    Cancelling --> Closed: 发送 CancelRequest 并关闭写端
    Completed --> Closed: 正常关闭流
    Failed --> [*]
    Closed --> [*]
```

## 对齐 `laoyaoInfer` 协议约束

客户端由 `laoyao-proto` 编译生成，对接明文 gRPC 双向流 `laoyao.infer.v1.RequestService/Run`。[网络协议](../../../../laoyaoInfer/csrc/scheduler/request/request_io/server/request_service.proto) · [RequestIO 设计](../../../../laoyaoInfer/docs/design/scheduler/request/request-io.md)

| 方向 | 消息类型 | 约定 |
| --- | --- | --- |
| Gateway → Infer（首帧） | `SubmitRequest` | 必须作为新开流的首帧，携带 `request_id`、`prompt_token_ids`、`max_new_tokens`、`eos_token_ids`、`entry_stage`（`STAGE_PREFILL` / `STAGE_DECODE`）、可选 `remote_kv`、扩展 `sampling`（含惩罚项、整请求总值 `min_tokens`、`logprobs`/`top_logprobs`、`response_format`、`tool_choice`、`grammar = 13` 以及由 Gateway 模型模板层编译的 XGrammar `structural_tag = 14`，引擎侧约束优先级：`structural_tag > grammar > response_format`）、`multimodal_items`（`STAGE_DECODE` 自动剥离 `payload` 仅透传 48B `MultimodalSpan`）以及 `cache_ttl_tier`（`5m` / `1h`） |
| Gateway → Infer（后续） | `CancelRequest` | 携带同流一致的 `request_id`，至多发送一次 |
| Infer → Gateway（中间帧） | `RequestEvent` | 携带增量 `new_token_ids`、可选首包 `cache_usage` 以及与 `new_token_ids` 严格 1:1 对齐的 `token_logprobs = 6`（`logprobs=true` 时填充），`completion` 为空 |
| Infer → Gateway（终态帧） | `RequestEvent` | `completion` 为 `finish_reason`（`EOS`/`LENGTH`/`CANCELLED`/`ERROR`）或 `handoff_complete`，并可携带 `cache_usage` 及与该帧 `new_token_ids` 对齐的 `token_logprobs = 6`，随后服务端正常结束流 |

关键不变量：
- **单流单请求**：双向流不跨请求复用；
- **`request_id` 唯一占坑**：后端在旧请求到达终态前持续占用该 ID，重复提交会返回 `ALREADY_EXISTS`，因此首包重试必须换新 ID；
- **保持写端开放**：发送完 `SubmitRequest` 后不主动半关写端，确保随时可下发 `CancelRequest`。

## 连接池与 Keepalive

- **按需轻量连接池（`ChannelPool`）**：全集群 1000 RPS 分摊到 3~4 台 Gateway 及多模型多版本实例后，单台 Gateway 到单台推理实例的并发流规模适中，每实例默认维护 **1~2 条（可配至 4 条）HTTP/2 连接**轮询分配。实例从拓扑快照移除且存量流归零后自动回收连接池。
- **防掉电半开连接（Keepalive）**：进程普通崩溃时 OS 的 TCP RST 会触发 `laoyaoInfer` 自动取消；宿主机直接掉电或网络黑洞不会发出 FIN/RST，因此强制开启 HTTP/2 Keepalive（默认 `keep_alive_interval = 10s`、`keep_alive_timeout = 3s`、`keep_alive_while_idle = true`，并与 `laoyaoInfer` 服务端协同配置），确保死流在十秒级清理并释放显存。

## 取消凭证与错误归类

- **`CancelGuard` 语义**：内部记录 `terminal_seen` 状态。正常收到 `FinishReason` 或 `HandoffComplete` 后标记完成；若在到达终态前触发取消或流对象离开作用域，优先尝试发送 `CancelRequest` 再关闭写端，让 `laoyaoInfer` 在最近调度步及时止损。
- **底层错误归一化**：

| 归一化类别 | 典型 gRPC 状态 | 执行层处理 |
| --- | --- | --- |
| **可重试错误** | `Unavailable`、`DeadlineExceeded`、建连失败 | 仅在首包前触发上报熔断并换机重试 |
| **不可重试错误** | `InvalidArgument`、`AlreadyExists`、业务终态错误 | 不重试，直接结束请求并映射错误返回 |

## 测试抽象与协议扩展预留

- **放开 gRPC 消息大小上限**：与 `laoyaoInfer` 服务端 `SetMaxReceiveMessageSize(-1)` 对齐，客户端显式配置 `max_encoding_message_size(usize::MAX)` / `max_decoding_message_size(usize::MAX)`，避免超长上下文或多模态视觉 `payload`（单张 2K 图约 4.8 MB）触发 tonic 默认 4 MiB 上限。
- **测试抽象**：`Pipeline` 只面向 `InferClient` 接口编程，生产注入 gRPC 连接池实现，测试与纯 CPU 压测注入内存 Mock 实现。
