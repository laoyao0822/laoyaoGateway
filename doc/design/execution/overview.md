# 执行层（Execution）总体设计

本文档定义 `laoyaoGateway` 执行层（`execution/`）的职责边界、内部结构、线程隔离模型及对外依赖契约。执行层只负责单条请求的固定计算与网络传输，不持有任何集群级共享状态，也不做全局路由或熔断决策。[核心架构](../../../coredesign.md) · [功能总览](../../features.md)

## 核心设计

执行层围绕三个核心原则组织：

1. **外接、编排、内连三段解耦**：把面对外部客户端的 `Ingress`、串联业务步骤的 `Pipeline` 和面对 `laoyaoInfer` 的 `Transport` 彻底拆开，纯文本编解码与流式解析下沉到独立的 `laoyao-text` 内核。新增外部协议只改 `Ingress`，后端协议演进只改 `Transport`。
2. **网络 I/O 与文本 CPU 严格隔离**：网络收发、SSE 推送和 gRPC 双向流跑在异步 I/O 线程池；耗 CPU 的模板渲染与长文本 Tokenize 卸载到独立的有界 CPU 线程池，防止长 Prompt 堵死网络心跳。
3. **全路径自动回收凭证，杜绝资源泄漏**：每条请求借出的并发名额、后端负载计数和在途流都绑定自动回收凭证。无论请求正常结束、报错提前返回、超时还是客户端断连，凭证离开作用域时自动归还计数或通知后端取消。

```mermaid
flowchart TD
    Client["客户端 (HTTP / SSE)"] --> Ingress["Ingress (外部接入与协议翻译)"]
    Ingress -->|"内部请求 + 有界事件通道"| Pipeline["Pipeline (单请求编排)"]
    Pipeline -->|"CPU 池编码 / 流式解码与解析"| Text["laoyao-text (模板 · 分词 · 解码 · 解析)"]
    Pipeline -->|"准入 · 定版本 · 选 P/D · 报结果"| Control["control/ (控制层)"]
    Pipeline -->|"只读模型资产"| State["state/ (数据层)"]
    Pipeline -->|"PREFILL / DECODE 指令"| Transport["Transport (gRPC 连接池与双向流)"]
    Transport -->|"RequestService/Run"| Infer["laoyaoInfer (P / D / Hybrid)"]
```

## 内部模块分工

| 子模块 | 面对对象 | 职责范围 | 详细设计 |
| --- | --- | --- | --- |
| **Ingress** | 外部客户端 | HTTP/SSE 接入、显式 API Key 鉴权、外部协议与内部模型互转、断连感知与背压 | [Ingress 设计](ingress.md) |
| **Pipeline** | `control/`、`laoyao-text`、`Transport` | 单请求上下文、CPU 池编码调度、Hybrid 与 P→D 交接编排、出口流式状态机、首包前重试 | [Pipeline 设计](pipeline.md) |
| **Transport** | `laoyaoInfer` 实例 | 每实例轻量 HTTP/2 连接池、Keepalive、`RequestService/Run` 双向流与断连取消 | [Transport 设计](transport.md) |

## 线程域与通道解耦

全集群面向 1000 RPS（单节点 250~500 RPS、数千并发长连接），执行层通过两道隔离防止局部抖动扩散：

| 隔离边界 | 运行内容 | 过载保护 |
| --- | --- | --- |
| **异步 I/O 线程域（Tokio）** | HTTP/SSE 读写、`Pipeline` 状态推进、gRPC 收发、微秒级出口流式解析 | 禁止同步阻塞计算，保证流式输出与探针低延迟 |
| **独立 CPU 线程池** | `minijinja` 模板渲染、HuggingFace `tokenizers` 文本编码 | 配置独立线程数与有界等待队列，队满直接快返 `429` |
| **Ingress ↔ Pipeline 有界通道** | 每请求独立的有界 `mpsc` 事件通道（容量 32~64） | 慢客户端触发背压；客户端断连时接收端释放，后台立刻触发后端取消 |

## 自动回收凭证

每条活跃请求按生命周期持有三张自动回收凭证（均为无锁轻量对象，离开作用域自动执行归还或取消）：

| 凭证名称 | 来源 | 持有范围 | 离开作用域时自动执行的动作 |
| --- | --- | --- | --- |
| `AdmissionPermit` | `control/` | 整条请求 | 归还全局与当前 `ModelVariant` 的并发准入名额 |
| `LoadGuard` | `control/` | 单次 P 或 D 阶段 | 原子扣减该推理实例在 `state/` 中的本地在途计数 |
| `CancelGuard` | `Transport` | 单条 gRPC 双向流 | 若流在收到终态（`FinishReason` 或 `HandoffComplete`）前退出，立即向 `laoyaoInfer` 发送 `CancelRequest` |

## 对外依赖契约

执行层只通过极窄接口向控制层请求决策，不直接修改任何集群状态：

| 调用接口 | 语义 |
| --- | --- |
| `control::admit_and_resolve_variant(req_meta)` | 校验准入并锁定 `ModelVariant(model, weight_version)`，返回 `AdmissionPermit` 与只读模型资产引用 |
| `control::select_prefill(logical_model, variant, session_id, prefix_tokens, excluded)` | 选定健康 Prefill（或 Hybrid）实例并返回带 `LoadGuard`（及可选 `RemoteKvHint`）的目标句柄 |
| `control::select_decode(variant, ctx_len, excluded)` | 在同一 `ModelVariant` 内选定健康 Decode 实例并返回带 `LoadGuard` 的目标句柄 |
| `control::report_outcome(instance_id, outcome)` | 上报请求成功、可重试故障或取消，驱动熔断与重试决策 |
| `control::is_ready()` / `list_available_models()` | 支撑 `/ready` 探针与 `/v1/models` 动态查询 |
