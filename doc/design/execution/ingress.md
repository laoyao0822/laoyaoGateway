# Ingress 外部接入与协议封装

本文档定义执行层 `Ingress` 子模块的端点划分、显式 API Key 鉴权、内外协议转换边界以及 SSE 断连与背压机制。`Ingress` 只面对外部客户端，不感知后端 P/D 分离、路由策略或 gRPC 细节。[执行层总览](overview.md)

## 核心设计

1. **协议翻译在边界收口**：无论 P0 的 OpenAI 接口还是 P1 的扩展协议（Anthropic Messages、OpenAI Responses），都在 `Ingress` 边界统一归一化为内部 `InferenceRequest`；后端执行完统一吐出 `StreamEvent`，再由各自格式化器组装为外部响应，编排与路由层完全零改动。
2. **显式 API Key 前置拦截**：鉴权中间件只拦截业务接口，运维探针与监控端点放行；采用启动配置显式声明 Key + 常量时间比对，无效请求直接快返 `401`，不消耗准入配额和 CPU。
3. **有界通道解耦客户端断连与背压**：`Ingress` 不在 HTTP 响应流里直接读后端 gRPC，而是通过每请求独立的有界 `mpsc` 通道衔接后台 `Pipeline` 任务——既防慢客户端拖垮内存，又能让客户端断连第一时间传播到后端取消算力。

```mermaid
flowchart LR
    ExtIn["外部请求 (OpenAI / P1 扩展)"] --> Auth["显式 API Key 鉴权"]
    Auth --> Norm["入站翻译器"]
    Norm --> IntReq["内部 InferenceRequest"]
    IntReq --> Pipe["Pipeline 后台任务"]
    Pipe -->|"有界 mpsc 通道"| IntEvt["内部 StreamEvent"]
    IntEvt --> Fmt["出站格式化器"]
    Fmt --> ExtOut["外部响应 (SSE / 非流式 JSON / Error)"]
```

## 端点与鉴权划分

| 路径 | 方法 | 鉴权 | 职责与流向 | 阶段 |
| --- | --- | --- | --- | --- |
| `/v1/chat/completions` | POST | 需要 | OpenAI 对话补全（流式与非流式），归一化后交 `Pipeline` | P0 |
| `/v1/completions` | POST | 需要 | OpenAI 文本补全（流式与非流式），归一化后交 `Pipeline` | P0 |
| `/v1/models` | GET | 需要 | 查询当前具备完整可用实例池的逻辑模型列表 | P0 |
| `/v1/tokenize` | POST | 需要 | 短路径：取模型资产后直接进 CPU 池编码并返回 token IDs，不进入推理管线 | P0 |
| `/health` | GET | 免鉴权 | 存活探针，进程运行即返回 `200` | P0 |
| `/ready` | GET | 免鉴权 | 就绪探针，查询 `control/` 生命周期：Warmup 完成且未 Drain 返回 `200`，否则 `503` | P0 |
| `/metrics` | GET | 免鉴权 | 导出旁路 Prometheus 监控指标 | P0 |
| `/v1/detokenize`、`/v1/messages`、`/v1/responses` | POST | 需要 | 扩展协议与工具接口预留，复用同一内部请求与事件模型 | P1 |

### 显式 API Key 鉴权约束

- 从启动配置加载显式 `api_keys` 列表，不做多租户体系与租户配额（开发联调允许显式配置关闭鉴权）。
- 读取 `Authorization: Bearer <key>` 并做常量时间比对（防时序侧信道）；校验失败直接返回 `401 Unauthorized` 标准错误 JSON。

## 内外协议映射

### 入站归一化

`Ingress` 校验请求参数，提取可选亲和标识（如 `X-Session-Id`、`X-Conversation-Id` 或请求体 `user` / `session_id`）与可选显式版本头（如 `X-Model-Version`），将消息体、生成与采样参数、停止条件（`stop`、`max_tokens`）和流式开关组装为统一的 `InferenceRequest`。

### 出站组装

| 内部 `StreamEvent` | OpenAI 流式 SSE 输出 | OpenAI 非流式聚合 |
| --- | --- | --- |
| `ReasoningDelta(text)` | `delta.reasoning_content` | 拼接至 `message.reasoning_content` |
| `ContentDelta(text)` | `delta.content` | 拼接至 `message.content` |
| `ToolCallDelta(fragment)` | `delta.tool_calls` 增量片段 | 归并为完整 `message.tool_calls` |
| `Usage(prompt, completion)` | 末尾独立 usage chunk（按 `stream_options`） | 写入根级 `usage` 字段 |
| `Finish(reason)` | 终态 chunk（含 `finish_reason`）后接 `data: [DONE]` | 填入 `finish_reason` 并返回完整 JSON |

结束原因映射：`Eos` / `StopSequence` → `"stop"`，`Length` → `"length"`，含工具调用结束 → `"tool_calls"`；`Cancelled` / `Error` 按是否已发首包决定返回 HTTP 错误码或流内错误终止。

### 首包前错误码映射

| 内部错误 | HTTP 状态码 |
| --- | --- |
| API Key 缺失或无效 | `401 Unauthorized` |
| 参数非法或超出最大上下文长度 | `400 Bad Request` |
| 逻辑模型不存在 | `404 Not Found` |
| 全局 / Variant 准入限流或 CPU 编码队列满 | `429 Too Many Requests` |
| 无健康可用实例或网关处于 `draining` | `503 Service Unavailable` |
| 后端推理超时 | `504 Gateway Timeout` |

## 断连感知与慢客户端背压

1. **流式断连感知**：客户端关闭 SSE 连接时，HTTP 框架释放响应流并丢弃有界通道接收端 `rx`；后台 `Pipeline` 任务在下一次发送（或取消令牌唤醒）时立即感知并触发后端 `CancelRequest`。
2. **慢消费背压**：客户端读取过慢导致有界通道写满时，若等待超过配置的客户端写超时，主动中止连接并通知后端取消，防止单连接积压内存。
3. **非流式断连**：客户端在等待完整 JSON 期间断开连接时，HTTP Handler 被取消，通过同一取消令牌立刻中止后台推理。
