# Pipeline 单请求编排与文本流水线

本文档定义执行层 `Pipeline` 的请求上下文、与控制层和文本内核的协作流程、Hybrid 与 P/D 分离交接状态机、出口流式解析及容错取消规则。`Pipeline` 只管单条请求的业务步骤，不碰 HTTP 报文格式也不直接管理 gRPC 连接池。[执行层总览](overview.md)

## 核心设计

1. **两步控制面交互，先定版本再编码**：请求进门先调 `control/` 完成准入校验并锁定 `ModelVariant(model, weight_version)`，再拿该版本对应的词表投递独立 CPU 池做模板渲染与 Tokenize，最后带 `session_id` 与前缀信息选路执行。这样既防止超载请求白耗 CPU，也杜绝词表与权重版本错配。
2. **一套骨架同时承接 Hybrid 与 P/D 分离**：两种模式共用同一份 `RequestContext`、文本流水线和取消机制；P/D 分离下客户端连接全程留在 Gateway，收到 Prefill 的 `handoff_complete(source_address, export_id)` 后再以同一 `request_id` 和 `RemoteKVHint(MODE_REQUEST_HANDOFF)` 衔接同版本 Decode 实例。
3. **出口 3 级轻量流式状态机**：后端每批增量 token 顺序经过「增量 UTF-8 安全解码 → 停止词安全窗口截断 → Reasoning / Tool Call 流式解析」，在 I/O 线程微秒级完成且零乱码。
4. **以 `first_token_sent` 划死重试红线**：仅在尚未向客户端发出任何首包之前允许透明换机重试（同时更换新 `request_id`）；已开始吐字后的中途故障在 P0 直接终止上报，同时留存 `emitted_token_ids` 供 P1 自动重算续写扩展。

```mermaid
flowchart TD
    Start["收到 InferenceRequest"] --> Admit["1. 调 control/ 准入并锁定 ModelVariant"]
    Admit -->|"拒绝 (429/503)"| FailFast["直接返回错误"]
    Admit -->|"Permit + Variant + Assets"| Encode["2. 投递独立 CPU 池：模板渲染 + Tokenize"]
    Encode -->|"队列满 (429)"| FailFast
    Encode -->|"prompt_token_ids"| Mode{"该 Variant 部署模式"}
    Mode -->|"Hybrid"| RunU["3a. 选 Hybrid 实例跑单条流"]
    Mode -->|"P/D 分离"| RunP["3b. 选 Prefill 实例跑 STAGE_PREFILL"]
    RunP -->|"收到 handoff_complete"| RunD["4. 同 Variant 选 Decode，同 request_id 跑 STAGE_DECODE"]
    RunU --> Done["Usage + FinishReason + 自动释放全部凭证"]
    RunD --> Done
```

## 请求上下文 `RequestContext`

每条请求独占一份上下文，集中承载局部状态：

| 字段 | 含义与约束 |
| --- | --- |
| `request_id` | 全局唯一标识，格式 `gw-{node_id}-{uuidv7}`；多活节点并发不碰撞，首包前重试时更换新 ID |
| `variant` | 锁定的 `ModelVariant(model_id, weight_version, kv_compat_id)`，本请求全程不可变 |
| `assets` | 该版本对应的只读模型资产引用（Tokenizer、Chat Template、Parser 配置、默认 EOS） |
| `prompt_token_ids` | 入口编码结果（共享只读 `Arc<Vec<i32>>`），供前缀哈希和首包前重试零拷贝复用 |
| `multimodal_items` / `mm_spans` | 多模态视觉预处理产物（`mm_hash`、`[offset, offset+length)`、二进制 `payload`），Prefill 全量下发、Decode 剥离 `payload` 且参与 `PrefixIndex` 防碰撞哈希 |
| `cache_usage` | Prefill / Hybrid 阶段上报的逻辑命中与 64-token 块对齐缓存写入用量及生效档位，跨 P/D 交接保留至请求结束 |
| `emitted_token_ids` | 已交付给出口流式状态机的生成 token 序列，用于统计用量并为中途续写扩展铺底 |
| `first_token_sent` | 是否已向客户端发出首块有效输出，作为是否允许透明重试的唯一边界 |
| `cancel_token` | 协作式取消信号，由客户端断连、请求超时、命中停止词或停机排空触发 |

## 入口文本、多模态编码与长度预检

- **异步图片并发拉取限流（`media.rs`）**：存在远程 HTTP(S) `image_url` 时先在 Tokio 异步侧受全局与单请求并发信号量、单图/总字节上限、请求超时与单请求图片数上限（默认 600 张）保护完成下载，绝不阻塞 CPU 池。
- **独立 CPU 池并行编码（`text_runner.rs`）**：视觉预处理（Kimi K3 NaViT 动态缩放 + 棋盘透明背景合成 + 14×14 patchify + `PayloadKind::KimiK3VisionPatches` 二进制封装 + SHA-256 `mm_hash`）、模板渲染与 Tokenize 提交至独立 Rayon 线程池并行执行，入口受有界队列保护；队列打满直接返回 `429`。
- **入口 `max_model_len` 双重预检**：编码完成后、发往后端 gRPC 之前按模型 `max_model_len` 校验：`prompt_tokens >= max_model_len` 直接返回 `400`；用户显式指定 `max_tokens`/`max_completion_tokens` 且 `prompt_tokens + max_new_tokens > max_model_len` 按 OpenAI 规范直接返回 `400`；未显式指定时将默认生成上限收敛到剩余上下文预算。
- **防控制 token 注入**：模板渲染时以 `EncodeSegment::{Text, Control, MediaSpan}` 严格隔离模板控制标记、多模态占位 span 与用户输入文本，防止用户输入伪造控制标记或 `<|media_pad|>`。
- **`/v1/tokenize` 短路径**：只需向控制层取回目标版本的只读资产并在 CPU 池完成编码即可返回，不占推理并发配额，也不进入后端执行阶段。

## Hybrid 与 P/D 分离执行流程

### Hybrid 模式

向 `control/` 申请一台同 `ModelVariant` 的健康 `Hybrid` 实例（获得 `LoadGuard`），经 `Transport` 打开一条双向流提交 `STAGE_PREFILL`（透传 `SamplingParams` 及可选迁移 `RemoteKVHint(MODE_PREFIX_PULL)`），持续消费增量 token 直至收到 `FinishReason`。

### P/D 分离交接模式

对齐 `laoyaoInfer` 协议 [request_service.proto](../../../../laoyaoInfer/csrc/scheduler/request/request_io/server/request_service.proto)：

1. **Prefill 阶段**：以 `(logical_model, variant, session_id, prefix_tokens, excluded)` 向 `control/` 选定 Prefill 实例（持有 `LoadGuard_P`），以 `STAGE_PREFILL` 提交 `request_id`、`prompt_token_ids`、`SamplingParams` 及可选 `RemoteKVHint(MODE_PREFIX_PULL)`。
2. **首 token、缓存用量、Logprobs 与交接完成**：Prefill 阶段先记录 `RequestEvent.cache_usage` 与 `token_logprobs`（均跨交接保留在 `RequestContext` 中，并通过 `laoyao-text` tokenizer 解码 `token` 文本与 UTF-8 `bytes`），在发出首个用户可见增量或完成交接时触发 `ready_tx` 提交 HTTP 200 响应头（携带 `Msh-Usage-Cache-Write-Tokens-{5m,1h}`）。收到 `handoff_complete(source_address, export_id)` 后关闭 P 流、释放 `LoadGuard_P`，并向 `control/` 上报 P 成功。
3. **Decode 阶段**：以 `(variant, ctx_len, excluded)` 向 `control/` 在**同一 `ModelVariant`** 内选定健康 Decode 实例（持有 `LoadGuard_D`），使用**相同的 `request_id`** 携带 `RemoteKVHint(MODE_REQUEST_HANDOFF)` 与 `SamplingParams`（含原始整请求 `min_tokens` 总值，不减 1，由 Decode 自动计入 Prefill 已产出 token；若命中 Kimi K3 XTML 下的 `response_format` 或 `tool_choice`，同时携带由 `laoyao-text` 编译的 XGrammar `structural_tag = 14`）提交 `STAGE_DECODE`。
4. **持续生成与收尾**：持续消费 D 返回的增量 `new_token_ids`，直至收到 `FinishReason` 后发送 `Usage` 与 `Finish`，所有自动回收凭证随作用域结束归还计数。

> **选 D 时机预留**：默认在收到 P 的 `handoff_complete` 后再选 D（适配 Pull 模式 KV 传输）；若后续 `laoyaoInfer` 采用 Push 模式（P 启动前必须获知目标 D 地址），只需把选 D 步骤提前至提交 P 之前，其余编排逻辑保持不变。

## 出口 3 级流式文本状态机

每批增量 `new_token_ids` 到达后，在当前任务内顺序经过 `laoyao-text` 提供的 3 级状态机：

```mermaid
flowchart LR
    In["增量 new_token_ids"] --> Detok["1. 增量 UTF-8 解码"]
    Detok --> Stop["2. Stop 词安全窗口截断"]
    Stop --> Parse["3. Reasoning 与 ToolCall 解析"]
    Parse --> Out["StreamEvent 发往 Ingress"]
```

1. **增量 UTF-8 安全解码**：采用滑动前缀差分解码，保留前导空格与 BPE byte-fallback；末尾遇到不完整多字节字符时暂存，待下个 token 补全后再输出。
2. **停止词安全窗口截断**：请求携带 `stop` 字符串时，输出末尾保留 `max_stop_len - 1` 字节安全窗口防止提前吐出停止词前缀；一旦命中立即吐出截断前文本，触发 `cancel_token` 通知后端停算，并以 `"stop"` 正常结束。
3. **Reasoning 与 Tool Call 流式解析**：
   - **Reasoning**：优先按特殊 token ID 结合标签（如 `<think>...</think>`）拆分 `ReasoningDelta` 与 `ContentDelta`，防止正文里出现字面量标签误切换状态；
   - **Tool Call**：进入工具调用标记后增量提取函数名与 JSON 参数片段，输出标准 `ToolCallDelta`；非工具区间零额外缓冲直通；
   - 正常结束时显式执行 `flush()`，刷出尾部安全窗口及解析器残余缓冲。

## 取消与容错边界

| 触发场景 | 处理规则 |
| --- | --- |
| **首包前后端故障或超时（`!first_token_sent`）** | 释放故障实例的 `LoadGuard`，向 `control/` 上报可重试故障；若控制层允许重试且客户端未取消，将故障实例加入 `excluded`、换新 `request_id` 重新选路执行（上限 `max_retries` 次） |
| **首包后或 Decode 中途后端故障** | P0 直接上报熔断并向客户端返回流内错误终止；P1 后续可基于 `prompt_token_ids + emitted_token_ids` 在此处扩展自动重算续写 |
| **客户端断连 / 请求超时 / 命中 Stop 词** | 触发 `cancel_token` 中止编排，`Transport` 立即发送 `CancelRequest`，凭证自动归还所有并发计数 |
| **网关收到 `SIGTERM` 优雅下线** | 存量请求继续跑到正常结束；超过 `drain_timeout` 仍未结束时统一触发 `cancel_token` 收尾 |
