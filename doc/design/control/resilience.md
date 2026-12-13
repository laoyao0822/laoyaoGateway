# Resilience 熔断驱动与首包前重试判定

本文档定义 `control/resilience/` 的职责边界与实现机制，负责接收执行层上报的每次后端调用结果（`InstanceOutcome`），驱动目标实例的熔断状态机流转，并结合网关生命周期与重试预算返回首包前重试判定（`RetryDecision`）。[控制层总览](overview.md) · [Runtime 熔断状态机](../state/runtime.md)

## 核心设计

1. **故障精准分类，避免误伤健康节点**：严格区分可重试基础设施/过载故障（`RetryableError`）、不可重试业务/协议错误（`NonRetryableError`）与客户端主动取消（`Cancelled`）；只有 `RetryableError` 会累计熔断失败计数，客户端参数错误或中途断连绝不把正常推理节点打熔断。
2. **半开探测防卡死**：当处于 `HalfOpen` 探测中的请求因客户端提前断连收到 `Cancelled` 时，显式归还探测令牌，保持 `HalfOpen` 允许下一条请求继续探测，杜绝节点永久锁死在半开态。
3. **优雅摘流与重试预算双防线**：网关进入 `Draining` 后立即停止重试以加速排空；正常 `Ready` 态下引入轻量滑动窗口重试预算（Retry Budget），防止整个模型池出现全局退化时重试风暴放大后端压力。

```mermaid
flowchart TD
    Out["execution/ report_outcome(instance_id, outcome)"] --> Circ["circuit.rs: 推进 InstanceRuntime 熔断态"]
    Circ --> Retry["retry.rs: 结合 outcome + lifecycle + 重试预算判定"]
    Retry -->|"RetryableError && Ready && 预算内"| GoRetry["RetryDecision::Retry"]
    Retry -->|"其余情况"| Stop["RetryDecision::Stop"]
```

## 模块分工

| 文件 | 职责 |
| --- | --- |
| `resilience/mod.rs` | `ResilienceController` 门面、`ResilienceConfig`，组合熔断状态推进与重试判定 |
| `resilience/circuit.rs` | 将 `InstanceOutcome` 精确映射到 `InstanceRuntime` 的受控熔断方法 |
| `resilience/retry.rs` | 结合 `InstanceOutcome`、网关 `LifecycleState` 与无锁重试预算给出 `RetryDecision` |

## 熔断状态机驱动（`resilience/circuit.rs`）

通过 `state.runtime.instances.get(instance_id)` 定位目标实例运行态（若实例已从拓扑移除则直接跳过），按结果分派：

| `InstanceOutcome` | 熔断动作 | 语义说明 |
| --- | --- | --- |
| **`Success`** | `rt.record_success()` | 清零 `consecutive_failures`；若原为 `HalfOpen` 则立即恢复 `Closed` 并释放探测权 |
| **`RetryableError`** | `rt.record_retryable_failure(now_mono_ms, &circuit_cfg)` | `Closed` 态递增连续失败，达到 `failure_threshold` 切 `Open` 并设定冷却到期时间；`HalfOpen` 态探测失败立即重新切 `Open`；已是 `Open` 态保持原到期时间不无限延长 |
| **`NonRetryableError`** | 无熔断操作 | 如 `ALREADY_EXISTS` / `INVALID_ARGUMENT` / 模型内部确定性报错，不计入节点故障 |
| **`Cancelled`** | `rt.record_cancelled()` | 客户端断连或停止词截断导致的取消；若本次恰好持有 `HalfOpen` 探测权则立即归还令牌，不触发熔断也不关闭熔断 |

## 重试决策与防风暴保护（`resilience/retry.rs`）

### 1. 与执行层的职责划分
- **执行层（`execution/pipeline/orchestrator.rs`）负责单请求约束**：强制保证**仅在首 token 发出前**才允许重试、限制单请求最大重试次数、每次重试生成新的 `request_id` 并将失败的 `instance_id` 加入 `excluded` 列表。
- **控制层（`control/resilience/retry.rs`）负责全局重试资格**：结合本次结果类型、网关生命周期与全机重试预算返回 `Retry` 或 `Stop`。

### 2. 判定规则
按顺序检查以下条件，任一不满足即返回 `RetryDecision::Stop`：
1. **结果类型**：仅 `InstanceOutcome::RetryableError` 允许重试；`Success`、`NonRetryableError`、`Cancelled` 均返回 `Stop`；
2. **网关生命周期**：读取 `GatewayState::lifecycle()`，非 `LifecycleState::Ready`（如 `Draining`）直接返回 `Stop`；
3. **无锁重试预算（可选，默认开启）**：
   - 维护轻量单调时间分桶的原子计数（记录近期正常完成数 `success_count` 与放行重试数 `retry_count`，按窗口自动翻转清零）；
   - 允许重试条件：`retry_count < min_retries_per_window`（低流量保底额度，保证偶发故障始终可重试）或 `retry_count * 100 <= (success_count + retry_count) * max_retry_ratio_pct`（例如上限 20%）；
   - 当全集群出现大面积故障导致重试占比突破预算上限时自动停止放大重试，保护仍在勉强存活的后端实例。
