# Admission 准入治理与版本路由

本文档定义 `control/admission/` 的职责与执行逻辑，涵盖网关生命周期门控、多网关动态并发配额拆分、逻辑模型到权重版本（`ModelVariant`）的定标规则以及 `/v1/tokenize`、`/v1/models` 短路径。[控制层总览](overview.md)

## 核心设计

1. **先定版本、再扣配额，杜绝错误请求抢占并发名额**：参数非法、模型不存在或显式版本不合法的请求在进入 `QuotaStore` 前即被拦截（Fail Fast），避免无效流量消耗健康模型的并发配额。
2. **多网关并发配额按活跃节点动态折算**：集群配置只需声明全集群目标并发上限，各网关依据 `ClusterSnapshot.active_gateways` 自动折算本机上限并带保底值；网关扩缩容或单台宕机时无需改配置，数秒内自动重算。
3. **灰度切流期保持多轮会话版本一致**：已建立 `session_id` 的多轮对话优先锁定既有活跃 `ModelVariant`，避免同一会话在灰度放量期间跨权重版本跳变导致上下文风格突变与 KV 失效。

```mermaid
flowchart TD
    Req["推理请求 (logical_model, explicit_version, session_id)"] --> Life{"lifecycle == Ready?"}
    Life -->|"Starting / Draining"| Err503["503 ServiceUnavailable"]
    Life -->|"Ready"| Ver["version.rs: 解析 ModelVariant 与 VariantPool"]
    Ver -->|"未找到 / 禁用 / 无可用池"| ErrVer["400 / 404 / 503 Fail Fast"]
    Ver -->|"命中 VariantPool"| Quota["quota.rs: 按 active_gateways 计算本机限额并 try_acquire"]
    Quota -->|"超限"| Err429["429 TooManyRequests"]
    Quota -->|"通过"| Ok["返回 ResolvedAdmission (variant, mode, assets, AdmissionPermit)"]
```

## 模块分工

| 文件 | 职责 |
| --- | --- |
| `admission/mod.rs` | `AdmissionController` 门面、`AdmissionConfig`，编排“生命周期门控 → 版本解析 → 并发准入”完整顺序 |
| `admission/quota.rs` | 生命周期校验、多网关动态限额折算、调用 `QuotaStore::try_acquire` 签发 `AdmissionPermit` |
| `admission/version.rs` | 显式版本校验、Session 版本锁定、健康池加权灰度分流、`/v1/tokenize` 资产查询与 `/v1/models` 列表 |

## 生命周期门控与动态配额（`quota.rs`）

### 1. 生命周期门控
- 读取 `GatewayState::lifecycle()`：仅当处于 `LifecycleState::Ready` 时放行外部推理请求；`Starting`（首份拓扑/资产/热恢复未完成）与 `Draining`（收到停机信号排空存量）立即返回 `503 ServiceUnavailable`。
- `is_ready()` 与准入共享同一状态源，确保上游 LB 摘流与本机拒新流语义一致。

### 2. 多网关动态限额折算

配置层提供三层全集群并发上限（均为 `usize`，`0` 表示该层不限制或关闭）：
- `cluster_max_global_inflight`：集群总并发上限；
- `default_cluster_model_inflight` + `model_overrides: HashMap<String, usize>`：单逻辑模型集群并发上限；
- `default_cluster_variant_inflight` + `variant_overrides: HashMap<ModelVariant, usize>`：单权重版本集群并发上限（用于灰度新版本小流量护航）。

每次准入时从当前 `ClusterSnapshot` 无锁读取 `active_gateways`（有效值 `n = active_gateways.max(1)`），按向上取整折算本机限额，并叠加可配置保底值 `min_local_inflight`（防止极端小限额被整除为 0）：

```text
local_limit(cluster_limit, n) =
    if cluster_limit == 0 { usize::MAX }
    else { ceil(cluster_limit / n).max(min_local_inflight).min(cluster_limit) }
```

随后调用 `state.runtime.quotas.try_acquire(logical_model, variant, local_global, local_model, local_variant)`：
- 任意一层超限立即回滚前序计数并返回 `429 TooManyRequests`；
- 成功即返回 `AdmissionPermit` 自动回收凭证，请求在任意路径结束时自动归还三层计数。

## 逻辑模型 → 版本路由（`version.rs`）

从 `GatewayState::snapshot()` 取出不可变 `ClusterSnapshot`，查找 `routes[logical_model]`（不存在直接返回 `404 ModelNotFound`），按严格优先级确定目标 `ModelVariant`：

| 优先级 | 触发条件 | 解析逻辑 | 异常与失败语义（Fail Fast） |
| --- | --- | --- | --- |
| **1. 显式版本** | 请求携带 `x-model-version` | 要求 `route.allow_explicit_version == true`；在 `route.weighted_variants` 或 `default_variant` 中匹配 `weight_version == explicit` 且对应 `VariantPool` 可服务 | 路由禁止显式指定 → `400 InvalidRequest`；版本不存在 → `404 ModelNotFound`；版本存在但无可用实例 → `503 NoAvailableInstance`（**绝不静默回退到默认版本**） |
| **2. 会话版本锁定** | 未显式指定版本，且携带 `session_id` | 查询 `SessionAffinityTable::lookup(logical_model, session_id)`；若命中的 `variant` 仍在当前快照且 `VariantPool` 存在可用服务实例，则直接复用该 `variant` | 若旧版本已从快照下线或无可用服务实例，视为锁定自然失效，进入第 3 步重新选版本（并在后续 Prefill 选路中刷新会话绑定） |
| **3. 权重灰度分流** | 无显式指定且无有效会话锁定 | 若 `weighted_variants` 非空，过滤出 `weight > 0` 且 `VariantPool` 可服务的条目做快速无锁加权抽样；仅当 `weighted_variants` 为空时直接取 `default_variant` | 无可服务池直接返回 `503 NoAvailableInstance`（不静默回退到权重为 0 的版本） |

### `VariantPool` 可服务判定
- `DeploymentMode::Hybrid`：`!pool.prefills.is_empty()`；
- `DeploymentMode::Disaggregated`：`!pool.prefills.is_empty() && !pool.decodes.is_empty()`。

若某个处于灰度切流中的版本其 P 或 D 池已被清空（如全部进入 `Draining`），上述判定会自动将其从候选灰度列表中剔除，防止新请求落入缺腿版本。

### 短路径契约
- **`resolve_assets_for_tokenize(logical_model, explicit_version)`**：校验网关 `Ready` 后，按上述逻辑解析出目标 `ModelVariant`（无 `session_id`），直接返回 `(variant, Arc::clone(&pool.assets))`，**不申请 `AdmissionPermit`**。
- **`list_available_models()`**：遍历当前快照 `routes`，返回所有至少包含一个可服务 `VariantPool` 的逻辑模型 `(id, created)`（按 `id` 排序，输出稳定）。
