# 控制层（Control）总体设计

本文档定义 `laoyaoGateway` 控制层（`control/`）的职责边界、子目录划分、核心决策链路与对外窄契约。控制层是无业务状态的纯决策与治理层：向下只通过 [GatewayState](../state/overview.md) 读取无锁快照、池分层视图与原子指标并回写副作用，向上通过 `ControlPlane` 窄接口支撑 [执行层](../execution/overview.md)。[核心架构](../../../coredesign.md) · [功能总览](../../features.md)

## 核心设计

控制层对齐执行层与数据层的分层规范，围绕四个原则组织：

1. **极薄一级目录 + 4 个正交职责子目录，严格 2 层扁平结构**：一级目录仅保留 `mod.rs`（`ControlPlane` 窄契约、门面与配置）以及 `admission/`、`routing/`、`strategy/`、`resilience/` 四个子目录，单文件保持高内聚小体量，杜绝三层深嵌套与单文件堆砌。
2. **稳定选路底座与易变策略集平级解耦**：`routing/` 沉淀与算法无关的 `O(1)` 采样、熔断准入、凭证签发与多维打分；`strategy/` 每种选路策略独立成文件，支持按逻辑模型与角色（Prefill / Decode / Hybrid）自由绑定和热扩展。
3. **1000 RPS 热路径零全池扫描、零阻塞 I/O**：全部决策基于 `ArcSwap` 不可变快照、后台聚合的 `PoolLoadView` 及单实例原子负载完成，单次选路仅评估常数台（1~6 台）候选实例。
4. **语义确定、失败即报（Fail Fast）**：显式版本缺失或禁用直接拒单，不静默回退；未配置 `transfer_addr` 时不猜测地址下发跨节点 KV 拉取；网关处于 `Starting` / `Draining` 时直接拒新流并停止重试。

```mermaid
flowchart TD
    Exec["execution/ (Pipeline · Ingress)"]

    subgraph Control["control/ (GatewayControlPlane 门面)"]
        Adm["admission/ (生命周期门控 · 动态配额 · 版本路由与锁定)"]
        Rout["routing/ (RoutingEngine · O(1) 采样器 · 多维打分器)"]
        Strat["strategy/ (P2C · Session 迁移 · Prefix 加权 · Decode KV)"]
        Res["resilience/ (熔断状态机驱动 · 首包前重试判定)"]
    end

    State["state/ (GatewayState: topology · runtime · affinity · sync)"]

    Exec -->|"1. admit_and_resolve_variant / tokenize / models"| Adm
    Exec -->|"2. select_prefill / select_decode"| Rout
    Rout -->|"按模型/角色调度策略"| Strat
    Strat -->|"O(1) 采样与打分"| Rout
    Exec -->|"3. report_outcome"| Res

    Adm -->|"快照 · 配额 · 会话版本查询"| State
    Rout -->|"PoolLoadView · 原子负载 · 熔断准入 · LoadGuard"| State
    Strat -->|"Session 亲和读写 · Prefix 读写"| State
    Res -->|"推进熔断态 · 读生命周期"| State
```

## 内部模块分工

| 子目录 / 文件 | 核心职责 | 详细设计 |
| --- | --- | --- |
| **`mod.rs`** | 对 `execution/` 暴露的窄契约（`ControlPlane` trait、`AdmissionPermit`、`LoadGuard`、`ModelAssets`）、`ControlConfig` 与 `GatewayControlPlane` 门面装配 | 本篇 |
| **`admission/`** | 生命周期门控（`Starting`/`Draining`）、按在线网关数动态拆分的并发配额准入、逻辑模型 → `ModelVariant` 路由（显式版本、会话版本锁定、权重灰度）、模型列表与 `/v1/tokenize` 资产解析 | [Admission 设计](admission.md) |
| **`routing/`** | `RoutingEngine` 策略注册与分发、共用 `O(1)` `PoolSampler`（`PoolLoadView` 分级采样、`excluded` 过滤、熔断准入、`LoadGuard` 签发）及可插拔 `LoadScorer` 多维打分器 | [Routing 设计](routing.md) |
| **`strategy/`** | 可插拔选路策略集：无状态 `P2C`（跨角色复用）、动态 `Session` 亲和与迟滞迁移、`Prefix` 链式缓存加权、默认 Prefill 组合编排与 `Decode` 显存/延迟感知均衡 | [Strategy 设计](strategy.md) |
| **`resilience/`** | 按执行结果推进 `InstanceRuntime` 熔断状态机（含半开探测取消归还），并结合网关生命周期与重试预算给出首包前重试决策 | [Resilience 设计](resilience.md) |

## 对 `execution/` 的窄契约

`ControlPlane` 是执行层访问控制层的唯一入口：

| 接口 | 签名要点 | 行为语义 |
| --- | --- | --- |
| `admit_and_resolve_variant` | `(logical_model, explicit_version, session_id) -> ResolvedAdmission` | 依次执行生命周期检查、目标 `ModelVariant` 定标、按在线网关数拆分后的并发准入；返回 `(variant, mode, assets, AdmissionPermit)` |
| `resolve_assets_for_tokenize` | `(logical_model, explicit_version) -> (ModelVariant, Arc<ModelAssets>)` | `/v1/tokenize` 短路径：仅解析目标版本与只读模型资产，不占推理并发配额 |
| `select_prefill` | `(logical_model, variant, session_id, prefix_tokens, excluded) -> SelectedInstance` | 在 `variant` 的 Prefill/Hybrid 池中按已绑定策略选路，签发 `LoadGuard`、可选 `RemoteKvHint(MODE_PREFIX_PULL)` 并回写亲和/前缀状态 |
| `select_decode` | `(variant, ctx_len, excluded) -> SelectedInstance` | 严格在同一 `variant` 的 Decode 池中按显存与延迟均衡选路，签发 `LoadGuard` |
| `report_outcome` | `(instance_id, outcome) -> RetryDecision` | 驱动实例熔断状态机并返回 `Retry` 或 `Stop` |
| `is_ready` | `() -> bool` | 透传 `GatewayState::lifecycle() == Ready`，支撑 `/healthz/ready` |
| `list_available_models` | `() -> Vec<ModelInfo>` | 列出当前拓扑快照中至少存在一个健康可用 `VariantPool` 的逻辑模型 |

> **契约演进说明**：`select_prefill` 显式传入 `logical_model: &str`，确保与 `SessionAffinityTable` 的 `(logical_model, session_id)` 键严格一致（即使未来逻辑模型名与底层权重 `model_id` 存在别名映射也不会脱节）；`InstanceSpec` 预留可选 `transfer_addr: Option<String>`，仅在显式配置时才于 Session 迁移期间下发 `RemoteKvHint(MODE_PREFIX_PULL)`。

## 配置结构总览（`ControlConfig`）

`ControlConfig` 按四个子域收敛，各子模块只持有自身所需配置切片：

| 配置组 | 关键配置项 |
| --- | --- |
| `admission` | 集群全局并发上限、默认/按模型/按版本并发上限、单机保底并发下限 |
| `routing` | 指标过期阈值（`metrics_stale_ms`）、默认采样数 `sample_size`、Prefill/Decode 多维打分权重 |
| `strategy` | 默认 Prefill/Decode 策略类型、按逻辑模型覆写的策略绑定、Session 迁移红线/迟滞比率/边界值、Prefix 最小长度与命中折抵系数 |
| `resilience` | 熔断配置（`CircuitConfig`：连续失败阈值与冷却时长）、可选滑动窗口重试预算比例 |
