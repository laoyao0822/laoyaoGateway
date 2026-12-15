use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};

use serde::Deserialize;

use crate::control::LoadGuard;

const NEVER_POLLED: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CircuitState {
    Closed = 0,
    Open = 1,
    HalfOpen = 2,
}

impl CircuitState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Open,
            2 => Self::HalfOpen,
            _ => Self::Closed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitAcquire {
    Allowed,
    HalfOpenProbe,
    Rejected,
}

#[derive(Debug, Clone, Copy)]
pub struct CircuitConfig {
    pub failure_threshold: u32,
    pub open_duration_ms: u64,
}

impl Default for CircuitConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 3,
            open_duration_ms: 15_000,
        }
    }
}

/// Subset of `laoyaoInfer` `MonitorHttpServer` `GET /load` per-DP-domain JSON object.
#[derive(Debug, Clone, Deserialize)]
pub struct InferDomainLoad {
    pub active_tokens: usize,
    pub hbm_used_ratio: f64,
    pub ema_step_latency_us: f64,
}

/// Subset of `laoyaoInfer` `MonitorHttpServer` `GET /load` JSON response.
/// Required fields are deserialized strictly (no silent defaults) so schema mismatches fail fast.
#[derive(Debug, Clone, Deserialize)]
pub struct InferLoadPayload {
    pub healthy: bool,
    pub waiting_requests: usize,
    pub active_requests: usize,
    pub dram_used_ratio: f64,
    pub domains: Vec<InferDomainLoad>,
}

fn ratio_to_bps(ratio: f64) -> u32 {
    if !ratio.is_finite() {
        0
    } else {
        (ratio.clamp(0.0, 1.0) * 10_000.0).round() as u32
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RemoteMetrics {
    pub running_reqs: u32,
    pub waiting_reqs: u32,
    pub active_tokens: u64,
    pub kv_cache_usage_bps: u32,
    pub dram_usage_bps: u32,
    pub ema_step_latency_us: u64,
}

impl RemoteMetrics {
    /// Aggregate a `laoyaoInfer` `/load` snapshot (taking bottleneck max across DP domains).
    pub fn from_infer_load(load: &InferLoadPayload) -> Self {
        let mut active_tokens: u64 = 0;
        let mut max_hbm_bps: u32 = 0;
        let mut max_ema_us: u64 = 0;
        for d in &load.domains {
            active_tokens = active_tokens.saturating_add(d.active_tokens as u64);
            max_hbm_bps = max_hbm_bps.max(ratio_to_bps(d.hbm_used_ratio));
            if d.ema_step_latency_us.is_finite() && d.ema_step_latency_us > 0.0 {
                max_ema_us = max_ema_us.max(d.ema_step_latency_us.round() as u64);
            }
        }
        Self {
            running_reqs: load.active_requests.min(u32::MAX as usize) as u32,
            waiting_reqs: load.waiting_requests.min(u32::MAX as usize) as u32,
            active_tokens,
            kv_cache_usage_bps: max_hbm_bps,
            dram_usage_bps: ratio_to_bps(load.dram_used_ratio),
            ema_step_latency_us: max_ema_us,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceLoadView {
    pub effective_reqs: u32,
    pub effective_tokens: u64,
    pub kv_cache_usage_bps: u32,
    pub dram_usage_bps: u32,
    pub ema_step_latency_us: u64,
    pub local_inflight_reqs: u32,
    pub local_inflight_tokens: u64,
    pub metrics_healthy: bool,
    pub metrics_stale: bool,
    pub circuit_state: CircuitState,
    /// True only while circuit is `Open` AND cooldown window has not yet expired.
    pub circuit_open_blocking: bool,
}

/// Lock-free per-instance runtime soft state:
/// remote polled metrics + gap deltas (to prevent double counting) + controlled circuit breaker.
pub struct InstanceRuntime {
    remote_running_reqs: AtomicU32,
    remote_waiting_reqs: AtomicU32,
    remote_active_tokens: AtomicU64,
    kv_cache_usage_bps: AtomicU32,
    dram_usage_bps: AtomicU32,
    ema_step_latency_us: AtomicU64,
    metrics_updated_mono_ms: AtomicU64,
    metrics_healthy: AtomicBool,

    delta_since_poll_reqs: AtomicU32,
    delta_since_poll_tokens: AtomicU64,
    local_inflight_reqs: AtomicU32,
    local_inflight_tokens: AtomicU64,

    circuit_state: AtomicU8,
    consecutive_failures: AtomicU32,
    open_until_mono_ms: AtomicU64,
    half_open_probe_inflight: AtomicBool,
}

impl Default for InstanceRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl InstanceRuntime {
    pub fn new() -> Self {
        Self {
            remote_running_reqs: AtomicU32::new(0),
            remote_waiting_reqs: AtomicU32::new(0),
            remote_active_tokens: AtomicU64::new(0),
            kv_cache_usage_bps: AtomicU32::new(0),
            dram_usage_bps: AtomicU32::new(0),
            ema_step_latency_us: AtomicU64::new(0),
            metrics_updated_mono_ms: AtomicU64::new(NEVER_POLLED),
            metrics_healthy: AtomicBool::new(true),
            delta_since_poll_reqs: AtomicU32::new(0),
            delta_since_poll_tokens: AtomicU64::new(0),
            local_inflight_reqs: AtomicU32::new(0),
            local_inflight_tokens: AtomicU64::new(0),
            circuit_state: AtomicU8::new(CircuitState::Closed as u8),
            consecutive_failures: AtomicU32::new(0),
            open_until_mono_ms: AtomicU64::new(0),
            half_open_probe_inflight: AtomicBool::new(false),
        }
    }

    /// Apply a parsed `laoyaoInfer` `GET /load` JSON snapshot directly.
    pub fn apply_infer_load(&self, payload: &InferLoadPayload, now_mono_ms: u64) {
        if !payload.healthy {
            self.mark_metrics_unhealthy();
            return;
        }
        self.apply_remote_metrics(RemoteMetrics::from_infer_load(payload), now_mono_ms);
    }

    /// Overwrite remote metrics pulled from `laoyaoInfer` and zero gap deltas to avoid double counting.
    pub fn apply_remote_metrics(&self, m: RemoteMetrics, now_mono_ms: u64) {
        self.remote_running_reqs.store(m.running_reqs, Ordering::Relaxed);
        self.remote_waiting_reqs.store(m.waiting_reqs, Ordering::Relaxed);
        self.remote_active_tokens.store(m.active_tokens, Ordering::Relaxed);
        self.kv_cache_usage_bps.store(m.kv_cache_usage_bps.min(10_000), Ordering::Relaxed);
        self.dram_usage_bps.store(m.dram_usage_bps.min(10_000), Ordering::Relaxed);
        self.ema_step_latency_us.store(m.ema_step_latency_us, Ordering::Relaxed);
        self.delta_since_poll_reqs.store(0, Ordering::Relaxed);
        self.delta_since_poll_tokens.store(0, Ordering::Relaxed);
        self.metrics_healthy.store(true, Ordering::Relaxed);
        self.metrics_updated_mono_ms.store(now_mono_ms, Ordering::Release);
    }

    pub fn mark_metrics_unhealthy(&self) {
        self.metrics_healthy.store(false, Ordering::Release);
    }

    /// Acquire an automatic `LoadGuard` incrementing both persistent inflight and gap deltas.
    pub fn acquire_load_guard(self: &Arc<Self>, tokens: u64) -> LoadGuard {
        self.local_inflight_reqs.fetch_add(1, Ordering::Relaxed);
        self.local_inflight_tokens.fetch_add(tokens, Ordering::Relaxed);
        self.delta_since_poll_reqs.fetch_add(1, Ordering::Relaxed);
        self.delta_since_poll_tokens.fetch_add(tokens, Ordering::Relaxed);

        let rt = self.clone();
        LoadGuard::new(move || {
            sat_sub_u32(&rt.local_inflight_reqs, 1);
            sat_sub_u64(&rt.local_inflight_tokens, tokens);
            sat_sub_u32(&rt.delta_since_poll_reqs, 1);
            sat_sub_u64(&rt.delta_since_poll_tokens, tokens);
        })
    }

    pub fn load_view(&self, now_mono_ms: u64, stale_threshold_ms: u64) -> InstanceLoadView {
        let updated = self.metrics_updated_mono_ms.load(Ordering::Acquire);
        let metrics_healthy = self.metrics_healthy.load(Ordering::Acquire);
        let metrics_stale =
            updated == NEVER_POLLED || now_mono_ms.saturating_sub(updated) > stale_threshold_ms;
        let local_reqs = self.local_inflight_reqs.load(Ordering::Relaxed);
        let local_tokens = self.local_inflight_tokens.load(Ordering::Relaxed);

        let (effective_reqs, effective_tokens, kv_bps, dram_bps, ema_us) =
            if !metrics_stale && metrics_healthy {
                let r = self
                    .remote_running_reqs
                    .load(Ordering::Relaxed)
                    .saturating_add(self.remote_waiting_reqs.load(Ordering::Relaxed))
                    .saturating_add(self.delta_since_poll_reqs.load(Ordering::Relaxed));
                let t = self
                    .remote_active_tokens
                    .load(Ordering::Relaxed)
                    .saturating_add(self.delta_since_poll_tokens.load(Ordering::Relaxed));
                (
                    r,
                    t,
                    self.kv_cache_usage_bps.load(Ordering::Relaxed),
                    self.dram_usage_bps.load(Ordering::Relaxed),
                    self.ema_step_latency_us.load(Ordering::Relaxed),
                )
            } else {
                (local_reqs, local_tokens, 0, 0, 0)
            };

        let circuit_state = self.circuit_state();
        let circuit_open_blocking = circuit_state == CircuitState::Open
            && now_mono_ms < self.open_until_mono_ms.load(Ordering::Acquire);

        InstanceLoadView {
            effective_reqs,
            effective_tokens,
            kv_cache_usage_bps: kv_bps,
            dram_usage_bps: dram_bps,
            ema_step_latency_us: ema_us,
            local_inflight_reqs: local_reqs,
            local_inflight_tokens: local_tokens,
            metrics_healthy,
            metrics_stale,
            circuit_state,
            circuit_open_blocking,
        }
    }

    pub fn circuit_state(&self) -> CircuitState {
        CircuitState::from_u8(self.circuit_state.load(Ordering::Acquire))
    }

    /// True when this instance is healthy enough to serve as a cross-instance `PrefixPull` KV source.
    pub fn is_transfer_source_healthy(&self) -> bool {
        self.circuit_state() == CircuitState::Closed
            && self.metrics_healthy.load(Ordering::Acquire)
    }

    pub fn try_acquire_circuit(&self, now_mono_ms: u64) -> CircuitAcquire {
        match self.circuit_state() {
            CircuitState::Closed => CircuitAcquire::Allowed,
            CircuitState::Open => {
                if now_mono_ms < self.open_until_mono_ms.load(Ordering::Acquire) {
                    return CircuitAcquire::Rejected;
                }
                let _ = self.circuit_state.compare_exchange(
                    CircuitState::Open as u8,
                    CircuitState::HalfOpen as u8,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                self.try_claim_probe()
            }
            CircuitState::HalfOpen => self.try_claim_probe(),
        }
    }

    fn try_claim_probe(&self) -> CircuitAcquire {
        if self
            .half_open_probe_inflight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            CircuitAcquire::HalfOpenProbe
        } else {
            CircuitAcquire::Rejected
        }
    }

    fn open_circuit(&self, now_mono_ms: u64, cfg: &CircuitConfig) {
        self.open_until_mono_ms
            .store(now_mono_ms.saturating_add(cfg.open_duration_ms), Ordering::Release);
        self.circuit_state.store(CircuitState::Open as u8, Ordering::Release);
        self.half_open_probe_inflight.store(false, Ordering::Release);
    }

    pub fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        self.half_open_probe_inflight.store(false, Ordering::Release);
        self.circuit_state.store(CircuitState::Closed as u8, Ordering::Release);
    }

    pub fn record_retryable_failure(&self, now_mono_ms: u64, cfg: &CircuitConfig) {
        match self.circuit_state() {
            CircuitState::Open => {}
            CircuitState::HalfOpen => self.open_circuit(now_mono_ms, cfg),
            CircuitState::Closed => {
                let fails = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
                if fails >= cfg.failure_threshold.max(1) {
                    self.open_circuit(now_mono_ms, cfg);
                }
            }
        }
    }

    /// Release the single HalfOpen probe token if the probe was cancelled by client disconnect.
    pub fn release_cancelled_probe(&self) {
        if self.circuit_state() == CircuitState::HalfOpen {
            self.half_open_probe_inflight.store(false, Ordering::Release);
        }
    }
}

macro_rules! impl_sat_sub {
    ($fn_name:ident, $atom:ty, $ty:ty) => {
        fn $fn_name(atom: &$atom, val: $ty) {
            let mut cur = atom.load(Ordering::Relaxed);
            while let Err(actual) = atom.compare_exchange_weak(
                cur,
                cur.saturating_sub(val),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                cur = actual;
            }
        }
    };
}
impl_sat_sub!(sat_sub_u32, AtomicU32, u32);
impl_sat_sub!(sat_sub_u64, AtomicU64, u64);

/// Holds `instance_id -> Arc<InstanceRuntime>` for topology compilation & GC;
/// the hot path reads `InstanceRuntime` directly from `InstanceEntry`.
#[derive(Default)]
pub struct RuntimeStore {
    map: RwLock<HashMap<String, Arc<InstanceRuntime>>>,
}

impl RuntimeStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_create(&self, instance_id: &str) -> Arc<InstanceRuntime> {
        if let Some(rt) = self.map.read().unwrap().get(instance_id).cloned() {
            return rt;
        }
        self.map
            .write()
            .unwrap()
            .entry(instance_id.to_string())
            .or_insert_with(|| Arc::new(InstanceRuntime::new()))
            .clone()
    }

    pub fn get(&self, instance_id: &str) -> Option<Arc<InstanceRuntime>> {
        self.map.read().unwrap().get(instance_id).cloned()
    }

    pub fn retain_instances(&self, active_ids: &HashSet<String>) -> usize {
        let mut guard = self.map.write().unwrap();
        let before = guard.len();
        guard.retain(|id, _| active_ids.contains(id));
        before - guard.len()
    }
}
