use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use serde::Deserialize;

use crate::control::LoadGuard;

const NEVER_POLLED: u64 = u64::MAX;

// Packed into a single `AtomicU64`: top 2 bits = circuit tag, bottom 62 bits = payload
// (`open_until_mono_ms` for Open, monotonic `probe_gen` for HalfOpenProbing).
const CIRCUIT_CLOSED: u8 = 0;
const CIRCUIT_OPEN: u8 = 1;
const CIRCUIT_HALF_OPEN_IDLE: u8 = 2;
const CIRCUIT_HALF_OPEN_PROBING: u8 = 3;
const CIRCUIT_STATE_SHIFT: u32 = 62;
const CIRCUIT_PAYLOAD_MASK: u64 = (1u64 << CIRCUIT_STATE_SHIFT) - 1;

#[inline]
const fn pack_circuit(tag: u8, payload: u64) -> u64 {
    ((tag as u64) << CIRCUIT_STATE_SHIFT) | (payload & CIRCUIT_PAYLOAD_MASK)
}

#[inline]
const fn unpack_tag(raw: u64) -> u8 {
    (raw >> CIRCUIT_STATE_SHIFT) as u8
}

#[inline]
const fn unpack_payload(raw: u64) -> u64 {
    raw & CIRCUIT_PAYLOAD_MASK
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CircuitState {
    Closed = 0,
    Open = 1,
    HalfOpen = 2,
}

impl CircuitState {
    fn from_tag(tag: u8) -> Self {
        match tag {
            CIRCUIT_OPEN => Self::Open,
            CIRCUIT_HALF_OPEN_IDLE | CIRCUIT_HALF_OPEN_PROBING => Self::HalfOpen,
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

    circuit: AtomicU64,
    next_probe_gen: AtomicU64,
    consecutive_failures: AtomicU32,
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
            circuit: AtomicU64::new(pack_circuit(CIRCUIT_CLOSED, 0)),
            next_probe_gen: AtomicU64::new(1),
            consecutive_failures: AtomicU32::new(0),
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
        self.acquire_load_guard_inner(tokens, None)
    }

    /// Atomically acquire circuit admission and an automatic `LoadGuard`.
    /// When the circuit admits a `HalfOpenProbe`, the returned `LoadGuard` owns that exact
    /// probe generation and automatically releases it on Drop if no terminal outcome moved
    /// the circuit to `Closed` or `Open`.
    pub fn try_acquire_guarded(
        self: &Arc<Self>,
        tokens: u64,
        now_mono_ms: u64,
    ) -> Option<LoadGuard> {
        let probe_gen = match self.try_acquire_circuit_inner(now_mono_ms) {
            CircuitClaim::Allowed => None,
            CircuitClaim::HalfOpenProbe(gen) => Some(gen),
            CircuitClaim::Rejected => return None,
        };
        Some(self.acquire_load_guard_inner(tokens, probe_gen))
    }

    fn acquire_load_guard_inner(
        self: &Arc<Self>,
        tokens: u64,
        probe_gen: Option<u64>,
    ) -> LoadGuard {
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
            if let Some(gen) = probe_gen {
                rt.release_probe_gen(gen);
            }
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

        let raw_circuit = self.circuit.load(Ordering::Acquire);
        let tag = unpack_tag(raw_circuit);
        let circuit_state = CircuitState::from_tag(tag);
        let circuit_open_blocking =
            tag == CIRCUIT_OPEN && now_mono_ms < unpack_payload(raw_circuit);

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
        CircuitState::from_tag(unpack_tag(self.circuit.load(Ordering::Acquire)))
    }

    /// True when this instance is healthy enough to serve as a cross-instance `PrefixPull` KV source.
    pub fn is_transfer_source_healthy(&self) -> bool {
        self.circuit_state() == CircuitState::Closed
            && self.metrics_healthy.load(Ordering::Acquire)
    }

    pub fn try_acquire_circuit(&self, now_mono_ms: u64) -> CircuitAcquire {
        match self.try_acquire_circuit_inner(now_mono_ms) {
            CircuitClaim::Allowed => CircuitAcquire::Allowed,
            CircuitClaim::HalfOpenProbe(_) => CircuitAcquire::HalfOpenProbe,
            CircuitClaim::Rejected => CircuitAcquire::Rejected,
        }
    }

    fn try_acquire_circuit_inner(&self, now_mono_ms: u64) -> CircuitClaim {
        loop {
            let cur = self.circuit.load(Ordering::Acquire);
            match unpack_tag(cur) {
                CIRCUIT_CLOSED => return CircuitClaim::Allowed,
                tag @ (CIRCUIT_OPEN | CIRCUIT_HALF_OPEN_IDLE) => {
                    if tag == CIRCUIT_OPEN && now_mono_ms < unpack_payload(cur) {
                        return CircuitClaim::Rejected;
                    }
                    let gen = self.alloc_probe_gen();
                    if self
                        .circuit
                        .compare_exchange(
                            cur,
                            pack_circuit(CIRCUIT_HALF_OPEN_PROBING, gen),
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return CircuitClaim::HalfOpenProbe(gen);
                    }
                }
                _ => return CircuitClaim::Rejected,
            }
        }
    }

    fn alloc_probe_gen(&self) -> u64 {
        let g = self.next_probe_gen.fetch_add(1, Ordering::Relaxed) & CIRCUIT_PAYLOAD_MASK;
        if g == 0 { 1 } else { g }
    }

    fn release_probe_gen(&self, gen: u64) {
        let _ = self.circuit.compare_exchange(
            pack_circuit(CIRCUIT_HALF_OPEN_PROBING, gen),
            pack_circuit(CIRCUIT_HALF_OPEN_IDLE, 0),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        self.circuit
            .store(pack_circuit(CIRCUIT_CLOSED, 0), Ordering::Release);
    }

    pub fn record_retryable_failure(&self, now_mono_ms: u64, cfg: &CircuitConfig) {
        let open_val = pack_circuit(
            CIRCUIT_OPEN,
            now_mono_ms.saturating_add(cfg.open_duration_ms),
        );
        loop {
            let cur = self.circuit.load(Ordering::Acquire);
            match unpack_tag(cur) {
                CIRCUIT_OPEN => return,
                CIRCUIT_HALF_OPEN_IDLE | CIRCUIT_HALF_OPEN_PROBING => {
                    if self
                        .circuit
                        .compare_exchange(cur, open_val, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        return;
                    }
                }
                CIRCUIT_CLOSED => {
                    let fails = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
                    if fails >= cfg.failure_threshold.max(1) {
                        let _ = self.circuit.compare_exchange(
                            cur,
                            open_val,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        );
                    }
                    return;
                }
                _ => return,
            }
        }
    }

    /// Release an active HalfOpen probe slot without closing or reopening the circuit.
    pub fn release_cancelled_probe(&self) {
        let mut cur = self.circuit.load(Ordering::Acquire);
        while unpack_tag(cur) == CIRCUIT_HALF_OPEN_PROBING {
            match self.circuit.compare_exchange_weak(
                cur,
                pack_circuit(CIRCUIT_HALF_OPEN_IDLE, 0),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}

enum CircuitClaim {
    Allowed,
    HalfOpenProbe(u64),
    Rejected,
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
