use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::control::{InstanceOutcome, RetryDecision};
use crate::state::GatewayState;

const UNINIT_WINDOW: u64 = u64::MAX;

#[derive(Debug, Clone, Copy)]
pub struct RetryBudgetConfig {
    pub enabled: bool,
    pub window_ms: u64,
    pub max_retry_ratio_pct: u32,
    pub min_retries_per_window: u32,
}

impl Default for RetryBudgetConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window_ms: 10_000,
            max_retry_ratio_pct: 20,
            min_retries_per_window: 5,
        }
    }
}

/// Lock-free tumbling-window retry budget preventing retry storms during wide pool degradation.
pub struct RetryPolicy {
    cfg: RetryBudgetConfig,
    window_start_mono_ms: AtomicU64,
    successes: AtomicU32,
    retries: AtomicU32,
}

impl RetryPolicy {
    pub fn new(cfg: RetryBudgetConfig) -> Self {
        Self {
            cfg,
            window_start_mono_ms: AtomicU64::new(UNINIT_WINDOW),
            successes: AtomicU32::new(0),
            retries: AtomicU32::new(0),
        }
    }

    fn rotate_if_expired(&self, now_mono_ms: u64) {
        let start = self.window_start_mono_ms.load(Ordering::Acquire);
        let expired = start == UNINIT_WINDOW
            || now_mono_ms.saturating_sub(start) >= self.cfg.window_ms.max(1);
        if expired
            && self
                .window_start_mono_ms
                .compare_exchange(start, now_mono_ms, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            self.successes.store(0, Ordering::Relaxed);
            self.retries.store(0, Ordering::Relaxed);
        }
    }

    fn try_consume_retry(&self, now_mono_ms: u64) -> bool {
        if !self.cfg.enabled {
            return true;
        }
        self.rotate_if_expired(now_mono_ms);

        let mut cur = self.retries.load(Ordering::Acquire);
        loop {
            let succ = self.successes.load(Ordering::Acquire) as u64;
            let next = cur as u64 + 1;
            let allowed = cur < self.cfg.min_retries_per_window
                || next * 100 <= (succ + next) * (self.cfg.max_retry_ratio_pct as u64);
            if !allowed {
                return false;
            }
            match self.retries.compare_exchange_weak(
                cur,
                cur.saturating_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn decide(
        &self,
        state: &GatewayState,
        outcome: InstanceOutcome,
        now_mono_ms: u64,
    ) -> RetryDecision {
        match outcome {
            InstanceOutcome::Success => {
                if self.cfg.enabled {
                    self.rotate_if_expired(now_mono_ms);
                    self.successes.fetch_add(1, Ordering::Relaxed);
                }
                RetryDecision::Stop
            }
            InstanceOutcome::RetryableError => {
                if !state.is_ready() {
                    return RetryDecision::Stop;
                }
                if self.try_consume_retry(now_mono_ms) {
                    RetryDecision::Retry
                } else {
                    RetryDecision::Stop
                }
            }
            InstanceOutcome::UpstreamFailureNoRetry
            | InstanceOutcome::NonRetryableError
            | InstanceOutcome::Cancelled => RetryDecision::Stop,
        }
    }
}
