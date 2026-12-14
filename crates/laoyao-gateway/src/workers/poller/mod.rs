pub mod http_client;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::state::GatewayState;

#[derive(Debug, Clone, Copy)]
pub struct MetricsPollerConfig {
    pub interval: Duration,
    pub timeout: Duration,
    pub max_concurrency: usize,
    pub unhealthy_threshold: u32,
}

impl Default for MetricsPollerConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_millis(250),
            timeout: Duration::from_millis(200),
            max_concurrency: 64,
            unhealthy_threshold: 3,
        }
    }
}

/// Periodically polls `laoyaoInfer` `GET /load` endpoints and rebuilds `PoolLoadView`s.
pub struct MetricsPoller {
    cfg: MetricsPollerConfig,
    consecutive_failures: Arc<Mutex<HashMap<String, u32>>>,
}

impl MetricsPoller {
    pub fn new(cfg: MetricsPollerConfig) -> Self {
        Self {
            cfg,
            consecutive_failures: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub async fn poll_once(&self, state: &Arc<GatewayState>) {
        let snap = state.snapshot();
        let sem = Arc::new(Semaphore::new(self.cfg.max_concurrency.max(1)));
        let mut join_set = JoinSet::new();
        let mut active_ids = HashSet::with_capacity(snap.all_instances.len());

        for entry in &snap.all_instances {
            active_ids.insert(entry.instance_id.clone());
            let Some(addr) = entry.metrics_addr.clone() else {
                continue;
            };
            let rt = entry.runtime.clone();
            let id = entry.instance_id.clone();
            let state_c = state.clone();
            let sem_c = sem.clone();
            let failures = self.consecutive_failures.clone();
            let timeout = self.cfg.timeout;
            let threshold = self.cfg.unhealthy_threshold.max(1);

            join_set.spawn(async move {
                let Ok(_permit) = sem_c.acquire_owned().await else {
                    return;
                };
                match http_client::fetch_infer_load(&addr, timeout).await {
                    Ok(payload) => {
                        let prev = failures.lock().unwrap().remove(&id).unwrap_or(0);
                        if prev >= threshold {
                            tracing::info!(instance = %id, addr = %addr, "instance /load polling recovered");
                        }
                        rt.apply_infer_load(&payload, state_c.clock().mono_now_ms());
                    }
                    Err(err) => {
                        let count = {
                            let mut map = failures.lock().unwrap();
                            let c = map.entry(id.clone()).or_insert(0);
                            *c = c.saturating_add(1);
                            *c
                        };
                        if count == threshold {
                            rt.mark_metrics_unhealthy();
                            tracing::warn!(instance = %id, addr = %addr, failures = count, %err, "marking instance metrics unhealthy");
                        } else if count > threshold {
                            rt.mark_metrics_unhealthy();
                            tracing::debug!(instance = %id, addr = %addr, failures = count, %err, "instance /load still failing");
                        } else {
                            tracing::debug!(instance = %id, addr = %addr, failures = count, %err, "transient /load poll failure");
                        }
                    }
                }
            });
        }

        while join_set.join_next().await.is_some() {}

        self.consecutive_failures
            .lock()
            .unwrap()
            .retain(|k, _| active_ids.contains(k));
        state.refresh_pool_views();
    }

    pub async fn run(self, state: Arc<GatewayState>, cancel: CancellationToken) {
        let mut ticker = tokio::time::interval(self.cfg.interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = ticker.tick() => {
                    self.poll_once(&state).await;
                }
            }
        }
    }
}
