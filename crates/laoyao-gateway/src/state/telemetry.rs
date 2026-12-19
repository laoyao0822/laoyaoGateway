use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::protocol::internal::{CacheTtlTier, CacheUsage};

const TTFT_BUCKETS: [f64; 12] = [
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
const TPOT_BUCKETS: [f64; 12] = [
    0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0,
];
const HANDOFF_BUCKETS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ModelKey {
    model: String,
    version: String,
}

struct AtomicHistogram<const N: usize> {
    bounds: &'static [f64; N],
    buckets: [AtomicU64; N],
    overflow: AtomicU64,
    sum_nanos: AtomicU64,
    count: AtomicU64,
}

impl<const N: usize> AtomicHistogram<N> {
    fn new(bounds: &'static [f64; N]) -> Self {
        Self {
            bounds,
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            overflow: AtomicU64::new(0),
            sum_nanos: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn observe(&self, dur: Duration) {
        let secs = dur.as_secs_f64();
        let mut placed = false;
        for (idx, &bound) in self.bounds.iter().enumerate() {
            if secs <= bound {
                self.buckets[idx].fetch_add(1, Ordering::Relaxed);
                placed = true;
                break;
            }
        }
        if !placed {
            self.overflow.fetch_add(1, Ordering::Relaxed);
        }
        let nanos = dur.as_nanos().min(u64::MAX as u128) as u64;
        self.sum_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    fn render(&self, out: &mut String, metric: &str, model: &str, version: &str) {
        let mut cumulative = 0u64;
        for (idx, &bound) in self.bounds.iter().enumerate() {
            cumulative += self.buckets[idx].load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "{metric}_bucket{{model=\"{model}\",version=\"{version}\",le=\"{bound}\"}} {cumulative}"
            );
        }
        let total = cumulative + self.overflow.load(Ordering::Relaxed);
        let sum_secs = self.sum_nanos.load(Ordering::Relaxed) as f64 / 1e9;
        let _ = writeln!(
            out,
            "{metric}_bucket{{model=\"{model}\",version=\"{version}\",le=\"+Inf\"}} {total}"
        );
        let _ = writeln!(
            out,
            "{metric}_sum{{model=\"{model}\",version=\"{version}\"}} {sum_secs:.6}"
        );
        let _ = writeln!(
            out,
            "{metric}_count{{model=\"{model}\",version=\"{version}\"}} {}",
            self.count.load(Ordering::Relaxed)
        );
    }
}

struct ModelTelemetry {
    ttft: AtomicHistogram<12>,
    tpot: AtomicHistogram<12>,
    pd_handoff: AtomicHistogram<11>,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    cache_write_tokens_5m: AtomicU64,
    cache_write_tokens_1h: AtomicU64,
    completion_tokens: AtomicU64,
    pre_first_token_retries: AtomicU64,
    outcomes: Mutex<BTreeMap<(u16, &'static str), u64>>,
}

impl ModelTelemetry {
    fn new() -> Self {
        Self {
            ttft: AtomicHistogram::new(&TTFT_BUCKETS),
            tpot: AtomicHistogram::new(&TPOT_BUCKETS),
            pd_handoff: AtomicHistogram::new(&HANDOFF_BUCKETS),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            cache_write_tokens_5m: AtomicU64::new(0),
            cache_write_tokens_1h: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            pre_first_token_retries: AtomicU64::new(0),
            outcomes: Mutex::new(BTreeMap::new()),
        }
    }
}

/// Low-contention per-`(model, version)` request telemetry exposed on `/metrics` for `tai-monitoring`.
pub struct RequestTelemetry {
    models: RwLock<BTreeMap<ModelKey, Arc<ModelTelemetry>>>,
}

impl Default for RequestTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

const MAX_TELEMETRY_SERIES: usize = 256;

impl RequestTelemetry {
    pub fn new() -> Self {
        Self {
            models: RwLock::new(BTreeMap::new()),
        }
    }

    fn get_or_create(&self, model: &str, version: &str) -> Arc<ModelTelemetry> {
        let key = ModelKey {
            model: model.to_string(),
            version: version.to_string(),
        };
        if let Some(entry) = self.models.read().unwrap().get(&key) {
            return entry.clone();
        }
        let mut guard = self.models.write().unwrap();
        if let Some(entry) = guard.get(&key) {
            return entry.clone();
        }
        let bounded_key = if guard.len() >= MAX_TELEMETRY_SERIES {
            ModelKey {
                model: "_other".to_string(),
                version: "_other".to_string(),
            }
        } else {
            key
        };
        guard
            .entry(bounded_key)
            .or_insert_with(|| Arc::new(ModelTelemetry::new()))
            .clone()
    }

    pub fn record_ttft(&self, model: &str, version: &str, dur: Duration) {
        self.get_or_create(model, version).ttft.observe(dur);
    }

    pub fn record_tpot(&self, model: &str, version: &str, dur: Duration) {
        self.get_or_create(model, version).tpot.observe(dur);
    }

    pub fn record_pd_handoff(&self, model: &str, version: &str, dur: Duration) {
        self.get_or_create(model, version).pd_handoff.observe(dur);
    }

    pub fn record_pre_first_token_retry(&self, model: &str, version: &str) {
        self.get_or_create(model, version)
            .pre_first_token_retries
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tokens(
        &self,
        model: &str,
        version: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        cache: CacheUsage,
    ) {
        let m = self.get_or_create(model, version);
        m.prompt_tokens.fetch_add(prompt_tokens, Ordering::Relaxed);
        m.completion_tokens
            .fetch_add(completion_tokens, Ordering::Relaxed);
        if cache.cached_tokens > 0 {
            m.cached_tokens
                .fetch_add(cache.cached_tokens, Ordering::Relaxed);
        }
        if cache.cache_write_tokens > 0 {
            match cache.cache_ttl_tier {
                CacheTtlTier::Ttl1h => m
                    .cache_write_tokens_1h
                    .fetch_add(cache.cache_write_tokens, Ordering::Relaxed),
                CacheTtlTier::Ttl5m | CacheTtlTier::Unspecified => m
                    .cache_write_tokens_5m
                    .fetch_add(cache.cache_write_tokens, Ordering::Relaxed),
            };
        }
    }

    pub fn record_outcome(
        &self,
        model: &str,
        version: &str,
        status_code: u16,
        error_type: &'static str,
    ) {
        let m = self.get_or_create(model, version);
        *m.outcomes
            .lock()
            .unwrap()
            .entry((status_code, error_type))
            .or_insert(0) += 1;
    }

    pub fn render_prometheus(&self, out: &mut String) {
        let snapshot: Vec<(ModelKey, Arc<ModelTelemetry>)> = self
            .models
            .read()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if snapshot.is_empty() {
            return;
        }

        let escaped: Vec<(String, String, Arc<ModelTelemetry>)> = snapshot
            .into_iter()
            .map(|(k, v)| (escape_label(&k.model), escape_label(&k.version), v))
            .collect();

        if escaped.iter().any(|(_, _, m)| m.ttft.count() > 0) {
            let _ = writeln!(out, "# TYPE laoyao_gateway_ttft_seconds histogram");
            for (model, ver, m) in &escaped {
                if m.ttft.count() > 0 {
                    m.ttft.render(out, "laoyao_gateway_ttft_seconds", model, ver);
                }
            }
        }

        if escaped.iter().any(|(_, _, m)| m.tpot.count() > 0) {
            let _ = writeln!(out, "# TYPE laoyao_gateway_tpot_seconds histogram");
            for (model, ver, m) in &escaped {
                if m.tpot.count() > 0 {
                    m.tpot.render(out, "laoyao_gateway_tpot_seconds", model, ver);
                }
            }
        }

        if escaped.iter().any(|(_, _, m)| m.pd_handoff.count() > 0) {
            let _ = writeln!(
                out,
                "# TYPE laoyao_gateway_pd_handoff_duration_seconds histogram"
            );
            for (model, ver, m) in &escaped {
                if m.pd_handoff.count() > 0 {
                    m.pd_handoff.render(
                        out,
                        "laoyao_gateway_pd_handoff_duration_seconds",
                        model,
                        ver,
                    );
                }
            }
        }

        let _ = writeln!(out, "# TYPE laoyao_gateway_prompt_tokens_total counter");
        for (model, ver, m) in &escaped {
            let _ = writeln!(
                out,
                "laoyao_gateway_prompt_tokens_total{{model=\"{model}\",version=\"{ver}\"}} {}",
                m.prompt_tokens.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# TYPE laoyao_gateway_cached_tokens_total counter");
        for (model, ver, m) in &escaped {
            let _ = writeln!(
                out,
                "laoyao_gateway_cached_tokens_total{{model=\"{model}\",version=\"{ver}\"}} {}",
                m.cached_tokens.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# TYPE laoyao_gateway_cache_write_tokens_total counter");
        for (model, ver, m) in &escaped {
            let _ = writeln!(
                out,
                "laoyao_gateway_cache_write_tokens_total{{model=\"{model}\",version=\"{ver}\",ttl_tier=\"5m\"}} {}",
                m.cache_write_tokens_5m.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "laoyao_gateway_cache_write_tokens_total{{model=\"{model}\",version=\"{ver}\",ttl_tier=\"1h\"}} {}",
                m.cache_write_tokens_1h.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# TYPE laoyao_gateway_completion_tokens_total counter");
        for (model, ver, m) in &escaped {
            let _ = writeln!(
                out,
                "laoyao_gateway_completion_tokens_total{{model=\"{model}\",version=\"{ver}\"}} {}",
                m.completion_tokens.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# TYPE laoyao_gateway_cache_hit_ratio gauge");
        for (model, ver, m) in &escaped {
            let prompt = m.prompt_tokens.load(Ordering::Relaxed);
            let cached = m.cached_tokens.load(Ordering::Relaxed);
            let ratio = if prompt > 0 {
                (cached as f64 / prompt as f64).min(1.0)
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "laoyao_gateway_cache_hit_ratio{{model=\"{model}\",version=\"{ver}\"}} {ratio:.6}"
            );
        }

        let _ = writeln!(
            out,
            "# TYPE laoyao_gateway_pre_first_token_retries_total counter"
        );
        for (model, ver, m) in &escaped {
            let _ = writeln!(
                out,
                "laoyao_gateway_pre_first_token_retries_total{{model=\"{model}\",version=\"{ver}\"}} {}",
                m.pre_first_token_retries.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# TYPE laoyao_gateway_requests_total counter");
        for (model, ver, m) in &escaped {
            let outcomes = m.outcomes.lock().unwrap();
            for ((code, err_type), count) in outcomes.iter() {
                let _ = writeln!(
                    out,
                    "laoyao_gateway_requests_total{{model=\"{model}\",version=\"{ver}\",status_code=\"{code}\",error_type=\"{err_type}\"}} {count}"
                );
            }
        }
    }
}

fn escape_label(raw: &str) -> String {
    raw.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}
