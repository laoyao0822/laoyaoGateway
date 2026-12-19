use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::control::AdmissionPermit;
use crate::protocol::internal::ModelVariant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuotaReject {
    GlobalLimit { current: usize, limit: usize },
    ModelLimit { model: String, current: usize, limit: usize },
    VariantLimit { variant: ModelVariant, current: usize, limit: usize },
}

/// Atomic bulkhead concurrency counter store (global + per-model + per-variant).
/// Limit numbers are supplied by `control/`; permits automatically decrement on drop.
pub struct QuotaStore {
    global: Arc<AtomicUsize>,
    by_model: RwLock<HashMap<String, Arc<AtomicUsize>>>,
    by_variant: RwLock<HashMap<ModelVariant, Arc<AtomicUsize>>>,
}

impl Default for QuotaStore {
    fn default() -> Self {
        Self::new()
    }
}

impl QuotaStore {
    pub fn new() -> Self {
        Self {
            global: Arc::new(AtomicUsize::new(0)),
            by_model: RwLock::new(HashMap::new()),
            by_variant: RwLock::new(HashMap::new()),
        }
    }

    /// Acquire a bounded concurrency permit. Limit `0` means unlimited for that tier.
    pub fn try_acquire(
        &self,
        logical_model: &str,
        variant: &ModelVariant,
        global_limit: usize,
        model_limit: usize,
        variant_limit: usize,
    ) -> Result<AdmissionPermit, QuotaReject> {
        if let Err(current) = try_inc_bounded(&self.global, global_limit) {
            return Err(QuotaReject::GlobalLimit {
                current,
                limit: global_limit,
            });
        }

        let model_counter = get_or_insert_counter(&self.by_model, logical_model.to_string());
        if let Err(current) = try_inc_bounded(&model_counter, model_limit) {
            self.global.fetch_sub(1, Ordering::AcqRel);
            return Err(QuotaReject::ModelLimit {
                model: logical_model.to_string(),
                current,
                limit: model_limit,
            });
        }

        let variant_counter = get_or_insert_counter(&self.by_variant, variant.clone());
        if let Err(current) = try_inc_bounded(&variant_counter, variant_limit) {
            model_counter.fetch_sub(1, Ordering::AcqRel);
            self.global.fetch_sub(1, Ordering::AcqRel);
            return Err(QuotaReject::VariantLimit {
                variant: variant.clone(),
                current,
                limit: variant_limit,
            });
        }

        let g = self.global.clone();
        Ok(AdmissionPermit::new(move || {
            variant_counter.fetch_sub(1, Ordering::AcqRel);
            model_counter.fetch_sub(1, Ordering::AcqRel);
            g.fetch_sub(1, Ordering::AcqRel);
        }))
    }

    pub fn global_inflight(&self) -> usize {
        self.global.load(Ordering::Acquire)
    }

    pub fn model_inflight(&self, logical_model: &str) -> usize {
        self.by_model
            .read()
            .unwrap()
            .get(logical_model)
            .map_or(0, |c| c.load(Ordering::Acquire))
    }

    pub fn model_counts(&self) -> HashMap<String, usize> {
        self.by_model
            .read()
            .unwrap()
            .iter()
            .map(|(k, c)| (k.clone(), c.load(Ordering::Relaxed)))
            .collect()
    }

    pub fn gc(
        &self,
        active_models: &HashSet<String>,
        active_variants: &HashSet<ModelVariant>,
    ) {
        // Never evict a counter still held by a concurrent `try_acquire` or live `AdmissionPermit`.
        self.by_model.write().unwrap().retain(|k, c| {
            active_models.contains(k) || c.load(Ordering::Acquire) > 0 || Arc::strong_count(c) > 1
        });
        self.by_variant.write().unwrap().retain(|k, c| {
            active_variants.contains(k) || c.load(Ordering::Acquire) > 0 || Arc::strong_count(c) > 1
        });
    }
}

fn get_or_insert_counter<K: Eq + std::hash::Hash>(
    map: &RwLock<HashMap<K, Arc<AtomicUsize>>>,
    key: K,
) -> Arc<AtomicUsize> {
    if let Some(c) = map.read().unwrap().get(&key).cloned() {
        return c;
    }
    let mut guard = map.write().unwrap();
    guard
        .entry(key)
        .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
        .clone()
}

fn try_inc_bounded(counter: &AtomicUsize, limit: usize) -> Result<usize, usize> {
    if limit == 0 {
        return Ok(counter.fetch_add(1, Ordering::AcqRel) + 1);
    }
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        if cur >= limit {
            return Err(cur);
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Ok(cur + 1),
            Err(actual) => cur = actual,
        }
    }
}
