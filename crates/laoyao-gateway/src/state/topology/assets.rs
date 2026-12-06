use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use laoyao_text::{ModelLoadOverrides, ModelTextAssets};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, OnceCell};

use crate::control::ModelAssets;

/// Complete cache key for deduplicating `ModelAssets` across weight versions.
/// Increment `asset_revision` to force-reload modified on-disk templates/configs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AssetSpec {
    pub model_dir: PathBuf,
    #[serde(default)]
    pub overrides: ModelLoadOverrides,
    #[serde(default)]
    pub asset_revision: u64,
}

impl AssetSpec {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            overrides: ModelLoadOverrides::default(),
            asset_revision: 0,
        }
    }
}

pub type AssetLoaderFn =
    Arc<dyn Fn(&AssetSpec) -> Result<Arc<ModelAssets>, String> + Send + Sync>;

type InflightCell = Arc<OnceCell<Result<Arc<ModelAssets>, String>>>;

/// Deduplicated, singleflight async asset cache (never reads disk on request hot path).
pub struct ModelAssetStore {
    cache: RwLock<HashMap<AssetSpec, Arc<ModelAssets>>>,
    inflight: Mutex<HashMap<AssetSpec, InflightCell>>,
    loader: AssetLoaderFn,
}

impl Default for ModelAssetStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelAssetStore {
    pub fn new() -> Self {
        let loader: AssetLoaderFn = Arc::new(|spec: &AssetSpec| {
            let text = ModelTextAssets::from_dir(&spec.model_dir, &spec.overrides)
                .map_err(|e| e.to_string())?;
            Ok(Arc::new(ModelAssets::new(Arc::new(text))))
        });
        Self::with_loader(loader)
    }

    pub fn with_loader(loader: AssetLoaderFn) -> Self {
        Self {
            cache: RwLock::new(HashMap::new()),
            inflight: Mutex::new(HashMap::new()),
            loader,
        }
    }

    pub async fn get_or_load(&self, spec: &AssetSpec) -> Result<Arc<ModelAssets>, String> {
        if let Some(hit) = self.cache.read().unwrap().get(spec).cloned() {
            return Ok(hit);
        }

        let cell = {
            let mut inflight = self.inflight.lock().await;
            if let Some(hit) = self.cache.read().unwrap().get(spec).cloned() {
                return Ok(hit);
            }
            inflight
                .entry(spec.clone())
                .or_insert_with(|| Arc::new(OnceCell::new()))
                .clone()
        };

        let loader = self.loader.clone();
        let spec_owned = spec.clone();
        let result = cell
            .get_or_init(|| async move {
                tokio::task::spawn_blocking(move || (loader)(&spec_owned))
                    .await
                    .unwrap_or_else(|e| Err(format!("asset loader panicked: {e}")))
            })
            .await
            .clone();

        {
            let mut inflight = self.inflight.lock().await;
            if let Ok(ref assets) = result {
                self.cache.write().unwrap().insert(spec.clone(), assets.clone());
            }
            if inflight
                .get(spec)
                .map_or(false, |cur| Arc::ptr_eq(cur, &cell))
            {
                inflight.remove(spec);
            }
        }

        result
    }

    pub fn retain_specs(&self, active: &HashSet<AssetSpec>) -> usize {
        let mut guard = self.cache.write().unwrap();
        let before = guard.len();
        guard.retain(|k, _| active.contains(k));
        before - guard.len()
    }

    pub fn len(&self) -> usize {
        self.cache.read().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
