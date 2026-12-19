use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures_util::stream::{self, StreamExt, TryStreamExt};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::protocol::internal::{GatewayError, ImageSource};

#[derive(Debug, Clone)]
pub struct MediaFetchConfig {
    pub max_images_per_request: usize,
    pub max_concurrency: usize,
    pub fetch_timeout: Duration,
    pub max_image_bytes: usize,
    pub max_total_image_bytes: usize,
}

impl Default for MediaFetchConfig {
    fn default() -> Self {
        Self {
            max_images_per_request: 600,
            max_concurrency: 16,
            fetch_timeout: Duration::from_secs(15),
            max_image_bytes: 20 * 1024 * 1024,
            max_total_image_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Pre-decoded image payload passed into the Rayon CPU pool so base64 decoding never
/// blocks Tokio async worker threads.
pub enum RawImageInput {
    Bytes(Vec<u8>),
    Base64(String),
}

/// Concurrency- and memory-bounded fetcher for OpenAI `image_url` inputs (inline base64 + HTTP(S) URLs).
pub struct MediaFetcher {
    client: reqwest::Client,
    global_limit: Arc<Semaphore>,
    config: MediaFetchConfig,
}

impl MediaFetcher {
    pub fn max_image_bytes(&self) -> usize {
        self.config.max_image_bytes
    }

    pub fn new(config: MediaFetchConfig) -> Result<Self, GatewayError> {
        let client = reqwest::Client::builder()
            .timeout(config.fetch_timeout)
            .connect_timeout(config.fetch_timeout.min(Duration::from_secs(5)))
            .pool_max_idle_per_host(config.max_concurrency.max(4))
            .build()
            .map_err(|e| GatewayError::Internal(format!("failed to build HTTP image client: {e}")))?;
        let global_permits = (config.max_concurrency.max(1) * 4).max(32);
        Ok(Self {
            client,
            global_limit: Arc::new(Semaphore::new(global_permits)),
            config,
        })
    }

    pub async fn fetch_all(
        &self,
        sources: Vec<ImageSource>,
        cancel: &CancellationToken,
    ) -> Result<Vec<RawImageInput>, GatewayError> {
        if sources.is_empty() {
            return Ok(Vec::new());
        }
        if sources.len() > self.config.max_images_per_request {
            return Err(GatewayError::InvalidRequest(format!(
                "image count {} exceeds max_images_per_request ({})",
                sources.len(),
                self.config.max_images_per_request
            )));
        }

        let total_bytes = Arc::new(AtomicUsize::new(0));
        let mut results: Vec<Option<RawImageInput>> = (0..sources.len()).map(|_| None).collect();
        let mut remote_tasks = Vec::new();

        for (idx, src) in sources.into_iter().enumerate() {
            match src {
                ImageSource::InlineBase64(b64) => {
                    // Upper-bound raw byte estimate (`ceil(len * 3 / 4)`) rejects oversized inline
                    // payloads before spawning CPU base64 decoding work.
                    let est_bytes = (b64.len() / 4).saturating_mul(3).saturating_add(3);
                    self.reserve_bytes(est_bytes, &total_bytes)?;
                    results[idx] = Some(RawImageInput::Base64(b64));
                }
                ImageSource::Url(url) => remote_tasks.push((idx, url)),
            }
        }

        if !remote_tasks.is_empty() {
            let per_req_concurrency = self.config.max_concurrency.max(1);
            let fetched: Vec<(usize, Vec<u8>)> = stream::iter(remote_tasks)
                .map(|(idx, url)| {
                    let total = total_bytes.clone();
                    async move {
                        let bytes = self.fetch_one_url(&url, &total, cancel).await?;
                        Ok::<(usize, Vec<u8>), GatewayError>((idx, bytes))
                    }
                })
                .buffer_unordered(per_req_concurrency)
                .try_collect()
                .await?;
            for (idx, bytes) in fetched {
                results[idx] = Some(RawImageInput::Bytes(bytes));
            }
        }

        Ok(results
            .into_iter()
            .map(|item| item.expect("every image slot populated"))
            .collect())
    }

    fn reserve_bytes(&self, len: usize, total_bytes: &AtomicUsize) -> Result<(), GatewayError> {
        if len > self.config.max_image_bytes {
            return Err(GatewayError::InvalidRequest(format!(
                "image payload ({len} bytes) exceeds max_image_bytes ({})",
                self.config.max_image_bytes
            )));
        }
        let prev = total_bytes.fetch_add(len, Ordering::AcqRel);
        if prev.saturating_add(len) > self.config.max_total_image_bytes {
            return Err(GatewayError::InvalidRequest(format!(
                "total image bytes exceeds max_total_image_bytes ({})",
                self.config.max_total_image_bytes
            )));
        }
        Ok(())
    }

    async fn fetch_one_url(
        &self,
        url: &str,
        total_bytes: &AtomicUsize,
        cancel: &CancellationToken,
    ) -> Result<Vec<u8>, GatewayError> {
        let _permit = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(GatewayError::Cancelled),
            p = self.global_limit.clone().acquire_owned() => {
                p.map_err(|_| GatewayError::Internal("image fetch semaphore closed".into()))?
            }
        };

        let mut resp = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(GatewayError::Cancelled),
            res = self.client.get(url).send() => {
                res.map_err(|e| {
                    if e.is_timeout() {
                        GatewayError::Timeout(format!("timed out fetching image URL: {e}"))
                    } else {
                        GatewayError::InvalidRequest(format!("failed to fetch image URL: {e}"))
                    }
                })?
            }
        };

        if !resp.status().is_success() {
            return Err(GatewayError::InvalidRequest(format!(
                "image URL returned HTTP {}",
                resp.status()
            )));
        }

        if let Some(cl) = resp.content_length() {
            if cl as usize > self.config.max_image_bytes {
                return Err(GatewayError::InvalidRequest(format!(
                    "image URL Content-Length ({cl}) exceeds max_image_bytes ({})",
                    self.config.max_image_bytes
                )));
            }
        }

        let mut buf = Vec::new();
        while let Some(chunk) = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(GatewayError::Cancelled),
            c = resp.chunk() => c.map_err(|e| {
                GatewayError::InvalidRequest(format!("failed reading image URL body: {e}"))
            })?,
        } {
            if buf.len().saturating_add(chunk.len()) > self.config.max_image_bytes {
                return Err(GatewayError::InvalidRequest(format!(
                    "image URL body exceeds max_image_bytes ({})",
                    self.config.max_image_bytes
                )));
            }
            let prev = total_bytes.fetch_add(chunk.len(), Ordering::AcqRel);
            if prev.saturating_add(chunk.len()) > self.config.max_total_image_bytes {
                return Err(GatewayError::InvalidRequest(format!(
                    "total image bytes exceeds max_total_image_bytes ({})",
                    self.config.max_total_image_bytes
                )));
            }
            buf.extend_from_slice(&chunk);
        }

        if buf.is_empty() {
            return Err(GatewayError::InvalidRequest(
                "fetched image URL returned empty body".into(),
            ));
        }
        Ok(buf)
    }
}
