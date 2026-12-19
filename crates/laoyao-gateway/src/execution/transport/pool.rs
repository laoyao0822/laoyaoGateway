use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use tonic::transport::{Channel, Endpoint};

use crate::execution::transport::stream::InferError;

#[derive(Debug, Clone)]
pub struct TransportConfig {
    pub connections_per_instance: usize,
    pub connect_timeout: Duration,
    pub keep_alive_interval: Duration,
    pub keep_alive_timeout: Duration,
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            connections_per_instance: 2,
            connect_timeout: Duration::from_secs(3),
            keep_alive_interval: Duration::from_secs(10),
            keep_alive_timeout: Duration::from_secs(3),
        }
    }
}

struct InstancePool {
    channels: Vec<Channel>,
    next: AtomicUsize,
}

impl InstancePool {
    fn pick(&self) -> Channel {
        let idx = self.next.fetch_add(1, Ordering::Relaxed) % self.channels.len();
        self.channels[idx].clone()
    }
}

/// Lightweight per-instance HTTP/2 channel pool with mandatory HTTP/2 Keepalive.
pub struct ChannelPool {
    config: TransportConfig,
    pools: RwLock<HashMap<String, Arc<InstancePool>>>,
}

impl ChannelPool {
    pub fn new(config: TransportConfig) -> Self {
        Self {
            config,
            pools: RwLock::new(HashMap::new()),
        }
    }

    pub async fn get_channel(&self, addr: &str) -> Result<Channel, InferError> {
        if let Some(pool) = self
            .pools
            .read()
            .expect("channel pool rwlock poisoned")
            .get(addr)
            .cloned()
        {
            return Ok(pool.pick());
        }

        let uri = if addr.starts_with("http://") || addr.starts_with("https://") {
            addr.to_string()
        } else {
            format!("http://{addr}")
        };

        let count = self.config.connections_per_instance.clamp(1, 4);
        let mut channels = Vec::with_capacity(count);
        for _ in 0..count {
            let endpoint = Endpoint::from_shared(uri.clone())
                .map_err(|e| InferError::NonRetryable(format!("invalid endpoint {uri}: {e}")))?
                .connect_timeout(self.config.connect_timeout)
                .http2_keep_alive_interval(self.config.keep_alive_interval)
                .keep_alive_timeout(self.config.keep_alive_timeout)
                .keep_alive_while_idle(false)
                .tcp_nodelay(true);

            let channel = endpoint
                .connect()
                .await
                .map_err(|e| InferError::Retryable(format!("connect to {uri} failed: {e}")))?;
            channels.push(channel);
        }

        let new_pool = Arc::new(InstancePool {
            channels,
            next: AtomicUsize::new(0),
        });
        let chosen = new_pool.pick();

        let mut map = self.pools.write().expect("channel pool rwlock poisoned");
        map.entry(addr.to_string()).or_insert(new_pool);
        Ok(chosen)
    }

    pub fn remove_instance(&self, addr: &str) {
        self.pools
            .write()
            .expect("channel pool rwlock poisoned")
            .remove(addr);
    }
}
