use std::sync::atomic::{AtomicI64, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use etcd_client::{
    Client, ConnectOptions, EventType, GetOptions, KeyValue, PutOptions, WatchOptions,
};
use serde::de::DeserializeOwned;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::config::EtcdDiscoveryConfig;
use crate::execution::transport::ChannelPool;
use crate::state::{
    FullTopology, GatewayState, InstanceSpec, LogicalModelSpec, PeerGateway, PeerLifecycle,
    TopologyEvent,
};
use crate::workers::discovery::{evict_removed_channels, TopologySource};

/// Production etcd v3 List-Then-Watch topology source + self gateway lease registration.
/// Watches ONLY `/routes/`, `/instances/`, and `/gateways/` under `key_prefix`, isolating
/// Gateway from `laoyaoDaemon` private prefixes (`/nodes/`, `/desired/`, `/leader/`).
pub struct EtcdTopologySource {
    cfg: EtcdDiscoveryConfig,
    node_id: String,
    sync_grpc_addr: String,
    started_at_ms: u64,
    lease_id: AtomicI64,
    self_lifecycle: AtomicU8,
    last_etcd_rev: AtomicU64,
}

impl EtcdTopologySource {
    pub fn new(
        cfg: EtcdDiscoveryConfig,
        node_id: String,
        sync_grpc_addr: String,
        started_at_ms: u64,
    ) -> Self {
        Self {
            cfg,
            node_id,
            sync_grpc_addr,
            started_at_ms,
            lease_id: AtomicI64::new(0),
            self_lifecycle: AtomicU8::new(lifecycle_to_u8(PeerLifecycle::Starting)),
            last_etcd_rev: AtomicU64::new(0),
        }
    }

    fn base_prefix(&self) -> &str {
        self.cfg.key_prefix.trim_end_matches('/')
    }

    fn routes_prefix(&self) -> String {
        format!("{}/routes/", self.base_prefix())
    }

    fn instances_prefix(&self) -> String {
        format!("{}/instances/", self.base_prefix())
    }

    fn gateways_prefix(&self) -> String {
        format!("{}/gateways/", self.base_prefix())
    }

    fn self_gateway_key(&self) -> String {
        format!("{}/gateways/{}", self.base_prefix(), self.node_id)
    }

    fn rpc_timeout(&self) -> Duration {
        Duration::from_millis(self.cfg.connect_timeout_ms.max(1_000))
    }

    async fn connect(&self) -> Result<Client, String> {
        let opts = ConnectOptions::new()
            .with_connect_timeout(Duration::from_millis(self.cfg.connect_timeout_ms))
            .with_keep_alive(Duration::from_secs(10), Duration::from_secs(5));
        Client::connect(&self.cfg.endpoints, Some(opts))
            .await
            .map_err(|e| format!("etcd connect failed: {e}"))
    }

    async fn register_or_update_self(
        &self,
        client: &mut Client,
        lifecycle: PeerLifecycle,
    ) -> Result<i64, String> {
        let mut lease_id = self.lease_id.load(Ordering::Acquire);
        if lease_id == 0 {
            let resp = client
                .lease_grant(self.cfg.lease_ttl_secs, None)
                .await
                .map_err(|e| format!("etcd lease_grant failed: {e}"))?;
            lease_id = resp.id();
            self.lease_id.store(lease_id, Ordering::Release);
        }

        let peer = PeerGateway {
            node_id: self.node_id.clone(),
            sync_grpc_addr: self.sync_grpc_addr.clone(),
            lifecycle,
            started_at_ms: self.started_at_ms,
        };
        let payload = serde_json::to_vec(&peer).map_err(|e| e.to_string())?;
        let put_res = client
            .put(
                self.self_gateway_key(),
                payload.clone(),
                Some(PutOptions::new().with_lease(lease_id)),
            )
            .await;

        if put_res.is_err() {
            // Lease may have expired across reconnect; grant a fresh lease and retry once.
            let resp = client
                .lease_grant(self.cfg.lease_ttl_secs, None)
                .await
                .map_err(|e| format!("etcd lease re-grant failed: {e}"))?;
            lease_id = resp.id();
            self.lease_id.store(lease_id, Ordering::Release);
            client
                .put(
                    self.self_gateway_key(),
                    payload,
                    Some(PutOptions::new().with_lease(lease_id)),
                )
                .await
                .map_err(|e| format!("etcd gateway registration failed: {e}"))?;
        }
        Ok(lease_id)
    }

    async fn list_full(&self, client: &mut Client) -> Result<(u64, FullTopology), String> {
        let routes_resp = client
            .get(self.routes_prefix(), Some(GetOptions::new().with_prefix()))
            .await
            .map_err(|e| format!("etcd list routes failed: {e}"))?;
        let rev = routes_resp
            .header()
            .map(|h| h.revision())
            .unwrap_or(0)
            .max(0);
        // Pin subsequent prefix reads to the exact same etcd revision for a consistent snapshot.
        let opts = GetOptions::new().with_prefix().with_revision(rev);
        let instances_resp = client
            .get(self.instances_prefix(), Some(opts.clone()))
            .await
            .map_err(|e| format!("etcd list instances failed: {e}"))?;
        let gateways_resp = client
            .get(self.gateways_prefix(), Some(opts))
            .await
            .map_err(|e| format!("etcd list gateways failed: {e}"))?;

        let mut full = FullTopology::default();
        for kv in routes_resp.kvs() {
            if let Some(spec) = decode_kv::<LogicalModelSpec>("route", kv) {
                full.routes.push(spec);
            }
        }
        for kv in instances_resp.kvs() {
            if let Some(spec) = decode_kv::<InstanceSpec>("instance", kv) {
                full.instances.push(spec);
            }
        }
        for kv in gateways_resp.kvs() {
            if let Some(peer) = decode_kv::<PeerGateway>("peer", kv) {
                full.peers.push(peer);
            }
        }
        Ok((rev as u64, full))
    }

    fn parse_event(&self, event_type: EventType, kv: &KeyValue) -> Option<TopologyEvent> {
        let key = kv.key_str().ok()?;
        if let Some(id) = key.strip_prefix(&self.routes_prefix()) {
            return match event_type {
                EventType::Put => decode_kv("route", kv).map(TopologyEvent::PutRoute),
                EventType::Delete => Some(TopologyEvent::DeleteRoute(id.to_string())),
            };
        }
        if let Some(id) = key.strip_prefix(&self.instances_prefix()) {
            return match event_type {
                EventType::Put => decode_kv("instance", kv).map(TopologyEvent::PutInstance),
                EventType::Delete => Some(TopologyEvent::DeleteInstance(id.to_string())),
            };
        }
        if let Some(id) = key.strip_prefix(&self.gateways_prefix()) {
            return match event_type {
                EventType::Put => decode_kv("peer", kv).map(TopologyEvent::PutPeer),
                EventType::Delete => Some(TopologyEvent::DeletePeer(id.to_string())),
            };
        }
        None
    }

    async fn apply_full_if_newer(
        &self,
        rev: u64,
        full: FullTopology,
        state: &Arc<GatewayState>,
        channel_pool: &Arc<ChannelPool>,
    ) -> u64 {
        let prev_etcd = self.last_etcd_rev.load(Ordering::Acquire);
        let cur_snap_rev = state.snapshot().revision;
        if prev_etcd > 0 && rev <= prev_etcd {
            return cur_snap_rev;
        }
        self.last_etcd_rev.store(rev, Ordering::Release);
        let applied_rev = rev.max(cur_snap_rev.saturating_add(1));
        let report = state.replace_topology(applied_rev, full).await;
        evict_removed_channels(&report, channel_pool);
        applied_rev
    }

    async fn watch_session(
        self: &Arc<Self>,
        state: &Arc<GatewayState>,
        channel_pool: &Arc<ChannelPool>,
        cancel: &CancellationToken,
    ) -> Result<(), String> {
        let mut client = self.connect().await?;
        let current_life = lifecycle_from_u8(self.self_lifecycle.load(Ordering::Acquire));
        let lease_id = self.register_or_update_self(&mut client, current_life).await?;

        let (rev, full) = self.list_full(&mut client).await?;
        let mut local_applied_rev = self
            .apply_full_if_newer(rev, full, state, channel_pool)
            .await;

        // Background lease keepalive tied to this watch session.
        let session_cancel = cancel.child_token();
        let (mut keeper, mut ka_stream) = client
            .lease_keep_alive(lease_id)
            .await
            .map_err(|e| format!("etcd lease_keep_alive failed: {e}"))?;
        let ka_interval = Duration::from_secs((self.cfg.lease_ttl_secs as u64 / 3).max(1));
        let ka_rpc_timeout = self.rpc_timeout().min(ka_interval.max(Duration::from_secs(2)));
        let ka_cancel = session_cancel.clone();
        let (err_tx, mut err_rx) = mpsc::channel::<String>(4);
        let ka_err_tx = err_tx.clone();
        let ka_task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(ka_interval);
            loop {
                tokio::select! {
                    _ = ka_cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        match tokio::time::timeout(ka_rpc_timeout, keeper.keep_alive()).await {
                            Ok(Ok(())) => {}
                            Ok(Err(e)) => {
                                let _ = ka_err_tx.try_send(format!("lease keepalive send: {e}"));
                                break;
                            }
                            Err(_) => {
                                let _ = ka_err_tx.try_send("lease keepalive send timed out".into());
                                break;
                            }
                        }
                        match tokio::time::timeout(ka_rpc_timeout, ka_stream.message()).await {
                            Ok(Ok(Some(resp))) if resp.ttl() > 0 => {}
                            Ok(Ok(_)) => {
                                let _ = ka_err_tx.try_send("etcd lease expired".into());
                                break;
                            }
                            Ok(Err(e)) => {
                                let _ = ka_err_tx.try_send(format!("lease keepalive recv: {e}"));
                                break;
                            }
                            Err(_) => {
                                let _ = ka_err_tx.try_send("lease keepalive recv timed out".into());
                                break;
                            }
                        }
                    }
                }
            }
        });

        // Multiplex 3 targeted prefix watches (never subscribing to Daemon private prefixes).
        let (ev_tx, mut ev_rx) = mpsc::channel::<(u64, Vec<TopologyEvent>)>(64);
        let mut watch_tasks = Vec::with_capacity(3);
        let start_rev = (rev as i64).saturating_add(1);
        for prefix in [
            self.routes_prefix(),
            self.instances_prefix(),
            self.gateways_prefix(),
        ] {
            let mut c = client.clone();
            let this = self.clone();
            let tx = ev_tx.clone();
            let etx = err_tx.clone();
            let w_cancel = session_cancel.clone();
            watch_tasks.push(tokio::spawn(async move {
                let opts = WatchOptions::new()
                    .with_prefix()
                    .with_start_revision(start_rev);
                let (_watcher, mut stream) = match c.watch(prefix.clone(), Some(opts)).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = etx.try_send(format!("etcd watch '{prefix}' open failed: {e}"));
                        return;
                    }
                };
                loop {
                    tokio::select! {
                        _ = w_cancel.cancelled() => break,
                        msg = stream.message() => match msg {
                            Ok(Some(resp)) => {
                                if resp.canceled() {
                                    let _ = etx.try_send(format!(
                                        "etcd watch '{prefix}' canceled (compact_rev={})",
                                        resp.compact_revision()
                                    ));
                                    break;
                                }
                                let w_rev = resp.header().map(|h| h.revision().max(0) as u64).unwrap_or(0);
                                let mut batch = Vec::new();
                                for ev in resp.events() {
                                    if let Some(kv) = ev.kv() {
                                        if let Some(parsed) = this.parse_event(ev.event_type(), kv) {
                                            batch.push(parsed);
                                        }
                                    }
                                }
                                if !batch.is_empty() && tx.send((w_rev, batch)).await.is_err() {
                                    break;
                                }
                            }
                            Ok(None) => {
                                let _ = etx.try_send(format!("etcd watch '{prefix}' closed"));
                                break;
                            }
                            Err(e) => {
                                let _ = etx.try_send(format!("etcd watch '{prefix}' error: {e}"));
                                break;
                            }
                        }
                    }
                }
            }));
        }
        drop(ev_tx);

        let result = loop {
            tokio::select! {
                _ = cancel.cancelled() => break Ok(()),
                Some(reason) = err_rx.recv() => break Err(reason),
                Some((w_rev, events)) = ev_rx.recv() => {
                    // The 3 watched prefixes are disjoint keyspaces (routes/instances/gateways).
                    // Advancing monotonically guarantees out-of-order delivery across streams never drops events.
                    self.last_etcd_rev.fetch_max(w_rev, Ordering::AcqRel);
                    local_applied_rev = w_rev.max(local_applied_rev.saturating_add(1));
                    let report = state.apply_topology_events(local_applied_rev, events).await;
                    evict_removed_channels(&report, channel_pool);
                }
            }
        };

        session_cancel.cancel();
        ka_task.abort();
        for t in watch_tasks {
            t.abort();
        }
        result
    }
}

#[async_trait]
impl TopologySource for EtcdTopologySource {
    async fn load_initial(
        &self,
        state: &Arc<GatewayState>,
        channel_pool: &Arc<ChannelPool>,
    ) -> Result<(), String> {
        let mut client = self.connect().await?;
        let life = lifecycle_from_u8(self.self_lifecycle.load(Ordering::Acquire));
        self.register_or_update_self(&mut client, life).await?;
        let (rev, full) = self.list_full(&mut client).await?;
        self.apply_full_if_newer(rev, full, state, channel_pool)
            .await;
        Ok(())
    }

    async fn update_self_lifecycle(&self, lifecycle: PeerLifecycle) -> Result<(), String> {
        self.self_lifecycle
            .store(lifecycle_to_u8(lifecycle), Ordering::Release);
        let mut client = self.connect().await?;
        self.register_or_update_self(&mut client, lifecycle).await?;
        Ok(())
    }

    async fn run_watch(
        self: Arc<Self>,
        state: Arc<GatewayState>,
        channel_pool: Arc<ChannelPool>,
        cancel: CancellationToken,
    ) {
        let mut backoff_ms: u64 = 500;
        while !cancel.is_cancelled() {
            let started = Instant::now();
            match self.watch_session(&state, &channel_pool, &cancel).await {
                Ok(()) => break,
                Err(err) => {
                    if started.elapsed() >= Duration::from_secs(10) {
                        backoff_ms = 500;
                    }
                    tracing::warn!(
                        error = %err,
                        retry_in_ms = backoff_ms,
                        "etcd watch disconnected; retaining last healthy snapshot and retrying"
                    );
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
                    }
                    backoff_ms = (backoff_ms * 2).min(5_000);
                }
            }
        }
    }

    async fn shutdown(&self) {
        let lease_id = self.lease_id.swap(0, Ordering::AcqRel);
        if lease_id == 0 {
            return;
        }
        let timeout = self.rpc_timeout();
        if let Ok(Ok(mut client)) = tokio::time::timeout(timeout, self.connect()).await {
            let _ = tokio::time::timeout(timeout, client.lease_revoke(lease_id)).await;
        }
    }
}

fn decode_kv<T: DeserializeOwned>(kind: &str, kv: &KeyValue) -> Option<T> {
    match serde_json::from_slice::<T>(kv.value()) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::error!(kind, key = %kv.key_str().unwrap_or(""), %err, "skip malformed etcd value");
            None
        }
    }
}

fn lifecycle_to_u8(l: PeerLifecycle) -> u8 {
    match l {
        PeerLifecycle::Starting => 0,
        PeerLifecycle::Ready => 1,
        PeerLifecycle::Draining => 2,
    }
}

fn lifecycle_from_u8(v: u8) -> PeerLifecycle {
    match v {
        1 => PeerLifecycle::Ready,
        2 => PeerLifecycle::Draining,
        _ => PeerLifecycle::Starting,
    }
}
