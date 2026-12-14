use laoyao_proto::sync::v1 as wire;

use crate::state::{DeltaBatch, SnapshotChunk, Stamp, SyncRecord};

pub fn record_to_wire(r: &SyncRecord) -> wire::SyncRecord {
    wire::SyncRecord {
        domain_id: r.domain_id.clone(),
        key: r.key.clone(),
        value: r.value.clone(),
        wall_ts_ms: r.stamp.wall_ts_ms,
        node_hash: r.stamp.node_hash,
        remaining_ttl_ms: r.remaining_ttl_ms,
    }
}

pub fn record_from_wire(w: wire::SyncRecord) -> SyncRecord {
    SyncRecord {
        domain_id: w.domain_id,
        key: w.key,
        value: w.value,
        stamp: Stamp::new(w.wall_ts_ms, w.node_hash),
        remaining_ttl_ms: w.remaining_ttl_ms,
    }
}

pub fn batch_to_wire(b: &DeltaBatch) -> wire::DeltaBatch {
    wire::DeltaBatch {
        origin_node_id: b.origin_node_id.clone(),
        boot_epoch: b.boot_epoch,
        seq: b.seq,
        records: b.records.iter().map(record_to_wire).collect(),
    }
}

pub fn batch_from_wire(w: wire::DeltaBatch) -> DeltaBatch {
    DeltaBatch {
        origin_node_id: w.origin_node_id,
        boot_epoch: w.boot_epoch,
        seq: w.seq,
        records: w.records.into_iter().map(record_from_wire).collect(),
    }
}

pub fn chunk_to_wire(c: &SnapshotChunk) -> wire::SnapshotChunk {
    wire::SnapshotChunk {
        domain_id: c.domain_id.clone(),
        chunk_index: c.chunk_index,
        is_last_for_domain: c.is_last_for_domain,
        records: c.records.iter().map(record_to_wire).collect(),
    }
}

pub fn chunk_from_wire(w: wire::SnapshotChunk) -> SnapshotChunk {
    SnapshotChunk {
        domain_id: w.domain_id,
        chunk_index: w.chunk_index,
        is_last_for_domain: w.is_last_for_domain,
        records: w.records.into_iter().map(record_from_wire).collect(),
    }
}
