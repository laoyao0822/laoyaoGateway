use std::collections::VecDeque;
use std::sync::Arc;

use crate::state::sync::protocol::DeltaBatch;

#[derive(Debug, Clone, Copy)]
pub struct RingConfig {
    pub max_batches: usize,
    pub max_bytes: usize,
}

impl Default for RingConfig {
    fn default() -> Self {
        Self {
            max_batches: 512,
            max_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingGap {
    pub oldest_available_seq: Option<u64>,
    pub requested_from_seq: u64,
}

/// Short-term bounded ring buffer retaining recent `DeltaBatch`es for fast gap catch-up.
pub struct DeltaRingBuffer {
    config: RingConfig,
    entries: VecDeque<(Arc<DeltaBatch>, usize)>,
    total_bytes: usize,
    latest_seq: u64,
}

impl DeltaRingBuffer {
    pub fn new(config: RingConfig) -> Self {
        Self {
            config: RingConfig {
                max_batches: config.max_batches.max(1),
                max_bytes: config.max_bytes.max(1024),
            },
            entries: VecDeque::new(),
            total_bytes: 0,
            latest_seq: 0,
        }
    }

    pub fn next_seq(&self) -> u64 {
        self.latest_seq + 1
    }

    pub fn push(&mut self, batch: Arc<DeltaBatch>) {
        let size = batch.estimated_bytes();
        self.latest_seq = self.latest_seq.max(batch.seq);
        self.total_bytes += size;
        self.entries.push_back((batch, size));

        while self.entries.len() > self.config.max_batches
            || (self.entries.len() > 1 && self.total_bytes > self.config.max_bytes)
        {
            if let Some((_, evicted_bytes)) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
            }
        }
    }

    pub fn oldest_seq(&self) -> Option<u64> {
        self.entries.front().map(|(b, _)| b.seq)
    }

    pub fn latest_seq(&self) -> u64 {
        self.latest_seq
    }

    pub fn range_from(&self, from_seq: u64) -> Result<Vec<Arc<DeltaBatch>>, RingGap> {
        let from_seq = from_seq.max(1);
        if from_seq > self.latest_seq {
            return Ok(Vec::new());
        }
        let Some(oldest) = self.oldest_seq() else {
            return Err(RingGap {
                oldest_available_seq: None,
                requested_from_seq: from_seq,
            });
        };
        if from_seq < oldest {
            return Err(RingGap {
                oldest_available_seq: Some(oldest),
                requested_from_seq: from_seq,
            });
        }
        Ok(self
            .entries
            .iter()
            .filter(|(b, _)| b.seq >= from_seq)
            .map(|(b, _)| b.clone())
            .collect())
    }
}
