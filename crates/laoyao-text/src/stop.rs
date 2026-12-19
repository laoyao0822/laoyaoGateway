/// Output of feeding one decoded text chunk into `StopSequenceMatcher`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopStep {
    pub emitted: String,
    pub hit_stop: bool,
}

/// Holds back a safety tail of `max_stop_len - 1` bytes so a stop sequence straddling
/// streaming chunks is never leaked to the client before truncation.
#[derive(Debug, Clone)]
pub struct StopSequenceMatcher {
    stops: Vec<String>,
    holdback_bytes: usize,
    buffer: String,
    stopped: bool,
}

impl StopSequenceMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let holdback_bytes = stops
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        Self {
            stops,
            holdback_bytes,
            buffer: String::new(),
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn has_stops(&self) -> bool {
        !self.stops.is_empty()
    }

    pub fn push(&mut self, chunk: &str) -> StopStep {
        if self.stopped {
            return StopStep {
                emitted: String::new(),
                hit_stop: true,
            };
        }
        if self.stops.is_empty() {
            return StopStep {
                emitted: chunk.to_string(),
                hit_stop: false,
            };
        }

        self.buffer.push_str(chunk);

        if let Some(earliest_idx) = self
            .stops
            .iter()
            .filter_map(|s| self.buffer.find(s.as_str()))
            .min()
        {
            self.stopped = true;
            let emitted = self.buffer[..earliest_idx].to_string();
            self.buffer.clear();
            return StopStep {
                emitted,
                hit_stop: true,
            };
        }

        if self.buffer.len() <= self.holdback_bytes {
            return StopStep {
                emitted: String::new(),
                hit_stop: false,
            };
        }

        let mut safe_end = self.buffer.len() - self.holdback_bytes;
        while safe_end > 0 && !self.buffer.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        let emitted = self.buffer[..safe_end].to_string();
        self.buffer.drain(..safe_end);
        StopStep {
            emitted,
            hit_stop: false,
        }
    }

    /// Flush remaining held-back text when generation finishes without hitting a stop string.
    pub fn flush(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.buffer)
    }
}
