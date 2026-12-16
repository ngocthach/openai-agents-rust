//! Optional limits on how far speech synthesis runs ahead of the consumer.
//!
//! Mirrors Python's `_SynthesisGate`. Only the workflow producer reserves slots, before it
//! starts a segment; audio and terminal events of segments already running are never held back.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::Notify;

use crate::voice::input::AudioData;

/// Limits on a voice result's speech synthesis.
#[derive(Debug)]
pub(crate) struct SynthesisGate {
    max_active: usize,
    max_bytes: Option<usize>,
    state: Mutex<GateState>,
    changed: Notify,
}

#[derive(Debug, Default)]
struct GateState {
    active: usize,
    unread_bytes: usize,
}

impl SynthesisGate {
    pub(crate) fn new(max_active: usize, max_bytes: Option<usize>) -> Self {
        SynthesisGate {
            max_active,
            max_bytes,
            state: Mutex::new(GateState::default()),
            changed: Notify::new(),
        }
    }

    /// Wait until a new segment may start, and reserve its slot. Returns `false`, reserving
    /// nothing, once `failed` is set: the session will not deliver further audio.
    pub(crate) async fn acquire(&self, failed: &AtomicBool) -> bool {
        loop {
            // Register for a wake-up before checking, so a release in between is not missed.
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if failed.load(Ordering::SeqCst) {
                return false;
            }
            {
                let mut state = self.state.lock().expect("synthesis gate poisoned");
                let under_bytes = self.max_bytes.is_none_or(|max| state.unread_bytes < max);
                if state.active < self.max_active && under_bytes {
                    state.active += 1;
                    return true;
                }
            }
            notified.await;
        }
    }

    /// A segment that held a slot finished, failed or was cancelled.
    pub(crate) fn finished(&self) {
        let mut state = self.state.lock().expect("synthesis gate poisoned");
        state.active = state.active.saturating_sub(1);
        drop(state);
        self.changed.notify_waiters();
    }

    /// Audio was queued for the consumer.
    pub(crate) fn buffered(&self, audio: &AudioData) {
        if self.max_bytes.is_some() {
            let mut state = self.state.lock().expect("synthesis gate poisoned");
            state.unread_bytes += audio_bytes(audio);
        }
    }

    /// The consumer read queued audio.
    pub(crate) fn consumed(&self, audio: &AudioData) {
        if self.max_bytes.is_some() {
            let mut state = self.state.lock().expect("synthesis gate poisoned");
            state.unread_bytes = state.unread_bytes.saturating_sub(audio_bytes(audio));
            drop(state);
            self.changed.notify_waiters();
        }
    }
}

/// Releases a segment's slot however its task ends, an abort included.
pub(crate) struct SlotGuard<'a>(pub(crate) &'a SynthesisGate);

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.0.finished();
    }
}

/// The size of the audio after conversion and any transform, as Python's `ndarray.nbytes`.
fn audio_bytes(audio: &AudioData) -> usize {
    match audio {
        AudioData::Int16(samples) => samples.len() * std::mem::size_of::<i16>(),
        AudioData::Float32(samples) => samples.len() * std::mem::size_of::<f32>(),
    }
}
