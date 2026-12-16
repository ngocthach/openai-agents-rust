//! Ports of the log-redaction tests of `tests/realtime/test_openai_realtime.py`: an invalid
//! server event and a raw client message that cannot be converted log only a fixed message when
//! model-data logging is off, and keep the payload for diagnostics when it is on.
#![cfg(feature = "realtime")]

use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use openai_agents_sdk::debug::{
    reset_dont_log_model_data, reset_dont_log_tool_data, set_dont_log_model_data,
    set_dont_log_tool_data,
};
use openai_agents_sdk::realtime::{
    RealtimeModel, RealtimeModelEvent, RealtimeModelEvents, RealtimeModelSendEvent,
};
use serde_json::json;

#[path = "py_realtime_support/mod.rs"]
mod support;
use support::*;

/// The redaction flag and the log sink are process-global, so the tests take turns.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct LogSink(Mutex<Vec<(log::Level, String, String)>>);

impl log::Log for LogSink {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        self.0.lock().unwrap().push((
            record.level(),
            record.target().to_string(),
            record.args().to_string(),
        ));
    }
    fn flush(&self) {}
}

fn sink() -> &'static LogSink {
    static SINK: OnceLock<LogSink> = OnceLock::new();
    let sink = SINK.get_or_init(|| LogSink(Mutex::new(Vec::new())));
    log::set_logger(sink).ok();
    log::set_max_level(log::LevelFilter::Trace);
    sink
}

struct PolicyGuard;

impl PolicyGuard {
    /// Set both redaction flags: these logs carry model and tool data, so either one hides them.
    fn set(redacted: bool) -> Self {
        set_dont_log_model_data(redacted);
        set_dont_log_tool_data(redacted);
        PolicyGuard
    }

    /// Log model data but redact tool data.
    fn tool_data_only() -> Self {
        set_dont_log_model_data(false);
        set_dont_log_tool_data(true);
        PolicyGuard
    }
}

impl Drop for PolicyGuard {
    fn drop(&mut self) {
        reset_dont_log_model_data();
        reset_dont_log_tool_data();
    }
}

/// Every SDK log line recorded so far, as `"message"` (the SDK target only).
fn sdk_lines(sink: &LogSink) -> Vec<String> {
    sink.0
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, target, _)| target == openai_agents_sdk::logger::LOG_TARGET)
        .map(|(_, _, line)| line.clone())
        .collect()
}

/// Every log line the SDK itself produced, under any of its targets (never a vendor crate's).
fn sdk_target_lines(sink: &LogSink) -> Vec<String> {
    sink.0
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, target, _)| target.starts_with("openai"))
        .map(|(_, _, line)| line.clone())
        .collect()
}

async fn emitted_until_error(events: &mut RealtimeModelEvents) -> Vec<RealtimeModelEvent> {
    let mut seen = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(event) = events.recv().await {
            let is_error = matches!(event, RealtimeModelEvent::Error { .. });
            seen.push(event);
            if is_error {
                return;
            }
        }
    })
    .await
    .expect("an error event arrived");
    seen
}

#[tokio::test]
async fn an_invalid_server_event_follows_the_model_and_tool_data_policy() {
    let _turn = SERIAL.lock().await;
    let sink = sink();

    // Redacting tool data alone hides the detail too, as the event can carry tool data.
    for (redacted, tool_only) in [(true, false), (true, true), (false, false)] {
        let _policy = if tool_only {
            PolicyGuard::tool_data_only()
        } else {
            PolicyGuard::set(redacted)
        };
        sink.0.lock().unwrap().clear();
        let mut server = MockRealtimeServer::start().await;
        let (model, mut events) = connect(&server, None, None).await;
        let _ = server.next_frame("session.update").await;
        sink.0.lock().unwrap().clear();

        server.push(json!({
            "type": "diagnostic.event",
            "event_id": "diagnostic_event_id",
            "delta": "diagnostic payload",
        }));
        let emitted = emitted_until_error(&mut events).await;

        // The listener still sees the failure as an error event after the raw event.
        assert!(matches!(
            emitted.last(),
            Some(RealtimeModelEvent::Error { error })
                if error["context"] == "Failed to validate server event"
        ));
        let lines = sdk_lines(sink).join("\n");
        let everything = sdk_target_lines(sink);
        if redacted {
            assert!(
                sdk_lines(sink)
                    .iter()
                    .any(|l| l == "Failed to validate server event"),
                "{lines}"
            );
            for secret in [
                "diagnostic.event",
                "diagnostic_event_id",
                "diagnostic payload",
            ] {
                assert!(
                    everything.iter().all(|l| !l.contains(secret)),
                    "{secret} leaked: {everything:?}"
                );
            }
        } else {
            for diagnostic in [
                "diagnostic.event",
                "diagnostic_event_id",
                "diagnostic payload",
            ] {
                assert!(lines.contains(diagnostic), "{diagnostic} missing: {lines}");
            }
        }
        model.close().await.unwrap();
        server.stop();
    }
}

#[tokio::test]
async fn a_raw_message_conversion_failure_follows_the_model_and_tool_data_policy() {
    let _turn = SERIAL.lock().await;
    let sink = sink();

    // Redacting tool data alone hides the detail too, as the event can carry tool data.
    for (redacted, tool_only) in [(true, false), (true, true), (false, false)] {
        let _policy = if tool_only {
            PolicyGuard::tool_data_only()
        } else {
            PolicyGuard::set(redacted)
        };
        let mut server = MockRealtimeServer::start().await;
        let (model, _events) = connect(&server, None, None).await;
        let _ = server.next_frame("session.update").await;
        sink.0.lock().unwrap().clear();

        model
            .send_event(RealtimeModelSendEvent::RawMessage {
                message: json!({
                    "type": "diagnostic.raw.event",
                    "other_data": {"transcript": "diagnostic transcript"},
                }),
            })
            .await
            .unwrap();

        let lines = sdk_lines(sink).join("\n");
        let everything = sdk_target_lines(sink);
        if redacted {
            assert!(
                sdk_lines(sink)
                    .iter()
                    .any(|l| l == "Failed to convert raw message"),
                "{lines}"
            );
            for secret in ["diagnostic.raw.event", "diagnostic transcript"] {
                assert!(
                    everything.iter().all(|l| !l.contains(secret)),
                    "{secret} leaked: {everything:?}"
                );
            }
        } else {
            for diagnostic in ["diagnostic.raw.event", "diagnostic transcript"] {
                assert!(lines.contains(diagnostic), "{diagnostic} missing: {lines}");
            }
        }
        model.close().await.unwrap();
        server.stop();
    }
}

/// Python: `test_item_diagnostics_respect_data_logging_policy`. A skipped interrupt or truncate
/// logs the item ID only when model data may be logged, cut to 128 characters and escaped so it
/// cannot split or forge a log line.
#[tokio::test]
async fn skipped_truncate_logs_follow_the_model_data_policy() {
    use openai_agents_sdk::realtime::{RealtimeInterrupt, RealtimePlaybackTracker};

    let _turn = SERIAL.lock().await;
    let sink = sink();
    let item_id = format!("synthetic-item\n\t\u{2028}{}omitted-tail", "x".repeat(140));
    let head: String = item_id.chars().take(128).collect();
    let shown = format!("'{}'", head.escape_default());

    for branch in ["missing-position", "negative-position", "complete-playback"] {
        for redacted in [true, false] {
            let _policy = PolicyGuard::set(redacted);
            let tracker = RealtimePlaybackTracker::shared();
            let mut server = MockRealtimeServer::start().await;
            let (model, mut events) = connect(&server, None, Some(tracker.clone())).await;
            let _ = server.next_frame("session.update").await;
            // Two bytes of PCM16 audio for the item, so its length is known.
            server.push(json!({
                "type": "response.output_audio.delta",
                "event_id": "event_audio",
                "response_id": "response_synthetic",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": base64_encode(&[0, 0]),
            }));
            server.push(json!({"type": "input_audio_buffer.cleared", "event_id": "barrier"}));
            tokio::time::timeout(Duration::from_secs(5), async {
                while let Some(event) = events.recv().await {
                    if matches!(&event, RealtimeModelEvent::Other { data }
                        if data["type"] == "input_audio_buffer.cleared")
                    {
                        return;
                    }
                }
            })
            .await
            .expect("the barrier arrived");
            match branch {
                "negative-position" => tracker.on_play_ms(&item_id, 0, -1.0),
                "complete-playback" => tracker.on_play_ms(&item_id, 0, 1.0),
                _ => {}
            }
            sink.0.lock().unwrap().clear();

            if branch == "complete-playback" {
                server.push(json!({
                    "type": "input_audio_buffer.speech_started",
                    "event_id": "event_synthetic",
                    "audio_start_ms": 0,
                    "item_id": "user_synthetic",
                }));
                server.push(json!({"type": "input_audio_buffer.cleared", "event_id": "barrier"}));
                tokio::time::timeout(Duration::from_secs(5), async {
                    while let Some(event) = events.recv().await {
                        if matches!(&event, RealtimeModelEvent::Other { data }
                            if data["type"] == "input_audio_buffer.cleared")
                        {
                            return;
                        }
                    }
                })
                .await
                .expect("the barrier arrived");
            } else {
                model
                    .send_event(RealtimeModelSendEvent::Interrupt(RealtimeInterrupt {
                        playback_only: true,
                        ..Default::default()
                    }))
                    .await
                    .unwrap();
            }

            let case = format!("{branch} redacted={redacted}");
            let messages: Vec<String> = sdk_lines(sink)
                .into_iter()
                .filter(|line| line.contains("Skipping"))
                .collect();
            assert_eq!(messages.len(), 1, "{case}: {messages:?}");
            let message = &messages[0];
            for raw in ['\n', '\t', '\u{2028}'] {
                assert!(!message.contains(raw), "{case}: {message}");
            }
            assert!(!message.contains("omitted-tail"), "{case}: {message}");
            if redacted || branch == "missing-position" {
                assert!(!message.contains("synthetic-item"), "{case}: {message}");
            } else {
                assert!(message.contains(&shown), "{case}: {message}");
            }
            model.close().await.unwrap();
            server.stop();
        }
    }
}
