//! The realtime transport asks the server to trace a session only while tracing is globally
//! enabled: `set_tracing_disabled(true)` and `OPENAI_AGENTS_DISABLE_TRACING` both keep the
//! session's tracing config off the wire, and a manual `false` overrides the environment.
//!
//! The switch is process-wide, so these cases live in their own test binary and run in sequence
//! inside one test.

#![cfg(feature = "realtime")]

use std::sync::Arc;

use openai_agents_sdk::realtime::{
    RealtimeModel, RealtimeModelEvent, RealtimeModelTracing, RealtimeModelTracingConfig,
    RealtimeSessionModelSettings,
};
use openai_agents_sdk::tracing::{DefaultTraceProvider, reset_trace_provider, set_trace_provider};
use serde_json::{Value, json};

#[path = "py_realtime_support/mod.rs"]
mod support;
use support::*;

/// Connect, acknowledge the session, and return the tracing configs the client sent.
async fn sent_tracing_configs(tracing: RealtimeModelTracing) -> Vec<Value> {
    let mut server = MockRealtimeServer::start().await;
    let settings = RealtimeSessionModelSettings::new().with_tracing(tracing);
    let (model, mut events) = connect(&server, Some(settings), None).await;
    server.push(session_created(None));
    // Server events are handled in order and the tracing config is sent while handling the
    // acknowledgement, so once a later event surfaces, any tracing frame is already written.
    server.push(json!({"type": "error", "error": {"message": "synthetic sync point"}}));
    wait_for_event(&mut events, |event| {
        matches!(event, RealtimeModelEvent::Error { .. }).then_some(())
    })
    .await;
    send_marker(&model).await;
    let configs = server
        .frames_before_marker()
        .await
        .into_iter()
        .filter(|frame| frame["type"] == "session.update")
        .filter_map(|frame| frame["session"].get("tracing").cloned())
        .filter(|tracing| !tracing.is_null())
        .collect();
    model.close().await.unwrap();
    server.stop();
    configs
}

/// Python: `test_realtime_tracing_respects_global_control`.
#[tokio::test]
async fn realtime_tracing_respects_global_control() {
    let configured = || {
        RealtimeModelTracing::Config(RealtimeModelTracingConfig {
            workflow_name: Some("synthetic".to_string()),
            group_id: None,
            metadata: None,
        })
    };
    for (mode, env, manual) in [
        ("enabled", "0", None),
        ("manual", "0", Some(true)),
        ("environment", "1", None),
        ("manual_override", "1", Some(false)),
    ] {
        for tracing in [RealtimeModelTracing::Auto, configured()] {
            // SAFETY: this binary runs a single test, so no other thread touches the environment.
            unsafe { std::env::set_var("OPENAI_AGENTS_DISABLE_TRACING", env) };
            let provider = Arc::new(DefaultTraceProvider::new());
            if let Some(disabled) = manual {
                openai_agents_sdk::tracing::TraceProvider::set_disabled(&*provider, disabled);
            }
            set_trace_provider(provider);
            let expected = usize::from(!matches!(mode, "manual" | "environment"));
            let label = format!("mode={mode} tracing={tracing:?}");
            assert_eq!(
                sent_tracing_configs(tracing).await.len(),
                expected,
                "{label}"
            );
        }
    }
    reset_trace_provider();
}
