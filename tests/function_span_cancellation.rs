//! A function call dropped before it finishes — its run was cancelled — still ends its span,
//! marked cancelled, so the span is exported like any other.

#[path = "py_core4_tracerunner_support/mod.rs"]
mod support;

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use openai_agents_sdk::result::CancelMode;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::tracing::{Span, TracingProcessor};
use openai_agents_sdk::{Agent, RunOptions, Runner};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use support::{Pipeline, SpanRecorder, lock_async};
use tokio::sync::Notify;

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

/// `active` never returns; `completed` returns at once. With `existing_error`, `active` records
/// an error on its own span first.
fn agent(started: Arc<Notify>, existing_error: bool) -> Arc<Agent<()>> {
    let active = FunctionTool::new("active", "blocks", move |_ctx, _: NoArgs| {
        let started = started.clone();
        async move {
            if existing_error && let Some(span) = openai_agents_sdk::tracing::current_span() {
                span.set_error("Existing tool error", Some(json!({"source": "tool"})));
            }
            started.notify_one();
            std::future::pending::<()>().await;
            Ok("never".to_string())
        }
    });
    let completed = FunctionTool::new("completed", "returns", |_ctx, _: NoArgs| async {
        Ok("done".to_string())
    });
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![
        function_call_with_id("active", "{}", "call_active"),
        function_call_with_id("completed", "{}", "call_completed"),
    ]);
    model.add_turn(vec![assistant_message("unreachable")]);
    Arc::new(
        Agent::<()>::new("cancellation")
            .with_tool(active)
            .with_tool(completed)
            .with_model_instance(model),
    )
}

fn function_spans(recorder: &SpanRecorder) -> Vec<Value> {
    recorder
        .ordered_spans()
        .iter()
        .filter_map(Span::export)
        .filter(|span| span["span_data"]["type"] == "function")
        .collect()
}

/// Wait until `completed` has ended its span, so cancelling reaches only `active`.
async fn until_completed_ends(recorder: &SpanRecorder) {
    for _ in 0..500 {
        if function_spans(recorder)
            .iter()
            .any(|span| span["span_data"]["name"] == "completed")
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the completed tool never ended its span");
}

/// Python: `test_function_span_cancellation`, for a cancelled task (non-streamed) and an
/// immediate stream cancel, with and without an error the tool recorded first.
#[tokio::test]
async fn a_cancelled_function_call_ends_its_span_as_cancelled() {
    let _lock = lock_async().await;
    for streamed in [false, true] {
        for existing_error in [false, true] {
            let mode = format!("streamed={streamed} existing_error={existing_error}");
            let recorder = SpanRecorder::new();
            let _pipeline = Pipeline::install(vec![recorder.clone() as Arc<dyn TracingProcessor>]);
            let started = Arc::new(Notify::new());
            let agent = agent(started.clone(), existing_error);

            if streamed {
                let mut result =
                    Runner::run_streamed_with_options(agent, "go", RunOptions::new(()));
                let cancel = result.cancel_handle();
                let drained = tokio::spawn(async move {
                    let mut events = std::pin::pin!(result.stream_events());
                    while events.next().await.is_some() {}
                });
                started.notified().await;
                until_completed_ends(&recorder).await;
                cancel.cancel(CancelMode::Immediate);
                tokio::time::timeout(Duration::from_secs(5), drained)
                    .await
                    .unwrap_or_else(|_| panic!("{mode}: the stream did not end"))
                    .unwrap();
            } else {
                let task = tokio::spawn(Runner::run_with_options(agent, "go", RunOptions::new(())));
                started.notified().await;
                until_completed_ends(&recorder).await;
                task.abort();
                assert!(task.await.unwrap_err().is_cancelled(), "{mode}");
            }

            let spans = function_spans(&recorder);
            let by_name = |name: &str| {
                spans
                    .iter()
                    .find(|span| span["span_data"]["name"] == name)
                    .cloned()
                    .unwrap_or_else(|| panic!("{mode}: no {name} span in {spans:?}"))
            };
            let (active, completed) = (by_name("active"), by_name("completed"));
            assert_eq!(spans.len(), 2, "{mode}");
            let expected = if existing_error {
                json!({"message": "Existing tool error", "data": {"source": "tool"}})
            } else {
                json!({"message": "Function span cancelled", "data": null})
            };
            assert_eq!(active["error"], expected, "{mode}");
            assert!(active["ended_at"].is_string(), "{mode}");
            assert_eq!(completed["error"], Value::Null, "{mode}");
            assert_eq!(active["parent_id"], completed["parent_id"], "{mode}");
            assert_ne!(active["id"], completed["id"], "{mode}");
            // A cancelled task marks no other span. (An immediate stream cancel also records the
            // cancellation on the agent span, so the streamed case checks only the function
            // spans.)
            if !streamed {
                let others_failed = recorder
                    .ordered_spans()
                    .iter()
                    .filter_map(Span::export)
                    .filter(|span| span["span_data"]["type"] != "function")
                    .any(|span| !span["error"].is_null());
                assert!(!others_failed, "{mode}: only the function span is marked");
            }
        }
    }
}

/// Python: the shell and custom tool cases of `test_tool_cancellation_tracing.py`: a cancelled
/// native tool call ends its span as cancelled too.
#[tokio::test]
async fn a_cancelled_native_tool_call_ends_its_span_as_cancelled() {
    use openai_agents_sdk::items::OutputItem;
    use openai_agents_sdk::tool::{CustomTool, ShellTool};

    let _lock = lock_async().await;
    for kind in ["shell", "custom"] {
        let recorder = SpanRecorder::new();
        let _pipeline = Pipeline::install(vec![recorder.clone() as Arc<dyn TracingProcessor>]);
        let started = Arc::new(Notify::new());
        let model = Arc::new(FakeModel::new());
        let agent = match kind {
            "shell" => {
                let started = started.clone();
                model.add_turn(vec![OutputItem::from_value(json!({
                    "type": "shell_call", "id": "sh_1", "call_id": "sh_1",
                    "status": "in_progress",
                    "action": {"type": "exec", "commands": ["true"], "timeout_ms": 1000},
                }))]);
                Agent::<()>::new("cancellation").with_tool(ShellTool::new(move |_req| {
                    let started = started.clone();
                    async move {
                        started.notify_one();
                        std::future::pending::<()>().await;
                        Ok("never")
                    }
                }))
            }
            _ => {
                let started = started.clone();
                model.add_turn(vec![OutputItem::from_value(json!({
                    "type": "custom_tool_call", "name": "raw", "call_id": "custom_1",
                    "input": "text",
                }))]);
                Agent::<()>::new("cancellation").with_tool(
                    CustomTool::new("raw", "Raw text.", move |_ctx, _input: String| {
                        let started = started.clone();
                        async move {
                            started.notify_one();
                            std::future::pending::<()>().await;
                            Ok("never".to_string())
                        }
                    })
                    .with_format(json!({"type": "text"})),
                )
            }
        };
        let agent = Arc::new(agent.with_model_instance(model));

        let task = tokio::spawn(Runner::run_with_options(agent, "go", RunOptions::new(())));
        started.notified().await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled(), "{kind}");

        let spans = function_spans(&recorder);
        assert_eq!(spans.len(), 1, "{kind}: {spans:?}");
        assert_eq!(
            spans[0]["error"],
            json!({"message": "Function span cancelled", "data": null}),
            "{kind}"
        );
        assert!(spans[0]["ended_at"].is_string(), "{kind}");
    }
}
