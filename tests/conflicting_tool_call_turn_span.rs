//! A model response that reuses a tool call ID for a different invocation fails the run and
//! marks the turn that received it, without marking the agent span or running the conflicting
//! call. Identical repeats of one call still run once.

#[path = "py_core4_tracerunner_support/mod.rs"]
mod support;

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::tracing::TracingProcessor;
use openai_agents_sdk::{Agent, AgentsError, RunConfig, RunOptions, Runner};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use support::{Pipeline, SpanRecorder, lock_async};

#[derive(Deserialize, JsonSchema)]
struct Args {
    a: i64,
}

fn recording_tool(executed: &Arc<Mutex<Vec<i64>>>) -> FunctionTool<()> {
    let executed = executed.clone();
    FunctionTool::new("foo", "records its argument", move |_ctx, args: Args| {
        let executed = executed.clone();
        async move {
            executed.lock().unwrap().push(args.a);
            Ok("ok".to_string())
        }
    })
}

async fn run(
    agent: Arc<Agent<()>>,
    streamed: bool,
    config: RunConfig<()>,
) -> Result<Option<String>, AgentsError> {
    let options = RunOptions::new(()).run_config(config);
    if streamed {
        let mut stream = Runner::run_streamed_with_options(agent, "test", options);
        {
            let mut events = std::pin::pin!(stream.stream_events());
            while let Some(event) = events.next().await {
                event?;
            }
        }
        Ok(stream.into_result().expect("a result").final_output_text())
    } else {
        Ok(Runner::run_with_options(agent, "test", options)
            .await?
            .final_output_text())
    }
}

/// The kind of an exported span: task and turn spans export as custom spans that name their
/// SDK type.
fn kind(span: &Value) -> &Value {
    match &span["span_data"]["data"]["sdk_span_type"] {
        Value::Null => &span["span_data"]["type"],
        sdk => sdk,
    }
}

/// The exported errors of every recorded span of `of_kind`.
fn span_errors(recorder: &SpanRecorder, of_kind: &str) -> Vec<Value> {
    recorder
        .ordered_spans()
        .iter()
        .filter_map(|span| span.export())
        .filter(|span| kind(span) == of_kind)
        .filter_map(|span| Some(span["error"].clone()).filter(|e| !e.is_null()))
        .collect()
}

fn assert_reused(error: &AgentsError) {
    assert!(
        matches!(error, AgentsError::ModelBehaviorError { .. })
            && error
                .to_string()
                .split_once("reused")
                .is_some_and(|(_, rest)| rest.contains("tool call ID")),
        "{error}"
    );
}

/// Python: `test_conflicting_tool_call_ids_mark_turn_span`.
#[tokio::test]
async fn conflicting_tool_call_ids_mark_the_turn_span() {
    let _lock = lock_async().await;
    for streamed in [false, true] {
        for reuse_completed_call in [false, true] {
            for sensitive in [false, true] {
                let recorder = SpanRecorder::new();
                let _pipeline =
                    Pipeline::install(vec![recorder.clone() as Arc<dyn TracingProcessor>]);
                let executed = Arc::new(Mutex::new(Vec::new()));
                let first = function_call_with_id("foo", r#"{"a": 1}"#, "dup");
                let conflicting = function_call_with_id("foo", r#"{"a": 2}"#, "dup");
                let model = Arc::new(FakeModel::new());
                if reuse_completed_call {
                    model.add_turn(vec![first]);
                    model.add_turn(vec![conflicting]);
                } else {
                    model.add_turn(vec![first, conflicting]);
                }
                let agent = Arc::new(
                    Agent::<()>::new("test_agent")
                        .with_tool(recording_tool(&executed))
                        .with_model_instance(model),
                );
                let config = RunConfig {
                    trace_include_sensitive_data: sensitive,
                    ..RunConfig::default()
                };

                let case = format!("streamed={streamed} reuse={reuse_completed_call}");
                let error = run(agent, streamed, config).await.unwrap_err();
                assert_reused(&error);
                let expected: Vec<i64> = if reuse_completed_call {
                    vec![1]
                } else {
                    vec![]
                };
                assert_eq!(*executed.lock().unwrap(), expected, "{case}");
                assert_eq!(
                    span_errors(&recorder, "turn"),
                    [json!({"message": "Invalid tool call", "data": {}})],
                    "{case}"
                );
                assert_eq!(
                    span_errors(&recorder, "agent"),
                    Vec::<Value>::new(),
                    "{case}"
                );
            }
        }
    }
}

/// Python: `test_conflicting_tool_call_trace_respects_disabled_spans`.
#[tokio::test]
async fn a_conflicting_call_marks_nothing_when_turn_spans_are_off() {
    let _lock = lock_async().await;
    for streamed in [false, true] {
        for tracing_disabled in [true, false] {
            let recorder = SpanRecorder::new();
            let _pipeline = Pipeline::install(vec![recorder.clone() as Arc<dyn TracingProcessor>]);
            let model = Arc::new(FakeModel::new());
            model.add_turn(
                [1, 2]
                    .map(|a| function_call_with_id("foo", format!(r#"{{"a": {a}}}"#), "dup"))
                    .to_vec(),
            );
            let agent = Arc::new(
                Agent::<()>::new("test_agent")
                    .with_tool(recording_tool(&Arc::default()))
                    .with_model_instance(model),
            );
            let config = if tracing_disabled {
                RunConfig {
                    tracing_disabled: true,
                    ..RunConfig::default()
                }
            } else {
                RunConfig {
                    include_task_and_turn_spans: false,
                    ..RunConfig::default()
                }
            };

            let error = run(agent, streamed, config).await.unwrap_err();
            assert_reused(&error);
            assert!(span_errors(&recorder, "turn").is_empty());
            assert!(span_errors(&recorder, "agent").is_empty());
            let spans = recorder.ordered_spans();
            if tracing_disabled {
                assert!(spans.is_empty(), "streamed={streamed}");
            } else {
                assert!(!spans.is_empty(), "streamed={streamed}");
                assert!(
                    spans
                        .iter()
                        .filter_map(|span| span.export())
                        .all(|span| kind(&span) != "turn"),
                    "streamed={streamed}"
                );
            }
        }
    }
}

/// Python: `test_identical_tool_call_ids_still_run_once`.
#[tokio::test]
async fn identical_tool_call_ids_still_run_once() {
    let _lock = lock_async().await;
    for streamed in [false, true] {
        let recorder = SpanRecorder::new();
        let _pipeline = Pipeline::install(vec![recorder.clone() as Arc<dyn TracingProcessor>]);
        let executed = Arc::new(Mutex::new(Vec::new()));
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![
            function_call_with_id("foo", r#"{"a": 1}"#, "dup"),
            function_call_with_id("foo", r#"{"a": 1}"#, "dup"),
        ]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = Arc::new(
            Agent::<()>::new("test_agent")
                .with_tool(recording_tool(&executed))
                .with_model_instance(model),
        );

        let output = run(agent, streamed, RunConfig::default()).await.unwrap();
        assert_eq!(output.as_deref(), Some("done"), "streamed={streamed}");
        assert_eq!(*executed.lock().unwrap(), [1], "streamed={streamed}");
        assert!(span_errors(&recorder, "turn").is_empty());
    }
}
