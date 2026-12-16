//! Trace processors can opt in to the model's call ID of each function tool the runner runs,
//! without the ID entering the span or its export.

#[path = "py_core4_tracerunner_support/mod.rs"]
mod support;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::tool_guardrails::{ToolGuardrailFunctionOutput, ToolInputGuardrail};
use openai_agents_sdk::tracing::{Span, Trace, TracingProcessor};
use openai_agents_sdk::{Agent, RunConfig, RunOptions, Runner};
use schemars::JsonSchema;
use serde::Deserialize;
use support::{Pipeline, SpanRecorder, lock_async};
use tokio::sync::Notify;

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

type Seen = Arc<Mutex<BTreeMap<String, String>>>;

/// Records each offered call ID with the span ID it came with.
#[derive(Debug, Default)]
struct IdRecorder {
    seen: Seen,
}

impl TracingProcessor for IdRecorder {
    fn on_trace_start(&self, _trace: &Trace) {}
    fn on_trace_end(&self, _trace: &Trace) {}
    fn on_span_start(&self, _span: &Span) {}
    fn on_span_end(&self, _span: &Span) {}
    fn on_function_tool_call_id(&self, span: &Span, call_id: &str) {
        self.seen
            .lock()
            .unwrap()
            .insert(call_id.to_string(), span.span_id().to_string());
    }
}

/// Panics on every offered ID.
#[derive(Debug)]
struct Panicking;

impl TracingProcessor for Panicking {
    fn on_trace_start(&self, _trace: &Trace) {}
    fn on_trace_end(&self, _trace: &Trace) {}
    fn on_span_start(&self, _span: &Span) {}
    fn on_span_end(&self, _span: &Span) {}
    fn on_function_tool_call_id(&self, _span: &Span, call_id: &str) {
        panic!("{call_id}");
    }
}

/// Python: `test_function_call_ids_reach_only_opted_in_processors`. Every runner function call
/// is offered — even one a tool guardrail then blocks — inside the span the tool runs under; a
/// panicking processor does not stop the others, and the ID stays out of spans and logs.
#[tokio::test]
async fn call_ids_reach_processors_that_opt_in() {
    let _lock = lock_async().await;
    support::capture_logs();
    for streamed in [false, true] {
        support::clear_logs();
        let seen: Seen = Arc::default();
        let ordinary = SpanRecorder::new();
        let _pipeline = Pipeline::install(vec![
            Arc::new(Panicking) as Arc<dyn TracingProcessor>,
            Arc::new(IdRecorder { seen: seen.clone() }),
            ordinary.clone(),
        ]);
        let invoked = Arc::new(Mutex::new(Vec::<String>::new()));
        let second_started = Arc::new(Notify::new());
        let lookup = {
            let seen = seen.clone();
            let invoked = invoked.clone();
            let second_started = second_started.clone();
            FunctionTool::new("lookup", "look up", move |ctx, _: NoArgs| {
                let seen = seen.clone();
                let invoked = invoked.clone();
                let second_started = second_started.clone();
                async move {
                    let current = openai_agents_sdk::tracing::current_span().expect("a span");
                    assert_eq!(
                        seen.lock().unwrap().get(&ctx.tool_call_id),
                        Some(&current.span_id().to_string())
                    );
                    invoked.lock().unwrap().push(ctx.tool_call_id.clone());
                    if ctx.tool_call_id == "private-first" {
                        second_started.notified().await;
                    } else {
                        second_started.notify_one();
                    }
                    Ok("ok".to_string())
                }
            })
            .with_input_guardrail(ToolInputGuardrail::new(
                "check",
                |data| async move {
                    Ok(if data.context.tool_call_id == "private-blocked" {
                        ToolGuardrailFunctionOutput::reject_content("blocked")
                    } else {
                        ToolGuardrailFunctionOutput::allow()
                    })
                },
            ))
        };
        let ids = ["private-first", "private-second", "private-blocked"];
        let model = Arc::new(FakeModel::new());
        model.add_turn(
            ids.iter()
                .map(|id| function_call_with_id("lookup", "{}", *id))
                .collect(),
        );
        model.add_turn(vec![assistant_message("done")]);
        let agent = Arc::new(
            Agent::<()>::new("test")
                .with_tool(lookup)
                .with_model_instance(model),
        );
        let config = RunConfig {
            trace_include_sensitive_data: false,
            ..RunConfig::default()
        };
        let options = RunOptions::new(()).run_config(config);

        let output = if streamed {
            let mut stream = Runner::run_streamed_with_options(agent, "go", options);
            {
                let mut events = std::pin::pin!(stream.stream_events());
                while let Some(event) = events.next().await {
                    event.unwrap();
                }
            }
            stream.into_result().unwrap().final_output_text()
        } else {
            Runner::run_with_options(agent, "go", options)
                .await
                .unwrap()
                .final_output_text()
        };

        assert_eq!(output.as_deref(), Some("done"), "streamed={streamed}");
        let seen = seen.lock().unwrap().clone();
        assert_eq!(
            seen.keys().map(String::as_str).collect::<Vec<_>>(),
            ["private-blocked", "private-first", "private-second"]
        );
        let mut ran = invoked.lock().unwrap().clone();
        ran.sort();
        assert_eq!(ran, ["private-first", "private-second"]);
        let spans: Vec<serde_json::Value> = ordinary
            .ordered_spans()
            .iter()
            .filter_map(Span::export)
            .filter(|span| span["span_data"]["type"] == "function")
            .collect();
        assert_eq!(spans.len(), 3);
        let distinct: std::collections::BTreeSet<&String> = seen.values().collect();
        assert_eq!(distinct.len(), 3, "one span per call");
        assert!(
            spans
                .iter()
                .all(|span| !span.to_string().contains("private-")),
            "{spans:?}"
        );
        let logs = support::logged_text();
        assert!(
            logs.contains("Error in trace processor during on_function_tool_call_id"),
            "{logs}"
        );
        assert!(!logs.contains("private-"), "{logs}");
    }
}

/// Replaces the installed processors when a function span starts.
#[derive(Debug)]
struct Replacing {
    replacement: Arc<dyn TracingProcessor>,
}

impl TracingProcessor for Replacing {
    fn on_trace_start(&self, _trace: &Trace) {}
    fn on_trace_end(&self, _trace: &Trace) {}
    fn on_span_start(&self, span: &Span) {
        if span
            .export()
            .is_some_and(|s| s["span_data"]["type"] == "function")
        {
            openai_agents_sdk::tracing::set_trace_processors(vec![self.replacement.clone()]);
        }
    }
    fn on_span_end(&self, _span: &Span) {}
}

/// Python: `test_function_call_id_skips_a_new_processor_registered_during_span_start`. A
/// processor installed while a span starts never saw that span start, so it is not offered that
/// span's ID; it is offered the next one.
#[tokio::test]
async fn a_processor_installed_during_span_start_skips_that_span() {
    let _lock = lock_async().await;
    let seen: Seen = Arc::default();
    let replacement: Arc<dyn TracingProcessor> = Arc::new(IdRecorder { seen: seen.clone() });
    let _pipeline = Pipeline::install(vec![Arc::new(Replacing { replacement })]);
    let lookup = FunctionTool::new("lookup", "look up", |_ctx, _: NoArgs| async {
        Ok("ok".to_string())
    });
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call_with_id("lookup", "{}", "first")]);
    model.add_turn(vec![function_call_with_id("lookup", "{}", "second")]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("test")
        .with_tool(lookup)
        .with_model_instance(model);

    Runner::run(&agent, "go").await.unwrap();

    assert_eq!(
        seen.lock().unwrap().keys().cloned().collect::<Vec<_>>(),
        ["second"]
    );
}

/// Replaces the installed processors when offered a call ID.
#[derive(Debug)]
struct ReplacingOnOffer;

impl TracingProcessor for ReplacingOnOffer {
    fn on_trace_start(&self, _trace: &Trace) {}
    fn on_trace_end(&self, _trace: &Trace) {}
    fn on_span_start(&self, _span: &Span) {}
    fn on_span_end(&self, _span: &Span) {}
    fn on_function_tool_call_id(&self, _span: &Span, _call_id: &str) {
        openai_agents_sdk::tracing::set_trace_processors(Vec::new());
    }
}

/// Processors replaced by an earlier processor's callback are no longer offered the ID.
#[tokio::test]
async fn processors_replaced_while_offering_are_skipped() {
    let _lock = lock_async().await;
    let seen: Seen = Arc::default();
    let _pipeline = Pipeline::install(vec![
        Arc::new(ReplacingOnOffer) as Arc<dyn TracingProcessor>,
        Arc::new(IdRecorder { seen: seen.clone() }),
    ]);
    let lookup = FunctionTool::new("lookup", "look up", |_ctx, _: NoArgs| async {
        Ok("ok".to_string())
    });
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call_with_id("lookup", "{}", "first")]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("test")
        .with_tool(lookup)
        .with_model_instance(model);

    Runner::run(&agent, "go").await.unwrap();

    assert!(seen.lock().unwrap().is_empty());
}
