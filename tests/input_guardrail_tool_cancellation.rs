//! A parallel input guardrail that rejects the run stops the turn's function tools: a tool
//! already running is stopped, and a tool still queued behind it never starts.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures::StreamExt;
use openai_agents_sdk::run_config::ToolExecutionConfig;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{
    Agent, AgentsError, GuardrailFunctionOutput, InputGuardrail, RunConfig, RunOptions, Runner,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::Notify;

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

struct Flags {
    active_started: Notify,
    active_started_flag: AtomicBool,
    release_active: Notify,
    queued_started: AtomicBool,
}

fn agent(flags: &Arc<Flags>, reject: bool) -> Agent<()> {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![
        function_call_with_id("active", "{}", "active"),
        function_call_with_id("queued", "{}", "queued"),
    ]);
    model.add_turn(vec![assistant_message("done")]);
    let active = {
        let flags = flags.clone();
        FunctionTool::new("active", "runs until released", move |_ctx, _: NoArgs| {
            let flags = flags.clone();
            async move {
                flags.active_started_flag.store(true, Ordering::SeqCst);
                flags.active_started.notify_waiters();
                flags.release_active.notified().await;
                Ok("active result".to_string())
            }
        })
    };
    let queued = {
        let flags = flags.clone();
        FunctionTool::new("queued", "queued behind active", move |_ctx, _: NoArgs| {
            let flags = flags.clone();
            async move {
                flags.queued_started.store(true, Ordering::SeqCst);
                Ok("queued result".to_string())
            }
        })
    };
    // The verdict arrives only once the first tool is running.
    let verdict = {
        let flags = flags.clone();
        InputGuardrail::new("verdict", move |_ctx, _agent, _input| {
            let flags = flags.clone();
            async move {
                while !flags.active_started_flag.load(Ordering::SeqCst) {
                    let notified = flags.active_started.notified();
                    if flags.active_started_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    notified.await;
                }
                Ok(GuardrailFunctionOutput::new(Value::Null, reject))
            }
        })
    };
    Agent::<()>::new("synthetic")
        .with_model_instance(model)
        .with_tool(active)
        .with_tool(queued)
        .with_input_guardrail(verdict)
}

fn config() -> RunConfig<()> {
    RunConfig {
        tracing_disabled: true,
        tool_execution: ToolExecutionConfig {
            max_function_tool_concurrency: Some(1),
            ..Default::default()
        },
        ..Default::default()
    }
}

async fn run(agent: &Agent<()>, streamed: bool) -> Result<Vec<String>, AgentsError> {
    let options = RunOptions::new(()).run_config(config());
    let outputs = |items: &[openai_agents_sdk::items::RunItem]| {
        items
            .iter()
            .filter_map(|item| match &item.kind {
                openai_agents_sdk::items::RunItemKind::ToolCallOutput { raw_item, .. } => {
                    raw_item["output"].as_str().map(str::to_string)
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    if streamed {
        let mut result = Runner::run_streamed_with_options(agent, "synthetic input", options);
        {
            let mut events = std::pin::pin!(result.stream_events());
            while let Some(event) = events.next().await {
                event?;
            }
        }
        Ok(result
            .result()
            .map(|r| outputs(&r.new_items))
            .unwrap_or_default())
    } else {
        let result = Runner::run_with_options(agent, "synthetic input", options).await?;
        Ok(outputs(&result.new_items))
    }
}

/// Python: `test_input_verdict_stops_active_and_queued_tools`.
#[tokio::test]
async fn input_verdict_stops_active_and_queued_tools() {
    for streamed in [false, true] {
        for reject in [false, true] {
            let label = format!("streamed={streamed} reject={reject}");
            let flags = Arc::new(Flags {
                active_started: Notify::new(),
                active_started_flag: AtomicBool::new(false),
                release_active: Notify::new(),
                queued_started: AtomicBool::new(false),
            });
            let agent = agent(&flags, reject);
            let releaser = {
                let flags = flags.clone();
                tokio::spawn(async move {
                    loop {
                        if flags.active_started_flag.load(Ordering::SeqCst) {
                            // Give a rejection time to land before the tool may finish.
                            tokio::time::sleep(Duration::from_millis(200)).await;
                            flags.release_active.notify_waiters();
                            flags.release_active.notify_one();
                            return;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                })
            };
            let outcome = tokio::time::timeout(Duration::from_secs(5), run(&agent, streamed))
                .await
                .unwrap_or_else(|_| panic!("{label}: run hung"));
            releaser.abort();
            assert!(flags.active_started_flag.load(Ordering::SeqCst), "{label}");
            if reject {
                assert!(
                    matches!(
                        outcome,
                        Err(AgentsError::InputGuardrailTripwireTriggered { .. })
                    ),
                    "{label}: {outcome:?}"
                );
                assert!(!flags.queued_started.load(Ordering::SeqCst), "{label}");
            } else {
                assert_eq!(
                    outcome.unwrap(),
                    vec!["active result".to_string(), "queued result".to_string()],
                    "{label}"
                );
                assert!(flags.queued_started.load(Ordering::SeqCst), "{label}");
            }
        }
    }
}
