//! A parallel input guardrail still deciding the run's input holds back work that depends on it:
//! a streamed run does not start its next turn, and an agent used as a tool runs its own input
//! checks but makes no model call until the calling run's verdict is in. A guardrail that calls
//! its own validator agent as a tool is not held back by itself.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures::StreamExt;
use openai_agents_sdk::run_context::RunContext;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::tool_context::ToolContext;
use openai_agents_sdk::{
    Agent, AgentsError, GuardrailFunctionOutput, InputGuardrail, RunOptions, Runner,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::Notify;

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

const LIMIT: Duration = Duration::from_secs(5);

/// Run `agent` to its final text output, streamed or not.
async fn final_text(agent: Arc<Agent<()>>, streamed: bool) -> Result<String, AgentsError> {
    if !streamed {
        let result = Runner::run_with_options(agent, "go", RunOptions::new(())).await?;
        return Ok(result.final_output_text().unwrap_or_default());
    }
    let mut stream = Runner::run_streamed_with_options(agent, "go", RunOptions::new(()));
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while let Some(event) = events.next().await {
            event?;
        }
    }
    Ok(stream
        .into_result()
        .expect("finished")
        .final_output_text()
        .unwrap_or_default())
}

fn tripped_by(error: &AgentsError) -> Option<&str> {
    match error {
        AgentsError::InputGuardrailTripwireTriggered {
            guardrail_result, ..
        } => Some(guardrail_result.guardrail_name.as_str()),
        _ => None,
    }
}

/// Python: `test_streamed_tool_turn_waits_for_parallel_input_guardrail`. The first turn's tools
/// race the guardrail, but the second model call waits for its verdict, and a rejection means
/// it never happens.
#[tokio::test]
async fn a_streamed_run_waits_for_the_input_verdict_before_its_next_turn() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for trip in [true, false] {
        let release = Arc::new(Notify::new());
        let released = Arc::new(AtomicBool::new(false));
        let tool_ran = Arc::new(Notify::new());
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_with_id("first_tool", "{}", "first")]);
        model.add_turn(vec![assistant_message("done")]);
        let tool = {
            let released = released.clone();
            let tool_ran = tool_ran.clone();
            FunctionTool::new("first_tool", "first", move |_ctx, _: NoArgs| {
                let released = released.clone();
                let tool_ran = tool_ran.clone();
                async move {
                    assert!(
                        !released.load(Ordering::SeqCst),
                        "the tool races the guardrail"
                    );
                    tool_ran.notify_one();
                    Ok("first result".to_string())
                }
            })
        };
        let guardrail = {
            let release = release.clone();
            InputGuardrail::new("check", move |_ctx, _agent, _input| {
                let release = release.clone();
                async move {
                    release.notified().await;
                    Ok(GuardrailFunctionOutput::new(Value::Null, trip))
                }
            })
        };
        let agent = Arc::new(
            Agent::<()>::new("test")
                .with_tool(tool)
                .with_input_guardrail(guardrail)
                .with_model_instance(model.clone()),
        );

        let run = tokio::spawn(final_text(agent, true));
        tokio::time::timeout(LIMIT, tool_ran.notified())
            .await
            .expect("the first tool ran");
        // The turn's tool is done; the next model call must still be waiting on the verdict.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(model.calls().len(), 1, "trip={trip}");
        released.store(true, Ordering::SeqCst);
        release.notify_one();
        let outcome = tokio::time::timeout(LIMIT, run).await.unwrap().unwrap();

        if trip {
            assert_eq!(tripped_by(&outcome.unwrap_err()), Some("check"));
            assert_eq!(model.calls().len(), 1);
        } else {
            assert_eq!(outcome.unwrap(), "done");
            assert_eq!(model.calls().len(), 2);
        }
    }
}

/// Python: `test_agent_tool_waits_for_parent_input_verdict`. The child runs its own blocking
/// input check, but its model and tools wait until the parent's parallel check decides; a
/// rejection stops the run before the child does anything.
#[tokio::test]
async fn an_agent_tool_waits_for_the_callers_input_verdict() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for streamed in [false, true] {
        for stream_child in [false, true] {
            for reject in [false, true] {
                let mode =
                    format!("streamed={streamed} stream_child={stream_child} reject={reject}");
                let child_checked = Arc::new(Notify::new());
                let tool_started = Arc::new(AtomicBool::new(false));
                let verdicts = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
                let child_model = Arc::new(FakeModel::new());
                child_model.add_turn(vec![function_call_with_id("record", "{}", "record")]);
                child_model.add_turn(vec![assistant_message("done")]);

                let parent_check = {
                    let child_checked = child_checked.clone();
                    let tool_started = tool_started.clone();
                    let verdicts = verdicts.clone();
                    let child_model = child_model.clone();
                    InputGuardrail::new("parent_check", move |_ctx, _agent, _input| {
                        let child_checked = child_checked.clone();
                        let tool_started = tool_started.clone();
                        let verdicts = verdicts.clone();
                        let child_model = child_model.clone();
                        async move {
                            child_checked.notified().await;
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            assert!(!tool_started.load(Ordering::SeqCst));
                            assert!(child_model.calls().is_empty());
                            verdicts
                                .lock()
                                .unwrap()
                                .push(if reject { "reject" } else { "accept" }.into());
                            Ok(GuardrailFunctionOutput::new(Value::Null, reject))
                        }
                    })
                };
                let child_check = {
                    let child_checked = child_checked.clone();
                    InputGuardrail::new("child_check", move |_ctx, _agent, _input| {
                        let child_checked = child_checked.clone();
                        async move {
                            child_checked.notify_one();
                            Ok(GuardrailFunctionOutput::new(Value::Null, false))
                        }
                    })
                    .blocking()
                };
                let record = {
                    let tool_started = tool_started.clone();
                    let verdicts = verdicts.clone();
                    FunctionTool::new("record", "record", move |_ctx, _: NoArgs| {
                        let tool_started = tool_started.clone();
                        let verdicts = verdicts.clone();
                        async move {
                            tool_started.store(true, Ordering::SeqCst);
                            verdicts.lock().unwrap().push("tool".into());
                            Ok("ok".to_string())
                        }
                    })
                };
                let child = Agent::<()>::new("child")
                    .with_input_guardrail(child_check)
                    .with_tool(record)
                    .with_model_instance(child_model.clone());
                let mut options = openai_agents_sdk::agent::AgentAsToolOptions::new()
                    .tool_name("delegate")
                    .tool_description("Run child");
                if stream_child {
                    options = options.on_stream(|_event| async {});
                }
                let parent_model = Arc::new(FakeModel::new());
                parent_model.add_turn(vec![function_call_with_id(
                    "delegate",
                    r#"{"input":"go"}"#,
                    "child",
                )]);
                parent_model.add_turn(vec![assistant_message("done")]);
                let parent = Arc::new(
                    Agent::<()>::new("parent")
                        .with_input_guardrail(parent_check)
                        .with_tool(child.as_tool_with(options))
                        .with_model_instance(parent_model),
                );

                let outcome = tokio::time::timeout(LIMIT, final_text(parent, streamed))
                    .await
                    .unwrap_or_else(|_| panic!("{mode}: the run hung"));

                if reject {
                    assert_eq!(
                        tripped_by(&outcome.unwrap_err()),
                        Some("parent_check"),
                        "{mode}"
                    );
                    assert_eq!(*verdicts.lock().unwrap(), ["reject"], "{mode}");
                } else {
                    assert_eq!(outcome.expect(&mode), "done", "{mode}");
                    assert_eq!(*verdicts.lock().unwrap(), ["accept", "tool"], "{mode}");
                }
            }
        }
    }
}

/// Python: `test_parallel_input_guardrail_can_invoke_its_own_agent_tool`. A parallel guardrail
/// that runs a validator agent as a tool is not held back waiting for its own verdict.
#[tokio::test]
async fn a_parallel_input_guardrail_can_run_its_own_agent_tool() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for streamed in [false, true] {
        let validator_model = Arc::new(FakeModel::new());
        validator_model.add_turn(vec![assistant_message("reject")]);
        let validator = Arc::new(
            Agent::<()>::new("validator")
                .with_model_instance(validator_model)
                .as_tool_with(
                    openai_agents_sdk::agent::AgentAsToolOptions::new()
                        .tool_name("validate")
                        .tool_description("Check the input"),
                )
                .without_failure_error_function(),
        );
        let check = {
            let validator = validator.clone();
            InputGuardrail::new("check", move |_ctx, _agent, _input| {
                let validator = validator.clone();
                async move {
                    let args = r#"{"input":"go"}"#;
                    let ctx = ToolContext::direct(RunContext::new(()), "parent", "validate", args);
                    let verdict = validator.invoke(ctx, args.to_string()).await?;
                    let verdict = verdict.to_model_string();
                    let reject = verdict == "reject";
                    Ok(GuardrailFunctionOutput::new(Value::String(verdict), reject))
                }
            })
        };
        let parent_model = Arc::new(FakeModel::new());
        parent_model.add_turn(vec![assistant_message("done")]);
        let parent = Arc::new(
            Agent::<()>::new("parent")
                .with_input_guardrail(check)
                .with_model_instance(parent_model),
        );

        let outcome = tokio::time::timeout(LIMIT, final_text(parent, streamed))
            .await
            .unwrap_or_else(|_| panic!("streamed={streamed}: the run hung"));

        let error = outcome.unwrap_err();
        assert_eq!(tripped_by(&error), Some("check"), "streamed={streamed}");
    }
}
