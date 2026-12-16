//! Resuming a run whose pending approvals belong to agents running as tools, after only some of
//! them were decided: each child call keeps exactly one pending approval per tool call, and the
//! parent's carried copies give way to what the resumed child publishes.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::agent::AgentAsToolOptions;
use openai_agents_sdk::items::RunInput;
use openai_agents_sdk::result::RunResult;
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::run_config::async_tool_error_formatter_fn;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, AgentsError, RunConfig, RunState, Runner};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio::sync::Notify;

type Log = Arc<Mutex<Vec<String>>>;

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

#[derive(Deserialize, JsonSchema)]
struct Owner {
    owner: String,
}

fn scripted(turns: Vec<Vec<openai_agents_sdk::items::OutputItem>>) -> Arc<FakeModel> {
    let model = Arc::new(FakeModel::new());
    for turn in turns {
        model.add_turn(turn);
    }
    model
}

fn call(name: &str, arguments: &str, call_id: &str) -> openai_agents_sdk::items::OutputItem {
    function_call_with_id(name, arguments, call_id)
}

fn delegate(agent: Agent<()>, name: &str) -> FunctionTool<()> {
    agent.as_tool_with(
        AgentAsToolOptions::new()
            .tool_name(name)
            .tool_description("Run a branch."),
    )
}

fn recording<A>(name: &str, executed: &Log, label: fn(A) -> String) -> FunctionTool<()>
where
    A: for<'de> Deserialize<'de> + JsonSchema + Send + 'static,
{
    let executed = executed.clone();
    FunctionTool::new(name, name, move |_ctx, args: A| {
        let executed = executed.clone();
        let value = label(args);
        async move {
            executed.lock().unwrap().push(value.clone());
            Ok(value)
        }
    })
    .with_needs_approval(true)
}

async fn run(
    agent: &Arc<Agent<()>>,
    input: impl Into<RunInput>,
    config: &RunConfig<()>,
    streamed: bool,
) -> Result<RunResult<()>, AgentsError> {
    let options = RunOptions::new(()).run_config(config.clone());
    if !streamed {
        return Runner::run_with_options(agent.clone(), input, options).await;
    }
    let mut stream = Runner::run_streamed_with_options(agent.clone(), input, options);
    let mut error = None;
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while let Some(event) = events.next().await {
            if let Err(e) = event {
                error = Some(e);
            }
        }
    }
    match error {
        Some(e) => Err(e),
        None => Ok(stream.into_result().expect("finished")),
    }
}

fn owners(result: &RunResult<()>) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = result
        .interruptions
        .iter()
        .map(|item| (item.agent.clone(), item.tool_name.clone()))
        .collect();
    pairs.sort();
    pairs
}

fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
    expected
        .iter()
        .map(|(agent, tool)| (agent.to_string(), tool.to_string()))
        .collect()
}

fn restore(state: RunState, round_trip: bool) -> RunState {
    if round_trip {
        RunState::from_json(state.to_json().unwrap()).unwrap()
    } else {
        state
    }
}

/// Python: `test_partial_rejection_replaces_pending_approvals_from_the_resumed_child`. Rejecting
/// one of a nested branch's two approvals resumes the branch, which publishes its one remaining
/// approval; the parent must not keep its carried copy of that approval beside the new one.
#[tokio::test]
async fn a_partial_rejection_keeps_one_pending_approval_per_child_call() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for streamed in [false, true] {
        for round_trip in [false, true] {
            let mode = format!("streamed={streamed} round_trip={round_trip}");
            let executed: Log = Arc::new(Mutex::new(Vec::new()));
            let parent_finished = Arc::new(Notify::new());

            let parent_action = {
                let executed = executed.clone();
                let parent_finished = parent_finished.clone();
                FunctionTool::new("parent_action", "parent", move |_ctx, _: NoArgs| {
                    let executed = executed.clone();
                    let parent_finished = parent_finished.clone();
                    async move {
                        executed.lock().unwrap().push("parent".into());
                        parent_finished.notify_one();
                        Ok("parent".to_string())
                    }
                })
                .with_needs_approval(true)
            };
            let alpha = recording("alpha", &executed, |_: NoArgs| "alpha".to_string());
            let beta = || recording("beta", &executed, |args: Owner| args.owner);

            let branch = Agent::<()>::new("branch")
                .with_tool(alpha)
                .with_tool(beta())
                .with_model_instance(scripted(vec![
                    vec![
                        call("alpha", "{}", "alpha"),
                        call("beta", r#"{"owner":"branch"}"#, "beta"),
                    ],
                    vec![assistant_message("branch completed")],
                ]));
            let middle = Agent::<()>::new("middle")
                .with_tool(delegate(branch, "branch"))
                .with_model_instance(scripted(vec![
                    vec![call("branch", r#"{"input":"go"}"#, "branch")],
                    vec![assistant_message("middle completed")],
                ]));
            let sibling = Agent::<()>::new("sibling")
                .with_tool(beta())
                .with_model_instance(scripted(vec![
                    vec![call("beta", r#"{"owner":"sibling"}"#, "beta")],
                    vec![assistant_message("sibling completed")],
                ]));
            let parent = Arc::new(
                Agent::<()>::new("parent")
                    .with_tool(delegate(middle, "middle"))
                    .with_tool(delegate(sibling, "sibling"))
                    .with_tool(parent_action)
                    .with_model_instance(scripted(vec![
                        vec![
                            call("middle", r#"{"input":"go"}"#, "middle"),
                            call("sibling", r#"{"input":"go"}"#, "sibling"),
                            call("parent_action", "{}", "parent"),
                        ],
                        vec![assistant_message("finished")],
                    ])),
            );
            // The rejection message waits for the later-listed parent call, so the parent's own
            // tool finishes before the resumed child publishes its approvals.
            let formatted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let config = {
                let parent_finished = parent_finished.clone();
                let formatted = formatted.clone();
                RunConfig::default().with_tool_error_formatter_handler(
                    async_tool_error_formatter_fn(move |_args| {
                        let parent_finished = parent_finished.clone();
                        formatted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Box::pin(async move {
                            parent_finished.notified().await;
                            Ok(Some("declined".to_string()))
                        })
                    }),
                )
            };

            let first = run(&parent, "go", &config, streamed).await.expect(&mode);
            assert_eq!(
                owners(&first),
                pairs(&[
                    ("branch", "alpha"),
                    ("branch", "beta"),
                    ("parent", "parent_action"),
                    ("sibling", "beta"),
                ]),
                "{mode}"
            );
            let original_beta = first
                .interruptions
                .iter()
                .find(|item| item.agent == "branch" && item.tool_name == "beta")
                .cloned()
                .unwrap();

            let mut state = restore(first.to_state(), round_trip);
            let pending = state.get_interruptions();
            let alpha = pending.iter().find(|i| i.tool_name == "alpha").unwrap();
            let action = pending
                .iter()
                .find(|i| i.tool_name == "parent_action")
                .unwrap();
            state.reject(alpha, false, None);
            state.approve(action, false);
            let second = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                run(&parent, state, &config, streamed),
            )
            .await
            .unwrap_or_else(|_| panic!("{mode}: the resume hung"))
            .expect(&mode);
            assert_eq!(
                owners(&second),
                pairs(&[("branch", "beta"), ("sibling", "beta")]),
                "{mode}"
            );
            assert_eq!(*executed.lock().unwrap(), ["parent"], "{mode}");
            assert_eq!(
                formatted.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "{mode}: the rejection was formatted"
            );

            let mut state = restore(second.to_state(), round_trip);
            state.approve(&original_beta, false);
            let third = run(&parent, state, &config, streamed).await.expect(&mode);
            assert_eq!(owners(&third), pairs(&[("sibling", "beta")]), "{mode}");
            let mut ran = executed.lock().unwrap().clone();
            ran.sort();
            assert_eq!(ran, ["branch", "parent"], "{mode}");

            let mut state = third.to_state();
            let last = state.get_interruptions()[0].clone();
            state.approve(&last, false);
            let fourth = run(&parent, state, &config, streamed).await.expect(&mode);
            assert_eq!(
                fourth.final_output_text().as_deref(),
                Some("finished"),
                "{mode}"
            );
            assert!(fourth.interruptions.is_empty(), "{mode}");
            let mut ran = executed.lock().unwrap().clone();
            ran.sort();
            assert_eq!(ran, ["branch", "parent", "sibling"], "{mode}");
        }
    }
}

/// Python: `test_resume_without_decisions_preserves_nested_and_parent_approval_order`.
#[tokio::test]
async fn resuming_without_decisions_keeps_nested_and_parent_approval_order() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    let executed: Log = Arc::new(Mutex::new(Vec::new()));
    let confirm = || recording("confirm", &executed, |_: NoArgs| "confirmed".to_string());
    let child = Agent::<()>::new("child")
        .with_tool(confirm())
        .with_model_instance(scripted(vec![vec![call("confirm", "{}", "child-confirm")]]));
    let parent = Arc::new(
        Agent::<()>::new("parent")
            .with_tool(delegate(child, "delegate"))
            .with_tool(confirm())
            .with_model_instance(scripted(vec![vec![
                call("delegate", r#"{"input":"go"}"#, "delegate"),
                call("confirm", "{}", "parent-confirm"),
            ]])),
    );
    let config = RunConfig::default();

    let first = run(&parent, "go", &config, false).await.unwrap();
    let agents = |result: &RunResult<()>| -> Vec<String> {
        result
            .interruptions
            .iter()
            .map(|item| item.agent.clone())
            .collect()
    };
    assert_eq!(agents(&first), ["child", "parent"]);
    let restored = RunState::from_json(first.to_state().to_json().unwrap()).unwrap();
    let second = run(&parent, restored, &config, false).await.unwrap();
    assert_eq!(agents(&second), ["child", "parent"]);
}
