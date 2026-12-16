//! Task and turn spans report the usage of their own run. Agent-tool runs share their caller's
//! usage accumulator, so a nested run's spans leave out what a parallel sibling run added
//! meanwhile, while the caller's spans still count every nested run.

#[path = "py_core4_tracerunner_support/mod.rs"]
mod support;

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::StreamExt;
use openai_agents_sdk::agent::AgentAsToolOptions;
use openai_agents_sdk::lifecycle::AgentHooks;
use openai_agents_sdk::result::RunResult;
use openai_agents_sdk::run_context::RunContext;
use openai_agents_sdk::testing::{
    ScriptedModel, ScriptedStep, assistant_message, function_call_with_id,
};
use openai_agents_sdk::tracing::{Span, TracingProcessor};
use openai_agents_sdk::usage::Usage;
use openai_agents_sdk::{Agent, RunOptions, Runner};
use serde_json::Value;
use support::{Pipeline, SpanRecorder, lock_async};
use tokio::sync::Notify;

fn usage(tokens: u64) -> Usage {
    Usage {
        requests: 1,
        input_tokens: tokens,
        output_tokens: 1,
        total_tokens: tokens + 1,
        ..Usage::default()
    }
}

async fn run_traced(agent: Arc<Agent<()>>, streamed: bool) -> RunResult<()> {
    if !streamed {
        return Runner::run_with_options(agent, "go", RunOptions::new(()))
            .await
            .unwrap();
    }
    let mut stream = Runner::run_streamed_with_options(agent, "go", RunOptions::new(()));
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while let Some(event) = events.next().await {
            event.unwrap();
        }
    }
    stream.into_result().expect("finished")
}

type TaskUsage = BTreeMap<String, (u64, u64)>;
type TurnUsage = BTreeMap<(String, u64), u64>;

/// `(requests, input tokens)` of every task span by agent, and the input tokens of every turn
/// span by agent and turn. Mirrors `_task_and_turn_usage`.
fn task_and_turn_usage(spans: &[Span]) -> (TaskUsage, TurnUsage) {
    let exports: Vec<Value> = spans.iter().filter_map(Span::export).collect();
    let agents: BTreeMap<String, String> = exports
        .iter()
        .filter(|s| s["span_data"]["type"] == "agent")
        .map(|s| {
            (
                s["parent_id"].as_str().unwrap_or_default().to_string(),
                s["span_data"]["name"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let (mut tasks, mut turns) = (TaskUsage::new(), TurnUsage::new());
    for span in &exports {
        let data = &span["span_data"]["data"];
        let tokens = || data["usage"]["input_tokens"].as_u64().unwrap();
        match span["span_data"]["name"].as_str() {
            Some("task") => {
                let agent = agents[span["id"].as_str().unwrap()].clone();
                tasks.insert(
                    agent,
                    (data["usage"]["requests"].as_u64().unwrap(), tokens()),
                );
            }
            Some("turn") => {
                let agent = data["agent_name"].as_str().unwrap().to_string();
                turns.insert((agent, data["turn"].as_u64().unwrap()), tokens());
            }
            _ => {}
        }
    }
    (tasks, turns)
}

/// Python: `test_agent_tool_task_and_turn_usage`. Two agent tools run one after the other or
/// in parallel; in the parallel case the first stays in its turn until the second finished.
#[tokio::test]
async fn agent_tool_task_and_turn_spans_report_their_own_usage() {
    let _lock = lock_async().await;
    for streamed in [false, true] {
        for nested_streamed in [false, true] {
            for parallel in [false, true] {
                let label =
                    format!("streamed={streamed} nested={nested_streamed} parallel={parallel}");
                let recorder = SpanRecorder::new();
                let _pipeline =
                    Pipeline::install(vec![recorder.clone() as Arc<dyn TracingProcessor>]);
                let first_started = Arc::new(Notify::new());
                let second_finished = Arc::new(Notify::new());

                let first_model = {
                    let (started, finished) = (first_started.clone(), second_finished.clone());
                    ScriptedModel::with_steps(vec![ScriptedStep::respond_async(move |_| {
                        let (started, finished) = (started.clone(), finished.clone());
                        async move {
                            started.notify_one();
                            if parallel {
                                // Keep the first turn open until the second nested run finished.
                                tokio::time::timeout(
                                    std::time::Duration::from_secs(5),
                                    finished.notified(),
                                )
                                .await
                                .expect("the second run finishes");
                            }
                            Ok(ScriptedStep::output(vec![assistant_message("first")])
                                .with_usage(usage(10)))
                        }
                    })])
                    .unwrap()
                };
                let second_model = {
                    let started = first_started.clone();
                    ScriptedModel::with_steps(vec![ScriptedStep::respond_async(move |_| {
                        let started = started.clone();
                        async move {
                            tokio::time::timeout(
                                std::time::Duration::from_secs(5),
                                started.notified(),
                            )
                            .await
                            .expect("the first run starts");
                            Ok(ScriptedStep::output(vec![assistant_message("second")])
                                .with_usage(usage(200)))
                        }
                    })])
                    .unwrap()
                };
                let options = |name: &str| {
                    let options = AgentAsToolOptions::new()
                        .tool_name(name)
                        .tool_description(name);
                    if nested_streamed {
                        options.on_stream(|_| async {})
                    } else {
                        options
                    }
                };
                let first = Agent::<()>::new("first").with_model_instance(Arc::new(first_model));
                let second = Agent::<()>::new("second").with_model_instance(Arc::new(second_model));
                let finished = second_finished.clone();
                let second_tool = second
                    .as_tool_with(options("second").custom_output_extractor(
                        move |result: RunResult<()>| {
                            finished.notify_one();
                            async move { Ok(result.final_output_text().unwrap_or_default()) }
                        },
                    ))
                    .without_failure_error_function();
                let calls: Vec<_> = ["first", "second"]
                    .iter()
                    .map(|name| {
                        function_call_with_id(*name, r#"{"input":"go"}"#, format!("call-{name}"))
                    })
                    .collect();
                let mut turns: Vec<Vec<_>> = if parallel {
                    vec![calls]
                } else {
                    calls.into_iter().map(|call| vec![call]).collect()
                };
                turns.push(vec![assistant_message("done")]);
                let root_model = ScriptedModel::with_steps(
                    turns.into_iter().map(ScriptedStep::output).collect(),
                )
                .unwrap();
                root_model.set_default_usage(Some(usage(3)));
                let root = Arc::new(
                    Agent::<()>::new("root")
                        .with_tool(
                            first
                                .as_tool_with(options("first"))
                                .without_failure_error_function(),
                        )
                        .with_tool(second_tool)
                        .with_model_instance(Arc::new(root_model)),
                );

                let result = run_traced(root, streamed).await;

                assert_eq!(
                    result.final_output_text().as_deref(),
                    Some("done"),
                    "{label}"
                );
                let total = result.context_wrapper.usage();
                let expected_total = if parallel { (4, 216) } else { (5, 219) };
                assert_eq!(
                    (total.requests, total.input_tokens),
                    expected_total,
                    "{label}"
                );
                let (tasks, turns) = task_and_turn_usage(&recorder.ordered_spans());
                assert_eq!(
                    tasks,
                    TaskUsage::from([
                        ("first".into(), (1, 10)),
                        ("second".into(), (1, 200)),
                        ("root".into(), expected_total),
                    ]),
                    "{label}"
                );
                let root_turns: &[u64] = if parallel { &[213, 3] } else { &[13, 203, 3] };
                let mut expected_turns =
                    TurnUsage::from([(("first".into(), 1), 10), (("second".into(), 1), 200)]);
                for (turn, tokens) in root_turns.iter().enumerate() {
                    expected_turns.insert(("root".into(), turn as u64 + 1), *tokens);
                }
                assert_eq!(turns, expected_turns, "{label}");
            }
        }
    }
}

/// Usage that hooks add counts for the run whose hook added it.
#[derive(Debug)]
struct AddOnModelStart(Usage);

#[async_trait::async_trait]
impl AgentHooks<()> for AddOnModelStart {
    async fn on_llm_start(
        &self,
        context: &RunContext<()>,
        _agent: &Agent<()>,
        _system_prompt: Option<&str>,
        _input: &[openai_agents_sdk::items::InputItem],
    ) {
        context.add_usage(&self.0);
    }
}

/// Python: `test_task_and_turn_usage_includes_hook_updates`. Usage a hook adds before a model
/// call belongs to the span of the run that called it.
#[tokio::test]
async fn task_and_turn_spans_include_usage_hooks_add() {
    let _lock = lock_async().await;
    for streamed in [false, true] {
        let recorder = SpanRecorder::new();
        let _pipeline = Pipeline::install(vec![recorder.clone() as Arc<dyn TracingProcessor>]);
        let tokens = |requests, input_tokens| Usage {
            requests,
            input_tokens,
            total_tokens: input_tokens,
            ..Usage::default()
        };
        let child_model =
            ScriptedModel::with_steps(vec![ScriptedStep::output(vec![assistant_message("child")])])
                .unwrap();
        child_model.set_default_usage(Some(tokens(1, 11)));
        let child = Agent::<()>::new("child")
            .with_hooks(Arc::new(AddOnModelStart(tokens(1, 23))))
            .with_model_instance(Arc::new(child_model));
        let root_model = ScriptedModel::with_steps(vec![
            ScriptedStep::output(vec![function_call_with_id(
                "child",
                r#"{"input":"go"}"#,
                "call-child",
            )]),
            ScriptedStep::output(vec![assistant_message("done")]),
        ])
        .unwrap();
        root_model.set_default_usage(Some(tokens(1, 3)));
        let root = Arc::new(
            Agent::<()>::new("root")
                .with_hooks(Arc::new(AddOnModelStart(tokens(1, 5))))
                .with_tool(
                    child
                        .as_tool_with(
                            AgentAsToolOptions::new()
                                .tool_name("child")
                                .tool_description("child"),
                        )
                        .without_failure_error_function(),
                )
                .with_model_instance(Arc::new(root_model)),
        );

        let result = run_traced(root, streamed).await;

        let total = result.context_wrapper.usage();
        assert_eq!(
            (total.requests, total.input_tokens, total.total_tokens),
            (6, 50, 50)
        );
        let (tasks, turns) = task_and_turn_usage(&recorder.ordered_spans());
        assert_eq!(
            tasks,
            TaskUsage::from([("root".into(), (6, 50)), ("child".into(), (2, 34))])
        );
        assert_eq!(
            turns,
            TurnUsage::from([
                (("root".into(), 1), 42),
                (("child".into(), 1), 34),
                (("root".into(), 2), 8),
            ])
        );
    }
}
