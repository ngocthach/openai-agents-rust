//! `RunConfig::run_handoff_input_guardrails`: after a handoff, the destination agent's own input
//! guardrails check its input before its first model call. A guarded handoff whose history the
//! run cannot rebuild is refused, a protected run state resumes only with the option, and a
//! checkpoint taken before the destination passed its check cannot be resumed.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::handoffs::{Handoff, HandoffInputData};
use openai_agents_sdk::items::{InputItem, RunInput};
use openai_agents_sdk::model_settings::ModelSettings;
use openai_agents_sdk::result::RunResult;
use openai_agents_sdk::run::{RunCheckpoint, RunOptions};
use openai_agents_sdk::run_config::{ModelInputData, RunConfig};
use openai_agents_sdk::run_state::CURRENT_SCHEMA_VERSION;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{
    Agent, AgentsError, GuardrailFunctionOutput, InputGuardrail, RunState, Runner,
};
use serde_json::{Map, Value, json};

type Log = Arc<Mutex<Vec<String>>>;
type Seen = Arc<Mutex<Vec<Vec<Value>>>>;

fn log() -> Log {
    Arc::new(Mutex::new(Vec::new()))
}

fn entries(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

/// A guardrail that records the input it saw and lets it through.
fn allow(seen: &Seen) -> InputGuardrail<()> {
    let seen = seen.clone();
    InputGuardrail::new("allow", move |_ctx, _agent, input: Vec<InputItem>| {
        seen.lock()
            .unwrap()
            .push(input.into_iter().map(|item| item.0).collect());
        async { Ok(GuardrailFunctionOutput::new(Value::Null, false)) }
    })
}

fn tool(name: &str, output: &str, events: &Log, approval: bool) -> FunctionTool<()> {
    let events = events.clone();
    let output = output.to_string();
    let label = name.to_string();
    FunctionTool::new(name, "A tool.", move |_ctx, _args: Value| {
        events.lock().unwrap().push(label.clone());
        let output = output.clone();
        async move { Ok(output) }
    })
    .with_needs_approval(approval)
}

fn handoff_call(id: &str) -> openai_agents_sdk::items::OutputItem {
    function_call_with_id("transfer_to_dest", "{}", id)
}

fn guarded() -> RunConfig<()> {
    RunConfig::default()
        .with_tracing_disabled(true)
        .with_run_handoff_input_guardrails(true)
}

async fn run(
    agent: &Arc<Agent<()>>,
    input: impl Into<RunInput>,
    options: RunOptions<()>,
    streamed: bool,
) -> Result<RunResult<()>, AgentsError> {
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

fn options(config: RunConfig<()>) -> RunOptions<()> {
    RunOptions::new(()).run_config(config)
}

fn round_trip(state: &RunState) -> RunState {
    RunState::from_json(state.to_json().unwrap()).unwrap()
}

fn user_error(result: Result<RunResult<()>, AgentsError>, needle: &str) {
    match result {
        Err(AgentsError::UserError { message, .. }) => {
            assert!(message.contains(needle), "{message}")
        }
        Err(other) => panic!("expected a user error containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected a user error containing {needle:?}, got a result"),
    }
}

/// Python: `test_handoff_checks_only_destination_once`. Run-level guardrails check the first
/// input only; with the option the destination's own guardrails also check its input, once.
#[tokio::test]
async fn only_the_destination_is_checked_once_after_a_handoff() {
    for streamed in [false, true] {
        for enabled in [false, true] {
            let checked = log();
            let recorder = checked.clone();
            let check = InputGuardrail::new("check", move |_ctx, agent: Arc<Agent<()>>, _input| {
                recorder.lock().unwrap().push(agent.name.clone());
                let name = agent.name.clone();
                async move { Ok(GuardrailFunctionOutput::new(json!(name), false)) }
            });
            let dest_model = Arc::new(FakeModel::new());
            dest_model.add_turn(vec![function_call_with_id("lookup", "{}", "lookup")]);
            dest_model.add_turn(vec![assistant_message("done")]);
            let dest = Arc::new(
                Agent::<()>::new("Dest")
                    .with_input_guardrail(check.clone())
                    .with_tool(tool("lookup", "found", &log(), false))
                    .with_model_instance(dest_model),
            );
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![handoff_call("handoff")]);
            let source = Arc::new(
                Agent::<()>::new("Source")
                    .with_handoff(dest)
                    .with_model_instance(source_model),
            );
            let config = RunConfig::default()
                .with_tracing_disabled(true)
                .with_input_guardrail(check)
                .with_run_handoff_input_guardrails(enabled);
            let result = run(&source, "route", options(config), streamed)
                .await
                .unwrap();
            let expected = if enabled {
                vec!["Source", "Dest"]
            } else {
                vec!["Source"]
            };
            assert_eq!(result.final_output_text().as_deref(), Some("done"));
            assert_eq!(entries(&checked), expected, "{streamed} {enabled}");
            let infos: Vec<Value> = result
                .input_guardrail_results
                .iter()
                .map(|r| r.output.output_info.clone())
                .collect();
            assert_eq!(infos, expected.iter().map(|n| json!(n)).collect::<Vec<_>>());
        }
    }
}

/// Python: `test_guarded_approval_handoff_fails_closed`. A handoff resumed after an approval is
/// checked with the approved tool's output; a trip or an error ends the run before the
/// destination's model or tools run, and the failed run's checkpoint cannot be resumed.
#[tokio::test]
async fn a_guarded_handoff_after_an_approval_fails_closed() {
    for streamed in [false, true] {
        for trip in [true, false] {
            let checked: Seen = Arc::new(Mutex::new(Vec::new()));
            let recorder = checked.clone();
            let check = InputGuardrail::new("check", move |_ctx, _agent, input: Vec<InputItem>| {
                recorder
                    .lock()
                    .unwrap()
                    .push(input.into_iter().map(|item| item.0).collect());
                async move {
                    if trip {
                        Ok(GuardrailFunctionOutput::new(json!("blocked"), true))
                    } else {
                        Err(AgentsError::user("check failed"))
                    }
                }
            });
            let effects = log();
            let dest_model = Arc::new(FakeModel::new());
            dest_model.add_turn(vec![function_call_with_id("send", "{}", "send")]);
            dest_model.add_turn(vec![assistant_message("done")]);
            let dest = Arc::new(
                Agent::<()>::new("Dest")
                    .with_input_guardrail(check)
                    .with_tool(tool("send", "sent", &effects, false))
                    .with_model_instance(dest_model.clone()),
            );
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![
                function_call_with_id("read_ticket", "{}", "read"),
                handoff_call("handoff"),
            ]);
            let source = Arc::new(
                Agent::<()>::new("Source")
                    .with_handoff(dest)
                    .with_tool(tool("read_ticket", "ticket result", &log(), true))
                    .with_model_instance(source_model),
            );
            let paused = run(&source, "route", options(guarded()), streamed)
                .await
                .unwrap();
            assert!(checked.lock().unwrap().is_empty());
            let mut state = paused.to_state();
            let pending = state.get_interruptions()[0].clone();
            state.approve(&pending, false);
            let state = round_trip(&state);

            let checkpoint = RunCheckpoint::new();
            let error = run(
                &source,
                state,
                options(guarded()).checkpoint(&checkpoint),
                streamed,
            )
            .await
            .unwrap_err();
            match (&error, trip) {
                (
                    AgentsError::InputGuardrailTripwireTriggered {
                        guardrail_result, ..
                    },
                    true,
                ) => {
                    assert_eq!(guardrail_result.output.output_info, json!("blocked"))
                }
                (error, false) => assert!(error.to_string().contains("check failed"), "{error}"),
                (other, _) => panic!("unexpected error {other:?}"),
            }
            let checked = checked.lock().unwrap().clone();
            assert_eq!(checked.len(), 1);
            let outputs: Vec<&Value> = checked[0]
                .iter()
                .filter(|item| item["type"] == "function_call_output")
                .map(|item| &item["output"])
                .collect();
            assert_eq!(
                outputs,
                [
                    &json!("ticket result"),
                    &json!(Handoff::<()>::get_transfer_message("Dest"))
                ]
            );

            let failed = round_trip(&checkpoint.take().expect("a checkpoint"));
            user_error(
                run(&source, failed, options(guarded()), streamed).await,
                "cannot be resumed",
            );
            assert!(dest_model.calls().is_empty());
            assert!(entries(&effects).is_empty());
        }
    }
}

/// Python: `test_guard_sees_final_filtered_destination_input`. The guard sees exactly what the
/// destination's first model call sends: after the handoff filter (or nested history) and
/// after the run's model input filter.
#[tokio::test]
async fn the_guard_sees_the_destination_input_after_every_filter() {
    for streamed in [false, true] {
        for nested in [false, true] {
            let seen: Seen = Arc::new(Mutex::new(Vec::new()));
            let filtered = log();
            let dest_model = Arc::new(FakeModel::new());
            dest_model.add_turn(vec![assistant_message("done")]);
            let dest = Arc::new(
                Agent::<()>::new("Dest")
                    .with_input_guardrail(allow(&seen))
                    .with_model_instance(dest_model.clone()),
            );
            let route = if nested {
                Handoff::new(dest).with_nest_handoff_history(true)
            } else {
                Handoff::new(dest).with_input_filter(|data: HandoffInputData| HandoffInputData {
                    input_history: vec![InputItem::user("replacement")],
                    pre_handoff_items: Vec::new(),
                    input_items: Some(Vec::new()),
                    ..data
                })
            };
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![handoff_call("handoff")]);
            let source = Arc::new(
                Agent::<()>::new("Source")
                    .with_handoff(route)
                    .with_model_instance(source_model),
            );
            let added = json!({"type": "message", "role": "assistant", "id": "msg_filtered",
                "status": "completed",
                "content": [{"type": "output_text", "text": "added at dispatch", "annotations": []}]});
            let marker = added.clone();
            let recorder = filtered.clone();
            let config = guarded().with_call_model_input_filter(move |data| {
                recorder.lock().unwrap().push(data.agent.name.clone());
                let mut input = data.model_data.input;
                if data.agent.name == "Dest" {
                    input.push(InputItem(marker.clone()));
                }
                let instructions = data.model_data.instructions;
                async move {
                    Ok(ModelInputData {
                        input,
                        instructions,
                    })
                }
            });
            run(&source, "original", options(config), streamed)
                .await
                .unwrap();
            assert_eq!(entries(&filtered), ["Source", "Dest"]);
            let seen = seen.lock().unwrap().clone();
            let sent: Vec<Value> = dest_model.calls()[0]
                .input
                .iter()
                .map(|item| item.0.clone())
                .collect();
            assert_eq!(seen, std::slice::from_ref(&sent));
            assert_eq!(sent.last(), Some(&added));
            if nested {
                assert!(json!(sent).to_string().contains("original"));
            } else {
                assert_eq!(
                    sent,
                    [json!({"role": "user", "content": "replacement"}), added]
                );
            }
        }
    }
}

/// Python: `test_server_handoff_checks_earlier_tool_result_and_preserves_delta`. In a fresh
/// `auto_previous_response_id` chain the guard sees the whole local history, including a tool
/// result already sent to the server, while the request still carries only the delta.
#[tokio::test]
async fn a_server_managed_handoff_checks_the_whole_local_history() {
    for streamed in [false, true] {
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let dest_model = Arc::new(FakeModel::new());
        dest_model.add_turn(vec![assistant_message("done")]);
        let dest = Arc::new(
            Agent::<()>::new("Dest")
                .with_input_guardrail(allow(&seen))
                .with_model_instance(dest_model.clone()),
        );
        let source_model = Arc::new(FakeModel::new());
        source_model.add_turn(vec![function_call_with_id("read_ticket", "{}", "read")]);
        source_model.add_turn(vec![handoff_call("handoff")]);
        let source = Arc::new(
            Agent::<()>::new("Source")
                .with_handoff(dest)
                .with_tool(tool("read_ticket", "earlier result", &log(), false))
                .with_model_instance(source_model.clone()),
        );
        run(
            &source,
            "route",
            options(guarded()).auto_previous_response_id(true),
            streamed,
        )
        .await
        .unwrap();
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0][0], json!({"role": "user", "content": "route"}));
        let kinds: Vec<&Value> = seen[0][1..].iter().map(|item| &item["type"]).collect();
        assert_eq!(
            kinds,
            [
                "function_call",
                "function_call_output",
                "function_call",
                "function_call_output"
            ]
        );
        assert_eq!(seen[0][2]["output"], "earlier result");
        let source_calls = source_model.calls();
        assert_eq!(source_calls[0].previous_response_id, None);
        assert!(source_calls[1].previous_response_id.is_some());
        assert!(dest_model.calls()[0].previous_response_id.is_some());
        let input = |items: &[InputItem]| items.iter().map(|i| i.0.clone()).collect::<Vec<_>>();
        assert_eq!(input(&source_calls[1].input), [seen[0][2].clone()]);
        assert_eq!(
            input(&dest_model.calls()[0].input),
            [seen[0].last().unwrap().clone()]
        );
    }
}

/// Python: `test_server_filter_rejected_before_work_including_resume`. A model input filter
/// cannot be combined with the option and server-managed history, on a new run or a resume.
#[tokio::test]
async fn a_model_input_filter_with_server_history_is_refused_before_any_work() {
    for streamed in [false, true] {
        let calls = log();
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_with_id("lookup", "{}", "lookup")]);
        let agent = Arc::new(
            Agent::<()>::new("Source")
                .with_tool(tool("lookup", "result", &calls, true))
                .with_model_instance(model.clone()),
        );
        let with_filter = |config: RunConfig<()>| {
            let recorder = calls.clone();
            config.with_call_model_input_filter(move |data| {
                recorder.lock().unwrap().push(data.agent.name.clone());
                async move { Ok(data.model_data) }
            })
        };
        user_error(
            run(
                &agent,
                "route",
                options(with_filter(guarded())).conversation_id("conv"),
                streamed,
            )
            .await,
            "call_model_input_filter",
        );
        assert!(model.calls().is_empty());
        assert!(entries(&calls).is_empty());

        let paused = run(
            &agent,
            "route",
            options(with_filter(
                RunConfig::default().with_tracing_disabled(true),
            ))
            .conversation_id("conv"),
            streamed,
        )
        .await
        .unwrap();
        assert_eq!(entries(&calls), ["Source"]);
        let mut state = paused.to_state();
        let pending = state.get_interruptions()[0].clone();
        state.approve(&pending, false);
        user_error(
            run(&agent, state, options(with_filter(guarded())), streamed).await,
            "call_model_input_filter",
        );
        assert_eq!(entries(&calls), ["Source"]);
    }
}

/// The source of a guarded handoff that needs an approval first, and the destination's model.
fn approval_then_handoff(seen: &Seen, effects: &Log) -> (Arc<Agent<()>>, Arc<FakeModel>) {
    let dest_model = Arc::new(FakeModel::new());
    dest_model.add_turn(vec![function_call_with_id("deliver", "{}", "deliver")]);
    dest_model.add_turn(vec![assistant_message("done")]);
    let dest = Arc::new(
        Agent::<()>::new("Dest")
            .with_input_guardrail(allow(seen))
            .with_tool(tool("deliver", "done", effects, false))
            .with_model_instance(dest_model.clone()),
    );
    let source_model = Arc::new(FakeModel::new());
    source_model.add_turn(vec![
        function_call_with_id("approve_route", "{}", "approve"),
        handoff_call("handoff"),
    ]);
    let source = Arc::new(
        Agent::<()>::new("Source")
            .with_handoff(dest)
            .with_tool(tool("approve_route", "approved", &log(), true))
            .with_model_instance(source_model),
    );
    (source, dest_model)
}

#[derive(Clone, Copy, Debug)]
enum Server {
    Previous,
    Conversation,
    AutoFromPrevious,
    Auto,
    Local,
}

impl Server {
    fn apply(self, options: RunOptions<()>) -> RunOptions<()> {
        match self {
            Server::Previous => options.previous_response_id("inherited"),
            Server::Conversation => options.conversation_id("conv"),
            Server::AutoFromPrevious => options
                .auto_previous_response_id(true)
                .previous_response_id("inherited"),
            Server::Auto => options.auto_previous_response_id(true),
            Server::Local => options,
        }
    }
}

/// Python: `test_guarded_transfer_refuses_unknown_history_after_approval`. A resumed server
/// chain cannot show where it began, so its guarded handoff is refused; so is a local run
/// resumed into a server continuation. The refused run cannot be resumed either.
#[tokio::test]
async fn a_guarded_transfer_refuses_unknown_history_after_an_approval() {
    for streamed in [false, true] {
        for server in [
            Server::Previous,
            Server::Conversation,
            Server::AutoFromPrevious,
            Server::Auto,
            Server::Local,
        ] {
            let seen: Seen = Arc::new(Mutex::new(Vec::new()));
            let effects = log();
            let (source, dest_model) = approval_then_handoff(&seen, &effects);
            let paused = run(&source, "route", server.apply(options(guarded())), streamed)
                .await
                .unwrap();
            let mut state = paused.to_state();
            let pending = state.get_interruptions()[0].clone();
            state.approve(&pending, false);
            let restored = round_trip(&state);
            // A local run is given a server continuation only when it resumes.
            let resume = |options: RunOptions<()>| match server {
                Server::Local => options.previous_response_id("inherited"),
                _ => options,
            };
            let checkpoint = RunCheckpoint::new();
            user_error(
                run(
                    &source,
                    restored.clone(),
                    resume(options(guarded()).checkpoint(&checkpoint)),
                    streamed,
                )
                .await,
                "full input history",
            );
            let failed = round_trip(&checkpoint.take().expect("a checkpoint"));
            user_error(
                run(&source, failed, options(guarded()), streamed).await,
                "cannot be resumed",
            );
            assert!(dest_model.calls().is_empty(), "{server:?}");
            assert!(seen.lock().unwrap().is_empty(), "{server:?}");
            assert!(entries(&effects).is_empty(), "{server:?}");
        }
    }
}

/// A resumed tracker counts its initial input as sent, as Python's `hydrate_from_state` does,
/// even when the saved run failed before its first request: the run cannot show where that
/// chain began, so a guarded handoff after the resume is refused.
#[tokio::test]
async fn a_chain_resumed_before_its_first_response_is_not_fresh() {
    for streamed in [false, true] {
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let dest_model = Arc::new(FakeModel::new());
        dest_model.add_turn(vec![assistant_message("done")]);
        let dest = Arc::new(
            Agent::<()>::new("Dest")
                .with_input_guardrail(allow(&seen))
                .with_model_instance(dest_model.clone()),
        );
        let source_model = Arc::new(FakeModel::new());
        source_model.add_error("unavailable");
        source_model.add_turn(vec![handoff_call("handoff")]);
        let source = Arc::new(
            Agent::<()>::new("Source")
                .with_handoff(dest)
                .with_model_instance(source_model),
        );
        let auto = || options(guarded()).auto_previous_response_id(true);
        let checkpoint = RunCheckpoint::new();
        let failed = run(&source, "route", auto().checkpoint(&checkpoint), streamed).await;
        assert!(failed.is_err());
        let saved = round_trip(&checkpoint.take().expect("a checkpoint"));
        user_error(
            run(&source, saved, auto(), streamed).await,
            "full input history",
        );
        assert!(dest_model.calls().is_empty());
        assert!(seen.lock().unwrap().is_empty());
    }
}

/// Python: `test_inherited_history_refused_at_guarded_handoff_only`. An unguarded agent may
/// continue an inherited server chain; the guarded destination may not.
#[tokio::test]
async fn inherited_history_is_refused_only_at_a_guarded_handoff() {
    for streamed in [false, true] {
        for server in [
            Server::Conversation,
            Server::Previous,
            Server::AutoFromPrevious,
        ] {
            let seen: Seen = Arc::new(Mutex::new(Vec::new()));
            let dest_model = Arc::new(FakeModel::new());
            dest_model.add_turn(vec![assistant_message("done")]);
            let dest = Arc::new(
                Agent::<()>::new("Dest")
                    .with_input_guardrail(allow(&seen))
                    .with_model_instance(dest_model.clone()),
            );
            let middle_model = Arc::new(FakeModel::new());
            middle_model.add_turn(vec![handoff_call("second")]);
            let middle = Arc::new(
                Agent::<()>::new("Middle")
                    .with_handoff(dest.clone())
                    .with_model_instance(middle_model.clone()),
            );
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![function_call_with_id(
                "transfer_to_middle",
                "{}",
                "first",
            )]);
            let source = Arc::new(
                Agent::<()>::new("Source")
                    .with_handoff(middle)
                    .with_model_instance(source_model),
            );
            user_error(
                run(&source, "route", server.apply(options(guarded())), streamed).await,
                "full input history",
            );
            assert_eq!(middle_model.calls().len(), 1, "{server:?}");
            assert!(dest_model.calls().is_empty(), "{server:?}");

            let direct_model = Arc::new(FakeModel::new());
            direct_model.add_turn(vec![handoff_call("handoff")]);
            dest_model.add_turn(vec![assistant_message("done")]);
            let direct = Arc::new(
                Agent::<()>::new("Source")
                    .with_handoff(dest)
                    .with_model_instance(direct_model),
            );
            let result = run(
                &direct,
                "route",
                server.apply(RunOptions::new(())),
                streamed,
            )
            .await
            .unwrap();
            assert_eq!(result.final_output_text().as_deref(), Some("done"));
        }
    }
}

/// Python: `test_request_override_cannot_attach_unchecked_history`. A request override that
/// names a conversation or replaces the input hides history from the guard: on the
/// destination's own request, or anywhere earlier in a server chain.
#[tokio::test]
async fn a_request_override_cannot_attach_unchecked_history() {
    let body = |value: Value| -> Map<String, Value> { value.as_object().unwrap().clone() };
    let cases = [
        (
            false,
            ModelSettings {
                extra_args: Some(body(json!({"previous_response_id": "prior"}))),
                ..Default::default()
            },
        ),
        (
            false,
            ModelSettings {
                extra_body: Some(body(json!({"conversation": {"id": "conv"}}))),
                ..Default::default()
            },
        ),
        (
            false,
            ModelSettings {
                extra_args: Some(body(
                    json!({"extra_body": {"previous_response_id": "prior"}}),
                )),
                ..Default::default()
            },
        ),
        (
            false,
            ModelSettings {
                extra_body: Some(body(json!({"input": "replacement"}))),
                ..Default::default()
            },
        ),
        (
            false,
            ModelSettings {
                extra_body: Some(body(
                    json!({"messages": [{"role": "user", "content": "replacement"}]}),
                )),
                ..Default::default()
            },
        ),
        (
            true,
            ModelSettings {
                extra_body: Some(body(json!({"previous_response_id": "prior"}))),
                ..Default::default()
            },
        ),
        (
            true,
            ModelSettings {
                extra_args: Some(body(json!({"extra_body": {"conversation": "conv"}}))),
                ..Default::default()
            },
        ),
    ];
    for streamed in [false, true] {
        for (on_source, settings) in &cases {
            let seen: Seen = Arc::new(Mutex::new(Vec::new()));
            let dest_model = Arc::new(FakeModel::new());
            dest_model.add_turn(vec![assistant_message("done")]);
            let dest = Arc::new(
                Agent::<()>::new("Dest")
                    .with_input_guardrail(allow(&seen))
                    .with_model_instance(dest_model.clone()),
            );
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![handoff_call("handoff")]);
            let mut source = Agent::<()>::new("Source")
                .with_handoff(dest)
                .with_model_instance(source_model);
            let mut config = guarded();
            if *on_source {
                source = source.with_model_settings(settings.clone());
            } else {
                config.model_settings = Some(settings.clone());
            }
            user_error(
                run(
                    &Arc::new(source),
                    "route",
                    options(config).auto_previous_response_id(*on_source),
                    streamed,
                )
                .await,
                "full input history",
            );
            assert!(dest_model.calls().is_empty(), "{settings:?}");
        }
    }
}

/// Python: `test_guard_checks_only_materialized_history`. A server item reference (typed, or an
/// untyped `{id}`) and a deduplication that dropped a different version of an item leave the
/// guard blind; an identical duplicate, or a filter that drops the reference, do not.
#[tokio::test]
async fn the_guard_checks_only_history_the_run_holds() {
    for streamed in [false, true] {
        for variant in ["insert", "remove", "chain", "conflict", "identical"] {
            let seen: Seen = Arc::new(Mutex::new(Vec::new()));
            let dest_model = Arc::new(FakeModel::new());
            dest_model.add_turn(vec![assistant_message("done")]);
            let dest = Arc::new(
                Agent::<()>::new("Dest")
                    .with_input_guardrail(allow(&seen))
                    .with_model_instance(dest_model.clone()),
            );
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![handoff_call("handoff")]);
            let source = Arc::new(
                Agent::<()>::new("Source")
                    .with_handoff(dest)
                    .with_model_instance(source_model),
            );
            let local = matches!(variant, "insert" | "remove");
            let mut config = guarded();
            config.model_settings = Some(ModelSettings {
                extra_body: Some(
                    json!({"metadata": {"safe": "true"}})
                        .as_object()
                        .unwrap()
                        .clone(),
                ),
                ..Default::default()
            });
            if local {
                config = config.with_call_model_input_filter(move |data| {
                    let mut model_data = data.model_data;
                    if data.agent.name == "Dest" {
                        model_data.input = vec![InputItem(if variant == "insert" {
                            json!({"id": "server-item"})
                        } else {
                            json!({"role": "user", "content": "local"})
                        })];
                    }
                    async move { Ok(model_data) }
                });
            }
            let items: Vec<InputItem> = if matches!(variant, "conflict" | "identical") {
                vec![
                    InputItem(
                        json!({"type": "function_call", "call_id": "old", "name": "read",
                        "arguments": "{}"}),
                    ),
                    InputItem(json!({"type": "function_call_output", "call_id": "old",
                        "output": if variant == "conflict" { "stale" } else { "latest" }})),
                    InputItem(json!({"type": "function_call_output", "call_id": "old",
                        "output": "latest"})),
                ]
            } else {
                vec![InputItem(
                    json!({"type": "item_reference", "id": "server-item"}),
                )]
            };
            let result = run(
                &source,
                items,
                options(config).auto_previous_response_id(!local),
                streamed,
            )
            .await;
            if matches!(variant, "remove" | "identical") {
                let result = result.unwrap();
                assert_eq!(result.final_output_text().as_deref(), Some("done"));
                let seen = seen.lock().unwrap().clone();
                assert_eq!(seen.len(), 1, "{variant}");
                if variant == "remove" {
                    let sent: Vec<Value> = dest_model.calls()[0]
                        .input
                        .iter()
                        .map(|i| i.0.clone())
                        .collect();
                    assert_eq!(seen[0], sent);
                    assert_eq!(sent, [json!({"role": "user", "content": "local"})]);
                }
            } else {
                user_error(result, "full input history");
                assert!(dest_model.calls().is_empty(), "{variant}");
                assert!(seen.lock().unwrap().is_empty(), "{variant}");
            }
        }
    }
}

/// Python: `test_stream_distinguishes_cancelled_guard_from_caller_cancellation` (caller case)
/// and `test_stream_checkpoint_during_check_cannot_bypass_it`. A stream cancelled while the
/// destination's check runs leaves a checkpoint that cannot be resumed.
#[tokio::test]
async fn a_checkpoint_taken_during_the_check_cannot_be_resumed() {
    let entered = Arc::new(tokio::sync::Notify::new());
    let signal = entered.clone();
    let check = InputGuardrail::new("check", move |_ctx, _agent, _input| {
        let signal = signal.clone();
        async move {
            signal.notify_one();
            std::future::pending::<()>().await;
            Ok(GuardrailFunctionOutput::new(Value::Null, false))
        }
    });
    let dest_model = Arc::new(FakeModel::new());
    dest_model.add_turn(vec![assistant_message("done")]);
    let dest = Arc::new(
        Agent::<()>::new("Dest")
            .with_input_guardrail(check)
            .with_model_instance(dest_model.clone()),
    );
    let source_model = Arc::new(FakeModel::new());
    source_model.add_turn(vec![handoff_call("handoff")]);
    let source = Arc::new(
        Agent::<()>::new("Source")
            .with_handoff(dest)
            .with_model_instance(source_model),
    );
    let mut stream = Runner::run_streamed_with_options(source.clone(), "route", options(guarded()));
    let cancel = stream.cancel_handle();
    let waiter = tokio::spawn(async move {
        let entered = tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified());
        let reached = entered.await.is_ok();
        cancel.cancel(openai_agents_sdk::result::CancelMode::Immediate);
        reached
    });
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while events.next().await.is_some() {}
    }
    assert!(waiter.await.unwrap(), "the destination's check never ran");
    assert!(dest_model.calls().is_empty());
    let state = round_trip(&stream.to_state().expect("a checkpoint"));
    user_error(
        run(&source, state, options(guarded()), false).await,
        "cannot be resumed",
    );
}

/// Python: `test_no_handoff_keeps_normal_server_request`. Without a handoff the option changes
/// nothing: a server request is still deduplicated.
#[tokio::test]
async fn a_run_without_a_handoff_keeps_its_server_request() {
    for streamed in [false, true] {
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![assistant_message("done")]);
        let source = Arc::new(Agent::<()>::new("Source").with_model_instance(model.clone()));
        let items = vec![
            InputItem(
                json!({"type": "function_call", "call_id": "old", "name": "read",
                "arguments": "{}"}),
            ),
            InputItem(json!({"type": "function_call_output", "call_id": "old", "output": "stale"})),
            InputItem(
                json!({"type": "function_call_output", "call_id": "old", "output": "latest"}),
            ),
        ];
        let result = run(
            &source,
            items,
            options(guarded()).conversation_id("conv"),
            streamed,
        )
        .await
        .unwrap();
        assert_eq!(result.final_output_text().as_deref(), Some("done"));
        let outputs: Vec<Value> = model.calls()[0]
            .input
            .iter()
            .filter(|item| item.0["type"] == "function_call_output")
            .map(|item| item.0["output"].clone())
            .collect();
        assert_eq!(outputs, [json!("latest")]);
    }
}

/// Python: `test_approval_resume_requires_original_opt_in`. A protected state resumes only
/// with the option; without it nothing runs and the same state can be retried.
#[tokio::test]
async fn an_approval_resume_requires_the_original_option() {
    for streamed in [false, true] {
        for restored in [false, true] {
            let events = log();
            let recorder = events.clone();
            let check = InputGuardrail::new("check", move |_ctx, _agent, _input| {
                recorder.lock().unwrap().push("guard".into());
                async { Ok(GuardrailFunctionOutput::new(Value::Null, false)) }
            });
            let dest_model = Arc::new(FakeModel::new());
            dest_model.add_turn(vec![assistant_message("done")]);
            let dest = Arc::new(
                Agent::<()>::new("Dest")
                    .with_input_guardrail(check)
                    .with_model_instance(dest_model.clone()),
            );
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![
                function_call_with_id("confirm", "{}", "confirm"),
                handoff_call("handoff"),
            ]);
            let source = Arc::new(
                Agent::<()>::new("Source")
                    .with_handoff(dest)
                    .with_tool(tool("confirm", "approved", &events, true))
                    .with_model_instance(source_model),
            );
            let paused = run(&source, "route", options(guarded()), streamed)
                .await
                .unwrap();
            let mut state = paused.to_state();
            let pending = state.get_interruptions()[0].clone();
            state.approve(&pending, false);
            if restored {
                state = round_trip(&state);
            }
            let snapshot = state.to_json().unwrap();
            assert_eq!(snapshot["requires_handoff_input_guardrails"], true);
            for config in [None, Some(RunConfig::default().with_tracing_disabled(true))] {
                let options = match config {
                    Some(config) => options(config),
                    None => RunOptions::new(()),
                };
                user_error(
                    run(&source, state.clone(), options, streamed).await,
                    "run_handoff_input_guardrails",
                );
                assert!(entries(&events).is_empty());
                assert!(dest_model.calls().is_empty());
                assert_eq!(state.to_json().unwrap(), snapshot);
            }
            let result = run(&source, state, options(guarded()), streamed)
                .await
                .unwrap();
            assert_eq!(result.final_output_text().as_deref(), Some("done"));
            assert_eq!(entries(&events), ["confirm", "guard"]);
            assert_eq!(dest_model.calls().len(), 1);
        }
    }
}

/// Python: `test_enabling_on_legacy_resume_protects_next_pause`. Resuming an unprotected state
/// with the option protects the run from then on.
#[tokio::test]
async fn enabling_the_option_on_a_resume_protects_the_next_pause() {
    for streamed in [false, true] {
        let calls = log();
        let recorder = calls.clone();
        let confirm = FunctionTool::new("confirm", "Confirm.", move |_ctx, args: Value| {
            recorder
                .lock()
                .unwrap()
                .push(args["value"].as_str().unwrap_or_default().to_string());
            async move { Ok(args["value"].as_str().unwrap_or_default().to_string()) }
        })
        .with_needs_approval(true);
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_with_id(
            "confirm",
            r#"{"value":"one"}"#,
            "first",
        )]);
        model.add_turn(vec![function_call_with_id(
            "confirm",
            r#"{"value":"two"}"#,
            "second",
        )]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = Arc::new(
            Agent::<()>::new("Source")
                .with_tool(confirm)
                .with_model_instance(model),
        );
        let paused = run(
            &agent,
            "route",
            options(RunConfig::default().with_tracing_disabled(true)),
            streamed,
        )
        .await
        .unwrap();
        let mut state = paused.to_state();
        let pending = state.get_interruptions()[0].clone();
        state.approve(&pending, false);
        let mut payload = state.to_json().unwrap();
        assert!(payload.get("requires_handoff_input_guardrails").is_none());
        payload["$schemaVersion"] = json!("1.22");
        let state = RunState::from_json(payload).unwrap();
        let again = run(&agent, state, options(guarded()), streamed)
            .await
            .unwrap();
        let mut state = again.to_state();
        let pending = state.get_interruptions()[0].clone();
        state.approve(&pending, false);
        let state = round_trip(&state);
        user_error(
            run(&agent, state.clone(), RunOptions::new(()), streamed).await,
            "run_handoff_input_guardrails",
        );
        assert_eq!(entries(&calls), ["one"]);
        let result = run(&agent, state, options(guarded()), streamed)
            .await
            .unwrap();
        assert_eq!(result.final_output_text().as_deref(), Some("done"));
        assert_eq!(entries(&calls), ["one", "two"]);
    }
}

/// Python: `test_protected_marker_requires_its_schema_before_restore`. The marker is exactly
/// `true` on schema 1.25 or later, also in a nested agent-tool checkpoint.
#[tokio::test]
async fn the_protection_marker_requires_its_schema() {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![assistant_message("done")]);
    let agent = Arc::new(Agent::<()>::new("Source").with_model_instance(model));
    let result = run(&agent, "route", options(guarded()), false)
        .await
        .unwrap();
    let payload = result.to_state().to_json().unwrap();
    assert_eq!(payload["$schemaVersion"], CURRENT_SCHEMA_VERSION);
    assert_eq!(payload["requires_handoff_input_guardrails"], true);
    assert!(
        RunState::from_json(payload.clone())
            .unwrap()
            .requires_handoff_input_guardrails
    );
    for (key, value) in [
        ("$schemaVersion", json!("1.22")),
        ("requires_handoff_input_guardrails", json!(1)),
        ("requires_handoff_input_guardrails", json!(false)),
    ] {
        let mut changed = payload.clone();
        changed[key] = value;
        let error = RunState::from_json(changed).unwrap_err();
        assert!(
            error.to_string().contains("handoff input guardrail marker"),
            "{error}"
        );
    }
    let mut child = payload.clone();
    child["$schemaVersion"] = json!("1.22");
    let mut parent = payload.clone();
    parent
        .as_object_mut()
        .unwrap()
        .remove("requires_handoff_input_guardrails");
    parent["rust"]["nested_agent_tool_states"] = json!({"route": child});
    let error = RunState::from_json(parent).unwrap_err();
    assert!(
        error.to_string().contains("handoff input guardrail marker"),
        "{error}"
    );
    for version in ["1.23", "1.24"] {
        let mut changed = payload.clone();
        changed["$schemaVersion"] = json!(version);
        assert!(RunState::from_json(changed).is_err(), "{version}");
    }
}

/// Python: `test_guarded_chain_refuses_rewritten_initial_context`. A destination capability that
/// rewrites the run's initial context cannot remove the original from the server chain, so the
/// guard could not see everything the server holds.
#[cfg(feature = "sandbox")]
mod sandbox {
    use super::*;
    use async_trait::async_trait;
    use openai_agents_sdk::sandbox::capabilities::Capability;
    use openai_agents_sdk::sandbox::sandboxes::unix_local::UnixLocalSandboxClient;
    use openai_agents_sdk::sandbox::{SandboxAgent, SandboxRunConfig, SandboxRunner};

    /// Drops every context item that mentions `earlier`.
    #[derive(Debug)]
    struct DropEarlier;

    #[async_trait]
    impl<C: Send + Sync + 'static> Capability<C> for DropEarlier {
        fn capability_type(&self) -> &str {
            "drop-earlier"
        }

        fn process_context(&self, context: Vec<InputItem>) -> Vec<InputItem> {
            context
                .into_iter()
                .filter(|item| !item.0.to_string().contains("earlier"))
                .collect()
        }
    }

    #[tokio::test]
    async fn a_guarded_chain_refuses_a_rewritten_initial_context() {
        for streamed in [false, true] {
            let seen: Seen = Arc::new(Mutex::new(Vec::new()));
            let worker_model = Arc::new(FakeModel::new());
            worker_model.add_turn(vec![assistant_message("done")]);
            let guard = allow(&seen);
            let worker = SandboxAgent::<()>::new("worker")
                .with_model_instance(worker_model.clone())
                .with_capability(Arc::new(DropEarlier))
                .map_agent(|agent| agent.with_input_guardrail(guard));
            let source_model = Arc::new(FakeModel::new());
            source_model.add_turn(vec![function_call_with_id(
                "transfer_to_worker",
                "{}",
                "handoff",
            )]);
            let triage = SandboxAgent::<()>::new("triage")
                .with_model_instance(source_model.clone())
                .with_sandbox_handoff(worker);
            let config = SandboxRunConfig::with_client(Arc::new(UnixLocalSandboxClient::new()));
            let items = vec![InputItem::user("earlier"), InputItem::user("route")];
            let options = options(guarded()).auto_previous_response_id(true);
            let result = if streamed {
                let mut run =
                    SandboxRunner::run_streamed_with_options(&triage, items, &config, options)
                        .await
                        .expect("the stream starts");
                let mut error = None;
                {
                    let mut events = std::pin::pin!(run.streaming.stream_events());
                    while let Some(event) = events.next().await {
                        if let Err(e) = event {
                            error = Some(e);
                        }
                    }
                }
                match error {
                    Some(e) => Err(e),
                    None => Ok(run.streaming.into_result().expect("finished")),
                }
            } else {
                SandboxRunner::run_with_options(&triage, items, &config, options).await
            };
            user_error(result, "full input history");
            assert!(
                json!(values(&source_model.calls()[0].input))
                    .to_string()
                    .contains("earlier")
            );
            assert!(seen.lock().unwrap().is_empty());
            assert!(worker_model.calls().is_empty());
        }
    }

    fn values(items: &[InputItem]) -> Vec<Value> {
        items.iter().map(|item| item.0.clone()).collect()
    }
}
