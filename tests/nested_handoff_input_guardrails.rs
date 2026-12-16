//! `RunConfig::run_handoff_input_guardrails` across agent tools: a nested run that resumes a
//! protected checkpoint needs the option in the configuration it runs with. The check happens
//! before any approved call of the batch runs, and its error reaches the application through
//! every agent tool instead of becoming a tool output.

use std::sync::{Arc, Mutex};

use openai_agents_sdk::agent::AgentAsToolOptions;
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::run_config::RunConfig;
use openai_agents_sdk::run_state::CURRENT_SCHEMA_VERSION;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{
    Agent, AgentsError, GuardrailFunctionOutput, InputGuardrail, RunState, Runner,
};
use serde_json::{Value, json};

type Log = Arc<Mutex<Vec<String>>>;

fn entries(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

fn count(log: &Log, name: &str) -> usize {
    entries(log).iter().filter(|e| *e == name).count()
}

fn tool(name: &str, events: &Log) -> FunctionTool<()> {
    let events = events.clone();
    let label = name.to_string();
    FunctionTool::new(name, "A tool.", move |_ctx, _args: Value| {
        events.lock().unwrap().push(label.clone());
        async { Ok("ok".to_string()) }
    })
    .with_needs_approval(true)
}

fn config(guarded: bool) -> RunConfig<()> {
    RunConfig::default()
        .with_tracing_disabled(true)
        .with_run_handoff_input_guardrails(guarded)
}

fn expect_config_error(result: Result<impl Sized, AgentsError>) {
    match result {
        Err(AgentsError::UserError { message, .. }) => {
            assert!(
                message.contains("run_handoff_input_guardrails"),
                "{message}"
            )
        }
        Err(other) => panic!("expected the configuration error, got {other:?}"),
        Ok(_) => panic!("expected the configuration error, got a result"),
    }
}

/// Python: `test_nested_resume_checks_current_child_config_before_effects`. A protected nested
/// checkpoint resumed through an agent tool whose configuration lacks the option fails before
/// the approved sibling or the nested tool runs, and the same state then resumes with the
/// option. A saved nested marker must also carry its schema.
#[tokio::test]
async fn a_nested_resume_checks_the_child_configuration_before_any_tool_runs() {
    for round_trip in [false, true] {
        let calls: Log = Arc::new(Mutex::new(Vec::new()));
        let recorder = calls.clone();
        let check = InputGuardrail::new("check", move |_ctx, _agent, _input| {
            recorder.lock().unwrap().push("guard".into());
            async { Ok(GuardrailFunctionOutput::new(Value::Null, false)) }
        });
        let dest_model = Arc::new(FakeModel::new());
        dest_model.add_turn(vec![assistant_message("inner done")]);
        let dest = Arc::new(
            Agent::<()>::new("Dest")
                .with_input_guardrail(check)
                .with_model_instance(dest_model.clone()),
        );
        let inner_model = Arc::new(FakeModel::new());
        inner_model.add_turn(vec![
            function_call_with_id("read_ticket", "{}", "read"),
            function_call_with_id("transfer_to_dest", "{}", "handoff"),
        ]);
        let inner = Agent::<()>::new("Inner")
            .with_tool(tool("read_ticket", &calls))
            .with_handoff(dest)
            .with_model_instance(inner_model.clone());
        let format_log = calls.clone();
        let nested_tool = |run_config: Option<RunConfig<()>>| {
            let format_log = format_log.clone();
            let mut options = AgentAsToolOptions::new()
                .tool_name("route")
                .tool_description("Route a ticket.")
                .failure_error_function(move |_ctx, _error| {
                    format_log.lock().unwrap().push("format".into());
                    "error".to_string()
                });
            options.run_config = run_config;
            inner.as_tool_with(options)
        };
        let outer_model = Arc::new(FakeModel::new());
        outer_model.add_turn(vec![
            function_call_with_id("log_request", "{}", "log"),
            function_call_with_id("route", r#"{"input":"route"}"#, "route"),
        ]);
        outer_model.add_turn(vec![assistant_message("outer done")]);
        let outer = |nested: FunctionTool<()>| {
            Arc::new(
                Agent::<()>::new("Outer")
                    .with_tool(tool("log_request", &calls))
                    .with_tool(nested)
                    .with_model_instance(outer_model.clone()),
            )
        };
        let outer_config = config(!round_trip);
        let paused = Runner::run_with_options(
            outer(nested_tool(Some(config(true)))),
            "start",
            RunOptions::new(()).run_config(outer_config.clone()),
        )
        .await
        .unwrap();
        let mut state = paused.to_state();
        // The failing resume's agent tool lacks the option; the passing one has it.
        let (failing, passing) = if round_trip {
            let saved = state.to_json().unwrap();
            let child = &saved["rust"]["nested_agent_tool_states"]["route"];
            assert_eq!(child["requires_handoff_input_guardrails"], true);
            let mut mislabeled = saved.clone();
            mislabeled["rust"]["nested_agent_tool_states"]["route"]["$schemaVersion"] =
                json!("1.22");
            let error = RunState::from_json(mislabeled).unwrap_err();
            assert!(
                error.to_string().contains("handoff input guardrail marker"),
                "{error}"
            );
            state = RunState::from_json(saved).unwrap();
            // Without its own configuration the agent tool uses the caller's, which lacks it.
            (nested_tool(None), nested_tool(Some(config(true))))
        } else {
            (nested_tool(Some(config(false))), nested_tool(None))
        };
        for pending in state.get_interruptions() {
            state.approve(&pending, false);
        }
        expect_config_error(
            Runner::run_with_options(
                outer(failing),
                state.clone(),
                RunOptions::new(()).run_config(outer_config.clone()),
            )
            .await,
        );
        assert!(entries(&calls).is_empty(), "{:?}", entries(&calls));
        assert_eq!(outer_model.calls().len(), 1);
        assert_eq!(inner_model.calls().len(), 1);
        assert!(dest_model.calls().is_empty());

        let resumed = Runner::run_with_options(
            outer(passing),
            state,
            RunOptions::new(()).run_config(outer_config),
        )
        .await
        .unwrap();
        assert_eq!(resumed.final_output_text().as_deref(), Some("outer done"));
        assert_eq!(count(&calls, "log_request"), 1);
        assert_eq!(count(&calls, "read_ticket"), 1);
        assert_eq!(count(&calls, "guard"), 1);
        assert_eq!(count(&calls, "format"), 0);
        assert_eq!(dest_model.calls().len(), 1);
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Protected {
    Nothing,
    Outer,
    Leaf,
}

/// Python: `test_nested_config_error_reaches_caller_across_agent_tools`. The configuration
/// error of a protected leaf two agent tools down reaches the application, past the middle
/// tool's failure handler; only the protected run's checkpoint carries the marker.
#[tokio::test]
async fn the_configuration_error_reaches_the_caller_across_agent_tools() {
    for (protected, round_trip) in [
        (Protected::Leaf, false),
        (Protected::Nothing, true),
        (Protected::Outer, true),
        (Protected::Leaf, true),
    ] {
        let events: Log = Arc::new(Mutex::new(Vec::new()));
        let two_turns = |name: &str| {
            let model = Arc::new(FakeModel::new());
            model.add_turn(vec![function_call_with_id(name, r#"{"input":"go"}"#, name)]);
            model.add_turn(vec![assistant_message("done")]);
            model
        };
        let leaf_model = Arc::new(FakeModel::new());
        leaf_model.add_turn(vec![function_call_with_id("read", "{}", "read")]);
        leaf_model.add_turn(vec![assistant_message("done")]);
        let leaf = Agent::<()>::new("Leaf")
            .with_tool(tool("read", &events))
            .with_model_instance(leaf_model);
        let leaf_tool = |run_config: Option<RunConfig<()>>| {
            let mut options = AgentAsToolOptions::new()
                .tool_name("leaf")
                .tool_description("Read");
            options.run_config = run_config;
            leaf.as_tool_with(options)
        };
        let middle_model = two_turns("leaf");
        let outer_model = two_turns("middle");
        let format_log = events.clone();
        let outer = |leaf_tool: FunctionTool<()>| {
            let format_log = format_log.clone();
            let middle = Agent::<()>::new("Middle")
                .with_tool(leaf_tool)
                .with_model_instance(middle_model.clone());
            Arc::new(
                Agent::<()>::new("Outer")
                    .with_tool(
                        middle.as_tool_with(
                            AgentAsToolOptions::new()
                                .tool_name("middle")
                                .tool_description("Delegate")
                                .run_config(RunConfig::default())
                                .failure_error_function(move |_ctx, _error| {
                                    format_log.lock().unwrap().push("format".into());
                                    "error".to_string()
                                }),
                        ),
                    )
                    .with_model_instance(outer_model.clone()),
            )
        };
        let outer_options = || {
            let options = RunOptions::new(());
            match protected {
                Protected::Outer => options.run_config(config(true)),
                _ => options,
            }
        };
        let protected_leaf = || Some(config(protected == Protected::Leaf));
        let paused =
            Runner::run_with_options(outer(leaf_tool(protected_leaf())), "go", outer_options())
                .await
                .unwrap();
        let mut state = paused.to_state();
        if round_trip {
            let saved = state.to_json().unwrap();
            let middle = &saved["rust"]["nested_agent_tool_states"]["middle"];
            let leaf = &middle["rust"]["nested_agent_tool_states"]["leaf"];
            for (name, node) in [
                (Protected::Outer, &saved),
                (Protected::Nothing, middle),
                (Protected::Leaf, leaf),
            ] {
                assert_eq!(node["$schemaVersion"], CURRENT_SCHEMA_VERSION);
                let marked = node.get("requires_handoff_input_guardrails").is_some();
                assert_eq!(marked, name == protected && name != Protected::Nothing);
            }
            state = RunState::from_json(saved).unwrap();
        }
        let pending = state.get_interruptions()[0].clone();
        state.approve(&pending, false);
        if protected != Protected::Nothing {
            // The leaf tool now runs with the middle run's configuration, which lacks it.
            let unprotected_leaf = if protected == Protected::Leaf {
                leaf_tool(None)
            } else {
                leaf_tool(protected_leaf())
            };
            expect_config_error(
                Runner::run_with_options(
                    outer(unprotected_leaf),
                    state.clone(),
                    RunOptions::new(()),
                )
                .await,
            );
            assert!(entries(&events).is_empty(), "{:?}", entries(&events));
        }
        let resumed =
            Runner::run_with_options(outer(leaf_tool(protected_leaf())), state, outer_options())
                .await
                .unwrap();
        assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
        assert_eq!(entries(&events), ["read"], "{protected:?} {round_trip}");
    }
}
