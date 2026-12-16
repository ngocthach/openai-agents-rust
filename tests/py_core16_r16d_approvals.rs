//! Python `tests/test_agent_scoped_approvals.py`: a snapshot restored onto a graph whose
//! same-named agents can no longer be told apart must ask again instead of guessing the owner.

use std::sync::{Arc, Mutex};

use openai_agents_sdk::handoffs::Handoff;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, RunState, Runner};

type Log = Arc<Mutex<Vec<String>>>;

fn make_agent(label: &str, instructions: &str, executed: &Log) -> Arc<Agent<()>> {
    let executed = executed.clone();
    let label = label.to_string();
    let tool = FunctionTool::<()>::new_no_args("operate", "", move |_ctx| {
        let executed = executed.clone();
        let label = label.clone();
        async move {
            executed.lock().unwrap().push(label.clone());
            Ok(label)
        }
    })
    .with_needs_approval(true);
    let model = Arc::new(FakeModel::new());
    model.add_turns(vec![
        vec![function_call_with_id("operate", "{}", "pending")],
        vec![assistant_message("done")],
    ]);
    Arc::new(
        Agent::<()>::new("same")
            .with_instructions(instructions)
            .with_tool(tool)
            .with_model_instance(model),
    )
}

/// `test_tied_duplicate_owner_restore_requires_reapproval`.
#[tokio::test]
async fn a_restore_onto_tied_duplicate_owners_asks_again() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for tied_at_write in [false, true] {
        for always in [false, true] {
            let ctx = format!("tied_at_write={tied_at_write} always={always}");
            let executed: Log = Arc::default();
            let first = make_agent(
                "first",
                if tied_at_write { "same" } else { "first" },
                &executed,
            );
            let second = make_agent(
                "second",
                if tied_at_write { "same" } else { "second" },
                &executed,
            );
            let root_model = Arc::new(FakeModel::new());
            root_model.add_turns(vec![vec![function_call_with_id(
                "to_first", "{}", "handoff",
            )]]);
            let root = Arc::new(
                Agent::<()>::new("root")
                    .with_handoff(Handoff::new(first.clone()).with_tool_name("to_first"))
                    .with_handoff(Handoff::new(second.clone()).with_tool_name("to_second"))
                    .with_model_instance(root_model),
            );
            let result = Runner::run(&root, "start").await.unwrap();
            assert_eq!(result.interruptions.len(), 1, "{ctx}");
            let mut state = result.to_state();
            state.approve(&result.interruptions[0], always);
            let payload = state.to_json_string().unwrap();

            // Identical visible signatures cannot tell these different closures apart.
            let restored_first = make_agent("restored-first", "same", &executed);
            let restored_second = make_agent("restored-second", "same", &executed);
            let root_model = Arc::new(FakeModel::new());
            root_model.add_turns(vec![vec![function_call_with_id(
                "to_first", "{}", "handoff",
            )]]);
            let configured = Arc::new(
                Agent::<()>::new("root")
                    .with_handoff(Handoff::new(restored_second).with_tool_name("to_second"))
                    .with_handoff(Handoff::new(restored_first).with_tool_name("to_first"))
                    .with_model_instance(root_model),
            );
            let restored = RunState::from_json_str(&payload).unwrap();
            let resumed = Runner::run(&configured, restored).await.unwrap();
            assert_eq!(resumed.interruptions.len(), 1, "{ctx}");
            assert!(executed.lock().unwrap().is_empty(), "{ctx}");
        }
    }
}

/// `test_sticky_function_approval_preserves_another_calls_rejection`: approving one call for
/// good keeps the explicit rejection of a sibling call (and its message).
#[tokio::test]
async fn a_sticky_approval_keeps_another_calls_rejection() {
    use openai_agents_sdk::items::{RunItem, RunItemKind};
    use openai_agents_sdk::{RunConfig, RunOptions};

    for streamed in [false, true] {
        let executed: Log = Arc::default();
        let record = {
            let executed = executed.clone();
            FunctionTool::<()>::new("record", "", move |_ctx, args: serde_json::Value| {
                let executed = executed.clone();
                async move {
                    let value = args["value"].as_str().unwrap_or_default().to_string();
                    executed.lock().unwrap().push(value.clone());
                    Ok(value)
                }
            })
            .with_needs_approval(true)
        };
        let model = Arc::new(FakeModel::new());
        model.add_turns(vec![
            vec![
                function_call_with_id("record", r#"{"value": "a"}"#, "a"),
                function_call_with_id("record", r#"{"value": "b"}"#, "b"),
            ],
            vec![function_call_with_id("record", r#"{"value": "c"}"#, "c")],
            vec![assistant_message("done")],
        ]);
        let agent = Arc::new(
            Agent::<()>::new("agent")
                .with_tool(record)
                .with_model_instance(model),
        );
        let options = || {
            RunOptions::new(()).run_config(RunConfig {
                tracing_disabled: true,
                ..Default::default()
            })
        };
        let paused = Runner::run_with_options(&agent, "start", options())
            .await
            .unwrap();
        let [a, b] = <[_; 2]>::try_from(paused.interruptions.clone()).expect("two approvals");
        let mut state = paused.to_state();
        state.reject(&a, false, Some("Skip a".to_string()));
        state.reject(&b, false, Some("Skip b".to_string()));
        state.approve(&b, true);
        let state = RunState::from_json_str(&state.to_json_string().unwrap()).unwrap();

        let (final_output, items) = if streamed {
            let mut result = Runner::run_streamed_with_options(&agent, state, options());
            {
                use futures::StreamExt;
                let mut events = std::pin::pin!(result.stream_events());
                while let Some(event) = events.next().await {
                    event.unwrap();
                }
            }
            let run = result.result().expect("finished");
            (run.final_output_text(), run.new_items.clone())
        } else {
            let run = Runner::run_with_options(&agent, state, options())
                .await
                .unwrap();
            (run.final_output_text(), run.new_items.clone())
        };

        assert_eq!(*executed.lock().unwrap(), ["b", "c"], "streamed={streamed}");
        assert_eq!(final_output.as_deref(), Some("done"), "streamed={streamed}");
        let outputs: Vec<String> = items
            .iter()
            .filter_map(|item: &RunItem| match &item.kind {
                RunItemKind::ToolCallOutput { raw_item, .. } => {
                    raw_item["output"].as_str().map(str::to_string)
                }
                _ => None,
            })
            .collect();
        assert_eq!(outputs, ["Skip a", "b", "c"], "streamed={streamed}");
    }
}
