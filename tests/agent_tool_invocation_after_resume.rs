//! An agent tool's output extractor sees the tool invocation that started the nested run, even
//! when that run is resumed from a JSON-restored state.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::agent::{AgentAsToolOptions, ToolUseBehavior};
use openai_agents_sdk::result::AgentToolInvocation;
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::testing::{FakeModel, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, RunState, Runner};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct Room {
    room: String,
}

/// Python: `test_agent_tool_extractor_keeps_invocation_after_json_resume`.
#[tokio::test]
async fn the_extractor_keeps_the_invocation_after_a_json_resume() {
    for streamed in [false, true] {
        for approve in [true, false] {
            let case = format!("streamed={streamed} approve={approve}");
            let calls = Arc::new(Mutex::new(Vec::<String>::new()));
            let invocations = Arc::new(Mutex::new(Vec::<Option<AgentToolInvocation>>::new()));

            let recorded = calls.clone();
            let reserve =
                FunctionTool::new("reserve", "Reserve a room", move |_ctx, args: Room| {
                    let recorded = recorded.clone();
                    async move {
                        recorded.lock().unwrap().push(args.room);
                        Ok("Reserved".to_string())
                    }
                })
                .with_needs_approval(true);
            let worker_model = Arc::new(FakeModel::new());
            worker_model.add_turn(vec![function_call_with_id(
                "reserve",
                r#"{"room":"Cedar"}"#,
                "inner",
            )]);
            let worker = Agent::<()>::new("Worker")
                .with_model_instance(worker_model)
                .with_tool(reserve)
                .with_tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
            let seen = invocations.clone();
            let mut options = AgentAsToolOptions::new()
                .tool_name("reservations")
                .tool_description("Reserve a meeting room")
                .custom_output_extractor(move |result| {
                    let seen = seen.clone();
                    async move {
                        seen.lock()
                            .unwrap()
                            .push(result.agent_tool_invocation.clone());
                        Ok(result.final_output_text().unwrap_or_default())
                    }
                });
            if streamed {
                options = options.on_stream(|_event| async {});
            }
            let delegate = worker.as_tool_with(options);

            let arguments = r#"{"input": "Reserve Cedar"}"#;
            let parent_model = Arc::new(FakeModel::new());
            parent_model.add_turn(vec![function_call_with_id(
                "reservations",
                arguments,
                "outer",
            )]);
            let parent = Arc::new(
                Agent::<()>::new("Parent")
                    .with_model_instance(parent_model)
                    .with_tool(delegate)
                    .with_tool_use_behavior(ToolUseBehavior::StopOnFirstTool),
            );

            let paused = Runner::run(&parent, "Book a room").await.unwrap();
            assert!(calls.lock().unwrap().is_empty(), "{case}");
            assert!(invocations.lock().unwrap().is_empty(), "{case}");
            let mut state = RunState::from_json(paused.to_state().to_json().unwrap()).unwrap();
            let pending = state.get_interruptions();
            assert_eq!(pending.len(), 1, "{case}");
            if approve {
                state.approve(&pending[0], false);
            } else {
                state.reject(&pending[0], false, Some("Denied".to_string()));
            }

            let result = if streamed {
                let mut stream =
                    Runner::run_streamed_with_options(parent.clone(), state, RunOptions::new(()));
                {
                    let mut events = std::pin::pin!(stream.stream_events());
                    while let Some(event) = events.next().await {
                        event.unwrap();
                    }
                }
                stream.into_result().expect("a result")
            } else {
                Runner::run_with_options(parent.clone(), state, RunOptions::new(()))
                    .await
                    .unwrap()
            };

            assert_eq!(result.agent_tool_invocation, None, "{case}");
            assert_eq!(
                result.final_output_text().as_deref(),
                Some(if approve { "Reserved" } else { "Denied" }),
                "{case}"
            );
            let expected_calls: Vec<String> = if approve {
                vec!["Cedar".into()]
            } else {
                vec![]
            };
            assert_eq!(*calls.lock().unwrap(), expected_calls, "{case}");
            assert_eq!(
                *invocations.lock().unwrap(),
                [Some(AgentToolInvocation {
                    tool_name: "reservations".into(),
                    tool_call_id: "outer".into(),
                    tool_arguments: arguments.into(),
                })],
                "{case}"
            );
        }
    }
}
