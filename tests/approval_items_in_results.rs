//! Where approval items appear once they are decided: a result and the saved `session_items` keep
//! each one in its original place, while the history the run continues from leaves it out.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::items::RunItem;
use openai_agents_sdk::result::RunResult;
use openai_agents_sdk::run_error_handlers::{RunErrorHandlerResult, RunErrorHandlers};
use openai_agents_sdk::run_state::RunState;
use openai_agents_sdk::stream_events::StreamEvent;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::{CustomTool, FunctionTool};
use openai_agents_sdk::{Agent, AgentsError, Handoff, RunOptions, Runner};
use serde_json::{Value, json};

fn tool(name: &str, asks: bool) -> FunctionTool<()> {
    FunctionTool::<()>::new(name, "Runs", |_ctx, _args: Value| async move {
        Ok("ran".to_string())
    })
    .with_params_json_schema(json!({
        "type": "object", "properties": {"x": {"type": "string"}},
        "required": ["x"], "additionalProperties": false
    }))
    .with_needs_approval(asks)
}

fn call(name: &str, id: &str) -> openai_agents_sdk::items::OutputItem {
    function_call_with_id(name, r#"{"x":"1"}"#, id)
}

fn agent(model: &Arc<FakeModel>) -> Agent<()> {
    Agent::<()>::new("a")
        .with_tool(tool("danger", true))
        .with_tool(tool("safe", false))
        .with_model_instance(model.clone())
}

/// `<kind>:<call id>` of a serialized item.
fn name(item: &Value) -> String {
    let kind = item["type"].as_str().unwrap().trim_end_matches("_item");
    match item["raw_item"]["call_id"].as_str() {
        Some(id) => format!("{kind}:{id}"),
        None => kind.to_string(),
    }
}

fn names(items: &[RunItem]) -> Vec<String> {
    items
        .iter()
        .map(|i| name(&serde_json::to_value(i).unwrap()))
        .collect()
}

fn listed(state: &Value, key: &str) -> Vec<String> {
    state[key].as_array().unwrap().iter().map(name).collect()
}

/// Approve or reject the first pending call and resume, from memory or from JSON.
async fn decide(
    agent: &Agent<()>,
    paused: &RunResult<()>,
    json: bool,
    approve: bool,
) -> RunResult<()> {
    let mut state = paused.to_state();
    if json {
        state = RunState::from_json(state.to_json().unwrap()).unwrap();
    }
    let item = state.get_interruptions()[0].clone();
    if approve {
        state.approve(&item, false);
    } else {
        state.reject(&item, false, None);
    }
    Runner::run(agent, state).await.unwrap()
}

#[tokio::test]
async fn a_decided_approval_stays_where_it_was_raised() {
    for json in [false, true] {
        for approve in [true, false] {
            let model = Arc::new(FakeModel::new());
            model.add_turn(vec![call("danger", "d")]);
            model.add_turn(vec![assistant_message("done")]);
            let agent = agent(&model);
            let paused = Runner::run(&agent, "go").await.unwrap();
            let done = decide(&agent, &paused, json, approve).await;
            let history = [
                "tool_call:d",
                "tool_approval:d",
                "tool_call_output:d",
                "message_output",
            ];
            assert_eq!(names(&done.new_items), history, "{json} {approve}");
            let saved = done.to_state().to_json().unwrap();
            assert_eq!(listed(&saved, "session_items"), history);
            assert_eq!(
                listed(&saved, "generated_items"),
                ["tool_call:d", "tool_call_output:d", "message_output"]
            );
            assert_eq!(saved["generated_session_item_indexes"], json!([0, 2, 3]));
            // The approval is never model input.
            assert_eq!(done.to_input_list().len(), 4);
        }
    }
}

#[tokio::test]
async fn deciding_one_of_two_approvals_keeps_both_in_place() {
    for json in [false, true] {
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![
            call("safe", "s"),
            call("danger", "d1"),
            call("danger", "d2"),
        ]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = agent(&model);
        let paused = Runner::run(&agent, "go").await.unwrap();
        let mut history = vec![
            "tool_call:s",
            "tool_call:d1",
            "tool_call:d2",
            "tool_call_output:s",
            "tool_approval:d1",
            "tool_approval:d2",
        ];
        assert_eq!(names(&paused.new_items), history);

        let half = decide(&agent, &paused, json, true).await;
        history.push("tool_call_output:d1");
        assert_eq!(names(&half.new_items), history, "{json}");
        let saved = half.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "generated_items"), history);
        assert_eq!(listed(&saved, "session_items"), history);
        assert_eq!(
            saved["current_response_generated_item_ownership"],
            json!({"start": 0, "end": 7, "interruptions": [5]})
        );

        let done = decide(&agent, &half, json, true).await;
        history.extend(["tool_call_output:d2", "message_output"]);
        assert_eq!(names(&done.new_items), history, "{json}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
        assert_eq!(
            saved["generated_session_item_indexes"],
            json!([0, 1, 2, 3, 6, 7, 8])
        );
    }
}

#[tokio::test]
async fn approvals_of_several_turns_survive_each_round_trip() {
    for json in [false, true] {
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![call("danger", "d1")]);
        model.add_turn(vec![call("danger", "d2")]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = agent(&model);
        let paused = Runner::run(&agent, "go").await.unwrap();
        let again = decide(&agent, &paused, json, true).await;
        let saved = again.to_state().to_json().unwrap();
        assert_eq!(
            listed(&saved, "session_items"),
            [
                "tool_call:d1",
                "tool_approval:d1",
                "tool_call_output:d1",
                "tool_call:d2",
                "tool_approval:d2",
            ]
        );
        assert_eq!(saved["generated_session_item_indexes"], json!([0, 2, 3, 4]));
        assert_eq!(
            saved["current_response_generated_item_ownership"],
            json!({"start": 2, "end": 4, "interruptions": [3]})
        );
        let done = decide(&agent, &again, json, true).await;
        assert_eq!(
            names(&done.new_items),
            [
                "tool_call:d1",
                "tool_approval:d1",
                "tool_call_output:d1",
                "tool_call:d2",
                "tool_approval:d2",
                "tool_call_output:d2",
                "message_output",
            ],
            "{json}"
        );
    }
}

#[tokio::test]
async fn an_error_after_a_decision_reports_the_approval_too() {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![call("danger", "d")]);
    let agent = agent(&model);
    let options = || RunOptions::new(()).max_turns(Some(1));
    let paused = Runner::run_with_options(&agent, "go", options())
        .await
        .unwrap();
    let mut state = paused.to_state();
    let item = state.get_interruptions()[0].clone();
    state.approve(&item, false);
    let error = Runner::run_with_options(&agent, state, options())
        .await
        .unwrap_err();
    assert!(
        matches!(error, AgentsError::MaxTurnsExceeded { .. }),
        "{error}"
    );
    assert_eq!(
        names(&error.run_data().unwrap().new_items),
        ["tool_call:d", "tool_approval:d", "tool_call_output:d"]
    );
}

#[tokio::test]
async fn rejecting_both_approvals_one_at_a_time_keeps_both_in_place() {
    for json in [false, true] {
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![call("danger", "d1"), call("danger", "d2")]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = agent(&model);
        let paused = Runner::run(&agent, "go").await.unwrap();
        let half = decide(&agent, &paused, json, false).await;
        let done = decide(&agent, &half, json, false).await;
        assert_eq!(
            names(&done.new_items),
            [
                "tool_call:d1",
                "tool_call:d2",
                "tool_approval:d1",
                "tool_approval:d2",
                "tool_call_output:d1",
                "tool_call_output:d2",
                "message_output",
            ],
            "{json}"
        );
    }
}

#[tokio::test]
async fn a_streamed_resume_lists_the_approval_without_an_event_for_it() {
    for json in [false, true] {
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![call("danger", "d")]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = agent(&model);
        let paused = Runner::run(&agent, "go").await.unwrap();
        let mut state = paused.to_state();
        if json {
            state = RunState::from_json(state.to_json().unwrap()).unwrap();
        }
        let item = state.get_interruptions()[0].clone();
        state.approve(&item, false);
        let mut stream = Runner::run_streamed(&agent, state);
        let mut events = Vec::new();
        {
            let mut source = std::pin::pin!(stream.stream_events());
            while let Some(event) = source.next().await {
                if let StreamEvent::RunItem { item, .. } = event.unwrap() {
                    events.push(name(&serde_json::to_value(&item).unwrap()));
                }
            }
        }
        assert_eq!(events, ["tool_call_output:d", "message_output"]);
        let done = stream.into_result().unwrap();
        assert_eq!(
            names(&done.new_items),
            [
                "tool_call:d",
                "tool_approval:d",
                "tool_call_output:d",
                "message_output",
            ],
            "{json}"
        );
    }
}

#[tokio::test]
async fn an_approval_stays_in_place_across_a_handoff() {
    for json in [false, true] {
        let first = Arc::new(FakeModel::new());
        first.add_turn(vec![call("danger", "d")]);
        first.add_turn(vec![function_call_with_id("transfer_to_b", "{}", "h")]);
        let second = Arc::new(FakeModel::new());
        second.add_turn(vec![assistant_message("bye")]);
        let b = Arc::new(Agent::<()>::new("b").with_model_instance(second.clone()));
        let agent = agent(&first).with_handoff(Handoff::new(b));
        let paused = Runner::run(&agent, "go").await.unwrap();
        let done = decide(&agent, &paused, json, true).await;
        let history = [
            "tool_call:d",
            "tool_approval:d",
            "tool_call_output:d",
            "handoff_call:h",
            "handoff_output:h",
            "message_output",
        ];
        assert_eq!(names(&done.new_items), history, "{json}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
    }
}

#[tokio::test]
async fn a_max_turns_handler_sees_the_approval() {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![call("danger", "d")]);
    let agent = agent(&model);
    let options = || RunOptions::new(()).max_turns(Some(1));
    let paused = Runner::run_with_options(&agent, "go", options())
        .await
        .unwrap();
    let mut state = paused.to_state();
    let item = state.get_interruptions()[0].clone();
    state.approve(&item, false);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    let handlers = RunErrorHandlers::new().on_max_turns(move |input| {
        *sink.lock().unwrap() = names(&input.run_data.new_items);
        async move { Ok(Some(RunErrorHandlerResult::new("x"))) }
    });
    let done = Runner::run_with_options(&agent, state, options().error_handlers(handlers))
        .await
        .unwrap();
    let history = ["tool_call:d", "tool_approval:d", "tool_call_output:d"];
    assert_eq!(*seen.lock().unwrap(), history);
    assert_eq!(names(&done.new_items)[..3], history);
    assert_eq!(names(&done.new_items)[3..], ["message_output"]);
}

#[tokio::test]
async fn a_custom_tool_approval_is_saved_as_the_call_the_model_made() {
    let raw = json!({
        "type": "custom_tool_call", "name": "native", "call_id": "n", "input": "synthetic"
    });
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![openai_agents_sdk::items::OutputItem::from_value(
        raw.clone(),
    )]);
    model.add_turn(vec![assistant_message("done")]);
    let native = CustomTool::<()>::new("native", "Runs", |_ctx, _input| async {
        Ok("completed".to_string())
    })
    .with_needs_approval(true);
    let agent = Agent::<()>::new("a")
        .with_tool(native)
        .with_model_instance(model.clone());
    let paused = Runner::run(&agent, "go").await.unwrap();
    let restored = RunState::from_json(paused.to_state().to_json().unwrap()).unwrap();
    assert_eq!(
        restored.get_interruptions()[0].raw_item,
        paused.interruptions[0].raw_item
    );
    let done = decide(&agent, &paused, true, true).await;
    let saved = done.to_state().to_json().unwrap();
    let approval = &saved["session_items"][1];
    assert_eq!(approval["type"], "tool_approval_item");
    assert_eq!(approval["raw_item"], raw);
    RunState::from_json(saved).unwrap();
}
