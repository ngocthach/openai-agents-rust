//! What a run reports as its history once a handoff input filter changed what the next agent
//! sees: the earlier turns' items stay as they were, and only the current turn follows the
//! filter, as Python's `session_items` do.

use std::sync::Arc;

use futures::StreamExt;
use openai_agents_sdk::extensions::handoff_filters::{nest_handoff_history, remove_all_tools};
use openai_agents_sdk::handoffs::HandoffInputData;
use openai_agents_sdk::items::{OutputItem, RunItem, RunItemKind};
use openai_agents_sdk::memory::InMemorySession;
use openai_agents_sdk::result::{RunResult, ToInputListMode};
use openai_agents_sdk::run_state::RunState;
use openai_agents_sdk::stream_events::StreamEvent;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, Handoff, RunConfig, RunOptions, Runner, Session};
use serde_json::{Value, json};

fn tool(name: &str, output: &'static str, asks: bool) -> FunctionTool<()> {
    FunctionTool::<()>::new(name, "Runs", move |_ctx, _args: Value| async move {
        Ok(output.to_string())
    })
    .with_params_json_schema(json!({
        "type": "object", "properties": {"x": {"type": "string"}},
        "required": ["x"], "additionalProperties": false
    }))
    .with_needs_approval(asks)
}

fn call(name: &str, id: &str) -> OutputItem {
    function_call_with_id(name, r#"{"x":"1"}"#, id)
}

fn model(turns: Vec<Vec<OutputItem>>) -> Arc<FakeModel> {
    let model = Arc::new(FakeModel::new());
    for turn in turns {
        model.add_turn(turn);
    }
    model
}

/// `<kind>:<call id>[=<output>]` of a serialized item.
fn name(item: &Value) -> String {
    let mut out = item["type"]
        .as_str()
        .unwrap()
        .trim_end_matches("_item")
        .to_string();
    if let Some(id) = item["raw_item"]["call_id"].as_str() {
        out.push_str(&format!(":{id}"));
    }
    if let Some(output) = item["raw_item"]["output"].as_str() {
        out.push_str(&format!("={output}"));
    }
    out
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

fn kinds(input: &[openai_agents_sdk::InputItem]) -> Vec<String> {
    input
        .iter()
        .map(|i| {
            let kind = i.0.get("type").or(i.0.get("role")).and_then(Value::as_str);
            kind.unwrap_or("?").to_string()
        })
        .collect()
}

/// Agent `a` calls `safe`, then hands off to `b` through `filter`; `b` says bye.
fn handing_off(filter: fn(HandoffInputData) -> HandoffInputData) -> Agent<()> {
    let b = Arc::new(
        Agent::<()>::new("b").with_model_instance(model(vec![vec![assistant_message("bye")]])),
    );
    Agent::<()>::new("a")
        .with_tool(tool("safe", "ok", false))
        .with_handoff(Handoff::new(b).with_input_filter(filter))
        .with_model_instance(model(vec![
            vec![call("safe", "s")],
            vec![
                assistant_message("thinking"),
                function_call_with_id("transfer_to_b", "{}", "h"),
            ],
        ]))
}

#[tokio::test]
async fn a_filter_leaves_the_earlier_turns_in_the_reported_history() {
    for streamed in [false, true] {
        let agent = handing_off(remove_all_tools);
        let session: Arc<dyn Session> = Arc::new(InMemorySession::new("filtered"));
        let options = RunOptions::new(()).session(session.clone());
        let mut events = Vec::new();
        let result = if streamed {
            let mut run = Runner::run_streamed_with_options(&agent, "go", options);
            {
                let mut source = std::pin::pin!(run.stream_events());
                while let Some(event) = source.next().await {
                    if let StreamEvent::RunItem { name, .. } = event.unwrap() {
                        events.push(format!("{name:?}"));
                    }
                }
            }
            run.into_result().unwrap()
        } else {
            Runner::run_with_options(&agent, "go", options)
                .await
                .unwrap()
        };
        let history = [
            "tool_call:s",
            "tool_call_output:s=ok",
            "message_output",
            "message_output",
        ];
        assert_eq!(names(&result.new_items), history, "streamed={streamed}");
        assert_eq!(
            kinds(&result.to_input_list()),
            [
                "user",
                "function_call",
                "function_call_output",
                "message",
                "message"
            ]
        );
        let saved = result.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
        assert_eq!(
            listed(&saved, "generated_items"),
            ["message_output", "message_output"]
        );
        assert_eq!(saved["generated_session_item_indexes"], json!([2, 3]));
        assert_eq!(
            kinds(&session.get_items(None).await.unwrap()),
            [
                "user",
                "function_call",
                "function_call_output",
                "message",
                "message"
            ]
        );
        if streamed {
            // The handoff output the filter removed is never announced.
            assert_eq!(
                events,
                [
                    "ToolCalled",
                    "ToolOutput",
                    "MessageOutputCreated",
                    "HandoffRequested",
                    "MessageOutputCreated"
                ]
            );
        }
    }
}

#[tokio::test]
async fn an_unfiltered_handoff_is_announced() {
    let agent = handing_off(|data| data);
    let mut run = Runner::run_streamed(&agent, "go");
    let mut events = Vec::new();
    {
        let mut source = std::pin::pin!(run.stream_events());
        while let Some(event) = source.next().await {
            if let StreamEvent::RunItem { name, .. } = event.unwrap() {
                events.push(format!("{name:?}"));
            }
        }
    }
    assert!(events.contains(&"HandoffOccured".to_string()), "{events:?}");
}

/// Redacts the earlier tool output and repeats the first earlier item.
fn rewrite(mut data: HandoffInputData) -> HandoffInputData {
    let first = data.pre_handoff_items[0].clone();
    for item in &mut data.pre_handoff_items {
        if let RunItemKind::ToolCallOutput {
            raw_item, output, ..
        } = &mut item.kind
        {
            raw_item["output"] = json!("REDACTED");
            *output = json!("REDACTED");
        }
    }
    data.pre_handoff_items.push(first);
    data
}

#[tokio::test]
async fn copies_a_filter_makes_of_earlier_items_stay_out_of_the_history() {
    let agent = handing_off(rewrite);
    let result = Runner::run(&agent, "go").await.unwrap();
    let history = [
        "tool_call:s",
        "tool_call_output:s=ok",
        "message_output",
        "handoff_call:h",
        "handoff_output:h={\"assistant\": \"b\"}",
        "message_output",
    ];
    assert_eq!(names(&result.new_items), history);
    let saved = result.to_state().to_json().unwrap();
    assert_eq!(listed(&saved, "session_items"), history);
    assert_eq!(
        listed(&saved, "generated_items"),
        [
            "tool_call:s",
            "tool_call_output:s=REDACTED",
            "tool_call:s",
            "message_output",
            "handoff_call:h",
            "handoff_output:h={\"assistant\": \"b\"}",
            "message_output",
        ]
    );
    assert_eq!(
        saved["generated_session_item_indexes"],
        json!([0, null, null, 2, 3, 4, 5])
    );
    // The saved layout reads back to the same history.
    let restored = RunState::from_json(saved).unwrap();
    assert_eq!(names(&restored.session_items()), history);
}

async fn approve_and_resume(
    agent: &Agent<()>,
    paused: &RunResult<()>,
    json: bool,
) -> RunResult<()> {
    let mut state = paused.to_state();
    if json {
        state = RunState::from_json(state.to_json().unwrap()).unwrap();
    }
    let item = state.get_interruptions()[0].clone();
    state.approve(&item, false);
    Runner::run(agent, state).await.unwrap()
}

#[tokio::test]
async fn an_approval_before_a_filtered_handoff_stays_in_the_history() {
    for json in [false, true] {
        let b = Arc::new(
            Agent::<()>::new("b").with_model_instance(model(vec![vec![assistant_message("bye")]])),
        );
        let agent = Agent::<()>::new("a")
            .with_tool(tool("danger", "ran", true))
            .with_handoff(Handoff::new(b).with_input_filter(remove_all_tools))
            .with_model_instance(model(vec![
                vec![call("danger", "d")],
                vec![function_call_with_id("transfer_to_b", "{}", "h")],
            ]));
        let paused = Runner::run(&agent, "go").await.unwrap();
        let done = approve_and_resume(&agent, &paused, json).await;
        let history = [
            "tool_call:d",
            "tool_approval:d",
            "tool_call_output:d=ran",
            "message_output",
        ];
        assert_eq!(names(&done.new_items), history, "json={json}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
        assert_eq!(saved["generated_session_item_indexes"], json!([3]));
    }
}

#[tokio::test]
async fn a_pause_after_a_filtered_handoff_keeps_the_earlier_turns() {
    for json in [false, true] {
        let b = Arc::new(
            Agent::<()>::new("b")
                .with_tool(tool("danger", "ran", true))
                .with_model_instance(model(vec![
                    vec![call("danger", "d")],
                    vec![assistant_message("bye")],
                ])),
        );
        let agent = Agent::<()>::new("a")
            .with_tool(tool("safe", "ok", false))
            .with_handoff(Handoff::new(b).with_input_filter(remove_all_tools))
            .with_model_instance(model(vec![
                vec![call("safe", "s")],
                vec![function_call_with_id("transfer_to_b", "{}", "h")],
            ]));
        let paused = Runner::run(&agent, "go").await.unwrap();
        assert_eq!(
            names(&paused.new_items),
            [
                "tool_call:s",
                "tool_call_output:s=ok",
                "tool_call:d",
                "tool_approval:d"
            ]
        );
        let saved = paused.to_state().to_json().unwrap();
        assert_eq!(
            listed(&saved, "generated_items"),
            ["tool_call:d", "tool_approval:d"]
        );
        assert_eq!(saved["generated_session_item_indexes"], json!([2, 3]));

        let done = approve_and_resume(&agent, &paused, json).await;
        let history = [
            "tool_call:s",
            "tool_call_output:s=ok",
            "tool_call:d",
            "tool_approval:d",
            "tool_call_output:d=ran",
            "message_output",
        ];
        assert_eq!(names(&done.new_items), history, "json={json}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
        assert_eq!(saved["generated_session_item_indexes"], json!([2, 4, 5]));
        assert_eq!(
            kinds(&done.to_input_list()),
            [
                "user",
                "function_call",
                "function_call_output",
                "function_call",
                "function_call_output",
                "message"
            ]
        );
    }
}

/// `a` calls `safe` and hands off to `b` through `filter`; `b` does the same towards `c`.
fn two_handoffs(filter: fn(HandoffInputData) -> HandoffInputData) -> Agent<()> {
    let c = Arc::new(
        Agent::<()>::new("c").with_model_instance(model(vec![vec![assistant_message("bye")]])),
    );
    let b = Arc::new(
        Agent::<()>::new("b")
            .with_tool(tool("safe", "ok", false))
            .with_handoff(Handoff::new(c).with_input_filter(filter))
            .with_model_instance(model(vec![
                vec![call("safe", "s2")],
                vec![function_call_with_id("transfer_to_c", "{}", "h2")],
            ])),
    );
    Agent::<()>::new("a")
        .with_tool(tool("safe", "ok", false))
        .with_handoff(Handoff::new(b).with_input_filter(filter))
        .with_model_instance(model(vec![
            vec![call("safe", "s")],
            vec![function_call_with_id("transfer_to_b", "{}", "h")],
        ]))
}

fn input_kinds(input: &[openai_agents_sdk::InputItem]) -> Vec<String> {
    input
        .iter()
        .map(|i| {
            let kind = i.0.get("type").or(i.0.get("role")).and_then(Value::as_str);
            match i.0.get("call_id").and_then(Value::as_str) {
                Some(id) => format!("{}:{id}", kind.unwrap_or("?")),
                None => kind.unwrap_or("?").to_string(),
            }
        })
        .collect()
}

#[tokio::test]
async fn each_filtered_handoff_keeps_the_turns_before_it() {
    let result = Runner::run(&two_handoffs(remove_all_tools), "go")
        .await
        .unwrap();
    let history = [
        "tool_call:s",
        "tool_call_output:s=ok",
        "tool_call:s2",
        "tool_call_output:s2=ok",
        "message_output",
    ];
    assert_eq!(names(&result.new_items), history);
    let saved = result.to_state().to_json().unwrap();
    assert_eq!(listed(&saved, "session_items"), history);
    assert_eq!(saved["generated_session_item_indexes"], json!([4]));
    assert_eq!(
        input_kinds(&result.to_input_list_with(ToInputListMode::Normalized)),
        ["user", "message"]
    );

    // The second filter copies the first filter's copies again; none of them is public.
    let result = Runner::run(&two_handoffs(rewrite), "go").await.unwrap();
    let history = [
        "tool_call:s",
        "tool_call_output:s=ok",
        "handoff_call:h",
        "handoff_output:h={\"assistant\": \"b\"}",
        "tool_call:s2",
        "tool_call_output:s2=ok",
        "handoff_call:h2",
        "handoff_output:h2={\"assistant\": \"c\"}",
        "message_output",
    ];
    assert_eq!(names(&result.new_items), history);
    let saved = result.to_state().to_json().unwrap();
    assert_eq!(listed(&saved, "session_items"), history);
    assert_eq!(
        saved["generated_session_item_indexes"],
        json!([0, null, null, 2, 3, 4, null, null, 6, 7, 8])
    );
}

/// `<type or role>[:<call id>][=<output>]` of each stored session item.
fn stored(items: &[openai_agents_sdk::InputItem]) -> Vec<String> {
    input_kinds(items)
        .into_iter()
        .zip(items)
        .map(
            |(kind, item)| match item.0.get("output").and_then(Value::as_str) {
                Some(output) => format!("{kind}={output}"),
                None => kind,
            },
        )
        .collect()
}

#[tokio::test]
async fn the_session_stores_the_original_items_when_a_filter_copies_them() {
    type Case = (fn() -> Agent<()>, &'static [&'static str]);
    let cases: [Case; 2] = [
        (
            || handing_off(rewrite),
            &[
                "user",
                "function_call:s",
                "function_call_output:s=ok",
                "message",
                "function_call:h",
                "function_call_output:h={\"assistant\": \"b\"}",
                "message",
            ],
        ),
        (
            || two_handoffs(rewrite),
            &[
                "user",
                "function_call:s",
                "function_call_output:s=ok",
                "function_call:h",
                "function_call_output:h={\"assistant\": \"b\"}",
                "function_call:s2",
                "function_call_output:s2=ok",
                "function_call:h2",
                "function_call_output:h2={\"assistant\": \"c\"}",
                "message",
            ],
        ),
    ];
    for (build, expected) in cases {
        for streamed in [false, true] {
            let agent = build();
            let session: Arc<dyn Session> = Arc::new(InMemorySession::new("copies"));
            let options = RunOptions::new(()).session(session.clone());
            if streamed {
                let mut run = Runner::run_streamed_with_options(&agent, "go", options);
                {
                    let mut source = std::pin::pin!(run.stream_events());
                    while let Some(event) = source.next().await {
                        event.unwrap();
                    }
                }
                run.into_result().unwrap();
            } else {
                Runner::run_with_options(&agent, "go", options)
                    .await
                    .unwrap();
            }
            assert_eq!(
                stored(&session.get_items(None).await.unwrap()),
                expected,
                "streamed={streamed}"
            );
        }
    }
}

#[tokio::test]
async fn a_rewritten_history_survives_a_pause_and_resume() {
    for json in [false, true] {
        let b = Arc::new(
            Agent::<()>::new("b")
                .with_tool(tool("danger", "ran", true))
                .with_model_instance(model(vec![
                    vec![call("danger", "d")],
                    vec![assistant_message("bye")],
                ])),
        );
        let agent = Agent::<()>::new("a")
            .with_tool(tool("safe", "ok", false))
            .with_handoff(Handoff::new(b).with_input_filter(rewrite))
            .with_model_instance(model(vec![
                vec![call("safe", "s")],
                vec![function_call_with_id("transfer_to_b", "{}", "h")],
            ]));
        let paused = Runner::run(&agent, "go").await.unwrap();
        let saved = paused.to_state().to_json().unwrap();
        assert_eq!(
            saved["generated_session_item_indexes"],
            json!([0, null, null, 2, 3, 4, 5])
        );

        let done = approve_and_resume(&agent, &paused, json).await;
        let history = [
            "tool_call:s",
            "tool_call_output:s=ok",
            "handoff_call:h",
            "handoff_output:h={\"assistant\": \"b\"}",
            "tool_call:d",
            "tool_approval:d",
            "tool_call_output:d=ran",
            "message_output",
        ];
        assert_eq!(names(&done.new_items), history, "json={json}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
        assert_eq!(
            saved["generated_session_item_indexes"],
            json!([0, null, null, 2, 3, 4, 6, 7])
        );
        assert_eq!(
            input_kinds(&done.to_input_list()),
            [
                "user",
                "function_call:s",
                "function_call_output:s",
                "function_call:h",
                "function_call_output:h",
                "function_call:d",
                "function_call_output:d",
                "message"
            ]
        );
        // The continuation the next agent saw, copies included.
        assert_eq!(
            input_kinds(&done.to_input_list_with(ToInputListMode::Normalized)),
            [
                "user",
                "function_call:s",
                "function_call_output:s",
                "function_call:s",
                "function_call:h",
                "function_call_output:h",
                "function_call:d",
                "function_call_output:d",
                "message"
            ]
        );
    }
}

#[tokio::test]
async fn an_approval_in_the_handoff_response_is_resumed_after_the_filter() {
    for json in [false, true] {
        let b = Arc::new(
            Agent::<()>::new("b").with_model_instance(model(vec![vec![assistant_message("bye")]])),
        );
        let agent = Agent::<()>::new("a")
            .with_tool(tool("safe", "ok", false))
            .with_tool(tool("danger", "ran", true))
            .with_handoff(Handoff::new(b).with_input_filter(remove_all_tools))
            .with_model_instance(model(vec![
                vec![call("safe", "s")],
                vec![
                    call("danger", "d"),
                    function_call_with_id("transfer_to_b", "{}", "h"),
                ],
            ]));
        let paused = Runner::run(&agent, "go").await.unwrap();
        assert_eq!(
            names(&paused.new_items),
            [
                "tool_call:s",
                "tool_call_output:s=ok",
                "tool_call:d",
                "handoff_call:h",
                "tool_approval:d"
            ]
        );
        let done = approve_and_resume(&agent, &paused, json).await;
        let history = [
            "tool_call:s",
            "tool_call_output:s=ok",
            "tool_call:d",
            "handoff_call:h",
            "tool_approval:d",
            "message_output",
        ];
        assert_eq!(names(&done.new_items), history, "json={json}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
        assert_eq!(saved["generated_session_item_indexes"], json!([5]));
        assert_eq!(
            input_kinds(&done.to_input_list_with(ToInputListMode::Normalized)),
            ["user", "message"]
        );
    }
}

#[tokio::test]
async fn a_nested_history_pause_keeps_the_earlier_turns() {
    fn nest(data: HandoffInputData) -> HandoffInputData {
        nest_handoff_history(data, None)
    }
    // Nesting through the handoff's filter or through the run config: either way the summary
    // carries the earlier turns, so the saved continuation is only the paused turn and a resume
    // does not send the summarized items again. Expected values are Python's.
    for (through_config, json) in [(false, false), (false, true), (true, false), (true, true)] {
        let b_model = model(vec![
            vec![call("danger", "d")],
            vec![assistant_message("bye")],
        ]);
        let b = Arc::new(
            Agent::<()>::new("b")
                .with_tool(tool("danger", "ran", true))
                .with_model_instance(b_model.clone()),
        );
        let handoff = if through_config {
            Handoff::new(b)
        } else {
            Handoff::new(b).with_input_filter(nest)
        };
        let agent = Agent::<()>::new("a")
            .with_tool(tool("safe", "ok", false))
            .with_handoff(handoff)
            .with_model_instance(model(vec![
                vec![call("safe", "s")],
                vec![function_call_with_id("transfer_to_b", "{}", "h")],
            ]));
        let config = RunConfig::<()> {
            nest_handoff_history: through_config,
            ..Default::default()
        };
        let paused = Runner::run_with_options(&agent, "go", RunOptions::new(()).run_config(config))
            .await
            .unwrap();
        let label = format!("config={through_config} json={json}");
        let saved = paused.to_state().to_json().unwrap();
        assert_eq!(
            listed(&saved, "generated_items"),
            ["tool_call:d", "tool_approval:d"],
            "{label}"
        );
        assert_eq!(
            saved["generated_session_item_indexes"],
            json!([4, 5]),
            "{label}"
        );
        let done = approve_and_resume(&agent, &paused, json).await;
        assert_eq!(
            input_kinds(&b_model.last_call().unwrap().input),
            ["assistant", "function_call:d", "function_call_output:d"],
            "{label}"
        );
        let history = [
            "tool_call:s",
            "tool_call_output:s=ok",
            "handoff_call:h",
            "handoff_output:h={\"assistant\": \"b\"}",
            "tool_call:d",
            "tool_approval:d",
            "tool_call_output:d=ran",
            "message_output",
        ];
        assert_eq!(names(&done.new_items), history, "{label}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history, "{label}");
        // The summary replaces the user input; each item is replayed once.
        assert_eq!(
            input_kinds(&done.to_input_list()),
            [
                "assistant",
                "function_call:s",
                "function_call_output:s",
                "function_call:h",
                "function_call_output:h",
                "function_call:d",
                "function_call_output:d",
                "message"
            ],
            "{label}"
        );
        assert_eq!(
            input_kinds(&done.to_input_list_with(ToInputListMode::Normalized)),
            [
                "assistant",
                "function_call:d",
                "function_call_output:d",
                "message"
            ],
            "{label}"
        );
    }
}

#[tokio::test]
async fn a_message_a_nested_handoff_forwards_is_replayed_once_after_a_pause() {
    // The message said before the handoff is forwarded into the summary input; it is only
    // public history after the handoff, and the nested history still owns it. Expected values
    // are Python's.
    for json in [false, true] {
        let b_model = model(vec![
            vec![call("danger", "d")],
            vec![assistant_message("bye")],
        ]);
        let b = Arc::new(
            Agent::<()>::new("b")
                .with_tool(tool("danger", "ran", true))
                .with_model_instance(b_model.clone()),
        );
        let agent = Agent::<()>::new("a")
            .with_tool(tool("safe", "ok", false))
            .with_handoff(Handoff::new(b))
            .with_model_instance(model(vec![
                vec![call("safe", "s")],
                vec![
                    assistant_message("passing"),
                    function_call_with_id("transfer_to_b", "{}", "h"),
                ],
            ]));
        let config = RunConfig::<()> {
            nest_handoff_history: true,
            ..Default::default()
        };
        let paused = Runner::run_with_options(&agent, "go", RunOptions::new(()).run_config(config))
            .await
            .unwrap();
        let saved = paused.to_state().to_json().unwrap();
        assert_eq!(saved["generated_session_item_indexes"], json!([5, 6]));
        let refs = saved["nested_history_owned_session_item_refs"]
            .as_array()
            .unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0]["index"], json!(2));
        let done = approve_and_resume(&agent, &paused, json).await;
        assert_eq!(
            input_kinds(&b_model.last_call().unwrap().input),
            [
                "assistant",
                "message",
                "assistant",
                "function_call:d",
                "function_call_output:d"
            ],
            "json={json}"
        );
        assert_eq!(
            input_kinds(&done.to_input_list()),
            [
                "assistant",
                "message",
                "assistant",
                "function_call:s",
                "function_call_output:s",
                "function_call:h",
                "function_call_output:h",
                "function_call:d",
                "function_call_output:d",
                "message"
            ],
            "json={json}"
        );
        let saved = done.to_state().to_json().unwrap();
        let refs = saved["nested_history_owned_session_item_refs"]
            .as_array()
            .unwrap();
        assert_eq!(refs.len(), 1, "json={json}");
        assert_eq!(refs[0]["index"], json!(2), "json={json}");
    }
}

#[tokio::test]
async fn a_snapshot_that_recorded_where_the_continuation_starts_still_resumes() {
    // Earlier Rust snapshots kept every item of a nested run in `generated_items` and recorded
    // in `model_input_start` where the next agent's continuation starts.
    let b_model = model(vec![
        vec![call("danger", "d")],
        vec![assistant_message("bye")],
    ]);
    let b = Arc::new(
        Agent::<()>::new("b")
            .with_tool(tool("danger", "ran", true))
            .with_model_instance(b_model.clone()),
    );
    let agent = Agent::<()>::new("a")
        .with_tool(tool("safe", "ok", false))
        .with_handoff(Handoff::new(b))
        .with_model_instance(model(vec![
            vec![call("safe", "s")],
            vec![function_call_with_id("transfer_to_b", "{}", "h")],
        ]));
    let config = RunConfig::<()> {
        nest_handoff_history: true,
        ..Default::default()
    };
    let paused = Runner::run_with_options(&agent, "go", RunOptions::new(()).run_config(config))
        .await
        .unwrap();
    let mut wire = paused.to_state().to_json().unwrap();
    wire["generated_items"] = wire["session_items"].clone();
    wire["generated_session_item_indexes"] = json!([0, 1, 2, 3, 4, 5]);
    wire["rust"]["model_input_start"] = json!(4);
    wire["rust"]["turn_start_index"] = json!(4);
    let mut state = RunState::from_json(wire).unwrap();
    let item = state.get_interruptions()[0].clone();
    state.approve(&item, false);
    let done = Runner::run(&agent, state).await.unwrap();
    assert_eq!(
        input_kinds(&b_model.last_call().unwrap().input),
        ["assistant", "function_call:d", "function_call_output:d"]
    );
    assert_eq!(
        names(&done.new_items),
        [
            "tool_call:s",
            "tool_call_output:s=ok",
            "handoff_call:h",
            "handoff_output:h={\"assistant\": \"b\"}",
            "tool_call:d",
            "tool_approval:d",
            "tool_call_output:d=ran",
            "message_output",
        ]
    );
    // Saved again, the snapshot holds only the continuation, as Python's does.
    let saved = done.to_state().to_json().unwrap();
    assert_eq!(saved["rust"]["model_input_start"], json!(0));
    assert_eq!(
        listed(&saved, "generated_items"),
        ["tool_call:d", "tool_call_output:d=ran", "message_output"]
    );
    assert_eq!(saved["generated_session_item_indexes"], json!([4, 6, 7]));
}

/// `<type or role>[:<call id>][=<output>]` of an input item.
fn input_brief(item: &openai_agents_sdk::InputItem) -> String {
    let value = &item.0;
    let kind = value
        .get("type")
        .or(value.get("role"))
        .and_then(Value::as_str);
    let mut out = kind.unwrap_or("?").to_string();
    if let Some(id) = value.get("call_id").and_then(Value::as_str) {
        out.push_str(&format!(":{id}"));
    }
    if let Some(output) = value.get("output").and_then(Value::as_str) {
        out.push_str(&format!("={output}"));
    }
    out
}

/// The next agent sees the message said before the handoff and a redacted handoff output, while
/// the history keeps the originals.
fn partial_input(mut data: HandoffInputData) -> HandoffInputData {
    let message = data.new_items[0].clone();
    let mut output = data.new_items[2].clone();
    if let RunItemKind::HandoffOutput { raw_item, .. } = &mut output.kind {
        raw_item.0["output"] = json!("REDACTED");
    }
    data.input_items = Some(vec![message, output]);
    data
}

#[tokio::test]
async fn a_paused_rewritten_handoff_with_a_session_saves_each_item_once() {
    // Expected values are what Python reports for the same runs, resumed through JSON.
    let weather = "function_call_output:w=The weather in Paris is sunny.";
    let transfer = "function_call_output:h={\"assistant\": \"File Agent\"}";
    let store_paused = vec![
        "user",
        "function_call:w",
        weather,
        "message",
        "function_call:h",
        transfer,
        "function_call:d",
    ];
    let mut store = store_paused.clone();
    store.extend(["function_call_output:d=deleted /tmp/x", "message"]);
    for (partial, json) in [(false, false), (false, true), (true, false), (true, true)] {
        let label = format!("partial={partial} json={json}");
        let files_model = model(vec![
            vec![function_call_with_id("delete_file", r#"{"x":"1"}"#, "d")],
            vec![assistant_message("bye")],
        ]);
        let files = Arc::new(
            Agent::<()>::new("File Agent")
                .with_tool(tool("delete_file", "deleted /tmp/x", true))
                .with_model_instance(files_model.clone()),
        );
        let to_files = if partial {
            Handoff::new(files).with_input_filter(partial_input)
        } else {
            Handoff::new(files)
        };
        let triage = Agent::<()>::new("Triage Agent")
            .with_tool(tool("get_weather", "The weather in Paris is sunny.", false))
            .with_handoff(to_files)
            .with_model_instance(model(vec![
                vec![function_call_with_id("get_weather", r#"{"x":"1"}"#, "w")],
                vec![
                    assistant_message("passing"),
                    function_call_with_id("transfer_to_file_agent", "{}", "h"),
                ],
            ]));
        let session: Arc<dyn Session> = Arc::new(InMemorySession::new("rewritten"));
        let options = || {
            RunOptions::new(())
                .session(session.clone())
                .run_config(RunConfig::<()> {
                    nest_handoff_history: !partial,
                    ..Default::default()
                })
        };
        let paused = Runner::run_with_options(&triage, "go", options())
            .await
            .unwrap();
        let saved = paused.to_state().to_json().unwrap();
        let (generated, map) = if partial {
            (
                vec![
                    "tool_call:w",
                    "tool_call_output:w=The weather in Paris is sunny.",
                    "message_output",
                    "handoff_output:h=REDACTED",
                    "tool_call:d",
                    "tool_approval:d",
                ],
                json!([0, 1, 2, null, 5, 6]),
            )
        } else {
            (vec!["tool_call:d", "tool_approval:d"], json!([5, 6]))
        };
        assert_eq!(listed(&saved, "generated_items"), generated, "{label}");
        assert_eq!(saved["generated_session_item_indexes"], map, "{label}");
        let stored = |items: Vec<openai_agents_sdk::InputItem>| -> Vec<String> {
            items.iter().map(input_brief).collect()
        };
        assert_eq!(
            stored(session.get_items(None).await.unwrap()),
            store_paused,
            "{label}"
        );

        let mut state = paused.to_state();
        if json {
            state = RunState::from_json(state.to_json().unwrap()).unwrap();
        }
        let item = state.get_interruptions()[0].clone();
        state.approve(&item, false);
        let done = Runner::run_with_options(&triage, state, options())
            .await
            .unwrap();
        let briefs = |items: &[openai_agents_sdk::InputItem]| -> Vec<String> {
            items.iter().map(input_brief).collect()
        };
        let (start, continued): (Vec<&str>, Vec<&str>) = if partial {
            (
                vec!["user", "function_call:w", weather, "message"],
                vec!["function_call_output:h=REDACTED"],
            )
        } else {
            (vec!["assistant", "message", "assistant"], vec![])
        };
        let mut expected_input = start.clone();
        expected_input.extend(&continued);
        expected_input.extend(["function_call:d", "function_call_output:d=deleted /tmp/x"]);
        assert_eq!(
            briefs(&files_model.last_call().unwrap().input),
            expected_input,
            "{label}"
        );
        let mut normalized = expected_input.clone();
        normalized.push("message");
        assert_eq!(
            briefs(&done.to_input_list_with(ToInputListMode::Normalized)),
            normalized,
            "{label}"
        );
        let mut full: Vec<&str> = if partial {
            vec!["user", "function_call:w", weather, "message"]
        } else {
            vec![
                "assistant",
                "message",
                "assistant",
                "function_call:w",
                weather,
            ]
        };
        full.extend([
            "function_call:h",
            transfer,
            "function_call:d",
            "function_call_output:d=deleted /tmp/x",
            "message",
        ]);
        assert_eq!(briefs(&done.to_input_list()), full, "{label}");
        assert_eq!(
            stored(session.get_items(None).await.unwrap()),
            store,
            "{label}"
        );
    }
}

#[tokio::test]
async fn a_filter_that_reorders_earlier_items_keeps_their_original_order() {
    fn reverse(mut data: HandoffInputData) -> HandoffInputData {
        data.pre_handoff_items.reverse();
        data
    }
    for json in [false, true] {
        let b = Arc::new(
            Agent::<()>::new("b")
                .with_tool(tool("danger", "ran", true))
                .with_model_instance(model(vec![
                    vec![call("danger", "d")],
                    vec![assistant_message("bye")],
                ])),
        );
        let agent = Agent::<()>::new("a")
            .with_tool(tool("safe", "ok", false))
            .with_handoff(Handoff::new(b).with_input_filter(reverse))
            .with_model_instance(model(vec![
                vec![call("safe", "s")],
                vec![function_call_with_id("transfer_to_b", "{}", "h")],
            ]));
        let paused = Runner::run(&agent, "go").await.unwrap();
        let done = approve_and_resume(&agent, &paused, json).await;
        let history = [
            "tool_call:s",
            "tool_call_output:s=ok",
            "handoff_call:h",
            "handoff_output:h={\"assistant\": \"b\"}",
            "tool_call:d",
            "tool_approval:d",
            "tool_call_output:d=ran",
            "message_output",
        ];
        assert_eq!(names(&done.new_items), history, "json={json}");
        let saved = done.to_state().to_json().unwrap();
        assert_eq!(listed(&saved, "session_items"), history);
        // The next agent saw the filter's order.
        assert_eq!(
            input_kinds(&done.to_input_list_with(ToInputListMode::Normalized))[..3],
            ["user", "function_call_output:s", "function_call:s"]
        );
    }
}

#[test]
fn the_transfer_message_is_written_as_python_writes_it() {
    assert_eq!(
        Handoff::<()>::get_transfer_message("History Tutor"),
        r#"{"assistant": "History Tutor"}"#
    );
    assert_eq!(
        Handoff::<()>::get_transfer_message("Café \"b\""),
        r#"{"assistant": "Caf\u00e9 \"b\""}"#
    );
}
