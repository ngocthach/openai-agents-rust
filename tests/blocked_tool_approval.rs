//! `RunState::get_blocked_tool_approval_call_id` tells an app which pending approvals cannot run
//! again: their invocation was marked as started but its output was never committed. It only
//! reads the state.

use std::sync::Arc;

use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, RunState, Runner};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Label {
    label: String,
}

fn check_tool() -> FunctionTool<()> {
    FunctionTool::new("check", "Check a label", |_c, a: Label| async move {
        Ok(a.label)
    })
    .with_needs_approval(true)
}

/// A run paused on one local approval, `local-1`.
async fn local_state() -> RunState {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call_with_id(
        "check",
        json!({"label": "a"}).to_string(),
        "local-1",
    )]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Arc::new(
        Agent::<()>::new("local")
            .with_model_instance(model)
            .with_tool(check_tool()),
    );
    let result = Runner::run_with_options(agent, "go", RunOptions::new(()))
        .await
        .unwrap();
    RunState::from_json(result.to_state().to_json().unwrap()).unwrap()
}

/// A run paused on a grandchild's approval (`leaf`), raised through two agent tools: the
/// parent's `outer` call runs `middle`, whose `inner` call runs `leaf_agent`.
async fn nested_state() -> RunState {
    let leaf_model = Arc::new(FakeModel::new());
    leaf_model.add_turn(vec![function_call_with_id(
        "check",
        json!({"label": "deep"}).to_string(),
        "leaf",
    )]);
    leaf_model.add_turn(vec![assistant_message("deep")]);
    let middle_model = Arc::new(FakeModel::new());
    middle_model.add_turn(vec![function_call_with_id(
        "ask_leaf",
        json!({"input": "deep"}).to_string(),
        "inner",
    )]);
    middle_model.add_turn(vec![assistant_message("middle")]);
    let parent_model = Arc::new(FakeModel::new());
    parent_model.add_turn(vec![function_call_with_id(
        "ask_middle",
        json!({"input": "deep"}).to_string(),
        "outer",
    )]);
    parent_model.add_turn(vec![assistant_message("done")]);

    let leaf = Agent::<()>::new("leaf_agent")
        .with_model_instance(leaf_model)
        .with_tool(check_tool());
    let middle = Agent::<()>::new("middle")
        .with_model_instance(middle_model)
        .with_tool(leaf.as_tool("ask_leaf", "Ask the leaf"));
    let parent = Arc::new(
        Agent::<()>::new("parent")
            .with_model_instance(parent_model)
            .with_tool(middle.as_tool("ask_middle", "Ask the middle")),
    );
    let result = Runner::run_with_options(parent, "go", RunOptions::new(()))
        .await
        .unwrap();
    RunState::from_json(result.to_state().to_json().unwrap()).unwrap()
}

/// Mark `call_id` as started without output in `state`'s invocation ledger.
fn mark_started(state: &mut RunState, call_id: &str) {
    let known: Vec<String> = state.tool_invocations.keys().cloned().collect();
    let record = state
        .tool_invocations
        .get_mut(call_id)
        .unwrap_or_else(|| panic!("{call_id} is not in the ledger: {known:?}"));
    record.executed = true;
    record.completed = false;
}

/// Apply `change` to the nested state parked under `path` (outer call ids, outermost first).
fn edit_nested(state: &mut RunState, path: &[&str], change: &dyn Fn(&mut RunState)) {
    let (first, rest) = path.split_first().unwrap();
    let value = state
        .nested_agent_tool_states
        .get_mut(*first)
        .expect("parked");
    let mut nested = RunState::from_json(value.clone()).unwrap();
    if rest.is_empty() {
        change(&mut nested);
    } else {
        edit_nested(&mut nested, rest, change);
    }
    *value = nested.to_json().unwrap();
}

/// Python's `test_unblocked_approval_does_not_imply_success_and_stale_item_raises` and the local
/// leg of `test_marker_before_tool_body_is_blocked_without_claiming_body_ran`.
#[tokio::test]
async fn a_local_approval_is_blocked_only_once_marked_started_without_output() {
    let mut state = local_state().await;
    let pending = state.get_interruptions();
    assert_eq!(pending.len(), 1);
    let item = &pending[0];

    assert_eq!(state.get_blocked_tool_approval_call_id(item).unwrap(), None);

    mark_started(&mut state, "local-1");
    let before = state.to_json().unwrap();
    assert_eq!(
        state.get_blocked_tool_approval_call_id(item).unwrap(),
        Some("local-1".to_string())
    );
    assert_eq!(
        state.to_json().unwrap(),
        before,
        "inspection changes nothing"
    );

    // Committed output means the call finished; it is not blocked.
    state.tool_invocations.get_mut("local-1").unwrap().completed = true;
    assert_eq!(state.get_blocked_tool_approval_call_id(item).unwrap(), None);

    // An item that is no longer pending cannot be inspected.
    let mut stale = item.clone();
    stale.raw_item.call_id = "gone".to_string();
    let error = state.get_blocked_tool_approval_call_id(&stale).unwrap_err();
    assert!(
        error.to_string().contains("not a current pending approval"),
        "{error}"
    );
}

/// A ledger record that disagrees with the pending call's identity is ambiguous, not blocked.
#[tokio::test]
async fn a_mismatched_ledger_record_is_refused() {
    let mut state = local_state().await;
    let item = state.get_interruptions().remove(0);
    let record = state.tool_invocations.get_mut("local-1").unwrap();
    record.executed = true;
    record.fingerprint = "0".repeat(64);
    let error = state.get_blocked_tool_approval_call_id(&item).unwrap_err();
    assert!(error.to_string().contains("ambiguous"), "{error}");
}

/// Python's `test_blocked_approval_identifies_outer_call_without_changing_state` and
/// `test_nested_approval_inspection_reuses_descendant_resolution`: a grandchild's blocked
/// approval names the parent's own agent-tool call, the one this state can act on.
#[tokio::test]
async fn a_nested_approval_names_the_enclosing_call_of_this_run() {
    let mut state = nested_state().await;
    let pending = state.get_interruptions();
    assert_eq!(pending.len(), 1, "{pending:?}");
    let item = &pending[0];
    assert_eq!(item.call_id(), "leaf");

    assert_eq!(state.get_blocked_tool_approval_call_id(item).unwrap(), None);

    // The parent's own ledger says nothing about the grandchild's call.
    state.tool_invocations.remove("leaf");
    edit_nested(&mut state, &["outer", "inner"], &|leaf: &mut RunState| {
        mark_started(leaf, "leaf")
    });
    let before: Value = state.to_json().unwrap();
    assert_eq!(
        state.get_blocked_tool_approval_call_id(item).unwrap(),
        Some("outer".to_string())
    );
    assert_eq!(
        state.to_json().unwrap(),
        before,
        "inspection changes nothing"
    );
}

/// Python's `test_same_leaf_call_id_in_distinct_children_is_not_conflated`: two sibling agent
/// tools whose children both used the call id `leaf` are told apart by their own ledgers.
#[tokio::test]
async fn the_same_leaf_call_id_in_sibling_children_is_not_conflated() {
    let parent_model = Arc::new(FakeModel::new());
    parent_model.add_turn(vec![
        function_call_with_id("ask_a", json!({"input": "a"}).to_string(), "outer-a"),
        function_call_with_id("ask_b", json!({"input": "b"}).to_string(), "outer-b"),
    ]);
    parent_model.add_turn(vec![assistant_message("done")]);
    let mut parent = Agent::<()>::new("parent").with_model_instance(parent_model);
    for label in ["a", "b"] {
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_with_id(
            "check",
            json!({"label": label}).to_string(),
            "leaf",
        )]);
        model.add_turn(vec![assistant_message(label)]);
        let child = Agent::<()>::new(format!("child_{label}"))
            .with_model_instance(model)
            .with_tool(check_tool());
        parent = parent.with_tool(child.as_tool(format!("ask_{label}"), "Ask a child"));
    }
    let result = Runner::run_with_options(Arc::new(parent), "go", RunOptions::new(()))
        .await
        .unwrap();
    let mut state = RunState::from_json(result.to_state().to_json().unwrap()).unwrap();
    let pending = state.get_interruptions();
    assert_eq!(pending.len(), 2, "{pending:?}");

    state.tool_invocations.remove("leaf");
    edit_nested(&mut state, &["outer-b"], &|child: &mut RunState| {
        mark_started(child, "leaf")
    });
    for item in &pending {
        let expected = (item.agent == "child_b").then(|| "outer-b".to_string());
        assert_eq!(
            state.get_blocked_tool_approval_call_id(item).unwrap(),
            expected,
            "{}",
            item.agent
        );
    }
}
