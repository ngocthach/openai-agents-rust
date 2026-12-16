//! What a resume checks about a serialized run state against the agent graph it is given.

use std::sync::Arc;

use openai_agents_sdk::testing::{FakeModel, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, RunState, Runner};
use serde_json::{Value, json};

fn approval_tool() -> FunctionTool<()> {
    FunctionTool::new("approve_me", "needs approval", |_c, _a: Value| async {
        Ok("approved".to_string())
    })
    .with_needs_approval(true)
}

/// A serialized function approval whose owning agent is gone from the graph is reported, not
/// silently dropped or applied to another agent.
#[tokio::test]
async fn missing_function_approval_owner_is_a_user_error() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call_with_id("approve_me", "{}", "call-1")]);
    let reviewer = Agent::<()>::new("Reviewer").with_model_instance(model.clone());
    let desk = Agent::<()>::new("Desk")
        .with_model_instance(model.clone())
        .with_tool(approval_tool())
        .with_handoff(reviewer.clone());
    let first = Runner::run(desk.clone(), "go").await.unwrap();
    let mut state = first.to_state();
    let pending = state.get_interruptions();
    state.approve(&pending[0], true);
    let mut json = state.to_json().unwrap();
    // Re-file the decision under the handoff target, which owns it in this snapshot.
    let approvals = json["context"]["function_tool_approvals"]
        .as_array_mut()
        .unwrap();
    assert!(!approvals.is_empty(), "{json}");
    for entry in approvals {
        entry["agent"] = json!({"name": "Reviewer"});
    }

    // While the owner is in the graph the snapshot resumes; the decision is the owner's, so
    // the desk's own call asks again.
    let resumed = Runner::run(desk.clone(), RunState::from_json(json.clone()).unwrap())
        .await
        .unwrap();
    assert_eq!(resumed.interruptions.len(), 1);

    let updated_desk = Agent::<()>::new("Desk")
        .with_model_instance(model.clone())
        .with_tool(approval_tool());
    let err = Runner::run(updated_desk, RunState::from_json(json).unwrap())
        .await
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "Function approval owner is absent from the restored graph."
    );
}
