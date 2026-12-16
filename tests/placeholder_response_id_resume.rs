//! The SDK's placeholder response id (`__fake_id__`, given to responses that come from a
//! non-Responses API) is never a provider id. A run state saved by an older streamed run could
//! carry it as the response chain to continue from and as a saved turn's id; restoring such a
//! state continues from the latest real id, or starts a new chain.

use std::sync::Arc;

use openai_agents_sdk::models::FAKE_RESPONSES_ID;
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, RunState, Runner};
use serde_json::{Value, json};

fn confirm() -> FunctionTool<()> {
    FunctionTool::new("confirm", "Confirm.", |_c, _a: Value| async move {
        Ok("ok".to_string())
    })
    .with_needs_approval(true)
}

/// Python: `test_resume_legacy_streamed_placeholder_uses_last_available_response_id`.
#[tokio::test]
async fn a_saved_placeholder_chain_resumes_from_the_last_real_response_id() {
    for with_handoff in [true, false] {
        openai_agents_sdk::tracing::set_tracing_disabled(true);
        let model = Arc::new(FakeModel::new());
        let delegate = Arc::new(
            Agent::<()>::new("delegate")
                .with_tool(confirm())
                .with_model_instance(model.clone()),
        );
        let triage = Arc::new(
            Agent::<()>::new("triage")
                .with_handoff(delegate.clone())
                .with_model_instance(model.clone()),
        );
        if with_handoff {
            model.add_turn(vec![function_call_with_id(
                "transfer_to_delegate",
                "{}",
                "handoff",
            )]);
        }
        model.add_turn(vec![function_call_with_id("confirm", "{}", "confirm")]);
        model.add_turn(vec![assistant_message("done")]);
        let start = if with_handoff { &triage } else { &delegate };

        let paused = Runner::run_with_options(
            start,
            "hello",
            RunOptions::new(()).previous_response_id("resp-seed"),
        )
        .await
        .unwrap();
        let mut payload = paused.to_state().to_json().unwrap();
        // An older streamed run saved the placeholder in both the turn and the chain.
        payload["previous_response_id"] = json!(FAKE_RESPONSES_ID);
        let responses = payload["model_responses"].as_array_mut().unwrap();
        responses.last_mut().unwrap()["response_id"] = json!(FAKE_RESPONSES_ID);

        let mut state = RunState::from_json(payload).unwrap();
        let expected = with_handoff.then(|| "resp_fake_1".to_string());
        assert_eq!(state.previous_response_id, expected, "{with_handoff}");
        assert_eq!(
            state.model_responses.last().unwrap().response_id,
            None,
            "{with_handoff}"
        );
        let pending = state.get_interruptions()[0].clone();
        state.approve(&pending, false);
        let resumed = Runner::run(start, state).await.unwrap();
        assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
        assert_eq!(
            model.last_call().unwrap().previous_response_id,
            expected,
            "{with_handoff}"
        );
    }
}

/// Python: `test_resume_legacy_pending_write_skips_placeholder_compaction`, at the state level:
/// a pending session write that saved the placeholder id restores without one.
#[test]
fn a_pending_session_write_drops_a_saved_placeholder_id() {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call_with_id("confirm", "{}", "confirm")]);
    let agent = Agent::<()>::new("agent")
        .with_tool(confirm())
        .with_model_instance(model);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let paused = runtime.block_on(Runner::run(&agent, "hello")).unwrap();
    let mut payload = paused.to_state().to_json().unwrap();
    payload["pending_session_write"] = json!({
        "session_id": "legacy-write",
        "items": [{"role": "user", "content": "hello"}],
        "before": null,
        "persisted_count": 0,
        "response_id": FAKE_RESPONSES_ID,
    });
    let restored = RunState::from_json(payload);
    let Ok(state) = restored else {
        // The pending write shape is validated; a placeholder id must never be the reason a
        // state cannot load.
        panic!("{:?}", restored.err());
    };
    assert_eq!(
        state
            .pending_session_write
            .as_ref()
            .and_then(|w| w.get("response_id"))
            .cloned(),
        Some(Value::Null)
    );
}
