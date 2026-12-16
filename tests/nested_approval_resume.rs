//! Resuming serialized runs whose pending approvals belong to an agent running as a tool.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::items::RunInput;
use openai_agents_sdk::memory::{InMemorySession, Session};
use openai_agents_sdk::result::RunResult;
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{
    Agent, AgentsError, GuardrailFunctionOutput, OutputGuardrail, RunState, Runner,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Label {
    label: String,
}

async fn run_mode(
    agent: &Arc<Agent<()>>,
    input: impl Into<RunInput>,
    session: &Arc<InMemorySession>,
    streamed: bool,
) -> Result<RunResult<()>, AgentsError> {
    let options = RunOptions::new(()).session(session.clone() as Arc<dyn Session>);
    if !streamed {
        return Runner::run_with_options(agent.clone(), input, options).await;
    }
    let mut stream = Runner::run_streamed_with_options(agent.clone(), input, options);
    let mut error = None;
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while let Some(ev) = events.next().await {
            if let Err(e) = ev {
                error = Some(e);
            }
        }
    }
    match error {
        Some(e) => Err(e),
        None => Ok(stream.into_result().expect("finished")),
    }
}

/// A child approval is owned by the nested run, not by the parent's history; a schema 1.22+
/// checkpoint records that, so a parent output guardrail can still prove the response boundary.
/// An older checkpoint, or one whose nested run state is missing, cannot.
#[tokio::test]
async fn serialized_nested_approval_resumes_under_a_parent_output_guardrail() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for streamed in [false, true] {
        let executed = Arc::new(Mutex::new(Vec::<String>::new()));
        let guarded = Arc::new(Mutex::new(Vec::<String>::new()));
        let child_model = Arc::new(FakeModel::new());
        let parent_model = Arc::new(FakeModel::new());
        for label in ["alpha", "beta"] {
            // The second child call reuses the ID of the parent's first, completed call.
            let child_call = if label == "beta" {
                "outer-alpha"
            } else {
                "inner-alpha"
            };
            child_model.add_turn(vec![function_call_with_id(
                "check",
                json!({"label": label}).to_string(),
                child_call,
            )]);
            child_model.add_turn(vec![assistant_message(label)]);
            parent_model.add_turn(vec![function_call_with_id(
                "ask",
                json!({"input": label}).to_string(),
                format!("outer-{label}"),
            )]);
        }
        parent_model.add_turn(vec![assistant_message("done")]);
        let log = executed.clone();
        let check = FunctionTool::new("check", "Check a label", move |_c, a: Label| {
            let log = log.clone();
            async move {
                log.lock().unwrap().push(a.label.clone());
                Ok(a.label)
            }
        })
        .with_needs_approval(true);
        let child = Agent::<()>::new("child")
            .with_model_instance(child_model.clone())
            .with_tool(check);
        let seen = guarded.clone();
        let parent = Arc::new(
            Agent::<()>::new("parent")
                .with_model_instance(parent_model.clone())
                .with_tool(child.as_tool("ask", "Check a label"))
                .with_output_guardrail(OutputGuardrail::new("guard", move |_c, _a, o: Value| {
                    let seen = seen.clone();
                    async move {
                        seen.lock()
                            .unwrap()
                            .push(o.as_str().unwrap_or_default().to_string());
                        Ok(GuardrailFunctionOutput::new(Value::Null, false))
                    }
                })),
        );
        let session = Arc::new(InMemorySession::new("nested"));

        let mut result = run_mode(&parent, "Check alpha and beta", &session, streamed)
            .await
            .unwrap();
        for (index, label) in ["alpha", "beta"].into_iter().enumerate() {
            let json = result.to_state().to_json().unwrap();
            let mut state = RunState::from_json(json.clone()).expect(label);
            let pending = state.get_interruptions();
            assert_eq!(pending.len(), 1, "streamed={streamed}");
            assert_eq!(pending[0].agent, "child");
            let expected_call = if label == "alpha" {
                "inner-alpha"
            } else {
                "outer-alpha"
            };
            assert_eq!(pending[0].call_id(), expected_call);
            assert_eq!(*executed.lock().unwrap(), ["alpha", "beta"][..index]);
            if label == "beta" {
                let mut legacy = json.clone();
                legacy["$schemaVersion"] = json!("1.21");
                let mut old_state = RunState::from_json(legacy).unwrap();
                let old_pending = old_state.get_interruptions();
                old_state.approve(&old_pending[0], false);
                let err = run_mode(&parent, old_state, &session, streamed)
                    .await
                    .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("current response boundary cannot be proven"),
                    "{err}"
                );
                let mut missing_child = json.clone();
                // The paused child run is what owns the approval; without it nothing does.
                missing_child["rust"]["nested_agent_tool_states"]
                    .as_object_mut()
                    .unwrap()
                    .clear();
                let unowned = RunState::from_json(missing_child).unwrap();
                let err = run_mode(&parent, unowned, &session, streamed)
                    .await
                    .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("current response boundary cannot be proven"),
                    "{err}"
                );
                assert_eq!(*executed.lock().unwrap(), ["alpha"]);
            }
            state.approve(&pending[0], false);
            result = run_mode(&parent, state, &session, streamed).await.unwrap();
        }
        assert_eq!(result.final_output_text().as_deref(), Some("done"));
        assert_eq!(*executed.lock().unwrap(), ["alpha", "beta"]);
        assert_eq!(*guarded.lock().unwrap(), ["done"]);
        let calls: Vec<String> = session
            .get_items(None)
            .await
            .unwrap()
            .iter()
            .filter(|i| i.0["type"] == "function_call")
            .map(|i| i.0["name"].as_str().unwrap_or_default().to_string())
            .collect();
        assert_eq!(calls, ["ask", "ask"], "streamed={streamed}");
    }
}
