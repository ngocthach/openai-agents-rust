//! Each apply_patch editor operation carries the id of the tool call it came from, so an editor
//! can correlate its work with the call (for logging or an approval UI).

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use openai_agents_sdk::editor::{ApplyPatchEditor, ApplyPatchOperation, ApplyPatchResult};
use openai_agents_sdk::items::OutputItem;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::ApplyPatchTool;
use openai_agents_sdk::{Agent, Runner};
use serde_json::json;

/// Each applied operation's path and call id.
type Applied = Arc<Mutex<Vec<(String, Option<String>)>>>;

#[derive(Clone, Default)]
struct RecordingEditor(Applied);

impl RecordingEditor {
    fn record(&self, op: &ApplyPatchOperation) -> openai_agents_sdk::Result<ApplyPatchResult> {
        self.0
            .lock()
            .unwrap()
            .push((op.path.clone(), op.call_id.clone()));
        Ok(ApplyPatchResult::completed("ok"))
    }

    fn seen(&self) -> Vec<(String, Option<String>)> {
        self.0.lock().unwrap().clone()
    }
}

#[async_trait]
impl ApplyPatchEditor for RecordingEditor {
    async fn create_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        self.record(op)
    }
    async fn update_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        self.record(op)
    }
    async fn delete_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        self.record(op)
    }
}

async fn run_with(editor: &RecordingEditor, call: OutputItem) {
    let model = Arc::new(FakeModel::new());
    model.add_turns(vec![vec![call], vec![assistant_message("done")]]);
    let agent = Agent::<()>::new("patcher")
        .with_model_instance(model)
        .with_tool(ApplyPatchTool::new(editor.clone()));
    let result = Runner::run(&agent, "patch").await.unwrap();
    assert_eq!(result.final_output_text().as_deref(), Some("done"));
}

#[tokio::test]
async fn every_operation_of_a_call_carries_its_call_id() {
    let editor = RecordingEditor::default();
    run_with(
        &editor,
        OutputItem::from_value(json!({
            "type": "apply_patch_call", "call_id": "call_patch", "status": "completed",
            "operations": [
                {"type": "create_file", "path": "a.md", "diff": "+a\n"},
                {"type": "delete_file", "path": "b.md"},
            ],
        })),
    )
    .await;
    assert_eq!(
        editor.seen(),
        [
            ("a.md".to_string(), Some("call_patch".to_string())),
            ("b.md".to_string(), Some("call_patch".to_string())),
        ]
    );
}

#[tokio::test]
async fn a_fallback_call_keeps_its_own_id_over_one_in_the_payload() {
    let editor = RecordingEditor::default();
    run_with(
        &editor,
        function_call_with_id(
            "apply_patch",
            r#"{"type": "update_file", "path": "c.md", "diff": "-a\n+b\n", "call_id": "spoofed"}"#,
            "call_fallback",
        ),
    )
    .await;
    assert_eq!(
        editor.seen(),
        [("c.md".to_string(), Some("call_fallback".to_string()))]
    );
}

/// Python: `test_apply_patch_call_id_survives_approval_resume`: the approval check and the
/// editor both see the enclosing call's id, never an id inside the payload, across a restore.
#[tokio::test]
async fn the_call_id_survives_an_approval_and_restore() {
    let approvals = Arc::new(Mutex::new(Vec::new()));
    let seen = approvals.clone();
    let editor = RecordingEditor::default();
    let tool = ApplyPatchTool::new(editor.clone()).with_needs_approval_fn(
        move |_ctx, op: ApplyPatchOperation, call_id: String| {
            seen.lock().unwrap().push((op.call_id.clone(), call_id));
            async { true }
        },
    );
    let input = json!({
        "call_id": "input",
        "operations": [
            {"type": "create_file", "path": "a.txt", "diff": "+a\n", "call_id": "nested"},
            {"type": "delete_file", "path": "b.txt"},
        ],
    });
    let model = Arc::new(FakeModel::new());
    model.add_turns(vec![
        vec![OutputItem::from_value(json!({
            "type": "custom_tool_call", "name": "apply_patch", "call_id": "outer",
            "input": input.to_string(),
        }))],
        vec![assistant_message("done")],
    ]);
    let agent = Agent::<()>::new("patcher")
        .with_model_instance(model)
        .with_tool(tool);

    let result = Runner::run(&agent, "edit the files").await.unwrap();
    assert!(editor.seen().is_empty());
    let mut state =
        openai_agents_sdk::RunState::from_json(result.to_state().to_json().unwrap()).unwrap();
    let pending = state.get_interruptions()[0].clone();
    state.approve(&pending, false);
    let resumed = Runner::run(&agent, state).await.unwrap();

    assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    assert_eq!(
        *approvals.lock().unwrap(),
        [(Some("outer".to_string()), "outer".to_string())]
    );
    assert_eq!(
        editor.seen(),
        [
            ("a.txt".to_string(), Some("outer".to_string())),
            ("b.txt".to_string(), Some("outer".to_string())),
        ]
    );
}
