//! When one operation of a multi-operation apply_patch call fails, the model still sees what the
//! operations before it reported, followed by the error.

use std::sync::Arc;

use async_trait::async_trait;
use openai_agents_sdk::editor::{ApplyPatchEditor, ApplyPatchOperation, ApplyPatchResult};
use openai_agents_sdk::items::{OutputItem, RunItemKind};
use openai_agents_sdk::testing::{FakeModel, assistant_message};
use openai_agents_sdk::tool::ApplyPatchTool;
use openai_agents_sdk::{Agent, AgentsError, Runner};
use serde_json::json;

/// Creates and updates succeed with a message; deleting fails with an error.
struct PartlyFailingEditor;

#[async_trait]
impl ApplyPatchEditor for PartlyFailingEditor {
    async fn create_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        Ok(ApplyPatchResult::completed(format!("created {}", op.path)))
    }
    async fn update_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        Ok(ApplyPatchResult::completed(format!("updated {}", op.path)))
    }
    async fn delete_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        Err(AgentsError::other(format!("cannot delete {}", op.path)))
    }
}

/// The output half of Python's `test_patch_change_between_operations_has_explicit_failure_without_replay`.
#[tokio::test]
async fn a_failed_operation_keeps_the_earlier_outputs() {
    let model = Arc::new(FakeModel::new());
    model.add_turns(vec![
        vec![OutputItem::from_value(json!({
            "type": "apply_patch_call", "call_id": "call_patch", "status": "completed",
            "operations": [
                {"type": "create_file", "path": "a.md", "diff": "+a\n"},
                {"type": "update_file", "path": "b.md", "diff": "+b\n"},
                {"type": "delete_file", "path": "c.md"},
                {"type": "create_file", "path": "d.md", "diff": "+d\n"},
            ],
        }))],
        vec![assistant_message("done")],
    ]);
    let agent = Agent::<()>::new("patcher")
        .with_model_instance(model)
        .with_tool(ApplyPatchTool::new(PartlyFailingEditor));

    let result = Runner::run(&agent, "patch").await.unwrap();

    let output = result
        .new_items
        .iter()
        .find_map(|item| match &item.kind {
            RunItemKind::ToolCallOutput { raw_item, .. } => Some(raw_item.clone()),
            _ => None,
        })
        .expect("the call has an output");
    assert_eq!(output["status"], "failed");
    let text = output["output"].as_str().expect("output text");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[..2], ["created a.md", "updated b.md"], "{text}");
    assert!(lines[2].contains("cannot delete c.md"), "{text}");
    assert_eq!(
        lines.len(),
        3,
        "the operation after the failure never ran: {text}"
    );
}
