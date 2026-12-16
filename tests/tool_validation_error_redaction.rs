//! A tool argument or output validation failure that ends a run carries the run's data
//! (`run_data`) only when tool data may be logged: under tool-data redaction the error carries
//! nothing from the run, as Python marks it data-redacted.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use openai_agents_sdk::editor::{ApplyPatchEditor, ApplyPatchOperation, ApplyPatchResult};
use openai_agents_sdk::testing::{FakeModel, function_call_with_id};
use openai_agents_sdk::tool::{ApplyPatchTool, FunctionTool, Tool};
use openai_agents_sdk::{Agent, AgentsError, Runner};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct InputArgs {
    #[allow(dead_code)]
    value: i64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
struct Output {
    value: i64,
}

struct UnusedEditor;

#[async_trait]
impl ApplyPatchEditor for UnusedEditor {
    async fn create_file(
        &self,
        _: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        unreachable!("the call never parses")
    }
    async fn update_file(
        &self,
        _: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        unreachable!("the call never parses")
    }
    async fn delete_file(
        &self,
        _: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        unreachable!("the call never parses")
    }
}

/// The tool, the arguments the model sends it, and the message the run fails with.
fn scenario(kind: &str) -> (Tool<()>, &'static str, &'static str, &'static str) {
    let input_tool = || {
        FunctionTool::new(
            "input_tool",
            "Takes a number",
            |_ctx, args: InputArgs| async move { Ok(args.value.to_string()) },
        )
        .without_failure_error_function()
    };
    match kind {
        "input-json" => (
            input_tool().into(),
            "input_tool",
            "{",
            "Invalid JSON input for tool",
        ),
        "input-shape" => (
            input_tool().into(),
            "input_tool",
            "[]",
            "Invalid JSON input for tool",
        ),
        "input-validation" => (
            input_tool().into(),
            "input_tool",
            r#"{"value":"ordinary synthetic value"}"#,
            "Invalid JSON input for tool",
        ),
        "typed-output" => (
            FunctionTool::new(
                "output_tool",
                "Returns a value",
                |_ctx, _args: Value| async { Ok(json!({"value": "ordinary synthetic value"})) },
            )
            .with_output_type::<Output>()
            .unwrap()
            .without_failure_error_function()
            .into(),
            "output_tool",
            "{}",
            "returned an output that does not match",
        ),
        "patch-function" => (
            ApplyPatchTool::new(UnusedEditor).into(),
            "apply_patch",
            "{",
            "Invalid apply_patch input JSON",
        ),
        other => unreachable!("{other}"),
    }
}

/// Python's `test_runner_validation_error_redaction_contract`.
#[tokio::test]
async fn validation_errors_carry_run_data_only_when_tool_data_is_logged() {
    for redacted in [false, true] {
        openai_agents_sdk::debug::set_dont_log_tool_data(redacted);
        for kind in [
            "input-json",
            "input-shape",
            "input-validation",
            "typed-output",
            "patch-function",
        ] {
            for streamed in [false, true] {
                let case = format!("{kind} streamed={streamed} redacted={redacted}");
                let (tool, name, arguments, expected) = scenario(kind);
                let model = Arc::new(FakeModel::new());
                model.add_turn(vec![function_call_with_id(name, arguments, "call")]);
                let agent = Agent::<()>::new("synthetic")
                    .with_model_instance(model)
                    .with_tool(tool);

                let error = if streamed {
                    let mut result = Runner::run_streamed(&agent, "ordinary input");
                    let mut failure = None;
                    let mut events = std::pin::pin!(result.stream_events());
                    while let Some(event) = events.next().await {
                        if let Err(error) = event {
                            failure = Some(error);
                        }
                    }
                    failure.expect(&case)
                } else {
                    Runner::run(&agent, "ordinary input")
                        .await
                        .expect_err(&case)
                };

                assert!(error.to_string().contains(expected), "{case}: {error}");
                assert!(
                    matches!(
                        error,
                        AgentsError::ModelBehaviorError { .. } | AgentsError::UserError { .. }
                    ),
                    "{case}: {error:?}"
                );
                match error.run_data() {
                    Some(details) => {
                        assert!(!redacted, "{case}: a redacted error carried run data");
                        assert_eq!(details.input.len(), 1, "{case}");
                    }
                    None => assert!(redacted, "{case}: run data is missing"),
                }
            }
        }
    }
}
