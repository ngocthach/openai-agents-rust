//! A persistent (`always`) approval decision sets a default for calls without one and also
//! decides its own call exactly, so changing the default later never changes a call that was
//! already decided. Snapshots that store a default use schema 1.26; an older snapshot cannot
//! carry one.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use openai_agents_sdk::editor::{ApplyPatchEditor, ApplyPatchOperation, ApplyPatchResult};
use openai_agents_sdk::items::{OutputItem, RunInput, RunItemKind};
use openai_agents_sdk::result::RunResult;
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::run_config::RunConfig;
use openai_agents_sdk::run_state::CURRENT_SCHEMA_VERSION;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::{ApplyPatchTool, FunctionTool, HostedMCPTool, ShellTool};
use openai_agents_sdk::{Agent, AgentsError, RunState, Runner, ToolUseBehavior};
use serde_json::{Value, json};

type Log = Arc<Mutex<Vec<String>>>;

fn entries(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

fn options() -> RunOptions<()> {
    RunOptions::new(()).run_config(RunConfig::default().with_tracing_disabled(true))
}

async fn run(agent: &Arc<Agent<()>>, input: impl Into<RunInput>, streamed: bool) -> RunResult<()> {
    if !streamed {
        return Runner::run_with_options(agent.clone(), input, options())
            .await
            .unwrap();
    }
    let mut stream = Runner::run_streamed_with_options(agent.clone(), input, options());
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while let Some(event) = events.next().await {
            event.unwrap();
        }
    }
    stream.into_result().expect("finished")
}

fn round_trip(state: &RunState) -> RunState {
    let saved = state.to_json().unwrap();
    assert_eq!(saved["$schemaVersion"], CURRENT_SCHEMA_VERSION);
    RunState::from_json(saved).unwrap()
}

fn tool_outputs(result: &RunResult<()>) -> Vec<String> {
    result
        .new_items
        .iter()
        .filter_map(|item| match &item.kind {
            RunItemKind::ToolCallOutput { output, .. } => Some(match output {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            }),
            _ => None,
        })
        .collect()
}

fn record_tool(executed: &Log, deferred: bool) -> FunctionTool<()> {
    let executed = executed.clone();
    FunctionTool::new("record", "Record a value.", move |_ctx, args: Value| {
        let value = args["value"].as_str().unwrap_or_default().to_string();
        executed.lock().unwrap().push(value.clone());
        async move { Ok(value) }
    })
    .with_needs_approval(true)
    .with_defer_loading(deferred)
}

fn record_call(value: &str, deferred: bool) -> OutputItem {
    let mut call = function_call_with_id("record", json!({ "value": value }).to_string(), value);
    if deferred {
        call = OutputItem::from_value({
            let mut raw = serde_json::to_value(&call).unwrap();
            raw["namespace"] = json!("record");
            raw
        });
    }
    call
}

/// Python: `test_sticky_function_approval_preserves_another_calls_rejection` with a rejection
/// read from a snapshot written before decisions had owners: approving a sibling for good keeps
/// that exact rejection and its message.
#[tokio::test]
async fn a_new_default_keeps_a_rejection_from_an_ownerless_snapshot() {
    let executed: Log = Arc::default();
    let model = Arc::new(FakeModel::new());
    model.add_turns(vec![
        vec![record_call("a", false), record_call("b", false)],
        vec![record_call("c", false)],
        vec![assistant_message("done")],
    ]);
    let agent = Arc::new(
        Agent::<()>::new("agent")
            .with_tool(record_tool(&executed, false))
            .with_model_instance(model),
    );
    let paused = run(&agent, "start", false).await;
    let [a, b] = <[_; 2]>::try_from(paused.interruptions.clone()).expect("two approvals");
    let mut state = paused.to_state();
    state.reject(&a, false, Some("Skip a".into()));
    state.reject(&b, false, Some("Skip b".into()));
    let mut snapshot = state.to_json().unwrap();
    snapshot["$schemaVersion"] = json!("1.17");
    let context = snapshot["context"].as_object_mut().unwrap();
    let saved = context.remove("function_tool_approvals").unwrap();
    let decision = saved[0]["decision"].clone();
    assert!(decision.get("default_decision").is_none());
    context.insert("approvals".into(), json!({ "record": decision }));
    let mut state = RunState::from_json(snapshot).unwrap();
    state.approve(&b, true);
    // A name-only query also prefers the exact rejection to the new default.
    assert_eq!(state.approvals.status("agent", "record", "a"), Some(false));
    assert_eq!(
        state
            .approvals
            .rejection_message("agent", "record", "a")
            .as_deref(),
        Some("Skip a")
    );
    assert_eq!(
        state.approvals.status("agent", "record", "future"),
        Some(true)
    );
    let result = run(&agent, round_trip(&state), false).await;

    assert_eq!(entries(&executed), ["b", "c"]);
    assert_eq!(result.final_output_text().as_deref(), Some("done"));
    assert_eq!(tool_outputs(&result), ["Skip a", "b", "c"]);
}

/// Python: `test_changing_default_preserves_calls_decided_under_previous_default`. A call
/// decided while one default was in force keeps its decision and message after the default
/// changes, also across snapshots and for a deferred tool.
#[tokio::test]
async fn changing_the_default_keeps_calls_decided_under_the_previous_one() {
    for deferred in [false, true] {
        for approve_first in [true, false] {
            let label = format!("deferred={deferred} approve_first={approve_first}");
            let executed: Log = Arc::default();
            let model = Arc::new(FakeModel::new());
            model.add_turns(vec![
                vec![
                    record_call("a", deferred),
                    record_call("b", deferred),
                    record_call("c", deferred),
                ],
                vec![record_call("d", deferred)],
                vec![assistant_message("done")],
            ]);
            let agent = Arc::new(
                Agent::<()>::new("agent")
                    .with_tool(record_tool(&executed, deferred))
                    .with_model_instance(model),
            );
            let paused = run(&agent, "start", false).await;
            let [a, b, c] =
                <[_; 3]>::try_from(paused.interruptions.clone()).expect("three approvals");
            let mut state = paused.to_state();
            if approve_first {
                state.reject(&a, false, Some("Superseded denial".into()));
                state.approve(&a, true);
                state.approve(&b, false);
            } else {
                state.approve(&a, false);
                state.reject(&a, true, Some("Skip a".into()));
                state.reject(&b, false, Some("Skip b".into()));
            }
            let mut state = round_trip(&state);
            if approve_first {
                state.reject(&c, true, Some("Default denial".into()));
            } else {
                state.approve(&c, true);
            }
            let result = run(&agent, round_trip(&state), false).await;

            assert_eq!(
                result.final_output_text().as_deref(),
                Some("done"),
                "{label}"
            );
            let context = &result.context_wrapper;
            assert_eq!(
                context.is_tool_approved("agent", "record", "a"),
                Some(approve_first),
                "{label}"
            );
            assert_eq!(
                context.rejection_message("agent", "record", "a"),
                (!approve_first).then(|| "Skip a".to_string()),
                "{label}"
            );
            if deferred {
                assert_eq!(
                    context.is_tool_approved("agent", "record", "future"),
                    None,
                    "{label}"
                );
            }
            let mut ran = entries(&executed);
            ran.sort();
            let (want_ran, want_outputs) = if approve_first {
                (
                    vec!["a", "b"],
                    vec!["a", "b", "Default denial", "Default denial"],
                )
            } else {
                (vec!["c", "d"], vec!["Skip a", "Skip b", "c", "d"])
            };
            assert_eq!(ran, want_ran, "{label}");
            assert_eq!(tool_outputs(&result), want_outputs, "{label}");
        }
    }
}

#[derive(Default, Clone)]
struct RecordingEditor {
    diffs: Log,
}

#[async_trait]
impl ApplyPatchEditor for RecordingEditor {
    async fn create_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        self.update_file(op).await
    }
    async fn update_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        self.diffs
            .lock()
            .unwrap()
            .push(op.diff.clone().unwrap_or_default());
        Ok(ApplyPatchResult::completed("updated"))
    }
    async fn delete_file(
        &self,
        op: &ApplyPatchOperation,
    ) -> openai_agents_sdk::Result<ApplyPatchResult> {
        self.update_file(op).await
    }
}

/// Python: `test_native_tool_defaults_preserve_other_calls_denials`. Approving one shell call
/// and one patch for good keeps the denial of their siblings.
#[tokio::test]
async fn a_native_tool_default_keeps_another_calls_denial() {
    let shell_calls: Log = Arc::default();
    let shell = {
        let shell_calls = shell_calls.clone();
        ShellTool::new(move |req| {
            shell_calls.lock().unwrap().push(req.data.call_id.clone());
            async { Ok("ok") }
        })
        .with_needs_approval(true)
    };
    let editor = RecordingEditor::default();
    let shell_call = |id: &str| {
        OutputItem::from_value(json!({
            "type": "shell_call", "id": id, "call_id": id, "status": "in_progress",
            "action": {"type": "exec", "commands": ["echo hi"], "timeout_ms": 1000},
        }))
    };
    let patch_call = |id: &str, diff: &str| {
        OutputItem::from_value(json!({
            "type": "apply_patch_call", "call_id": id,
            "operation": {"type": "update_file", "path": "test.md", "diff": diff},
        }))
    };
    let model = Arc::new(FakeModel::new());
    model.add_turns(vec![
        vec![
            shell_call("shell-a"),
            shell_call("shell-b"),
            patch_call("patch-a", "-old\n+a\n"),
            patch_call("patch-b", "-old\n+b\n"),
        ],
        vec![assistant_message("done")],
    ]);
    let agent = Arc::new(
        Agent::<()>::new("agent")
            .with_tool(shell)
            .with_tool(ApplyPatchTool::new(editor.clone()).with_needs_approval(true))
            .with_model_instance(model),
    );
    let paused = run(&agent, "start", false).await;
    let [shell_a, shell_b, patch_a, patch_b] =
        <[_; 4]>::try_from(paused.interruptions.clone()).expect("four approvals");
    let mut state = paused.to_state();
    for (denied, allowed) in [(&shell_a, &shell_b), (&patch_a, &patch_b)] {
        state.reject(denied, false, None);
        state.approve(allowed, true);
    }
    let result = run(&agent, round_trip(&state), false).await;

    assert_eq!(result.final_output_text().as_deref(), Some("done"));
    assert_eq!(entries(&shell_calls), ["shell-b"]);
    assert_eq!(entries(&editor.diffs), ["-old\n+b\n"]);
}

/// Python: `test_hosted_mcp_default_preserves_outgoing_denial_for_other_request`. A hosted MCP
/// default chosen for one request keeps the denial of another, also when that denial was read
/// from a snapshot written before hosted decisions had typed identities.
#[tokio::test]
async fn a_hosted_mcp_default_keeps_another_requests_denial() {
    for legacy in [false, true] {
        let request = |id: &str| {
            OutputItem::from_value(json!({
                "type": "mcp_approval_request", "id": id, "server_label": "server",
                "name": "record", "arguments": "{}",
            }))
        };
        let model = Arc::new(FakeModel::new());
        model.add_turns(vec![
            vec![request("a"), request("b")],
            vec![assistant_message("done")],
        ]);
        let agent = Arc::new(
            Agent::<()>::new("agent")
                .with_tool(HostedMCPTool::<()>::new(json!({
                    "type": "mcp", "server_label": "server",
                    "server_url": "https://server.example/mcp",
                })))
                .with_model_instance(model.clone()),
        );
        let paused = run(&agent, "start", false).await;
        let [a, b] = <[_; 2]>::try_from(paused.interruptions.clone()).expect("two requests");
        let mut state = paused.to_state();
        state.reject(&a, false, Some("Skip a".into()));
        if legacy {
            let mut snapshot = state.to_json().unwrap();
            snapshot["$schemaVersion"] = json!("1.13");
            let context = snapshot["context"].as_object_mut().unwrap();
            context.remove("hosted_mcp_approvals");
            context.remove("tool_invocations");
            context.insert(
                "approvals".into(),
                json!({"record": {
                    "approved": [], "rejected": ["a"], "rejection_messages": {"a": "Skip a"},
                }}),
            );
            state = RunState::from_json(snapshot).unwrap();
        }
        state.approve(&b, true);
        let result = run(&agent, state, false).await;

        assert_eq!(
            result.final_output_text().as_deref(),
            Some("done"),
            "{legacy}"
        );
        let responses: Vec<(Value, Value, Value)> = model
            .calls()
            .last()
            .unwrap()
            .input
            .iter()
            .map(|item| &item.0)
            .filter(|item| item["type"] == "mcp_approval_response")
            .map(|item| {
                (
                    item["approval_request_id"].clone(),
                    item["approve"].clone(),
                    item.get("reason").cloned().unwrap_or(Value::Null),
                )
            })
            .collect();
        assert_eq!(
            responses,
            [
                (json!("a"), json!(false), json!("Skip a")),
                (json!("b"), json!(true), Value::Null),
            ],
            "{legacy}"
        );
    }
}

/// Two worker agents wrapped as tools of a group agent, itself a tool of a parent agent.
fn sibling_approval_agents(executed: &Log) -> Arc<Agent<()>> {
    let worker = |name: &str| {
        let executed = executed.clone();
        let owner = name.to_string();
        let confirm = FunctionTool::new_no_args("confirm", "Confirm", move |_ctx| {
            executed.lock().unwrap().push(owner.clone());
            async { Ok("Confirmed".to_string()) }
        })
        .with_needs_approval(true);
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_with_id("confirm", "{}", "shared")]);
        Agent::<()>::new(name)
            .with_tool(confirm)
            .with_tool_use_behavior(ToolUseBehavior::StopOnFirstTool)
            .with_model_instance(model)
            .as_tool(name, "Confirm")
    };
    let group_model = Arc::new(FakeModel::new());
    group_model.add_turn(vec![
        function_call_with_id("alice", r#"{"input":"go"}"#, "alice"),
        function_call_with_id("bob", r#"{"input":"go"}"#, "bob"),
    ]);
    let group = Agent::<()>::new("Group")
        .with_tool(worker("alice"))
        .with_tool(worker("bob"))
        .with_tool_use_behavior(ToolUseBehavior::StopOnFirstTool)
        .with_model_instance(group_model);
    let parent_model = Arc::new(FakeModel::new());
    parent_model.add_turn(vec![function_call_with_id(
        "group",
        r#"{"input":"go"}"#,
        "parent",
    )]);
    Arc::new(
        Agent::<()>::new("Parent")
            .with_tool(group.as_tool("group", "Ask both workers"))
            .with_tool_use_behavior(ToolUseBehavior::StopOnFirstTool)
            .with_model_instance(parent_model),
    )
}

/// The saved nested run of the agent-tool call `call_id` inside `saved`.
fn nested<'a>(saved: &'a mut Value, call_id: &str) -> &'a mut Value {
    &mut saved["rust"]["nested_agent_tool_states"][call_id]
}

fn user_error(result: Result<RunState, AgentsError>, needle: &str) {
    match result {
        Err(AgentsError::UserError { message, .. }) => {
            assert!(message.contains(needle), "{message}")
        }
        Err(other) => panic!("expected a user error containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected a user error containing {needle:?}"),
    }
}

/// Python: `test_nested_approval_default_requires_a_compatible_schema_on_restore`. Every saved
/// run is written with the current schema, and a snapshot that stores a default cannot claim an
/// older one. Rust keeps the decisions about nested approvals in the outermost run (they reach
/// the nested runs when the run resumes), so that is where the default is checked.
#[tokio::test]
async fn a_nested_approval_default_requires_its_schema_on_restore() {
    let executed: Log = Arc::default();
    let parent = sibling_approval_agents(&executed);
    let paused = run(&parent, "go", false).await;
    let mut state = paused.to_state();
    let items: Vec<_> = state.get_interruptions();
    let by_agent = |name: &str| items.iter().find(|i| i.agent == name).unwrap().clone();
    state.approve(&by_agent("alice"), false);
    state.reject(&by_agent("bob"), true, None);

    let mut saved = state.to_json().unwrap();
    assert_eq!(saved["$schemaVersion"], CURRENT_SCHEMA_VERSION);
    let group = nested(&mut saved, "parent");
    assert_eq!(group["$schemaVersion"], CURRENT_SCHEMA_VERSION);
    for worker in ["alice", "bob"] {
        let worker_state = nested(group, worker);
        assert_eq!(
            worker_state["$schemaVersion"], CURRENT_SCHEMA_VERSION,
            "{worker}"
        );
    }
    let mut older = saved.clone();
    older["$schemaVersion"] = json!("1.25");
    user_error(
        RunState::from_json(older),
        "approval default requires schema 1.26 or later",
    );
    assert!(entries(&executed).is_empty());
    let resumed = run(&parent, RunState::from_json(saved).unwrap(), false).await;
    assert!(resumed.interruptions.is_empty());
    assert_eq!(entries(&executed), ["alice"]);
}

/// An approval default is a boolean on schema 1.26 or later, in the outermost run and in every
/// nested run; the boolean `approved`/`rejected` form of older snapshots still reads as a
/// default and is written back in the current form.
#[tokio::test]
async fn an_approval_default_requires_its_schema() {
    let executed: Log = Arc::default();
    let parent = sibling_approval_agents(&executed);
    let paused = run(&parent, "go", false).await;
    let mut state = paused.to_state();
    let bob = state
        .get_interruptions()
        .into_iter()
        .find(|i| i.agent == "bob")
        .unwrap();
    state.reject(&bob, true, None);
    let saved = state.to_json().unwrap();
    let decision = &saved["context"]["function_tool_approvals"][0]["decision"];
    assert_eq!(decision["default_decision"], false);
    assert_eq!(decision["rejected"], json!(["shared"]));

    for (where_, version, default, error) in [
        ("nested", "1.22", json!(false), Some("requires schema 1.26")),
        ("nested", "1.25", json!(true), Some("requires schema 1.26")),
        (
            "nested",
            CURRENT_SCHEMA_VERSION,
            json!("no"),
            Some("must be a boolean"),
        ),
        ("nested", CURRENT_SCHEMA_VERSION, json!(true), None),
        ("root", "1.25", json!(false), Some("requires schema 1.26")),
        (
            "root",
            CURRENT_SCHEMA_VERSION,
            json!(null),
            Some("must be a boolean"),
        ),
        ("root", CURRENT_SCHEMA_VERSION, json!(false), None),
    ] {
        let label = format!("{where_} {version} {default}");
        let mut edited = saved.clone();
        let node = if where_ == "root" {
            &mut edited
        } else {
            nested(nested(&mut edited, "parent"), "bob")
        };
        node["$schemaVersion"] = json!(version);
        if where_ == "root" {
            node["context"]["function_tool_approvals"][0]["decision"]["default_decision"] = default;
        } else {
            node["context"]["approvals"] =
                json!({"other": {"approved": [], "rejected": [], "default_decision": default}});
        }
        match error {
            Some(needle) => user_error(RunState::from_json(edited), needle),
            None => {
                let again = RunState::from_json(edited).unwrap().to_json().unwrap();
                assert_eq!(again["$schemaVersion"], CURRENT_SCHEMA_VERSION, "{label}");
            }
        }
    }

    // A 1.22 snapshot's boolean form is a default, not a 1.26 field.
    let mut legacy = saved.clone();
    legacy["$schemaVersion"] = json!("1.22");
    legacy["context"]["function_tool_approvals"][0]["decision"] =
        json!({"approved": [], "rejected": true});
    let restored = RunState::from_json(legacy).unwrap();
    let again = restored.to_json().unwrap();
    assert_eq!(again["$schemaVersion"], CURRENT_SCHEMA_VERSION);
    let decision = &again["context"]["function_tool_approvals"][0]["decision"];
    assert_eq!(decision["default_decision"], false);
    assert_eq!(decision["rejected"], json!([]));
    // The read default still rejects bob's call; only alice's undecided call is asked again.
    let resumed = run(&parent, restored, false).await;
    let asked: Vec<&str> = resumed
        .interruptions
        .iter()
        .map(|i| i.agent.as_str())
        .collect();
    assert_eq!(asked, ["alice"]);
    assert!(entries(&executed).is_empty());
}

/// Merging decisions treats the merged-in ones as the later decisions: their default replaces
/// an earlier one, and exact decisions of either side survive.
#[test]
fn merged_decisions_replace_the_earlier_default() {
    use openai_agents_sdk::run_context::{ApprovalRecord, ApprovalsState};
    let record = |default: bool, approved: &[&str], rejected: &[&str]| ApprovalRecord {
        approved_call_ids: approved.iter().map(|id| id.to_string()).collect(),
        rejected_call_ids: rejected.iter().map(|id| id.to_string()).collect(),
        default_decision: Some(default),
        ..ApprovalRecord::default()
    };
    let key = "agent\u{1}record".to_string();
    let mut earlier = ApprovalsState::default();
    earlier.0.insert(key.clone(), record(true, &["a"], &[]));
    let mut later = ApprovalsState::default();
    later.0.insert(key.clone(), record(false, &[], &["b"]));
    earlier.merge(&later);
    assert_eq!(earlier.status("agent", "record", "a"), Some(true));
    assert_eq!(earlier.status("agent", "record", "b"), Some(false));
    assert_eq!(earlier.status("agent", "record", "future"), Some(false));
}
