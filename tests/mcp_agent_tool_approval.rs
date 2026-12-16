//! An agent's own approval policy for its local MCP tools (`MCPConfig::tool_needs_approval`):
//! it is combined with the server's `require_approval`, it binds the tool to the definition it
//! saw, and a call of a bound tool is sent once, only while the server still lists that exact
//! definition.
#![cfg(feature = "mcp")]
#![allow(clippy::field_reassign_with_default)] // one changed field of a default config

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use openai_agents_sdk::agent::{Agent, MCPConfig};
use openai_agents_sdk::mcp::util::get_all_function_tools;
use openai_agents_sdk::mcp::{
    MCPServer, MCPServerConfig, MCPServerStreamableHttp, MCPServerStreamableHttpParams,
    MCPToolApprovalPolicy, RequireApproval,
};
use openai_agents_sdk::run_config::ToolNotFoundBehavior;
use openai_agents_sdk::run_state::RunState;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_full};
use openai_agents_sdk::tool::{FunctionTool, Tool};
use openai_agents_sdk::tool_context::ToolContext;
use openai_agents_sdk::{RunContext, RunOptions, Runner};
use serde_json::{Value, json};

mod mcp_http_mock;
use mcp_http_mock::{Mock, spawn};

/// What an approval callback saw: server name, tool name, tool description.
type Seen = (String, String, Option<String>);

const PER_CALL_DECISION: &str = "Local MCP tool policies require a per-call decision.";

const DEFINITION_UNAVAILABLE: &str =
    "Local MCP tool definition changed or is unavailable. Rediscover the tools.";

fn tool_def(name: &str, description: &str) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
    })
}

/// Three retries without backoff, so an unbound call that fails is sent again.
fn retrying() -> MCPServerConfig {
    let mut config = MCPServerConfig::default();
    config.max_retry_attempts = 3;
    config.retry_backoff_seconds_base = 0.0;
    config
}

async fn server(mock: &Arc<Mock>, config: MCPServerConfig) -> Arc<dyn MCPServer> {
    server_with(mock, config, false).await
}

async fn server_with(mock: &Arc<Mock>, config: MCPServerConfig, renew: bool) -> Arc<dyn MCPServer> {
    let url = spawn(mock.clone()).await;
    let params = MCPServerStreamableHttpParams {
        url,
        renew_expired_session: renew,
        ..Default::default()
    };
    let server = MCPServerStreamableHttp::new("approvals", params).with_config(config);
    server.connect().await.unwrap();
    Arc::new(server)
}

fn agent(server: &Arc<dyn MCPServer>, config: MCPConfig<()>) -> Arc<Agent<()>> {
    Arc::new(
        Agent::new("agent")
            .with_mcp_server(server.clone())
            .with_mcp_config(config),
    )
}

/// The agent's function tools, by exposed name.
async fn tools(agent: &Arc<Agent<()>>) -> HashMap<String, Arc<FunctionTool<()>>> {
    agent
        .get_all_tools(&RunContext::new(()))
        .await
        .unwrap()
        .into_iter()
        .filter_map(|t| match t {
            Tool::Function(f) => Some((f.name.clone(), f)),
            _ => None,
        })
        .collect()
}

async fn needs_approval(tool: &FunctionTool<()>) -> bool {
    tool.try_evaluate_needs_approval(&RunContext::new(()), r#"{"text":"hi"}"#, "call-1")
        .await
        .unwrap()
}

async fn invoke(tool: &FunctionTool<()>) -> openai_agents_sdk::Result<String> {
    let args = r#"{"text":"hi"}"#;
    tool.invoke(
        ToolContext::direct(RunContext::new(()), "agent", &tool.name, args),
        args.to_string(),
    )
    .await
    .map(|output| output.to_json_value().to_string())
}

/// No failure formatter, so a failed call surfaces as an error.
fn config(policy: MCPToolApprovalPolicy<()>) -> MCPConfig<()> {
    let mut config = MCPConfig::default().with_tool_needs_approval(policy);
    config.failure_error_function = None;
    config
}

#[tokio::test]
async fn the_agent_policy_asks_for_every_call_or_leaves_it_to_the_server() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;

    let always = tools(&agent(&server, config(true.into()))).await;
    assert!(needs_approval(&always["echo"]).await);
    let never = tools(&agent(&server, config(false.into()))).await;
    assert!(!needs_approval(&never["echo"]).await);
    let default = tools(&agent(&server, MCPConfig::default())).await;
    assert!(!needs_approval(&default["echo"]).await);
}

#[tokio::test]
async fn a_callback_decides_per_tool_from_the_listed_definition() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([
        tool_def("echo", "Echo"),
        tool_def("other", "Other")
    ]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let seen: Arc<Mutex<Vec<Seen>>> = Arc::default();
    let record = seen.clone();
    let policy = MCPToolApprovalPolicy::callback(move |_ctx, server, tool| {
        record.lock().unwrap().push((
            server.name().to_string(),
            tool.name.clone(),
            tool.description.clone(),
        ));
        async move { tool.name == "echo" }
    });
    let tools = tools(&agent(
        &server,
        config(policy).with_include_server_in_tool_names(true),
    ))
    .await;
    let (echo, other) = (
        &tools["mcp_approvals__echo"],
        &tools["mcp_approvals__other"],
    );
    assert!(needs_approval(echo).await);
    assert!(!needs_approval(other).await);
    // The callback sees the server's own (unprefixed) tool name and definition.
    assert_eq!(
        *seen.lock().unwrap(),
        [
            ("approvals".into(), "echo".into(), Some("Echo".into())),
            ("approvals".into(), "other".into(), Some("Other".into())),
        ]
    );
}

#[tokio::test]
async fn the_server_asking_for_approval_wins_over_the_agent_policy() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([
        tool_def("echo", "Echo"),
        tool_def("other", "Other")
    ]));
    let mut server_config = MCPServerConfig::default();
    server_config.require_approval =
        RequireApproval::PerTool(HashMap::from([("echo".to_string(), true)]));
    let server = server(&mock, server_config).await;
    let consulted = Arc::new(AtomicUsize::new(0));
    let count = consulted.clone();
    let policy = MCPToolApprovalPolicy::callback(move |_ctx, _server, _tool| {
        count.fetch_add(1, Ordering::SeqCst);
        async { false }
    });
    let tools = tools(&agent(&server, config(policy))).await;
    // The server asks: the agent's callback is not consulted.
    assert!(needs_approval(&tools["echo"]).await);
    assert_eq!(consulted.load(Ordering::SeqCst), 0);
    // The server does not ask: the agent's callback decides.
    assert!(!needs_approval(&tools["other"]).await);
    assert_eq!(consulted.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_tool_converted_elsewhere_answers_to_the_consuming_agents_policy() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let converted = get_all_function_tools(
        std::slice::from_ref(&server),
        &MCPConfig::<()>::default(),
        &RunContext::new(()),
        "other-agent",
    )
    .await
    .unwrap();
    let shared = converted[0].as_function().unwrap().clone();

    let consumer = Arc::new(
        Agent::new("agent")
            .with_tool(Tool::Function(shared.clone()))
            .with_mcp_config(config(true.into())),
    );
    let bound = tools(&consumer).await;
    assert!(needs_approval(&bound["echo"]).await);
    // The shared tool itself keeps no agent's policy.
    assert!(!needs_approval(&shared).await);
}

#[tokio::test]
async fn an_approved_call_is_sent_once_and_never_retried() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;

    let bound = tools(&agent(&server, config(true.into()))).await;
    mock.failing_calls.store(10, Ordering::SeqCst);
    assert!(invoke(&bound["echo"]).await.is_err());
    assert_eq!(mock.count("tools/call"), 1);

    // Without the agent policy the same failure is retried.
    let unbound = tools(&agent(&server, config(false.into()))).await;
    let before = mock.count("tools/call");
    assert!(invoke(&unbound["echo"]).await.is_err());
    assert!(mock.count("tools/call") - before > 1);
}

#[tokio::test]
async fn an_approved_call_goes_out_against_the_current_listing() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let bound = tools(&agent(&server, config(true.into()))).await;
    let echo = &bound["echo"];

    // The listing made while collecting the tools is current: no new listing.
    let listings = mock.count("tools/list");
    let output = invoke(echo).await.unwrap();
    assert!(output.contains("ok:sess-1"), "{output}");
    assert_eq!(mock.count("tools/list"), listings);
    assert_eq!(mock.count("tools/call"), 1);

    // An invalidated listing is fetched again; the definition is unchanged, so the call goes.
    server.invalidate_tools_cache().await;
    invoke(echo).await.unwrap();
    assert_eq!(mock.count("tools/list"), listings + 1);
    assert_eq!(mock.count("tools/call"), 2);
}

#[tokio::test]
async fn an_approved_call_is_refused_when_the_definition_changed() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let bound = tools(&agent(&server, config(true.into()))).await;
    let echo = &bound["echo"];

    for listed in [
        json!([tool_def("echo", "Echo, differently")]),
        json!([tool_def("echo", "Echo"), tool_def("echo", "Echo")]),
        json!([]),
    ] {
        mock.set_tools(listed.clone());
        server.invalidate_tools_cache().await;
        let error = invoke(echo).await.unwrap_err();
        assert!(
            error.to_string().contains(DEFINITION_UNAVAILABLE),
            "{listed}: {error}"
        );
        assert_eq!(mock.count("tools/call"), 0, "{listed}");
    }

    // The definition the policy saw comes back: the call goes out again.
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    server.invalidate_tools_cache().await;
    invoke(echo).await.unwrap();
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn a_refused_call_reaches_the_model_through_the_failure_formatter() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let config = MCPConfig::default().with_tool_needs_approval(true);
    let bound = tools(&agent(&server, config)).await;

    mock.set_tools(json!([tool_def("echo", "Echo, differently")]));
    server.invalidate_tools_cache().await;
    // The run goes on: the model is told the tool failed, and nothing was sent.
    let output = invoke(&bound["echo"]).await.unwrap();
    assert!(!output.contains("ok:"), "{output}");
    assert_eq!(mock.count("tools/call"), 0);
}

#[tokio::test]
async fn a_renewed_session_checks_an_approved_call_against_its_digest_first() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server_with(&mock, retrying(), true).await;
    let bound = tools(&agent(&server, config(true.into()))).await;
    let echo = &bound["echo"];

    // Unchanged on the renewed session: sent there, once.
    mock.expire("sess-1");
    assert!(server.call_tool("echo", None).await.is_err());
    let calls = mock.count("tools/call");
    let output = invoke(echo).await.unwrap();
    assert!(output.contains("ok:sess-2"), "{output}");
    assert_eq!(mock.count("tools/call"), calls + 1);

    // Changed on the next renewed session: the approved definition is unavailable.
    mock.set_tools(json!([tool_def("echo", "Echo, differently")]));
    mock.expire("sess-2");
    assert!(server.call_tool("echo", None).await.is_err());
    let calls = mock.count("tools/call");
    let error = invoke(echo).await.unwrap_err();
    assert!(
        error.to_string().contains(DEFINITION_UNAVAILABLE),
        "{error}"
    );
    assert_eq!(mock.count("tools/call"), calls);
}

/// A run of `agent_config`'s agent that calls `echo` once, then answers "done".
async fn interrupted_run(
    server: &Arc<dyn MCPServer>,
    agent_config: MCPConfig<()>,
) -> (Agent<()>, openai_agents_sdk::run_state::RunState) {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call_full(
        "echo",
        r#"{"text":"hi"}"#,
        "call_1",
        None,
        None,
    )]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("agent")
        .with_mcp_server(server.clone())
        .with_mcp_config(agent_config)
        .with_model_instance(model);
    let first = Runner::run(&agent, "call echo").await.unwrap();
    assert_eq!(first.interruptions.len(), 1, "the policy asks for approval");
    (agent, first.to_state())
}

#[tokio::test]
async fn an_approved_call_runs_once_through_the_runner() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let (agent, mut state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let item = state.get_interruptions()[0].clone();
    state.try_approve(&item, false).unwrap();
    mock.failing_calls.store(10, Ordering::SeqCst);
    let resumed = Runner::run(&agent, state).await.unwrap();
    // The failure reached the model instead of being retried.
    assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn a_protected_call_takes_only_a_per_call_decision() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let (_agent, mut state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let item = state.get_interruptions()[0].clone();
    for result in [
        state.try_approve(&item, true),
        state.try_reject(&item, true, None),
    ] {
        let error = result.unwrap_err();
        assert!(error.to_string().contains(PER_CALL_DECISION), "{error}");
    }
}

#[tokio::test]
async fn an_approval_is_not_saved_and_a_restored_run_asks_again() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let (agent, mut state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let item = state.get_interruptions()[0].clone();
    state.try_approve(&item, false).unwrap();

    let saved = state.to_json().unwrap();
    assert_eq!(saved["$schemaVersion"], "1.27");
    assert_eq!(saved["mcp_approval_agents"], json!(["agent"]));
    let binding = &saved["last_processed_response"]["mcp_tool_bindings"]["call_1"];
    assert_eq!(binding.as_array().map(Vec::len), Some(4), "{binding}");
    assert!(
        !saved.to_string().contains("live"),
        "no live grant is written"
    );
    assert_eq!(
        saved["context"]["approvals"],
        json!({}),
        "the approval is not saved"
    );
    assert_eq!(saved["context"]["function_tool_approvals"], json!([]));

    let restored = RunState::from_json(saved.clone()).unwrap();
    let resumed = Runner::run(&agent, restored).await.unwrap();
    assert_eq!(resumed.interruptions.len(), 1, "asked again");
    assert_eq!(mock.count("tools/call"), 0);
}

#[tokio::test]
async fn a_rejection_is_saved_and_holds_after_a_restore() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let (agent, mut state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let item = state.get_interruptions()[0].clone();
    state
        .try_reject(&item, false, Some("not now".into()))
        .unwrap();

    let restored = RunState::from_json(state.to_json().unwrap()).unwrap();
    let resumed = Runner::run(&agent, restored).await.unwrap();
    assert!(resumed.interruptions.is_empty());
    assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    assert_eq!(mock.count("tools/call"), 0);
}

#[tokio::test]
async fn an_approval_recorded_outside_the_live_decision_does_not_approve_the_call() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let (agent, mut state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let item = state.get_interruptions()[0].clone();
    // Written straight to the decisions, as an imported or merged record would be: a sticky
    // default and an exact approval.
    state.approvals.approve(&item, true);
    let resumed = Runner::run(&agent, state).await.unwrap();
    assert_eq!(
        resumed.interruptions.len(),
        1,
        "still waiting for a live decision"
    );
    assert_eq!(mock.count("tools/call"), 0);

    // The live decision on the run's own context approves it.
    let pending = resumed.interruptions[0].clone();
    resumed
        .context_wrapper
        .try_approve_tool(&pending, false)
        .unwrap();
    let finished = Runner::run(&agent, resumed.to_state()).await.unwrap();
    assert_eq!(finished.final_output_text().as_deref(), Some("done"));
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn a_saved_run_resumes_only_with_the_original_policy() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let (_agent, state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let restored = RunState::from_json(state.to_json().unwrap()).unwrap();
    let without_policy = Agent::<()>::new("agent")
        .with_mcp_server(server.clone())
        .with_model_instance(Arc::new(FakeModel::new()));
    let error = Runner::run(&without_policy, restored).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Restore the original local MCP approval policy."),
        "{error}"
    );
}

/// A state the Python SDK wrote (schema 1.27): the call is bound to the definition Python
/// digested, and resuming it on the same tool, listed over a real transport, runs the call
/// once the restored interruption is approved again.
#[tokio::test]
async fn a_python_written_policy_state_resumes_on_the_same_definition() {
    let fixture = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/python_run_state/mcp_policy_interrupted.json"
    ))
    .unwrap();
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("agent")
        .with_mcp_server(server.clone())
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_model_instance(model);

    let mut state = RunState::from_json_str(&fixture).unwrap();
    let item = state.get_interruptions()[0].clone();
    assert!(state.try_approve(&item, true).is_err(), "per-call only");
    state.try_approve(&item, false).unwrap();
    let resumed = Runner::run(&agent, state).await.unwrap();
    assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn a_policy_schema_must_match_its_agent_list_and_bindings() {
    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/python_run_state/mcp_policy_interrupted.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let invalid = |edit: &dyn Fn(&mut Value)| {
        let mut state = fixture.clone();
        edit(&mut state);
        RunState::from_json(state).unwrap_err().to_string()
    };
    // The agent list without the schema, the schema without the list, and a definition-bound
    // call on the older schema.
    let errors = [
        invalid(&|s| s["$schemaVersion"] = json!("1.26")),
        invalid(&|s| {
            s.as_object_mut().unwrap().remove("mcp_approval_agents");
        }),
        invalid(&|s| {
            s["$schemaVersion"] = json!("1.26");
            s.as_object_mut().unwrap().remove("mcp_approval_agents");
        }),
    ];
    for error in errors {
        assert!(
            error.contains("Invalid local MCP approval schema version."),
            "{error}"
        );
    }
    // A run saved on the older schema cannot carry a policy run inside it.
    let error = invalid(&|s| {
        s["$schemaVersion"] = json!("1.26");
        s.as_object_mut().unwrap().remove("mcp_approval_agents");
        let bindings = s["last_processed_response"]["mcp_tool_bindings"]
            .as_object_mut()
            .unwrap();
        for binding in bindings.values_mut() {
            binding.as_array_mut().unwrap().truncate(3);
        }
        s["rust"] = json!({"nested_agent_tool_states": {
            "nested": {"$schemaVersion": "1.27", "mcp_approval_agents": ["agent"]}
        }});
    });
    assert!(
        error.contains("Invalid local MCP approval schema version."),
        "{error}"
    );
    let error = invalid(&|s| s["mcp_approval_agents"] = json!("agent"));
    assert!(
        error.contains("Restore the original local MCP approval policy."),
        "{error}"
    );
}

#[tokio::test]
async fn a_completed_protected_call_id_is_not_run_again() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let model = Arc::new(FakeModel::new());
    let call = || function_call_full("echo", r#"{"text":"hi"}"#, "call_1", None, None);
    model.add_turn(vec![call()]);
    model.add_turn(vec![call()]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("agent")
        .with_mcp_server(server.clone())
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_model_instance(model);
    let first = Runner::run(&agent, "call echo").await.unwrap();
    let mut state = first.to_state();
    let item = state.get_interruptions()[0].clone();
    state.try_approve(&item, false).unwrap();
    let resumed = Runner::run(&agent, state).await.unwrap();
    // The repeated call id names the call already made: it is neither sent nor asked about again.
    assert!(resumed.interruptions.is_empty());
    assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn a_protected_call_id_still_pending_cannot_be_reused_on_the_same_context() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let model = Arc::new(FakeModel::new());
    let call = || function_call_full("echo", r#"{"text":"hi"}"#, "shared", None, None);
    model.add_turn(vec![call()]);
    model.add_turn(vec![call()]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("agent")
        .with_mcp_server(server.clone())
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_model_instance(model);
    let context = RunContext::new(());
    let options = || RunOptions::with_run_context(context.clone());
    let first = Runner::run_with_options(&agent, "one", options())
        .await
        .unwrap();
    assert_eq!(first.interruptions.len(), 1);
    let error = Runner::run_with_options(&agent, "two", options())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("fresh tool call ID"), "{error}");
    assert_eq!(mock.count("tools/call"), 0);
    // The run that issued the request still completes it.
    let mut state = first.to_state();
    let item = state.get_interruptions()[0].clone();
    state.try_approve(&item, false).unwrap();
    let resumed = Runner::run(&agent, state).await.unwrap();
    assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn the_run_context_applies_the_same_per_call_rules() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call_full(
        "echo",
        r#"{"text":"hi"}"#,
        "call_1",
        None,
        None,
    )]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("agent")
        .with_mcp_server(server.clone())
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_model_instance(model);
    let first = Runner::run(&agent, "call echo").await.unwrap();
    let item = first.interruptions[0].clone();
    let context = &first.context_wrapper;

    let error = context.try_approve_tool(&item, true).unwrap_err();
    assert!(error.to_string().contains("per-call decision"), "{error}");
    context.try_approve_tool(&item, false).unwrap();
    let saved = first.to_state().to_json().unwrap();
    assert_eq!(
        saved["context"]["approvals"],
        json!({}),
        "the approval is not saved"
    );
    assert_eq!(saved["context"]["function_tool_approvals"], json!([]));

    // A later rejection withdraws the live approval.
    context.reject_tool(&item, false, None);
    let resumed = Runner::run(&agent, first.to_state()).await.unwrap();
    assert!(resumed.interruptions.is_empty());
    assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    assert_eq!(mock.count("tools/call"), 0);
}

#[tokio::test]
async fn a_definition_changed_before_resume_is_a_different_recipient() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let (agent, mut state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let item = state.get_interruptions()[0].clone();
    state.try_approve(&item, false).unwrap();
    mock.set_tools(json!([tool_def("echo", "Echo, now with side effects")]));
    let error = Runner::run(&agent, state).await.unwrap_err();
    assert!(
        error.to_string().contains("different recipient binding"),
        "{error}"
    );
    assert_eq!(mock.count("tools/call"), 0);
}

/// Run `agent` once on `context`.
async fn run_on(
    agent: &Agent<()>,
    context: &RunContext<()>,
) -> openai_agents_sdk::Result<openai_agents_sdk::result::RunResult<()>> {
    Runner::run_with_options(agent, "go", RunOptions::with_run_context(context.clone())).await
}

fn echo_call(call_id: &str) -> openai_agents_sdk::items::OutputItem {
    function_call_full("echo", r#"{"text":"hi"}"#, call_id, None, None)
}

#[tokio::test]
async fn an_approval_cannot_be_borrowed_by_another_run_on_the_same_context() {
    for protected_first in [true, false] {
        let mock = Arc::new(Mock::default());
        mock.set_tools(json!([tool_def("echo", "Echo")]));
        // The server asks for every call, so the agent without a policy parks on one too.
        let asking = MCPServerConfig {
            require_approval: RequireApproval::Always,
            ..Default::default()
        };
        let server = server(&mock, asking).await;
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![echo_call("same")]);
        model.add_turn(vec![echo_call("same")]);
        model.add_turn(vec![assistant_message("done")]);
        let ordinary = Agent::<()>::new("booking")
            .with_mcp_server(server.clone())
            .with_model_instance(model);
        let protected = ordinary
            .clone()
            .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true));
        let (original, other) = if protected_first {
            (&protected, &ordinary)
        } else {
            (&ordinary, &protected)
        };
        let context = RunContext::new(());
        let first = run_on(original, &context).await.unwrap();
        // Approved on the shared context before the second run reuses the call id.
        context.approve_tool(&first.interruptions[0], false);
        let error = run_on(other, &context).await.unwrap_err();
        assert!(error.to_string().contains("fresh tool call ID"), "{error}");
        assert_eq!(mock.count("tools/call"), 0);
        let finished = Runner::run(original, first.to_state()).await.unwrap();
        assert_eq!(finished.final_output_text().as_deref(), Some("done"));
        assert_eq!(mock.count("tools/call"), 1);
    }
}

#[tokio::test]
async fn a_missing_tool_cannot_complete_a_pending_protected_call() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![echo_call("same")]);
    model.add_turn(vec![echo_call("same")]);
    let other = Agent::<()>::new("other").with_model_instance(model.clone());
    let protected = Agent::<()>::new("booking")
        .with_mcp_server(server.clone())
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_model_instance(model);
    let context = RunContext::new(());
    let pending = run_on(&protected, &context).await.unwrap();
    assert_eq!(pending.interruptions.len(), 1);
    let mut options = RunOptions::with_run_context(context.clone());
    options.run_config.tool_not_found_behavior = ToolNotFoundBehavior::ReturnErrorToModel;
    let error = Runner::run_with_options(&other, "try", options)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("fresh tool call ID"), "{error}");
}

#[tokio::test]
async fn concurrent_runs_reserve_one_request_per_shared_call_id() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![echo_call("shared")]);
    model.add_turn(vec![echo_call("shared")]);
    let agent = Agent::<()>::new("booking")
        .with_mcp_server(server.clone())
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_model_instance(model);
    let context = RunContext::new(());
    let (one, two) = tokio::join!(run_on(&agent, &context), run_on(&agent, &context));
    let (parked, failed): (Vec<_>, Vec<_>) = [one, two].into_iter().partition(Result::is_ok);
    assert_eq!((parked.len(), failed.len()), (1, 1));
    let error = failed.into_iter().next().unwrap().unwrap_err();
    assert!(error.to_string().contains("fresh tool call ID"), "{error}");
    assert_eq!(mock.count("tools/call"), 0);
}

#[tokio::test]
async fn a_nested_run_cannot_borrow_the_outer_runs_approval() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, retrying()).await;
    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();
    let danger = FunctionTool::<()>::new_raw(
        "danger",
        "Danger",
        json!({"type": "object", "properties": {}}),
        move |_ctx, _args| {
            counter.fetch_add(1, Ordering::SeqCst);
            async move { Ok("ran".to_string()) }
        },
    )
    .with_needs_approval(true);
    let inner_model = Arc::new(FakeModel::new());
    // The nested model repeats the id of the outer call that was approved.
    inner_model.add_turn(vec![function_call_full(
        "danger", "{}", "call_1", None, None,
    )]);
    inner_model.add_turn(vec![assistant_message("nested done")]);
    let inner = Agent::<()>::new("inner")
        .with_tool(danger)
        .with_model_instance(inner_model);
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![echo_call("call_1")]);
    model.add_turn(vec![function_call_full(
        "delegate",
        r#"{"input":"go"}"#,
        "call_2",
        None,
        None,
    )]);
    model.add_turn(vec![assistant_message("done")]);
    let agent = Agent::<()>::new("outer")
        .with_mcp_server(server.clone())
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_tool(inner.as_tool("delegate", "Delegate"))
        .with_model_instance(model);
    let first = Runner::run(&agent, "go").await.unwrap();
    let mut state = first.to_state();
    let item = state.get_interruptions()[0].clone();
    state.try_approve(&item, false).unwrap();
    let _ = Runner::run(&agent, state).await;
    assert_eq!(mock.count("tools/call"), 1, "the approved call ran");
    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "the nested call was never approved"
    );
}

/// Writes `rust/rust_mcp_policy_interrupted.json` for `resume_rust_state.py`, which resumes it
/// with the Python SDK; see `core_python_run_state::write_rust_states_for_the_python_consumer`.
#[tokio::test]
async fn write_a_policy_state_for_the_python_consumer() {
    let Ok(dir) = std::env::var("OARS_RUST_STATE_OUT") else {
        return;
    };
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let (_agent, state) =
        interrupted_run(&server, MCPConfig::default().with_tool_needs_approval(true)).await;
    let json = serde_json::to_string_pretty(&state.to_json().unwrap()).unwrap();
    std::fs::write(
        format!("{dir}/rust_mcp_policy_interrupted.json"),
        json + "\n",
    )
    .unwrap();
}

#[tokio::test]
async fn only_open_protected_calls_hold_their_call_id() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let asking = MCPServerConfig {
        require_approval: RequireApproval::Always,
        ..Default::default()
    };
    let asking = server(&mock, asking).await;
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![echo_call("same")]);
    model.add_turn(vec![echo_call("same")]);
    let ordinary = Agent::<()>::new("booking")
        .with_mcp_server(asking)
        .with_model_instance(model);
    let context = RunContext::new(());
    // Neither call is bound to a policy, so the second run parks like the first.
    for _ in 0..2 {
        let parked = run_on(&ordinary, &context).await.unwrap();
        assert_eq!(parked.interruptions.len(), 1);
    }

    // A call that completed frees its id for a later policy-bound call.
    let quiet = server(&mock, MCPServerConfig::default()).await;
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![echo_call("done")]);
    model.add_turn(vec![assistant_message("done")]);
    model.add_turn(vec![echo_call("done")]);
    let ordinary = Agent::<()>::new("booking")
        .with_mcp_server(quiet)
        .with_model_instance(model);
    let protected = ordinary
        .clone()
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true));
    let context = RunContext::new(());
    run_on(&ordinary, &context).await.unwrap();
    let parked = run_on(&protected, &context).await.unwrap();
    assert_eq!(parked.interruptions.len(), 1);
}

#[tokio::test]
async fn a_nested_policy_call_is_decided_through_a_restored_parent() {
    for (approve, restore) in [(true, true), (true, false), (false, true)] {
        let mock = Arc::new(Mock::default());
        mock.set_tools(json!([tool_def("echo", "Echo")]));
        let server = server(&mock, MCPServerConfig::default()).await;
        let child_model = Arc::new(FakeModel::new());
        child_model.add_turn(vec![echo_call("inner_1")]);
        child_model.add_turn(vec![assistant_message("ok")]);
        let child = Agent::<()>::new("child")
            .with_mcp_server(server)
            .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
            .with_model_instance(child_model);
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_full(
            "book",
            r#"{"input":"go"}"#,
            "outer_1",
            None,
            None,
        )]);
        model.add_turn(vec![assistant_message("done")]);
        // Only the nested agent has a policy.
        let parent = Agent::<()>::new("parent")
            .with_tool(child.as_tool("book", "Book"))
            .with_model_instance(model);
        let first = Runner::run(&parent, "book").await.unwrap();
        let mut state = first.to_state();
        if restore {
            let saved = state.to_json().unwrap();
            assert_eq!(saved["$schemaVersion"], "1.27");
            assert_eq!(saved["mcp_approval_agents"], json!([]));
            state = RunState::from_json(saved).unwrap();
        }
        let item = state.get_interruptions()[0].clone();
        let error = state.try_approve(&item, true).unwrap_err();
        assert!(error.to_string().contains("per-call decision"), "{error}");
        if approve {
            state.try_approve(&item, false).unwrap();
            // The approval lives in memory only: a reloaded copy asks again.
            let reloaded = RunState::from_json(state.to_json().unwrap()).unwrap();
            let asked = Runner::run(&parent, reloaded).await.unwrap();
            assert_eq!(asked.interruptions.len(), 1);
            assert_eq!(mock.count("tools/call"), 0);
        } else {
            state.try_reject(&item, false, None).unwrap();
            state = RunState::from_json(state.to_json().unwrap()).unwrap();
        }
        let done = Runner::run(&parent, state).await.unwrap();
        assert!(done.interruptions.is_empty(), "{approve} {restore}");
        assert_eq!(done.final_output_text().as_deref(), Some("done"));
        assert_eq!(mock.count("tools/call"), usize::from(approve));
    }
}

#[tokio::test]
async fn a_nested_approval_needs_the_policy_and_definition_it_was_made_for() {
    for change in ["policy", "definition", "renamed server"] {
        for restore in [false, true] {
            let mock = Arc::new(Mock::default());
            mock.set_tools(json!([tool_def("echo", "Echo")]));
            let other = Arc::new(Mock::default());
            other.set_tools(json!([tool_def("echo", "Echo")]));
            let original = server(&mock, MCPServerConfig::default()).await;
            // A server is recognized by its name, so the replacement needs another one.
            let params = MCPServerStreamableHttpParams {
                url: spawn(other.clone()).await,
                ..Default::default()
            };
            let replacement = MCPServerStreamableHttp::new("elsewhere", params);
            replacement.connect().await.unwrap();
            let replacement: Arc<dyn MCPServer> = Arc::new(replacement);
            let child_model = Arc::new(FakeModel::new());
            child_model.add_turn(vec![echo_call("inner_1")]);
            child_model.add_turn(vec![assistant_message("ok")]);
            let model = Arc::new(FakeModel::new());
            model.add_turn(vec![function_call_full(
                "book",
                r#"{"input":"go"}"#,
                "outer_1",
                None,
                None,
            )]);
            model.add_turn(vec![assistant_message("done")]);
            let parent = |server: &Arc<dyn MCPServer>, asks: bool| {
                let child = Agent::<()>::new("child")
                    .with_mcp_server(server.clone())
                    .with_mcp_config(MCPConfig::default().with_tool_needs_approval(asks))
                    .with_model_instance(child_model.clone());
                Agent::<()>::new("parent")
                    .with_tool(child.as_tool("book", "Book"))
                    .with_model_instance(model.clone())
            };
            let first = Runner::run(&parent(&original, true), "book").await.unwrap();
            let mut state = first.to_state();
            if restore {
                state = RunState::from_json(state.to_json().unwrap()).unwrap();
            }
            let item = state.get_interruptions()[0].clone();
            state.try_approve(&item, false).unwrap();
            let changed = match change {
                "policy" => parent(&original, false),
                "renamed server" => parent(&replacement, true),
                _ => {
                    mock.set_tools(json!([tool_def("echo", "A new operation")]));
                    original.invalidate_tools_cache().await;
                    parent(&original, true)
                }
            };
            let _ = Runner::run(&changed, state).await;
            let ran = mock.count("tools/call") + other.count("tools/call");
            assert_eq!(ran, 0, "{change}, restored: {restore}");
        }
    }
}

#[tokio::test]
async fn a_completed_protected_call_id_is_not_run_by_a_later_run_on_the_context() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([tool_def("echo", "Echo")]));
    let server = server(&mock, MCPServerConfig::default()).await;
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![echo_call("same")]);
    model.add_turn(vec![assistant_message("done")]);
    model.add_turn(vec![echo_call("same")]);
    let agent = Agent::<()>::new("booking")
        .with_mcp_server(server)
        .with_mcp_config(MCPConfig::default().with_tool_needs_approval(true))
        .with_model_instance(model);
    let context = RunContext::new(());
    let first = run_on(&agent, &context).await.unwrap();
    let mut state = first.to_state();
    let item = state.get_interruptions()[0].clone();
    state.try_approve(&item, false).unwrap();
    Runner::run_with_options(&agent, state, RunOptions::with_run_context(context.clone()))
        .await
        .unwrap();
    assert_eq!(mock.count("tools/call"), 1);
    let error = run_on(&agent, &context).await.unwrap_err();
    assert!(error.to_string().contains("fresh tool call ID"), "{error}");
    assert_eq!(mock.count("tools/call"), 1);
}
