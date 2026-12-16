//! A realtime agent's approval policy for its local MCP tools: one decision per call, for the
//! recipient the call was made to.
#![cfg(all(feature = "mcp", feature = "realtime"))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use openai_agents_sdk::RunContext;
use openai_agents_sdk::agent::MCPConfig;
use openai_agents_sdk::items::ToolApprovalItem;
use openai_agents_sdk::mcp::util::get_all_function_tools;
use openai_agents_sdk::mcp::{MCPServer, MCPServerStreamableHttp, MCPServerStreamableHttpParams};
use openai_agents_sdk::realtime::{
    FakeRealtimeModel, RealtimeAgent, RealtimeModelEvent, RealtimeModelToolCallEvent,
    RealtimeRunConfig, RealtimeSession,
};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::tool_guardrails::{ToolGuardrailFunctionOutput, ToolInputGuardrail};
use serde_json::{Value, json};

mod mcp_http_mock;
use mcp_http_mock::{Mock, spawn};

fn hold(description: &str) -> Value {
    json!([{"name": "hold", "description": description,
            "inputSchema": {"type": "object", "properties": {}}}])
}

async fn server(mock: &Arc<Mock>) -> Arc<dyn MCPServer> {
    let url = spawn(mock.clone()).await;
    let server = MCPServerStreamableHttp::new(
        "booking",
        MCPServerStreamableHttpParams {
            url,
            ..Default::default()
        },
    );
    server.connect().await.unwrap();
    Arc::new(server)
}

fn policy() -> MCPConfig<()> {
    MCPConfig::default().with_tool_needs_approval(true)
}

fn booking(server: &Arc<dyn MCPServer>) -> RealtimeAgent<()> {
    let mut agent = RealtimeAgent::<()>::new("booking").with_mcp_server(server.clone());
    agent.mcp_config = policy();
    agent
}

/// `server`'s tool, converted without a policy, behind a guardrail that raises while `blocked`.
async fn prefetched(server: &Arc<dyn MCPServer>, blocked: &Arc<AtomicBool>) -> FunctionTool<()> {
    let tools = get_all_function_tools(
        std::slice::from_ref(server),
        &MCPConfig::default(),
        &RunContext::new(()),
        "fetcher",
    )
    .await
    .unwrap();
    let mut tool = FunctionTool::clone(tools[0].as_function().unwrap());
    let blocked = blocked.clone();
    tool.tool_input_guardrails = vec![ToolInputGuardrail::new("gate", move |_data| {
        let blocked = blocked.load(Ordering::SeqCst);
        async move {
            Ok(if blocked {
                ToolGuardrailFunctionOutput::raise_exception()
            } else {
                ToolGuardrailFunctionOutput::allow()
            })
        }
    })];
    tool
}

async fn start(model: &Arc<FakeRealtimeModel>, agent: RealtimeAgent<()>) -> RealtimeSession<()> {
    let config = RealtimeRunConfig {
        async_tool_calls: false,
        ..Default::default()
    };
    RealtimeSession::connect(model.clone(), agent.into_arc(), (), None, Some(config))
        .await
        .unwrap()
}

/// Deliver a call of `hold` and let the session handle it.
async fn deliver(model: &Arc<FakeRealtimeModel>, call_id: &str) {
    model.emit(RealtimeModelEvent::FunctionCall(
        RealtimeModelToolCallEvent::new("hold", call_id, "{}"),
    ));
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
}

#[tokio::test]
async fn a_policy_bound_call_takes_one_decision_per_call() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(hold("Hold"));
    let server = server(&mock).await;
    let model = Arc::new(FakeRealtimeModel::new());
    let session = start(&model, booking(&server)).await;

    deliver(&model, "first").await;
    let error = session.approve_tool_call("first", true).await.unwrap_err();
    assert!(error.to_string().contains("per-call decision"), "{error}");
    assert_eq!(mock.count("tools/call"), 0);
    // The refused decision left the call pending.
    session.approve_tool_call("first", false).await.unwrap();
    assert_eq!(mock.count("tools/call"), 1);

    deliver(&model, "second").await;
    assert_eq!(mock.count("tools/call"), 1, "the next call asks again");
    let error = session
        .reject_tool_call("second", true, None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("per-call decision"), "{error}");
    session
        .reject_tool_call("second", false, None)
        .await
        .unwrap();
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn a_tool_converted_elsewhere_answers_to_the_realtime_agents_policy() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(hold("Hold"));
    let server = server(&mock).await;
    let tool = prefetched(&server, &Arc::default()).await;
    let mut agent = RealtimeAgent::<()>::new("booking").with_tool(tool);
    agent.mcp_config = policy();
    let model = Arc::new(FakeRealtimeModel::new());
    let session = start(&model, agent).await;
    deliver(&model, "first").await;
    assert_eq!(mock.count("tools/call"), 0, "the policy asks first");
    session.approve_tool_call("first", false).await.unwrap();
    assert_eq!(mock.count("tools/call"), 1);
}

#[tokio::test]
async fn a_redelivered_call_reaches_only_the_approved_recipient() {
    for change in ["none", "definition", "server"] {
        let mock = Arc::new(Mock::default());
        mock.set_tools(hold("Hold"));
        let original = server(&mock).await;
        let blocked = Arc::new(AtomicBool::new(true));
        let with_tool = |tool: FunctionTool<()>| {
            let mut agent = RealtimeAgent::<()>::new("booking").with_tool(tool);
            agent.mcp_config = policy();
            agent
        };
        let model = Arc::new(FakeRealtimeModel::new());
        let session = start(&model, with_tool(prefetched(&original, &blocked).await)).await;
        deliver(&model, "first").await;
        // Approved, but stopped before it ran: the model may deliver the call again.
        session.approve_tool_call("first", false).await.unwrap_err();
        assert_eq!(mock.count("tools/call"), 0);
        blocked.store(false, Ordering::SeqCst);

        let other = Arc::new(Mock::default());
        other.set_tools(hold("Hold"));
        let current = match change {
            "server" => server(&other).await,
            _ => original.clone(),
        };
        if change == "definition" {
            mock.set_tools(hold("A new operation"));
            original.invalidate_tools_cache().await;
        }
        session
            .update_agent(with_tool(prefetched(&current, &blocked).await).into_arc())
            .await
            .unwrap();
        deliver(&model, "first").await;
        let ran = mock.count("tools/call") + other.count("tools/call");
        assert_eq!(ran, usize::from(change == "none"), "{change}");
        if change != "none" {
            while session.recv().await.is_some() {}
            let error = session.take_error().expect("the redelivery is refused");
            assert!(
                error.to_string().contains("different recipient binding"),
                "{change}: {error}"
            );
        }
    }
}

#[tokio::test]
async fn a_shared_context_refuses_a_persistent_decision_too() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(hold("Hold"));
    let server = server(&mock).await;
    let model = Arc::new(FakeRealtimeModel::new());
    let context = RunContext::new(());
    let config = RealtimeRunConfig {
        async_tool_calls: false,
        ..Default::default()
    };
    let _session = RealtimeSession::connect_with_context(
        model.clone(),
        booking(&server).into_arc(),
        context.clone(),
        None,
        Some(config),
    )
    .await
    .unwrap();
    deliver(&model, "first").await;
    let item = ToolApprovalItem {
        agent: "booking".into(),
        raw_item: serde_json::from_value(json!({
            "type": "function_call", "name": "hold", "call_id": "first", "arguments": "{}"
        }))
        .unwrap(),
        tool_name: "hold".into(),
        tool_origin: None,
    };
    let error = context.try_approve_tool(&item, true).unwrap_err();
    assert!(error.to_string().contains("per-call decision"), "{error}");
}

#[tokio::test]
async fn a_call_that_ran_is_not_run_again_when_redelivered() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(hold("Hold"));
    let server = server(&mock).await;
    let model = Arc::new(FakeRealtimeModel::new());
    let session = start(&model, booking(&server)).await;
    deliver(&model, "first").await;
    session.approve_tool_call("first", false).await.unwrap();
    assert_eq!(mock.count("tools/call"), 1);
    deliver(&model, "first").await;
    assert_eq!(mock.count("tools/call"), 1, "one approval runs one call");
}
