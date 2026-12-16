//! Opt-in renewal of an expired Streamable HTTP MCP session: a request answered with HTTP 404
//! for the server-issued session id fails without a retry, and the next operation opens a new
//! session, on which an agent's tool must still match the definition it discovered. Without
//! renewal the session stays expired: nothing is replayed on a new session behind the caller.
#![cfg(feature = "mcp")]
#![allow(clippy::field_reassign_with_default)] // one changed field of a default config

use std::sync::Arc;
use std::sync::atomic::Ordering;

use openai_agents_sdk::RunContext;
use openai_agents_sdk::mcp::util::to_function_tool_with_failure;
use openai_agents_sdk::mcp::{
    MCPServer, MCPServerConfig, MCPServerStreamableHttp, MCPServerStreamableHttpParams, MCPTool,
};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::tool_context::ToolContext;
use serde_json::{Value, json};

mod mcp_http_mock;
use mcp_http_mock::{Mock, spawn};

fn echo_tool(description: &str) -> Value {
    json!({
        "name": "echo",
        "description": description,
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
    })
}

async fn server(mock: &Arc<Mock>, renew: bool) -> Arc<MCPServerStreamableHttp> {
    let url = spawn(mock.clone()).await;
    let params = MCPServerStreamableHttpParams {
        url,
        renew_expired_session: renew,
        ..Default::default()
    };
    let server = MCPServerStreamableHttp::new("renewal", params).with_config(retrying());
    server.connect().await.unwrap();
    Arc::new(server)
}

/// Three retries without backoff.
fn retrying() -> MCPServerConfig {
    let mut config = MCPServerConfig::default();
    config.max_retry_attempts = 3;
    config.retry_backoff_seconds_base = 0.0;
    config
}

fn text(result: &Value) -> &str {
    result["content"][0]["text"].as_str().unwrap_or_default()
}

/// Python's `test_no_renewal_without_transport_evidence` (disabled): without renewal nothing is
/// replayed on a new session, not even by an isolated retry, and the session keeps failing.
#[tokio::test]
async fn without_renewal_an_expired_session_keeps_failing() {
    let mock = Arc::new(Mock::default());
    let server = server(&mock, false).await;
    assert_eq!(server.session_id().await.as_deref(), Some("sess-1"));
    mock.expire("sess-1");

    for _ in 0..2 {
        let error = server.call_tool("echo", None).await.unwrap_err();
        assert!(error.to_string().contains("404"), "{error}");
    }
    assert_eq!(
        mock.count("initialize"),
        1,
        "no session was opened behind the caller"
    );
    assert!(
        mock.sessions_of("tools/call")
            .iter()
            .all(|s| s.as_deref() == Some("sess-1"))
    );
}

/// Python's `test_no_replay_even_if_output_validation_fails_after_the_effect`: the 404 fails
/// the request without a retry; the next operation renews the session.
#[tokio::test]
async fn an_expired_session_fails_once_and_the_next_operation_renews_it() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([echo_tool("Echo")]));
    let server = server(&mock, true).await;
    mock.expire("sess-1");

    let error = server.call_tool("echo", None).await.unwrap_err();
    assert!(error.to_string().contains("404"), "{error}");
    assert_eq!(
        mock.count("tools/call"),
        1,
        "the expired request is not retried"
    );
    assert_eq!(
        mock.count("initialize"),
        1,
        "nothing is renewed until the next operation"
    );

    let result = server.call_tool("echo", None).await.unwrap();
    assert_eq!(text(&result), "ok:sess-2");
    assert_eq!(server.session_id().await.as_deref(), Some("sess-2"));
    assert_eq!(mock.count("initialize"), 2);

    // The renewed session's tool list is kept for the calls after it, cached or not.
    let listings = mock.count("tools/list");
    server.call_tool("echo", None).await.unwrap();
    assert_eq!(mock.count("tools/list"), listings);
}

/// A listing on the expired session is not retried either, and the cached list is dropped with
/// the session it came from.
#[tokio::test]
async fn an_expired_listing_is_not_retried_and_the_cache_is_dropped() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([echo_tool("Echo")]));
    let url = spawn(mock.clone()).await;
    let params = MCPServerStreamableHttpParams {
        url,
        renew_expired_session: true,
        ..Default::default()
    };
    let server = MCPServerStreamableHttp::new("renewal", params)
        .with_config(retrying())
        .with_cache_tools_list(true);
    server.connect().await.unwrap();
    server.list_tools().await.unwrap();
    // A fresh listing on the expired session fails once; the cached list stays behind.
    mock.expire("sess-1");
    server.invalidate_tools_cache().await;
    let error = server.list_tools().await.unwrap_err();
    assert!(error.to_string().contains("404"), "{error}");
    assert_eq!(
        mock.count("tools/list"),
        2,
        "the expired listing is not retried"
    );

    mock.set_tools(
        json!([echo_tool("Echo"), {"name": "other", "inputSchema": {"type": "object"}}]),
    );
    let tools = server.list_tools().await.unwrap();
    assert_eq!(
        tools.len(),
        2,
        "the renewed session's list, not the cached one"
    );
    assert_eq!(
        mock.sessions_of("tools/list")
            .last()
            .cloned()
            .flatten()
            .as_deref(),
        Some("sess-2")
    );
}

/// Python's `test_recovered_tool_requires_one_matching_definition`: on a renewed session the
/// tool must still be listed, once, and match what the agent discovered.
#[tokio::test]
async fn a_renewed_session_checks_the_tool_against_its_discovered_definition() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([echo_tool("Echo")]));
    let server = server(&mock, true).await;
    let discovered: Vec<MCPTool> = server.list_tools().await.unwrap();
    let tool: FunctionTool<()> = to_function_tool_with_failure(
        server.clone() as Arc<dyn MCPServer>,
        &discovered[0],
        "echo".into(),
        false,
        "agent",
        None,
    )
    .await;
    let invoke = || {
        tool.invoke(
            ToolContext::direct(RunContext::new(()), "agent", "echo", "{}"),
            "{}".to_string(),
        )
    };

    // Unchanged after renewal: the call goes through on the new session.
    mock.expire("sess-1");
    assert!(server.call_tool("echo", None).await.is_err());
    let output = invoke().await.unwrap();
    assert!(
        output.to_json_value().to_string().contains("ok:sess-2"),
        "{output:?}"
    );

    // Changed on the next renewed session: refused before the call is sent.
    mock.set_tools(json!([echo_tool("Echo, differently")]));
    mock.expire("sess-2");
    assert!(server.call_tool("echo", None).await.is_err());
    let calls = mock.count("tools/call");
    let error = invoke().await.unwrap_err();
    assert!(
        error.to_string().contains("Tool definition changed"),
        "{error}"
    );
    assert_eq!(mock.count("tools/call"), calls);

    // Listed twice: ambiguous.
    mock.set_tools(json!([echo_tool("Echo"), echo_tool("Echo")]));
    server.invalidate_tools_cache().await;
    let error = server.call_tool("echo", None).await.unwrap_err();
    assert!(error.to_string().contains("ambiguous"), "{error}");

    // Gone: not available.
    mock.set_tools(json!([]));
    server.invalidate_tools_cache().await;
    let error = server.call_tool("echo", None).await.unwrap_err();
    assert!(
        error.to_string().contains("not available in the renewed"),
        "{error}"
    );
}

/// An isolated retry runs on a session of its own, which never replaces the shared session id.
#[tokio::test]
async fn an_isolated_retry_keeps_the_shared_session_id() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([echo_tool("Echo")]));
    let server = server(&mock, true).await;
    mock.failing_calls.store(1, Ordering::SeqCst);
    let result = server.call_tool("echo", None).await.unwrap();
    assert_eq!(
        text(&result),
        "ok:sess-2",
        "the retry ran on an isolated session"
    );
    assert_eq!(server.session_id().await.as_deref(), Some("sess-1"));
    let result = server.call_tool("echo", None).await.unwrap();
    assert_eq!(text(&result), "ok:sess-1");
}

/// Python's `test_no_renewal_without_transport_evidence` (stateless, rpc): a 404 without a
/// server-issued id, or a JSON-RPC error, is no evidence that the session expired.
#[tokio::test]
async fn only_a_404_for_the_issued_session_renews_it() {
    for stateless in [true, false] {
        let mock = Arc::new(Mock::default());
        mock.stateless.store(stateless, Ordering::SeqCst);
        // Every attempt, retries included, fails.
        if stateless {
            mock.missing_calls.store(10, Ordering::SeqCst);
        } else {
            mock.rejected_calls.store(10, Ordering::SeqCst);
        }
        let server = server(&mock, true).await;
        assert!(server.call_tool("echo", None).await.is_err());
        server.list_prompts().await.unwrap();
        assert_eq!(mock.count("initialize"), 1, "stateless: {stateless}");
    }
}

/// Python's `test_in_flight_sibling_survives_and_new_requests_share_one_renewal`: a session is
/// not replaced under a request still running on it.
#[tokio::test]
async fn a_session_is_not_renewed_while_a_request_is_in_flight() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([echo_tool("Echo")]));
    let server = server(&mock, true).await;
    mock.hold_next_call.store(true, Ordering::SeqCst);
    let held = tokio::spawn({
        let server = server.clone();
        async move { server.call_tool("echo", None).await }
    });
    mock.held.notified().await;

    mock.expire("sess-1");
    assert!(server.call_tool("echo", None).await.is_err());
    let error = server.call_tool("echo", None).await.unwrap_err();
    assert!(error.to_string().contains("in flight"), "{error}");
    assert_eq!(mock.count("initialize"), 1);

    mock.release.notify_one();
    assert_eq!(text(&held.await.unwrap().unwrap()), "ok:sess-1");
    assert_eq!(
        text(&server.call_tool("echo", None).await.unwrap()),
        "ok:sess-2"
    );
    assert_eq!(mock.count("initialize"), 2);
}

/// Python's `test_failed_renewal_does_not_send_the_waiting_tool` and
/// `test_renewal_outage_preserves_http_failure_and_allows_later_recovery`.
#[tokio::test]
async fn a_failed_renewal_sends_nothing_and_the_next_operation_tries_again() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([echo_tool("Echo")]));
    let server = server(&mock, true).await;
    mock.expire("sess-1");
    assert!(server.call_tool("echo", None).await.is_err());
    let calls = mock.count("tools/call");

    mock.failing_initializations.store(1, Ordering::SeqCst);
    let error = server.call_tool("echo", None).await.unwrap_err();
    assert!(error.to_string().contains("503"), "{error}");
    assert_eq!(
        mock.count("tools/call"),
        calls,
        "the waiting tool was not sent"
    );

    assert_eq!(
        text(&server.call_tool("echo", None).await.unwrap()),
        "ok:sess-2"
    );
}

/// Python's `test_filtered_isolated_retry_checks_its_own_definition_and_preserves_shared_cache`:
/// an isolated retry checks the tool on its own session; a changed definition there ends the
/// call without sending it, and without spending the remaining retries.
#[tokio::test]
async fn an_isolated_retry_refuses_a_changed_tool_without_retrying() {
    let mock = Arc::new(Mock::default());
    mock.set_tools(json!([echo_tool("Echo")]));
    let server = server(&mock, true).await;
    let discovered: Vec<MCPTool> = server.list_tools().await.unwrap();
    let tool: FunctionTool<()> = to_function_tool_with_failure(
        server.clone() as Arc<dyn MCPServer>,
        &discovered[0],
        "echo".into(),
        false,
        "agent",
        None,
    )
    .await;
    mock.set_tools(json!([echo_tool("Echo, differently")]));
    mock.failing_calls.store(1, Ordering::SeqCst);
    let error = tool
        .invoke(
            ToolContext::direct(RunContext::new(()), "agent", "echo", "{}"),
            "{}".to_string(),
        )
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("Tool definition changed"),
        "{error}"
    );
    assert_eq!(
        mock.count("tools/call"),
        1,
        "only the shared attempt was sent"
    );
    assert_eq!(
        mock.count("initialize"),
        2,
        "one isolated session, no further retries"
    );
}
