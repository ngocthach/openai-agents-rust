//! A model request that offers a hosted MCP tool, or forwards an MCP approval response, may
//! have started a remote MCP call before it failed. The runner replays it only on evidence that
//! the replay is safe (or on an explicit approval of a provider-marked unsafe failure), never on
//! an HTTP status or an unknown classification alone.
#![cfg(feature = "websocket")]

use std::sync::Arc;

use futures::StreamExt;
use openai_agents_sdk::items::{InputItem, OutputItem};
use openai_agents_sdk::model_settings::{ModelRetrySettings, ModelSettings};
use openai_agents_sdk::models::openai_responses_ws::{
    WS_PRE_EVENT_DISCONNECT_MESSAGE, websocket_retry_advice,
};
use openai_agents_sdk::retry::{
    ModelRetryAdvice, ModelRetryAdviceRequest, ReplaySafety, RetryDecision, RetryPolicy,
    get_openai_retry_advice, retry_policies,
};
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::run_config::{ModelInputData, RunConfig};
use openai_agents_sdk::testing::{ScriptedModel, ScriptedStep, assistant_message};
use openai_agents_sdk::tool::{HostedMCPTool, Tool};
use openai_agents_sdk::{Agent, AgentsError, Runner};
use serde_json::json;

fn hosted_mcp_tool(require_approval: &str) -> Tool<()> {
    Tool::HostedMCP(HostedMCPTool::new(json!({
        "type": "mcp",
        "server_label": "server",
        "server_url": "https://example.invalid/mcp",
        "require_approval": require_approval,
    })))
}

fn timeout() -> AgentsError {
    AgentsError::ModelTimeoutError {
        timeout_seconds: 1.0,
        run_data: None,
    }
}

fn failing_step(error: AgentsError, advice: Option<ModelRetryAdvice>) -> ScriptedStep {
    ScriptedStep {
        error: Some(error),
        retry_advice: advice,
        ..Default::default()
    }
}

fn retry_settings(policy: RetryPolicy) -> ModelSettings {
    ModelSettings {
        retry: Some(ModelRetrySettings {
            max_retries: Some(1),
            policy: Some(policy),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn approval_response() -> InputItem {
    InputItem(json!({
        "type": "mcp_approval_response",
        "approval_request_id": "req",
        "approve": true,
    }))
}

/// Python's `test_hosted_mcp_replay_requires_evidence`.
#[tokio::test]
async fn a_hosted_mcp_replay_requires_evidence() {
    use ReplaySafety::{Safe, Unknown, Unsafe};
    let cases = [
        ("unknown", Unknown, false, false, false),
        ("stream-unknown-with-approval", Unknown, true, true, false),
        ("unknown-with-approval", Unknown, false, true, false),
        ("safe", Safe, false, false, true),
        ("stream-safe", Safe, true, false, true),
        ("unsafe", Unsafe, false, false, false),
        ("approved", Unsafe, false, true, true),
        ("stream-unsafe-with-approval", Unsafe, true, true, false),
    ];
    for (case, safety, streamed, approve, retried) in cases {
        let advice = ModelRetryAdvice {
            suggested: Some(true),
            replay_safety: (safety != Unknown).then_some(safety),
            ..Default::default()
        };
        let model = Arc::new(
            ScriptedModel::with_steps(vec![
                failing_step(timeout(), Some(advice)),
                ScriptedStep::output(vec![assistant_message("ok")]),
            ])
            .unwrap(),
        );
        let policy = RetryPolicy::new(move |ctx| {
            assert!(!ctx.stateful_request());
            let decision = RetryDecision::retry().with_delay(0.0);
            if approve {
                decision.with_unsafe_replay_approved()
            } else {
                decision
            }
        });
        let agent = Agent::<()>::new("test")
            .with_model_instance(model.clone())
            .with_tool(hosted_mcp_tool("never"))
            .with_model_settings(retry_settings(policy));

        let outcome = if streamed {
            let mut result = Runner::run_streamed(&agent, "start");
            let mut failure = None;
            {
                let mut events = std::pin::pin!(result.stream_events());
                while let Some(event) = events.next().await {
                    if let Err(error) = event {
                        failure = Some(error);
                    }
                }
            }
            match failure {
                Some(error) => Err(error),
                None => Ok(result.final_output_text()),
            }
        } else {
            Runner::run(&agent, "start")
                .await
                .map(|r| r.final_output_text())
        };
        if retried {
            assert_eq!(outcome.unwrap().as_deref(), Some("ok"), "{case}");
            assert_eq!(model.calls().len(), 2, "{case}");
        } else {
            let error = outcome.expect_err(case);
            assert!(
                matches!(error, AgentsError::ModelTimeoutError { .. }),
                "{case}: {error}"
            );
            assert_eq!(model.calls().len(), 1, "{case}");
        }
    }
}

/// Python's `test_hosted_mcp_replay_uses_filtered_approval_input`: what counts is the input the
/// model input filter sends, not the input the caller gave.
#[tokio::test(start_paused = true)]
async fn the_replay_check_reads_the_filtered_input() {
    for forward in [false, true] {
        let message = InputItem(json!({"role": "user", "content": "next"}));
        let filtered = if forward {
            vec![approval_response()]
        } else {
            vec![message.clone()]
        };
        let model = Arc::new(
            ScriptedModel::with_steps(vec![
                failing_step(timeout(), None),
                ScriptedStep::output(vec![assistant_message("ok")]),
            ])
            .unwrap(),
        );
        let agent = Arc::new(
            Agent::<()>::new("test")
                .with_model_instance(model.clone())
                .with_model_settings(retry_settings(retry_policies::network_error())),
        );
        let sent = filtered.clone();
        let config = RunConfig::<()>::default().with_call_model_input_filter(move |_| {
            let input = sent.clone();
            async move {
                Ok(ModelInputData {
                    input,
                    instructions: None,
                })
            }
        });
        let input = if forward {
            vec![message]
        } else {
            vec![approval_response()]
        };
        let outcome =
            Runner::run_with_options(agent, input, RunOptions::new(()).run_config(config)).await;
        if forward {
            let error = outcome.expect_err("a forwarded approval is not replayed");
            assert!(
                matches!(error, AgentsError::ModelTimeoutError { .. }),
                "{error}"
            );
            assert_eq!(model.calls().len(), 1);
        } else {
            assert_eq!(outcome.unwrap().final_output_text().as_deref(), Some("ok"));
            assert_eq!(model.calls().len(), 2);
        }
        assert_eq!(
            model.calls()[0].request.input,
            filtered,
            "forward={forward}"
        );
    }
}

/// Python's `test_hosted_mcp_approval_resume_does_not_replay_on_conversation_locked`: the
/// legacy `conversation_locked` retry does not resend a forwarded approval.
#[tokio::test]
async fn an_approval_resume_is_not_replayed_on_conversation_locked() {
    let locked = AgentsError::ApiError {
        status: 400,
        message: "conversation locked".into(),
        body: Some(Box::new(json!({"error": {"code": "conversation_locked"}}))),
        request_id: None,
        headers: None,
    };
    let model = Arc::new(
        ScriptedModel::with_steps(vec![
            ScriptedStep::output(vec![OutputItem::from_value(json!({
                "type": "mcp_approval_request", "id": "req", "server_label": "server",
                "name": "record", "arguments": "{}",
            }))]),
            failing_step(locked, None),
            ScriptedStep::output(vec![assistant_message("ok")]),
        ])
        .unwrap(),
    );
    let agent = Arc::new(
        Agent::<()>::new("test")
            .with_model_instance(model.clone())
            .with_tool(hosted_mcp_tool("always")),
    );
    let paused = Runner::run_with_options(
        agent.clone(),
        "start",
        RunOptions::new(()).conversation_id("conv"),
    )
    .await
    .unwrap();
    let mut state = paused.to_state();
    let pending = state.get_interruptions();
    assert_eq!(pending.len(), 1);
    state.approve(&pending[0], false);

    let error = Runner::run(&agent, state).await.expect_err("not replayed");
    assert!(
        matches!(error, AgentsError::ApiError { status: 400, .. }),
        "{error}"
    );
    let calls = model.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[1].request.input,
        vec![InputItem(json!({
            "type": "mcp_approval_response", "approval_request_id": "req", "approve": true,
        }))]
    );
}

/// Python's `test_stateful_http_retry_advice_for_hosted_mcp`: a 5xx on a stateful request is
/// replay-safe only without hosted MCP, unless the provider says so in `x-should-retry`.
#[test]
fn stateful_http_retry_advice_for_hosted_mcp() {
    for (hosted, header, expected) in [
        (false, None, Some(ReplaySafety::Safe)),
        (true, None, None),
        (true, Some("true"), Some(ReplaySafety::Safe)),
    ] {
        let error = AgentsError::ApiError {
            status: 500,
            message: "server error".into(),
            body: None,
            request_id: None,
            headers: header.map(|h| [("x-should-retry".to_string(), h.to_string())].into()),
        };
        let advice = get_openai_retry_advice(&ModelRetryAdviceRequest {
            error: &error,
            attempt: 1,
            stream: false,
            previous_response_id: None,
            conversation_id: Some("conv"),
            has_hosted_mcp: hosted,
        })
        .expect("advice");
        assert_eq!(
            advice.suggested,
            Some(true),
            "hosted={hosted} header={header:?}"
        );
        assert_eq!(
            advice.replay_safety, expected,
            "hosted={hosted} header={header:?}"
        );
    }
}

/// A WebSocket that dropped after the request was sent may have started a hosted MCP call, so
/// its replay is unsafe even for a stateless request; one that dropped before sending stays safe.
#[test]
fn a_post_send_websocket_drop_is_unsafe_with_hosted_mcp() {
    let sent = AgentsError::other(format!(
        "{WS_PRE_EVENT_DISCONNECT_MESSAGE} (the request frame was already sent)"
    ));
    let advice = |error: &AgentsError, hosted: bool| {
        websocket_retry_advice(&ModelRetryAdviceRequest {
            error,
            attempt: 1,
            stream: false,
            previous_response_id: None,
            conversation_id: None,
            has_hosted_mcp: hosted,
        })
        .expect("advice")
    };
    let plain = advice(&sent, false);
    assert_eq!(plain.suggested, Some(true));
    assert_eq!(plain.replay_safety, None);
    let hosted = advice(&sent, true);
    assert_eq!(hosted.suggested, Some(false));
    assert_eq!(hosted.replay_safety, Some(ReplaySafety::Unsafe));
    assert!(!hosted.response_started);
}

/// Without a retry policy, the status-code retry (`retry_statuses`) does not replay a hosted MCP
/// request either; the same failure without hosted MCP is retried.
#[tokio::test(start_paused = true)]
async fn status_code_retries_skip_hosted_mcp_requests() {
    for hosted in [true, false] {
        let failure = AgentsError::ApiError {
            status: 500,
            message: "server error".into(),
            body: None,
            request_id: None,
            headers: None,
        };
        let model = Arc::new(
            ScriptedModel::with_steps(vec![
                failing_step(failure, None),
                ScriptedStep::output(vec![assistant_message("ok")]),
            ])
            .unwrap(),
        );
        let mut agent = Agent::<()>::new("test")
            .with_model_instance(model.clone())
            .with_model_settings(ModelSettings {
                retry: Some(ModelRetrySettings {
                    max_retries: Some(1),
                    retry_statuses: Some(vec![500]),
                    ..Default::default()
                }),
                ..Default::default()
            });
        if hosted {
            agent = agent.with_tool(hosted_mcp_tool("never"));
        }
        let outcome = Runner::run(&agent, "start").await;
        if hosted {
            let error = outcome.expect_err("not replayed");
            assert!(
                matches!(error, AgentsError::ApiError { status: 500, .. }),
                "{error}"
            );
            assert_eq!(model.calls().len(), 1);
        } else {
            assert_eq!(outcome.unwrap().final_output_text().as_deref(), Some("ok"));
            assert_eq!(model.calls().len(), 2);
        }
    }
}
