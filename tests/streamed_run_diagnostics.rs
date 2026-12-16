//! What a streamed run reports when the model stream misbehaves: a stream that ends without a
//! terminal event names what it did observe, so the failure can be traced to a request.

use std::sync::Arc;

use openai_agents_sdk::testing::{ScriptedModel, ScriptedStep};
use openai_agents_sdk::{Agent, AgentsError, Runner};
use serde_json::json;

async fn run_stream(events: Vec<serde_json::Value>) -> AgentsError {
    let model = Arc::new(ScriptedModel::with_steps(vec![ScriptedStep::stream(events)]).unwrap());
    let agent = Agent::<()>::new("assistant").with_model_instance(model.clone());
    let mut stream = Runner::run_streamed(agent, "hi");
    let error = stream.finish().await.unwrap_err();
    assert_eq!(model.calls().len(), 1);
    error
}

#[tokio::test]
async fn missing_completion_reports_observed_stream_metadata() {
    let response = json!({
        "id": "resp_synthetic", "status": "in_progress", "output": [],
        "_request_id": "req_synthetic",
    });
    let error = run_stream(vec![
        json!({"type": "response.created", "response": response, "sequence_number": 0}),
        json!({"type": "response.output_text.delta", "delta": "private synthetic",
               "item_id": "msg", "output_index": 0, "content_index": 0, "sequence_number": 1}),
    ])
    .await;
    let message = error.to_string();
    assert!(
        matches!(error, AgentsError::ModelBehaviorError { .. }),
        "{error:?}"
    );
    assert!(
        message.contains("Model did not produce a final response!"),
        "{message}"
    );
    assert!(message.contains("stream ended before a response.completed event was received"));
    assert!(message.contains("event_count=2"), "{message}");
    assert!(
        message.contains("last_event_type='response.output_text.delta'"),
        "{message}"
    );
    assert!(
        message.contains("response_id='resp_synthetic'"),
        "{message}"
    );
    assert!(message.contains("request_id='req_synthetic'"), "{message}");
    assert!(!message.contains("private synthetic"), "{message}");
}

#[tokio::test]
async fn empty_stream_reports_none_for_unobserved_values() {
    let message = run_stream(vec![]).await.to_string();
    assert!(message.contains("event_count=0"), "{message}");
    assert!(message.contains("last_event_type=None"), "{message}");
    assert!(message.contains("response_id=None"), "{message}");
    assert!(message.contains("request_id=None"), "{message}");
}
