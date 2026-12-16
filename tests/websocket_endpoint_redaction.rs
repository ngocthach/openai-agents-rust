//! A Responses WebSocket endpoint can carry credentials in its user info or query string. A
//! failure to parse or reach it never repeats them.
#![cfg(feature = "websocket")]

use std::collections::HashMap;

use openai_agents_sdk::items::InputItem;
use openai_agents_sdk::model_settings::ModelSettings;
use openai_agents_sdk::models::interface::{ModelRequest, ModelTracing};
use openai_agents_sdk::models::openai_responses_ws::OpenAIResponsesWSModel;
use openai_agents_sdk::models::{Model, OpenAIClient};

const SECRET: &str = "s3cr3t-token";

fn request(extra_query: Option<HashMap<String, String>>) -> ModelRequest {
    let settings = ModelSettings {
        extra_query,
        ..ModelSettings::default()
    };
    ModelRequest {
        input: vec![InputItem::user("hi")],
        model_settings: settings,
        tracing: ModelTracing::Disabled,
        ..Default::default()
    }
}

/// Python's `test_responses_websocket_diagnostics` cases for rejected and unreachable
/// endpoints: neither the user info nor the query appears in the error or its debug form.
#[tokio::test]
async fn endpoint_failures_never_repeat_credentials() {
    let endpoints = [
        // Rejected by the URI parser: a space in the authority and an out-of-range port.
        format!("wss://user:{SECRET}@bad host/v1?api-key={SECRET}"),
        format!("wss://user:{SECRET}@example.invalid:99999/v1?api-key={SECRET}"),
        // Parsed, but unreachable: nothing listens on the discard port of the loopback host.
        format!("ws://user:{SECRET}@127.0.0.1:9/v1?api-key={SECRET}"),
    ];
    for endpoint in endpoints {
        let model = OpenAIResponsesWSModel::new("gpt-4", OpenAIClient::new("sk-test"))
            .with_websocket_base_url(endpoint.clone());
        let extra = HashMap::from([("token".to_string(), SECRET.to_string())]);
        let error = model
            .get_response(request(Some(extra)))
            .await
            .expect_err("the endpoint cannot be used");
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains(SECRET), "{endpoint}: {shown}");
    }
}
