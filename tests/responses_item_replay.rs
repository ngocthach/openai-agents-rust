//! How model output items are replayed as Responses input.

use openai_agents_sdk::items::{ModelResponse, OutputItem, RunItem, RunItemKind};
use openai_agents_sdk::usage::Usage;
use serde_json::json;

/// Provider fields the SDK does not model, such as an async function call's `async` flag, are
/// replayed under their wire names; the output-only `created_by` is not.
#[test]
fn async_function_call_replays_its_wire_fields_without_created_by() {
    let expected = json!({
        "id": "fc_1", "arguments": "{}", "call_id": "call_1", "name": "lookup",
        "type": "function_call", "async": true,
    });
    let mut raw = expected.clone();
    raw["created_by"] = json!("server");
    let output: OutputItem = serde_json::from_value(raw.clone()).unwrap();
    let response = ModelResponse {
        output: vec![output],
        usage: Usage::default(),
        response_id: None,
        request_id: None,
        raw_usage: None,
    };
    let replayed: Vec<_> = response.to_input_items().into_iter().map(|i| i.0).collect();
    assert_eq!(replayed, vec![expected.clone()]);

    let item = RunItem::new("agent", RunItemKind::ToolCall { raw_item: raw });
    assert_eq!(item.to_input_item().0, expected);
}
