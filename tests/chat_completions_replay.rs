//! How conversation history is replayed to Chat Completions: items restored from a checkpoint,
//! handoffs and hosted tool calls become the messages the provider expects.

use openai_agents_sdk::items::InputItem;
use openai_agents_sdk::models::openai_chatcompletions::items_to_messages;
use serde_json::{Value, json};

fn messages(items: Vec<Value>) -> Vec<Value> {
    let items: Vec<InputItem> = items.into_iter().map(InputItem).collect();
    items_to_messages(&items, None).unwrap()
}

#[test]
fn checkpointed_assistant_text_stays_its_own_message() {
    // A run state stores a plain assistant string as one `output_text` part.
    let out = messages(vec![
        json!({"role": "user", "content": "Record a receipt."}),
        json!({"role": "assistant", "status": "completed",
               "content": [{"type": "output_text", "text": "I will record it."}]}),
        json!({"type": "function_call", "call_id": "call_1", "name": "record_receipt",
               "arguments": "{}"}),
        json!({"type": "function_call_output", "call_id": "call_1", "output": "Recorded."}),
    ]);
    assert_eq!(
        out[0],
        json!({"role": "user", "content": "Record a receipt."})
    );
    assert_eq!(
        out[1],
        json!({"role": "assistant", "content": "I will record it."})
    );
    assert_eq!(out[2]["tool_calls"][0]["id"], "call_1");
    assert!(
        out[2].get("content").is_none_or(Value::is_null),
        "{}",
        out[2]
    );
    assert_eq!(out[3]["tool_call_id"], "call_1");
}
