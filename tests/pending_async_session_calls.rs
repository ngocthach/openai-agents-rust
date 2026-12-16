//! An external async call stored in a session may still be waiting for its output. The runner
//! replays it (with the reasoning around it) instead of pruning it as an orphan, and its later
//! output reaches the model too.

use std::sync::Arc;

use futures::StreamExt;
use openai_agents_sdk::memory::{InMemorySession, Session};
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::testing::{FakeModel, assistant_message};
use openai_agents_sdk::{Agent, InputItem, Runner};
use serde_json::{Value, json};

fn imported_history(call_type: &str, status: Option<&str>, is_async: bool) -> Vec<InputItem> {
    let payload_key = if call_type == "function_call" {
        "arguments"
    } else {
        "input"
    };
    let mut call = json!({
        "type": call_type, "id": "tool_external", "call_id": "call_external",
        "name": "external_job", payload_key: "{}",
    });
    if is_async {
        call["async"] = json!(true);
    }
    match status {
        Some("omitted") => {}
        Some(status) => call["status"] = json!(status),
        None => call["status"] = Value::Null,
    }
    [
        json!({"role": "user", "content": "Start the external job."}),
        json!({"type": "reasoning", "id": "rs_before", "summary": [],
               "encrypted_content": "synthetic-before"}),
        call,
        json!({"type": "reasoning", "id": "rs_after", "summary": [],
               "encrypted_content": "synthetic-after"}),
        json!({"role": "assistant", "content": "The external job is pending."}),
    ]
    .into_iter()
    .map(InputItem)
    .collect()
}

async fn run(agent: &Agent<()>, session: &Arc<InMemorySession>, streamed: bool) {
    let options = RunOptions::new(()).session(session.clone() as Arc<dyn Session>);
    if streamed {
        let mut result = Runner::run_streamed_with_options(agent, "Continue.", options);
        let mut events = Box::pin(result.stream_events());
        while let Some(event) = events.next().await {
            event.unwrap();
        }
    } else {
        Runner::run_with_options(agent, "Continue.", options)
            .await
            .unwrap();
    }
}

fn values(items: &[InputItem]) -> Vec<Value> {
    items.iter().map(|i| i.0.clone()).collect()
}

fn continue_input() -> Value {
    json!({"role": "user", "content": "Continue."})
}

#[tokio::test]
async fn pending_async_history_and_its_later_output_reach_the_model() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for call_type in ["function_call", "custom_tool_call"] {
        for status in [Some("completed"), None, Some("omitted")] {
            for streamed in [false, true] {
                let case = format!("{call_type} status={status:?} streamed={streamed}");
                let history = imported_history(call_type, status, true);
                let session = Arc::new(InMemorySession::new("pending"));
                session.add_items(history.clone()).await.unwrap();
                let model = Arc::new(FakeModel::new());
                model.add_turns(vec![
                    vec![assistant_message("Still pending.")],
                    vec![assistant_message("Done.")],
                ]);
                let agent = Agent::<()>::new("test").with_model_instance(model.clone());

                run(&agent, &session, streamed).await;
                let mut expected = values(&history);
                expected.push(continue_input());
                assert_eq!(values(&model.calls()[0].input), expected, "{case}");

                let output_type = format!("{call_type}_output");
                session
                    .add_items(vec![InputItem(json!({
                        "type": output_type, "call_id": "call_external", "output": "job result",
                    }))])
                    .await
                    .unwrap();
                let committed = session.get_items(None).await.unwrap();
                run(&agent, &session, streamed).await;
                let mut expected = values(&committed);
                expected.push(continue_input());
                assert_eq!(values(&model.calls()[1].input), expected, "{case}");
            }
        }
    }
}

#[tokio::test]
async fn sync_and_in_progress_orphans_are_still_pruned() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for (is_async, status) in [(false, Some("completed")), (true, Some("in_progress"))] {
        let case = format!("async={is_async} status={status:?}");
        let session = Arc::new(InMemorySession::new("orphans"));
        session
            .add_items(imported_history("function_call", status, is_async))
            .await
            .unwrap();
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![assistant_message("ok")]);
        let agent = Agent::<()>::new("test").with_model_instance(model.clone());
        run(&agent, &session, false).await;
        let sent = values(&model.calls()[0].input);
        assert!(
            !sent.iter().any(|item| item["call_id"] == "call_external"),
            "{case}: {sent:?}"
        );
    }
}
