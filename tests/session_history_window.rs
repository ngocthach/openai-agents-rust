//! How a limited session history window is replayed to the model.

use std::sync::Arc;

use futures::StreamExt;
use openai_agents_sdk::memory::{InMemorySession, Session, SessionSettings};
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::run_config::RunConfig;
use openai_agents_sdk::testing::{FakeModel, assistant_message, assistant_message_with_id};
use openai_agents_sdk::{Agent, InputItem, Runner};
use serde_json::json;

fn reasoning(id: &str) -> openai_agents_sdk::items::OutputItem {
    serde_json::from_value(json!({"type": "reasoning", "id": id, "summary": []})).unwrap()
}

/// When the window starts after a response's reasoning, the response's leading answer is
/// replayed without its `msg_` id; the stored history keeps it.
#[tokio::test]
async fn limited_window_replays_the_boundary_answer_by_value() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for streamed in [false, true] {
        let model = Arc::new(FakeModel::new());
        let agent = Agent::<()>::new("test").with_model_instance(model.clone());
        let session = Arc::new(InMemorySession::new("reasoning-window"));
        for turn in [1, 2] {
            model.add_turn(vec![
                reasoning(&format!("rs_{turn}")),
                assistant_message_with_id(format!("answer {turn}"), format!("msg_{turn}")),
            ]);
            let options = RunOptions::new(()).session(session.clone() as Arc<dyn Session>);
            Runner::run_with_options(agent.clone(), format!("question {turn}"), options)
                .await
                .unwrap();
        }
        let stored = session.get_items(None).await.unwrap();
        model.add_turn(vec![assistant_message("done")]);
        let config = RunConfig {
            session_settings: Some(SessionSettings::with_limit(4)),
            ..Default::default()
        };
        let options = RunOptions::new(())
            .session(session.clone() as Arc<dyn Session>)
            .run_config(config);
        if streamed {
            let mut stream = Runner::run_streamed_with_options(agent.clone(), "continue", options);
            let mut events = std::pin::pin!(stream.stream_events());
            while let Some(event) = events.next().await {
                event.unwrap();
            }
        } else {
            Runner::run_with_options(agent.clone(), "continue", options)
                .await
                .unwrap();
        }
        let mut boundary = stored[stored.len() - 4].clone();
        assert_eq!(
            boundary.0.as_object_mut().unwrap().remove("id"),
            Some(json!("msg_1")),
            "{:?}",
            stored
        );
        let mut expected = vec![boundary];
        expected.extend(stored[stored.len() - 3..].iter().cloned());
        expected.push(InputItem(json!({"role": "user", "content": "continue"})));
        let sent: Vec<_> = model
            .last_call()
            .unwrap()
            .input
            .iter()
            .map(|i| i.0.clone())
            .collect();
        let expected: Vec<_> = expected.into_iter().map(|i| i.0).collect();
        assert_eq!(sent, expected, "streamed={streamed}");
        assert_eq!(
            session.get_items(None).await.unwrap()[..stored.len()],
            stored[..]
        );
    }
}

/// A custom session input callback receives and keeps the stored ids.
#[tokio::test]
async fn custom_callback_owns_the_boundary_message_ids() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    let model = Arc::new(FakeModel::new());
    let agent = Agent::<()>::new("test").with_model_instance(model.clone());
    let session = Arc::new(InMemorySession::new("callback-window"));
    model.add_turn(vec![assistant_message_with_id("answer", "msg_original")]);
    let options = RunOptions::new(()).session(session.clone() as Arc<dyn Session>);
    Runner::run_with_options(agent.clone(), "question", options)
        .await
        .unwrap();
    let stored_answer = session
        .get_items(None)
        .await
        .unwrap()
        .last()
        .unwrap()
        .clone();
    model.add_turn(vec![assistant_message("done")]);
    let config = RunConfig {
        session_settings: Some(SessionSettings::with_limit(1)),
        session_input_callback: Some(Arc::new(|history: Vec<InputItem>, new: Vec<InputItem>| {
            Box::pin(async move { Ok(history.into_iter().chain(new).collect()) })
                as futures::future::BoxFuture<'static, _>
        })),
        ..Default::default()
    };
    let options = RunOptions::new(())
        .session(session.clone() as Arc<dyn Session>)
        .run_config(config);
    Runner::run_with_options(agent.clone(), "continue", options)
        .await
        .unwrap();
    let sent: Vec<_> = model
        .last_call()
        .unwrap()
        .input
        .iter()
        .map(|i| i.0.clone())
        .collect();
    assert_eq!(
        sent,
        vec![
            stored_answer.0,
            json!({"role": "user", "content": "continue"})
        ]
    );
}
