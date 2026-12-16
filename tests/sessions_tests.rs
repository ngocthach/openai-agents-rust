//! Exercise the session backends end to end: encryption with TTL, SQLite branching and usage
//! analytics, Responses compaction against a mock OpenAI endpoint, and the Dapr state API
//! against a mock sidecar. No real network or external services are used.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[cfg(feature = "sqlite")]
use openai_agents_sdk::memory::AdvancedSqliteSession;
#[cfg(feature = "encrypt")]
use openai_agents_sdk::memory::{CompactionMode, EncryptedSession};
use openai_agents_sdk::memory::{
    DaprConsistency, DaprSession, InMemorySession, OpenAIResponsesCompactionArgs,
    OpenAIResponsesCompactionSession, Session, SessionRunCompletion,
};
use openai_agents_sdk::testing::{FakeModel, assistant_message};
use openai_agents_sdk::usage::Usage;
use openai_agents_sdk::{Agent, InputItem, OpenAIClient, RunOptions, Runner};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[cfg(feature = "encrypt")]
const TEST_KEY: &str = "0123456789abcdef0123456789abcdef";

/// One request seen by a mock server: method, path with query, and parsed JSON body.
#[derive(Debug, Clone)]
struct Request {
    method: String,
    path: String,
    body: Value,
}

/// What a mock server answers with.
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Reply {
    fn json(value: Value) -> Self {
        Reply {
            status: 200,
            headers: vec![("content-type".into(), "application/json".into())],
            body: value.to_string(),
        }
    }

    fn empty(status: u16) -> Self {
        Reply {
            status,
            headers: Vec::new(),
            body: String::new(),
        }
    }
}

type Handler = Arc<dyn Fn(&Request) -> Reply + Send + Sync>;

/// Start a mock HTTP server driven by `handler`; returns its base URL.
async fn serve(handler: Handler) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let handler = handler.clone();
            tokio::spawn(async move {
                let Some(request) = read_request(&mut sock).await else {
                    return;
                };
                let reply = handler(&request);
                let mut head = format!(
                    "HTTP/1.1 {} OK\r\ncontent-length: {}\r\nconnection: close\r\n",
                    reply.status,
                    reply.body.len()
                );
                for (k, v) in &reply.headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str("\r\n");
                head.push_str(&reply.body);
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    format!("http://{addr}")
}

/// Read one HTTP request, honouring `content-length`.
async fn read_request(sock: &mut tokio::net::TcpStream) -> Option<Request> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        let n = sock.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        let text = String::from_utf8_lossy(&buf).to_string();
        let Some(idx) = text.find("\r\n\r\n") else {
            continue;
        };
        let headers = &text[..idx];
        let len: usize = headers
            .lines()
            .find_map(|l| {
                l.to_lowercase()
                    .strip_prefix("content-length:")
                    .map(|v| v.trim().parse().unwrap_or(0))
            })
            .unwrap_or(0);
        if buf.len() < idx + 4 + len {
            continue;
        }
        let mut parts = headers.split_whitespace();
        let method = parts.next()?.to_string();
        let path = parts.next()?.to_string();
        let body = serde_json::from_slice(&buf[idx + 4..idx + 4 + len]).unwrap_or(Value::Null);
        return Some(Request { method, path, body });
    }
}

/// A mock OpenAI endpoint answering the queued replies in order; returns the base URL for
/// [`OpenAIClient::with_base_url`] and the captured requests.
async fn mock_openai(replies: Vec<Value>) -> (String, Arc<Mutex<Vec<Request>>>) {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let queue = Arc::new(Mutex::new(replies.into_iter().collect::<Vec<_>>()));
    let cap = captured.clone();
    let base = serve(Arc::new(move |req: &Request| {
        cap.lock().unwrap().push(req.clone());
        let mut queue = queue.lock().unwrap();
        let reply = if queue.is_empty() {
            json!({"error": {"message": "unexpected request"}})
        } else {
            queue.remove(0)
        };
        Reply::json(reply)
    }))
    .await;
    (format!("{base}/v1"), captured)
}

fn compaction_reply(text: &str) -> Value {
    json!({
        "id": "cmp_1",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
        "usage": {"input_tokens": 500, "output_tokens": 30, "total_tokens": 530},
    })
}

/// A long history: one user message plus enough model items to pass the default threshold.
fn long_history() -> Vec<InputItem> {
    let mut items = vec![InputItem::user("What is the weather?")];
    for i in 0..12 {
        items.push(InputItem::assistant(format!("turn {i}")));
    }
    items
}

#[cfg(feature = "encrypt")]
#[tokio::test]
async fn encrypted_session_round_trips_and_hides_plaintext() {
    let inner = Arc::new(InMemorySession::new("s1"));
    let session = EncryptedSession::new("s1", inner.clone(), TEST_KEY, 600).unwrap();

    session
        .add_items(vec![
            InputItem::user("my social security number"),
            InputItem::assistant("noted"),
        ])
        .await
        .unwrap();

    let stored = inner.get_items(None).await.unwrap();
    assert_eq!(stored.len(), 2);
    for item in &stored {
        let v = item.as_value();
        assert_eq!(v["__enc__"], 1);
        assert_eq!(v["kid"], "hkdf-v1");
        assert_eq!(v["v"], 1);
        assert!(v["payload"].as_str().is_some());
        assert!(!v.to_string().contains("social"));
    }

    let items = session.get_items(None).await.unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(
        items[0].text_content().as_deref(),
        Some("my social security number")
    );
    assert_eq!(session.get_items(Some(1)).await.unwrap().len(), 1);

    assert_eq!(
        session
            .pop_item()
            .await
            .unwrap()
            .unwrap()
            .text_content()
            .as_deref(),
        Some("noted")
    );
    session.clear_session().await.unwrap();
    assert!(session.get_items(None).await.unwrap().is_empty());
    assert!(inner.get_items(None).await.unwrap().is_empty());
}

#[cfg(feature = "encrypt")]
#[tokio::test]
async fn encrypted_session_skips_expired_items() {
    let inner = Arc::new(InMemorySession::new("s1"));
    let session = EncryptedSession::new("s1", inner.clone(), TEST_KEY, 1).unwrap();
    session
        .add_items(vec![InputItem::user("short lived")])
        .await
        .unwrap();
    assert_eq!(session.get_items(None).await.unwrap().len(), 1);

    tokio::time::sleep(std::time::Duration::from_millis(2100)).await;

    // The envelope is still stored, but it is no longer returned as history.
    assert_eq!(inner.get_items(None).await.unwrap().len(), 1);
    assert!(session.get_items(None).await.unwrap().is_empty());
    assert!(session.get_items(Some(5)).await.unwrap().is_empty());
}

#[cfg(feature = "encrypt")]
#[tokio::test]
async fn encrypted_session_rejects_a_wrong_key_and_a_wrong_session_id() {
    let inner = Arc::new(InMemorySession::new("s1"));
    let writer = EncryptedSession::new("s1", inner.clone(), TEST_KEY, 600).unwrap();
    writer
        .add_items(vec![InputItem::user("classified")])
        .await
        .unwrap();

    let wrong_key =
        EncryptedSession::new("s1", inner.clone(), "fedcba9876543210fedcba9876543210", 600)
            .unwrap();
    assert!(wrong_key.get_items(None).await.unwrap().is_empty());

    // The session id is the HKDF salt, so another session cannot read these items either.
    let wrong_salt = EncryptedSession::new("s2", inner.clone(), TEST_KEY, 600).unwrap();
    assert!(wrong_salt.get_items(None).await.unwrap().is_empty());

    // The original key still reads them.
    assert_eq!(writer.get_items(None).await.unwrap().len(), 1);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn advanced_sqlite_session_tracks_branches_turns_and_usage() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("advanced.db");
    let session = AdvancedSqliteSession::open("u1", &path).unwrap();

    session
        .add_items(vec![
            InputItem::user("What is Rust?"),
            InputItem(json!({"type": "function_call", "name": "search", "arguments": "{}"})),
            InputItem::assistant("A systems language"),
        ])
        .await
        .unwrap();
    session
        .store_run_usage(&Usage::single(200, 40))
        .await
        .unwrap();
    session
        .add_items(vec![
            InputItem::user("And Python?"),
            InputItem::assistant("A scripting language"),
        ])
        .await
        .unwrap();
    session
        .store_run_usage(&Usage::single(80, 20))
        .await
        .unwrap();

    assert_eq!(session.get_items(None).await.unwrap().len(), 5);
    let turns = session.get_conversation_turns(None).await.unwrap();
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[1].content, "And Python?");

    let tools = session.get_tool_usage(None).await.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].tool_name, "search");

    let usage = session.get_session_usage(None).await.unwrap().unwrap();
    assert_eq!(usage.requests, 2);
    assert_eq!(usage.total_tokens, 340);
    let turn_usage = session.get_turn_usage(Some(1), None).await.unwrap();
    assert_eq!(turn_usage.len(), 1);
    assert_eq!(turn_usage[0].input_tokens, 200);

    // Fork before turn 2: the first turn's items are shared, the rest is dropped.
    let branch = session
        .create_branch_from_turn(2, Some("retry"))
        .await
        .unwrap();
    assert_eq!(branch, "retry");
    assert_eq!(session.current_branch(), "retry");
    let forked = session.get_items(None).await.unwrap();
    assert_eq!(forked.len(), 3);
    session
        .add_items(vec![InputItem::user("And Go?")])
        .await
        .unwrap();
    assert_eq!(session.get_items(None).await.unwrap().len(), 4);
    assert_eq!(session.get_conversation_turns(None).await.unwrap().len(), 2);

    session.switch_to_branch("main").await.unwrap();
    assert_eq!(session.get_items(None).await.unwrap().len(), 5);

    let branches = session.list_branches().await.unwrap();
    assert_eq!(branches.len(), 2);
    let main = branches.iter().find(|b| b.branch_id == "main").unwrap();
    assert!(main.is_current);
    assert_eq!(main.user_turns, 2);

    // Reopening the file keeps structure and usage.
    drop(session);
    let reopened = AdvancedSqliteSession::open("u1", &path).unwrap();
    assert_eq!(reopened.get_items(None).await.unwrap().len(), 5);
    assert_eq!(reopened.list_branches().await.unwrap().len(), 2);
    assert_eq!(
        reopened
            .get_session_usage(Some("main"))
            .await
            .unwrap()
            .unwrap()
            .total_tokens,
        340
    );

    reopened.delete_branch("retry", false).await.unwrap();
    assert_eq!(reopened.list_branches().await.unwrap().len(), 1);
    assert_eq!(reopened.get_items(None).await.unwrap().len(), 5);
}

#[tokio::test]
async fn compaction_session_sends_previous_response_id_and_replaces_history() {
    let (base, captured) = mock_openai(vec![compaction_reply("Summary of the conversation")]).await;
    let inner = Arc::new(InMemorySession::new("s1"));
    inner.add_items(long_history()).await.unwrap();

    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base));

    let usage = session
        .run_compaction(OpenAIResponsesCompactionArgs {
            response_id: Some("resp_42".into()),
            store: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();

    let requests = captured.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/v1/responses/compact");
    assert_eq!(requests[0].body["model"], "gpt-6-luna");
    assert_eq!(requests[0].body["previous_response_id"], "resp_42");
    assert!(requests[0].body.get("input").is_none());

    // History was replaced by the compacted output.
    let items = inner.get_items(None).await.unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(
        items[0].text_content().as_deref(),
        Some("Summary of the conversation")
    );
    assert_eq!(usage.requests, 1);
    assert_eq!(usage.total_tokens, 530);
}

#[tokio::test]
async fn compaction_session_declines_below_the_threshold_and_honours_force() {
    let (base, captured) = mock_openai(vec![compaction_reply("Summary")]).await;
    let inner = Arc::new(InMemorySession::new("s1"));
    inner
        .add_items(vec![InputItem::user("hi"), InputItem::assistant("hello")])
        .await
        .unwrap();
    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base));

    let declined = session
        .run_compaction(OpenAIResponsesCompactionArgs {
            response_id: Some("resp_1".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(declined, Usage::default());
    assert!(captured.lock().unwrap().is_empty());
    assert_eq!(inner.get_items(None).await.unwrap().len(), 2);

    session
        .run_compaction(OpenAIResponsesCompactionArgs {
            response_id: Some("resp_1".into()),
            force: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(captured.lock().unwrap().len(), 1);
    assert_eq!(inner.get_items(None).await.unwrap().len(), 1);
}

#[cfg(feature = "encrypt")]
#[tokio::test]
async fn compaction_over_an_encrypted_store_sends_plaintext_and_rewrites_envelopes() {
    let (base, captured) = mock_openai(vec![compaction_reply("Compacted")]).await;
    let store = Arc::new(InMemorySession::new("s1"));
    let encrypted = Arc::new(EncryptedSession::new("s1", store.clone(), TEST_KEY, 600).unwrap());
    encrypted
        .add_items(vec![
            InputItem::user("remember my secret phrase"),
            InputItem::assistant("ok"),
        ])
        .await
        .unwrap();

    let session = OpenAIResponsesCompactionSession::new("s1", encrypted.clone())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base))
        .with_compaction_mode(CompactionMode::Input);

    session
        .run_compaction(OpenAIResponsesCompactionArgs {
            response_id: Some("resp_1".into()),
            force: true,
            ..Default::default()
        })
        .await
        .unwrap();

    // The compaction request carries decrypted history, not envelopes.
    let body = captured.lock().unwrap()[0].body.clone();
    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 2);
    assert!(body.to_string().contains("remember my secret phrase"));
    assert!(!body.to_string().contains("__enc__"));

    // The replacement went back through the encryption layer.
    let raw = store.get_items(None).await.unwrap();
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0].as_value()["__enc__"], 1);
    assert_eq!(
        encrypted.get_items(None).await.unwrap()[0]
            .text_content()
            .as_deref(),
        Some("Compacted")
    );
}

#[tokio::test]
async fn runner_triggers_compaction_after_a_run() {
    openai_agents_sdk::set_tracing_disabled(true);
    let (base, captured) = mock_openai(vec![compaction_reply("Recap")]).await;

    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![assistant_message("Hello!")]);
    let agent = Agent::<()>::new("Assistant").with_model_instance(model.clone());

    let inner = Arc::new(InMemorySession::new("s1"));
    inner.add_items(long_history()).await.unwrap();
    let session = Arc::new(
        OpenAIResponsesCompactionSession::new("s1", inner.clone())
            .unwrap()
            .with_client(OpenAIClient::new("sk-test").with_base_url(base)),
    );

    let result = Runner::run_with_options(
        &agent,
        "Say hello",
        RunOptions::new(()).session(session.clone()),
    )
    .await
    .unwrap();
    assert_eq!(result.final_output_text().as_deref(), Some("Hello!"));

    // The runner called `on_run_completed`, which compacted using the model's response id.
    let requests = captured.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].path, "/v1/responses/compact");
    assert_eq!(requests[0].body["previous_response_id"], "resp_fake_1");
    assert_eq!(model.calls().len(), 1);

    // History is the compacted output, and the compaction usage is part of the run usage.
    let items = inner.get_items(None).await.unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].text_content().as_deref(), Some("Recap"));
    let usage = result.usage();
    assert_eq!(usage.requests, 2);
    assert_eq!(usage.input_tokens, 10 + 500);
    assert_eq!(usage.output_tokens, 5 + 30);
}

/// State of the mock Dapr sidecar: the store (value + etag per key) and the requests seen.
#[derive(Debug, Default)]
struct DaprState {
    store: HashMap<String, (String, String)>,
    requests: Vec<Request>,
    conflicts_left: u32,
}

/// A mock Dapr sidecar: an in-memory state store with ETags.
///
/// The first `conflicts` conditional writes to the messages key are rejected with 409 so the
/// session's retry path is exercised.
async fn mock_dapr(conflicts: u32) -> (String, Arc<Mutex<DaprState>>) {
    let shared = Arc::new(Mutex::new(DaprState {
        conflicts_left: conflicts,
        ..Default::default()
    }));
    let revision = Arc::new(Mutex::new(0u64));
    let state = shared.clone();
    let base = serve(Arc::new(move |req: &Request| {
        let path = req.path.split('?').next().unwrap_or_default().to_string();
        let Some(rest) = path.strip_prefix("/v1.0/state/statestore") else {
            return Reply::empty(404);
        };
        let key = rest.trim_start_matches('/').to_string();
        let mut state = state.lock().unwrap();
        state.requests.push(req.clone());
        match req.method.as_str() {
            "GET" => match state.store.get(&key) {
                None => Reply::empty(204),
                Some((value, etag)) => Reply {
                    status: 200,
                    headers: vec![
                        ("content-type".into(), "application/json".into()),
                        ("etag".into(), etag.clone()),
                    ],
                    body: value.clone(),
                },
            },
            "POST" => {
                let entry = &req.body[0];
                let entry_key = entry["key"].as_str().unwrap_or_default().to_string();
                let sent_etag = entry["etag"].as_str().map(str::to_string);
                let current = state.store.get(&entry_key).map(|(_, e)| e.clone());
                let seeded_conflict = sent_etag.is_some()
                    && entry_key.ends_with(":messages")
                    && state.conflicts_left > 0;
                if seeded_conflict {
                    state.conflicts_left -= 1;
                }
                if seeded_conflict || (sent_etag.is_some() && sent_etag != current) {
                    return Reply {
                        status: 409,
                        headers: Vec::new(),
                        body: json!({"errorCode": "ERR_STATE_SAVE"}).to_string(),
                    };
                }
                let mut revision = revision.lock().unwrap();
                *revision += 1;
                state.store.insert(
                    entry_key,
                    (entry["value"].to_string(), revision.to_string()),
                );
                Reply::empty(204)
            }
            "DELETE" => {
                state.store.remove(&key);
                Reply::empty(204)
            }
            _ => Reply::empty(405),
        }
    }))
    .await;
    (base, shared)
}

#[tokio::test]
async fn dapr_session_round_trips_against_a_mock_sidecar() {
    let (base, state) = mock_dapr(1).await;
    let session = DaprSession::new("user-123", "statestore", &base)
        .with_consistency(DaprConsistency::Strong)
        .with_ttl(600);

    assert_eq!(session.messages_key(), "user-123:messages");
    assert_eq!(session.metadata_key(), "user-123:metadata");
    assert!(session.get_items(None).await.unwrap().is_empty());

    session
        .add_items(vec![InputItem::user("hello"), InputItem::assistant("hi")])
        .await
        .unwrap();
    // The second append hits the seeded 409 and succeeds on retry.
    session
        .add_items(vec![InputItem::user("again")])
        .await
        .unwrap();

    let items = session.get_items(None).await.unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(items[0].text_content().as_deref(), Some("hello"));
    assert_eq!(items[2].text_content().as_deref(), Some("again"));
    assert_eq!(session.get_items(Some(2)).await.unwrap().len(), 2);
    assert!(session.get_items(Some(0)).await.unwrap().is_empty());

    {
        let state = state.lock().unwrap();
        assert_eq!(
            state.conflicts_left, 0,
            "the seeded conflict was not served"
        );

        // The stored value is a JSON array of serialized items, as Python writes it.
        let (value, _) = state.store.get("user-123:messages").unwrap();
        let parsed: Value = serde_json::from_str(value).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), 3);
        let metadata: Value =
            serde_json::from_str(&state.store.get("user-123:metadata").unwrap().0).unwrap();
        assert_eq!(metadata["session_id"], "user-123");
        assert!(metadata["created_at"].as_str().is_some());

        // Reads carry the consistency level; writes carry it plus the TTL and, once an ETag
        // has been read, first-write concurrency.
        let gets: Vec<&Request> = state
            .requests
            .iter()
            .filter(|r| r.method == "GET")
            .collect();
        assert!(!gets.is_empty());
        assert!(gets.iter().all(|r| r.path.contains("consistency=strong")));

        let posts: Vec<&Request> = state
            .requests
            .iter()
            .filter(|r| r.method == "POST")
            .collect();
        assert!(posts.len() >= 3);
        for post in &posts {
            assert_eq!(post.path, "/v1.0/state/statestore");
            let entry = &post.body[0];
            assert_eq!(entry["metadata"]["ttlInSeconds"], "600");
            assert_eq!(entry["options"]["consistency"], "strong");
        }
        let conditional: Vec<&&Request> = posts
            .iter()
            .filter(|p| p.body[0]["etag"].is_string())
            .collect();
        assert!(conditional.len() >= 2);
        assert!(
            conditional
                .iter()
                .all(|p| p.body[0]["options"]["concurrency"] == "first-write")
        );
    }

    assert_eq!(
        session
            .pop_item()
            .await
            .unwrap()
            .unwrap()
            .text_content()
            .as_deref(),
        Some("again")
    );
    assert_eq!(session.get_items(None).await.unwrap().len(), 2);

    session.clear_session().await.unwrap();
    assert!(session.get_items(None).await.unwrap().is_empty());
    assert!(state.lock().unwrap().store.is_empty());
    assert!(session.pop_item().await.unwrap().is_none());
}

/// A session that appends an extra item the moment compaction reads the history, standing in
/// for another process writing to the same store.
#[derive(Debug)]
struct RacingSession {
    inner: Arc<InMemorySession>,
    inject_on_read: Mutex<Option<InputItem>>,
}

#[async_trait::async_trait]
impl Session for RacingSession {
    fn session_id(&self) -> &str {
        self.inner.session_id()
    }

    async fn get_items(&self, limit: Option<usize>) -> openai_agents_sdk::Result<Vec<InputItem>> {
        let items = self.inner.get_items(limit).await?;
        // The first read is the compaction snapshot; append behind its back afterwards.
        let extra = self.inject_on_read.lock().unwrap().take();
        if let Some(extra) = extra {
            self.inner.add_items(vec![extra]).await?;
        }
        Ok(items)
    }

    async fn add_items(&self, items: Vec<InputItem>) -> openai_agents_sdk::Result<()> {
        self.inner.add_items(items).await
    }

    async fn pop_item(&self) -> openai_agents_sdk::Result<Option<InputItem>> {
        self.inner.pop_item().await
    }

    async fn clear_session(&self) -> openai_agents_sdk::Result<()> {
        self.inner.clear_session().await
    }
}

#[tokio::test]
async fn compaction_retains_history_when_another_writer_appends_mid_request() {
    let (base, captured) = mock_openai(vec![compaction_reply("Summary")]).await;
    let inner = Arc::new(InMemorySession::new("s1"));
    inner.add_items(long_history()).await.unwrap();
    let racing = Arc::new(RacingSession {
        inner: inner.clone(),
        inject_on_read: Mutex::new(Some(InputItem::user("snuck in"))),
    });

    let session = OpenAIResponsesCompactionSession::new("s1", racing)
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base));

    let usage = session
        .run_compaction(OpenAIResponsesCompactionArgs {
            response_id: Some("resp_1".into()),
            store: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();

    // The request was made and billed, but the replacement was skipped because the stored
    // history no longer matched the snapshot, so the concurrent append is not lost.
    assert_eq!(captured.lock().unwrap().len(), 1);
    assert_eq!(usage.requests, 1);
    let items = inner.get_items(None).await.unwrap();
    assert_eq!(items.len(), long_history().len() + 1);
    assert_eq!(
        items.last().unwrap().text_content().as_deref(),
        Some("snuck in")
    );
}

#[tokio::test]
async fn compaction_skips_without_a_response_id_and_defers_for_local_tool_outputs() {
    let (base, captured) = mock_openai(vec![compaction_reply("Recap")]).await;
    let inner = Arc::new(InMemorySession::new("s1"));
    inner.add_items(long_history()).await.unwrap();
    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base));

    // No response id: there is nothing to compact against, so no request is sent.
    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: None,
            store: None,
            has_local_tool_outputs: false,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage, Usage::default());
    assert!(captured.lock().unwrap().is_empty());

    // Local tool outputs defer the compaction instead of running it.
    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_1".into()),
            store: Some(true),
            has_local_tool_outputs: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage, Usage::default());
    assert!(captured.lock().unwrap().is_empty());
    assert_eq!(inner.get_items(None).await.unwrap().len(), 13);

    // The next settled turn forces the deferred compaction even though the decision hook now
    // declines; the stored history is unchanged, so only the deferral can explain the call.
    let session = session.with_should_trigger_compaction(|_| false);
    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_2".into()),
            store: Some(true),
            has_local_tool_outputs: false,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage.requests, 1);
    let requests = captured.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].body["previous_response_id"], "resp_2");
    assert_eq!(inner.get_items(None).await.unwrap().len(), 1);
}

/// An envelope and master key produced by the Python SDK's `EncryptedSession` with
/// `cryptography` 48, pinning cross-language compatibility of the stored history.
#[cfg(feature = "encrypt")]
#[tokio::test]
async fn encrypted_session_reads_history_written_by_the_python_sdk() {
    const PYTHON_PAYLOAD: &str = "gAAAAABlU_EAyicwKYzApg0fhqXu4Mf3MVoIR0uJ44-qrbeqamzFwpJDScnj0z_en8pDpJuSDaVsUBtisfKKy0CLq497sBTG0Y4xoA_8WDOETvmk20rM7SUC2AHvNPk5Z7cctoi6GNrROOABA0B_fT-L9HlY_1DTjA==";
    const CREATED_AT: u64 = 1_700_000_000;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let inner = Arc::new(InMemorySession::new("user-123"));
    inner
        .add_items(vec![InputItem(json!({
            "__enc__": 1,
            "v": 1,
            "kid": "hkdf-v1",
            "payload": PYTHON_PAYLOAD,
        }))])
        .await
        .unwrap();

    // The vector was minted in 2023, so the TTL has to still cover it.
    let session =
        EncryptedSession::new("user-123", inner.clone(), TEST_KEY, now - CREATED_AT + 600).unwrap();
    let items = session.get_items(None).await.unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].role(), Some("user"));
    assert_eq!(
        items[0].text_content().as_deref(),
        Some("hello from python (raw)")
    );

    // Appending through the Rust session leaves a history Python can still read in full: both
    // envelopes carry Fernet tokens under the same key.
    session
        .add_items(vec![InputItem::assistant("hello from rust")])
        .await
        .unwrap();
    let raw = inner.get_items(None).await.unwrap();
    assert_eq!(raw.len(), 2);
    for envelope in &raw {
        let v = envelope.as_value();
        assert_eq!(v["__enc__"], 1);
        assert_eq!(v["v"], 1);
        assert_eq!(v["kid"], "hkdf-v1");
        let payload = v["payload"].as_str().unwrap();
        assert!(payload.starts_with("gAAAAA"), "{payload}");
        assert!(session.envelope_timestamp(envelope).is_some());
    }
    assert_eq!(session.get_items(None).await.unwrap().len(), 2);
}

/// Digests of `items`, as the runner records them for the last model exchange.
fn exchange_digests(items: &[InputItem]) -> Vec<String> {
    items
        .iter()
        .map(openai_agents_sdk::memory::compaction_item_digest)
        .collect()
}

#[tokio::test]
async fn compaction_replaces_only_the_suffix_the_model_exchange_covers() {
    let (base, captured) = mock_openai(vec![compaction_reply("Recap of the last turn")]).await;
    let inner = Arc::new(InMemorySession::new("s1"));

    // Two turns: only the second was part of the latest model exchange.
    let retained = vec![
        InputItem::user("turn one question"),
        InputItem::assistant("turn one answer"),
    ];
    let replaceable = vec![
        InputItem::user("turn two question"),
        InputItem::assistant("turn two answer"),
    ];
    let mut history = retained.clone();
    history.extend(replaceable.clone());
    inner.add_items(history).await.unwrap();

    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base))
        .with_should_trigger_compaction(|_| true);

    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_1".into()),
            store: Some(true),
            has_local_tool_outputs: false,
            model_exchange: exchange_digests(&replaceable),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage.requests, 1);

    // A partial suffix cannot be summarized through a response chain, so the request carries
    // exactly the replaceable items as explicit input.
    let body = captured.lock().unwrap()[0].body.clone();
    assert!(body.get("previous_response_id").is_none(), "{body}");
    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 2);
    assert_eq!(input[0]["content"], "turn two question");

    // The earlier turn survives; only the matched suffix became the summary.
    let items = inner.get_items(None).await.unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(
        items[0].text_content().as_deref(),
        Some("turn one question")
    );
    assert_eq!(items[1].text_content().as_deref(), Some("turn one answer"));
    assert_eq!(
        items[2].text_content().as_deref(),
        Some("Recap of the last turn")
    );
}

#[tokio::test]
async fn compaction_retains_history_it_cannot_match_or_safely_split() {
    let inner = Arc::new(InMemorySession::new("s1"));
    inner
        .add_items(vec![
            InputItem::user("question"),
            InputItem::assistant("answer"),
        ])
        .await
        .unwrap();
    let original = inner.get_items(None).await.unwrap();

    // Nothing in the stored tail belongs to the exchange: no request, no change.
    let (base, captured) = mock_openai(vec![]).await;
    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base))
        .with_should_trigger_compaction(|_| true);
    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_1".into()),
            store: Some(true),
            has_local_tool_outputs: false,
            model_exchange: exchange_digests(&[InputItem::user("something else")]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage, Usage::default());
    assert!(captured.lock().unwrap().is_empty());
    assert_eq!(inner.get_items(None).await.unwrap(), original);

    // A suffix that starts after the only user message has nothing safe to start from.
    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_2".into()),
            store: Some(true),
            has_local_tool_outputs: false,
            model_exchange: exchange_digests(&original[1..]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage, Usage::default());
    assert!(captured.lock().unwrap().is_empty());
    assert_eq!(inner.get_items(None).await.unwrap(), original);
}

#[tokio::test]
async fn compaction_refuses_to_split_a_pending_tool_call() {
    let (base, captured) = mock_openai(vec![]).await;
    let inner = Arc::new(InMemorySession::new("s1"));
    // The call's output has not been stored yet, so the group is incomplete.
    let history = vec![
        InputItem::user("old"),
        InputItem::assistant("old answer"),
        InputItem::user("use the tool"),
        InputItem(json!({"type": "function_call", "call_id": "c1", "name": "f"})),
    ];
    inner.add_items(history.clone()).await.unwrap();

    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base))
        .with_should_trigger_compaction(|_| true);

    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_1".into()),
            store: Some(true),
            has_local_tool_outputs: false,
            model_exchange: exchange_digests(&history[2..]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage, Usage::default());
    assert!(captured.lock().unwrap().is_empty());
    assert_eq!(inner.get_items(None).await.unwrap().len(), 4);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_sessions_replace_a_compaction_suffix_atomically() {
    use openai_agents_sdk::memory::{CompactionSnapshot, SqliteSession};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("compaction.db");
    let session = SqliteSession::open("u1", &path).unwrap();
    session
        .add_items(vec![
            InputItem::user("a"),
            InputItem::assistant("b"),
            InputItem::user("c"),
            InputItem::assistant("d"),
        ])
        .await
        .unwrap();

    // A bounded window reports that it did not reach the start of the history.
    let window = session.compaction_snapshot(2).await.unwrap().unwrap();
    assert_eq!(window.items.len(), 2);
    assert_eq!(window.handles.len(), 2);
    assert!(!window.complete);
    assert_eq!(window.items[0].text_content().as_deref(), Some("c"));

    let full: CompactionSnapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert!(full.complete);
    assert_eq!(full.items.len(), 4);

    // Replacing the last two leaves the first two untouched.
    assert!(
        session
            .replace_compaction_suffix(&full.handles[2..], vec![InputItem::assistant("summary")])
            .await
            .unwrap()
    );
    let items = session.get_items(None).await.unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(items[2].text_content().as_deref(), Some("summary"));

    // The stale handles no longer name the stored tail, so a replay changes nothing.
    assert!(
        !session
            .replace_compaction_suffix(&full.handles[2..], vec![InputItem::assistant("again")])
            .await
            .unwrap()
    );
    assert_eq!(session.get_items(None).await.unwrap().len(), 3);

    // An append after the snapshot is likewise detected rather than overwritten.
    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    session
        .add_items(vec![InputItem::user("later")])
        .await
        .unwrap();
    assert!(
        !session
            .replace_compaction_suffix(&snapshot.handles[..], vec![InputItem::assistant("x")])
            .await
            .unwrap()
    );
    assert_eq!(session.get_items(None).await.unwrap().len(), 4);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn advanced_sqlite_suffix_replacement_is_scoped_to_the_branch() {
    let session = AdvancedSqliteSession::in_memory("u1").unwrap();
    session
        .add_items(vec![InputItem::user("q1"), InputItem::assistant("a1")])
        .await
        .unwrap();
    session
        .add_items(vec![InputItem::user("q2"), InputItem::assistant("a2")])
        .await
        .unwrap();
    let branch = session
        .create_branch_from_turn(2, Some("fork"))
        .await
        .unwrap();
    session
        .add_items(vec![
            InputItem::user("q2 alt"),
            InputItem::assistant("a2 alt"),
        ])
        .await
        .unwrap();

    // Replace the fork's last turn.
    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert_eq!(snapshot.items.len(), 4);
    assert!(
        session
            .replace_compaction_suffix(&snapshot.handles[2..], vec![InputItem::assistant("recap")])
            .await
            .unwrap()
    );
    let forked = session.get_items(None).await.unwrap();
    assert_eq!(forked.len(), 3);
    assert_eq!(forked[2].text_content().as_deref(), Some("recap"));

    // `main` still has its own four items, including the shared first turn.
    session.switch_to_branch("main").await.unwrap();
    let main = session.get_items(None).await.unwrap();
    assert_eq!(main.len(), 4);
    assert_eq!(main[0].text_content().as_deref(), Some("q1"));
    assert_eq!(main[3].text_content().as_deref(), Some("a2"));
    assert_eq!(session.list_branches().await.unwrap().len(), 2);
    assert_eq!(branch, "fork");
}

#[cfg(feature = "encrypt")]
#[tokio::test]
async fn encrypted_sessions_forward_compaction_snapshots_in_plaintext() {
    let store = Arc::new(InMemorySession::new("s1"));
    let session = EncryptedSession::new("s1", store.clone(), TEST_KEY, 600).unwrap();
    session
        .add_items(vec![
            InputItem::user("secret one"),
            InputItem::assistant("secret two"),
        ])
        .await
        .unwrap();

    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert!(snapshot.complete);
    assert_eq!(snapshot.items.len(), 2);
    assert_eq!(
        snapshot.items[0].text_content().as_deref(),
        Some("secret one")
    );

    // The replacement goes back through the encryption layer.
    assert!(
        session
            .replace_compaction_suffix(&snapshot.handles[1..], vec![InputItem::assistant("recap")])
            .await
            .unwrap()
    );
    let raw = store.get_items(None).await.unwrap();
    assert_eq!(raw.len(), 2);
    assert!(raw.iter().all(|i| i.as_value()["__enc__"] == 1));
    let items = session.get_items(None).await.unwrap();
    assert_eq!(items[1].text_content().as_deref(), Some("recap"));

    // An envelope this key cannot read holds everything before it out of the window.
    store
        .add_items(vec![InputItem(json!({
            "__enc__": 1, "v": 1, "kid": "hkdf-v1", "payload": "gAAAAABlU_EAbm90LWEtdG9rZW4=",
        }))])
        .await
        .unwrap();
    session
        .add_items(vec![InputItem::user("after the bad one")])
        .await
        .unwrap();
    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert!(!snapshot.complete);
    assert_eq!(snapshot.items.len(), 1);
    assert_eq!(
        snapshot.items[0].text_content().as_deref(),
        Some("after the bad one")
    );
}

#[tokio::test]
async fn dapr_sessions_replace_a_compaction_suffix_under_an_etag() {
    let (base, _state) = mock_dapr(0).await;
    let session = DaprSession::new("user-123", "statestore", &base);
    session
        .add_items(vec![
            InputItem::user("a"),
            InputItem::assistant("b"),
            InputItem::user("c"),
        ])
        .await
        .unwrap();

    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert!(snapshot.complete);
    assert_eq!(snapshot.items.len(), 3);
    let bounded = session.compaction_snapshot(2).await.unwrap().unwrap();
    assert!(!bounded.complete);
    assert_eq!(bounded.items.len(), 2);

    assert!(
        session
            .replace_compaction_suffix(&snapshot.handles[1..], vec![InputItem::assistant("recap")])
            .await
            .unwrap()
    );
    let items = session.get_items(None).await.unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].text_content().as_deref(), Some("a"));
    assert_eq!(items[1].text_content().as_deref(), Some("recap"));

    // Stale handles are refused rather than applied to the new tail.
    assert!(
        !session
            .replace_compaction_suffix(&snapshot.handles[1..], vec![InputItem::assistant("x")])
            .await
            .unwrap()
    );
    assert_eq!(session.get_items(None).await.unwrap().len(), 2);
}

#[tokio::test]
async fn runner_compacts_only_what_the_run_loaded_from_a_limited_session() {
    openai_agents_sdk::set_tracing_disabled(true);
    let (base, captured) = mock_openai(vec![compaction_reply("Recap")]).await;

    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![assistant_message("Hello!")]);
    let agent = Agent::<()>::new("Assistant").with_model_instance(model.clone());

    // The session only exposes its last two items to a run, so older history was never part of
    // the model exchange and must survive compaction.
    let inner = Arc::new(
        InMemorySession::new("s1").with_settings(openai_agents_sdk::SessionSettings::with_limit(2)),
    );
    inner
        .add_items(vec![
            InputItem::user("ancient question"),
            InputItem::assistant("ancient answer"),
            InputItem::user("recent question"),
            InputItem::assistant("recent answer"),
        ])
        .await
        .unwrap();

    let session = Arc::new(
        OpenAIResponsesCompactionSession::new("s1", inner.clone())
            .unwrap()
            .with_client(OpenAIClient::new("sk-test").with_base_url(base))
            .with_should_trigger_compaction(|_| true),
    );

    let result = Runner::run_with_options(
        &agent,
        "Say hello",
        RunOptions::new(()).session(session.clone()),
    )
    .await
    .unwrap();
    assert_eq!(result.final_output_text().as_deref(), Some("Hello!"));

    // The compaction request covers only the loaded window plus this run's items.
    let body = captured.lock().unwrap()[0].body.clone();
    let input = body["input"].as_array().unwrap();
    assert!(
        input
            .iter()
            .all(|i| i["content"] != "ancient question" && i["content"] != "ancient answer"),
        "{body}"
    );

    // The two ancient items are retained, with the summary replacing the rest. The store's own
    // settings cap `get_items(None)`, so reading all of it takes an explicit large limit.
    let items = inner.get_items(Some(usize::MAX)).await.unwrap();
    assert_eq!(items[0].text_content().as_deref(), Some("ancient question"));
    assert_eq!(items[1].text_content().as_deref(), Some("ancient answer"));
    assert_eq!(
        items.last().unwrap().text_content().as_deref(),
        Some("Recap")
    );
    assert!(items.len() < 7, "history should have shrunk: {items:?}");
    assert_eq!(result.usage().requests, 2);
}

/// A session with no atomic suffix replacement, standing in for MongoDB or a user-defined
/// store: it delegates everything and leaves `compaction_snapshot` at its default `None`.
#[derive(Debug)]
struct HookLessSession(Arc<InMemorySession>);

#[async_trait::async_trait]
impl Session for HookLessSession {
    fn session_id(&self) -> &str {
        self.0.session_id()
    }

    async fn get_items(&self, limit: Option<usize>) -> openai_agents_sdk::Result<Vec<InputItem>> {
        self.0.get_items(limit).await
    }

    async fn add_items(&self, items: Vec<InputItem>) -> openai_agents_sdk::Result<()> {
        self.0.add_items(items).await
    }

    async fn pop_item(&self) -> openai_agents_sdk::Result<Option<InputItem>> {
        self.0.pop_item().await
    }

    async fn clear_session(&self) -> openai_agents_sdk::Result<()> {
        self.0.clear_session().await
    }
}

#[tokio::test]
async fn stores_without_the_snapshot_hook_require_complete_coverage() {
    let inner = Arc::new(InMemorySession::new("s1"));
    let history = vec![
        InputItem::user("old question"),
        InputItem::assistant("old answer"),
        InputItem::user("new question"),
        InputItem::assistant("new answer"),
    ];
    inner.add_items(history.clone()).await.unwrap();

    // Only the last turn was part of the exchange. Replacing the whole history would summarize
    // away the older turn with a chain that never contained it, so compaction must refuse.
    let (base, captured) = mock_openai(vec![compaction_reply("Recap")]).await;
    let session =
        OpenAIResponsesCompactionSession::new("s1", Arc::new(HookLessSession(inner.clone())))
            .unwrap()
            .with_client(OpenAIClient::new("sk-test").with_base_url(base))
            .with_should_trigger_compaction(|_| true);

    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_1".into()),
            store: Some(true),
            has_local_tool_outputs: false,
            model_exchange: exchange_digests(&history[2..]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage, Usage::default());
    assert!(captured.lock().unwrap().is_empty());
    assert_eq!(inner.get_items(None).await.unwrap().len(), 4);

    // With the complete history covered, the whole-history fallback still applies.
    let usage = session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_2".into()),
            store: Some(true),
            has_local_tool_outputs: false,
            model_exchange: exchange_digests(&history),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(usage.requests, 1);
    assert_eq!(captured.lock().unwrap().len(), 1);
    let items = inner.get_items(None).await.unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].text_content().as_deref(), Some("Recap"));
}

#[cfg(feature = "encrypt")]
#[tokio::test]
async fn expired_envelopes_do_not_shrink_a_compaction_snapshot() {
    // The Python vector is authentic but was minted in 2023, so it is expired under this TTL.
    // An expired item is already invisible as history, so it must not clear the window the way
    // an unauthenticated envelope does.
    const PYTHON_PAYLOAD: &str = "gAAAAABlU_EAyicwKYzApg0fhqXu4Mf3MVoIR0uJ44-qrbeqamzFwpJDScnj0z_en8pDpJuSDaVsUBtisfKKy0CLq497sBTG0Y4xoA_8WDOETvmk20rM7SUC2AHvNPk5Z7cctoi6GNrROOABA0B_fT-L9HlY_1DTjA==";
    let store = Arc::new(InMemorySession::new("user-123"));
    store
        .add_items(vec![InputItem(json!({
            "__enc__": 1, "v": 1, "kid": "hkdf-v1", "payload": PYTHON_PAYLOAD,
        }))])
        .await
        .unwrap();

    let session = EncryptedSession::new("user-123", store.clone(), TEST_KEY, 600).unwrap();
    session
        .add_items(vec![InputItem::user("still fresh")])
        .await
        .unwrap();

    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert!(
        snapshot.complete,
        "an expired item must not make the window look partial"
    );
    assert_eq!(snapshot.items.len(), 1);
    assert_eq!(
        snapshot.items[0].text_content().as_deref(),
        Some("still fresh")
    );

    // An envelope that cannot be authenticated at all is still treated as coverage loss.
    store
        .add_items(vec![InputItem(json!({
            "__enc__": 1, "v": 1, "kid": "hkdf-v1", "payload": "gAAAAABlU_EAbm90LWEtdG9rZW4=",
        }))])
        .await
        .unwrap();
    session
        .add_items(vec![InputItem::user("after the bad one")])
        .await
        .unwrap();
    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert!(!snapshot.complete);
    assert_eq!(snapshot.items.len(), 1);
}

/// A mock Conversations endpoint: creates `conv_<n>`, records every request, and serves
/// whatever items were posted to the conversation that is currently alive.
fn conversations_mock() -> (Handler, Arc<Mutex<Vec<Request>>>) {
    let captured = Arc::new(Mutex::new(Vec::<Request>::new()));
    let created = Arc::new(Mutex::new(0u32));
    let items = Arc::new(Mutex::new(Vec::<Value>::new()));
    let cap = captured.clone();
    let handler: Handler = Arc::new(move |req: &Request| {
        cap.lock().unwrap().push(req.clone());
        let path = req.path.split('?').next().unwrap_or("").to_string();
        let path = path.strip_prefix("/v1").unwrap_or(&path).to_string();
        if req.method == "POST" && path == "/conversations" {
            let mut n = created.lock().unwrap();
            *n += 1;
            items.lock().unwrap().clear();
            return Reply::json(json!({"id": format!("conv_{n}")}));
        }
        if req.method == "POST" && path.ends_with("/items") {
            let mut stored = items.lock().unwrap();
            for item in req.body["items"].as_array().cloned().unwrap_or_default() {
                stored.push(item);
            }
            return Reply::json(json!({"data": []}));
        }
        if req.method == "GET" && path.ends_with("/items") {
            let stored = items.lock().unwrap().clone();
            let desc = req.path.contains("order=desc");
            let data: Vec<Value> = if desc {
                stored.into_iter().rev().collect()
            } else {
                stored
            };
            return Reply::json(json!({"data": data, "has_more": false, "last_id": Value::Null}));
        }
        if req.method == "DELETE" {
            return Reply::json(json!({"deleted": true}));
        }
        Reply::empty(404)
    });
    (handler, captured)
}

#[tokio::test]
async fn conversations_session_batches_writes_and_resets_on_clear() {
    use openai_agents_sdk::memory::OpenAIConversationsSession;

    let (handler, captured) = conversations_mock();
    let base = serve(handler).await;
    let client = OpenAIClient::new("sk-test").with_base_url(base);
    let session = OpenAIConversationsSession::with_client(client);

    assert_eq!(session.session_id(), "", "no conversation exists yet");

    // 25 items must go out as a request of 20 followed by one of 5: the endpoint rejects more.
    let items: Vec<InputItem> = (0..25).map(|i| InputItem::user(format!("m{i}"))).collect();
    session.add_items(items).await.unwrap();
    assert_eq!(session.session_id(), "conv_1");

    let writes: Vec<usize> = captured
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.method == "POST" && r.path.ends_with("/items"))
        .map(|r| r.body["items"].as_array().map(Vec::len).unwrap_or(0))
        .collect();
    assert_eq!(writes, vec![20, 5]);
    assert_eq!(session.get_items(None).await.unwrap().len(), 25);

    // Clearing forgets the deleted conversation, so the next write creates a new one.
    session.clear_session().await.unwrap();
    assert_eq!(session.session_id(), "");
    session
        .add_items(vec![InputItem::user("fresh")])
        .await
        .unwrap();
    assert_eq!(session.session_id(), "conv_2");
    let items = session.get_items(None).await.unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].text_content().as_deref(), Some("fresh"));
}

#[tokio::test]
async fn conversations_session_honors_its_own_settings_limit() {
    use openai_agents_sdk::memory::{OpenAIConversationsSession, SessionSettings};

    let (handler, _captured) = conversations_mock();
    let base = serve(handler).await;
    let client = OpenAIClient::new("sk-test").with_base_url(base);
    let session = OpenAIConversationsSession::with_client(client)
        .with_settings(SessionSettings::with_limit(2));
    session
        .add_items(vec![
            InputItem::user("a"),
            InputItem::user("b"),
            InputItem::user("c"),
        ])
        .await
        .unwrap();

    // A direct `get_items(None)` must honour the session's own limit, as Python's
    // `resolve_session_limit` does inside every backend.
    let items = session.get_items(None).await.unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].text_content().as_deref(), Some("b"));

    let zero = OpenAIConversationsSession::from_conversation_id(
        "conv_known",
        OpenAIClient::new("sk-test"),
    )
    .with_settings(SessionSettings { limit: Some(0) });
    assert_eq!(zero.session_id(), "conv_known");
    assert!(zero.get_items(None).await.unwrap().is_empty());
}

#[tokio::test]
async fn compaction_session_refuses_a_server_managed_store() {
    use openai_agents_sdk::memory::OpenAIConversationsSession;

    let remote: Arc<dyn Session> = Arc::new(OpenAIConversationsSession::from_conversation_id(
        "conv_1",
        OpenAIClient::new("sk-test"),
    ));
    let err = OpenAIResponsesCompactionSession::new("s1", remote.clone())
        .expect_err("wrapping a server-managed store must be rejected");
    assert!(err.to_string().contains("manages its own history"), "{err}");

    // The infallible constructor still refuses to operate on one.
    // The wrapped store is rejected at construction, so there is no wrapper to fail later.
    assert!(OpenAIResponsesCompactionSession::new("s1", remote).is_err());
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn advanced_sqlite_reports_turn_structure_and_usage_details() {
    use openai_agents_sdk::usage::{InputTokensDetails, OutputTokensDetails, Usage};

    let dir = tempfile::tempdir().unwrap();
    let session = AdvancedSqliteSession::open("s1", dir.path().join("adv.db")).unwrap();
    session
        .add_items(vec![InputItem::user("x".repeat(150))])
        .await
        .unwrap();
    session
        .add_items(vec![InputItem(json!({
            "type": "function_call", "name": "weather", "call_id": "c1", "arguments": "{}"
        }))])
        .await
        .unwrap();
    session
        .store_run_usage(&Usage {
            requests: 1,
            input_tokens: 100,
            input_tokens_details: InputTokensDetails {
                cached_tokens: 40,
                cache_write_tokens: 7,
            },
            output_tokens: 20,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: 9,
            },
            total_tokens: 120,
            ..Default::default()
        })
        .await
        .unwrap();

    let turns = session.get_conversation_turns(None).await.unwrap();
    assert_eq!(
        turns[0].content.chars().count(),
        103,
        "preview is cut at 100"
    );
    assert!(turns[0].content.ends_with("..."));
    assert_eq!(turns[0].full_content.len(), 150);
    assert!(turns[0].can_branch);

    let structure = session.get_turn_structure(None).await.unwrap();
    let first = &structure[&1];
    assert_eq!(first[0].message_type, "user");
    assert_eq!(
        first.iter().find_map(|m| m.tool_name.clone()).as_deref(),
        Some("weather")
    );

    // Both detail columns are written; reading them back must not drop them.
    let usage = session.get_turn_usage(None, None).await.unwrap();
    assert_eq!(usage[0].input_tokens_details.cached_tokens, 40);
    assert_eq!(usage[0].input_tokens_details.cache_write_tokens, 7);
    assert_eq!(usage[0].output_tokens_details.reasoning_tokens, 9);
}

#[tokio::test]
async fn whole_history_compaction_reads_past_the_stores_own_limit() {
    openai_agents_sdk::set_tracing_disabled(true);
    // A store that only ever hands out its last two items by default. Compaction replaces the
    // history it read, so reading through that default would delete the two older items.
    let inner = Arc::new(
        InMemorySession::new("s1").with_settings(openai_agents_sdk::SessionSettings::with_limit(2)),
    );
    let history = vec![
        InputItem::user("old question"),
        InputItem::assistant("old answer"),
        InputItem::user("new question"),
        InputItem::assistant("new answer"),
    ];
    inner.add_items(history.clone()).await.unwrap();

    let (base, captured) = mock_openai(vec![compaction_reply("Recap")]).await;
    let session =
        OpenAIResponsesCompactionSession::new("s1", Arc::new(HookLessSession(inner.clone())))
            .unwrap()
            .with_client(OpenAIClient::new("sk-test").with_base_url(base))
            .with_should_trigger_compaction(|_| true);

    session
        .on_run_completed(&SessionRunCompletion {
            response_id: Some("resp_1".into()),
            // `store: false` sends the history itself, which is what makes the read observable.
            store: Some(false),
            has_local_tool_outputs: false,
            model_exchange: exchange_digests(&history),
            ..Default::default()
        })
        .await
        .unwrap();

    // All four items were sent for compaction, not just the two the limit would have returned.
    let requests = captured.lock().unwrap().clone();
    assert_eq!(requests.len(), 1, "{requests:?}");
    let body = requests[0].body.clone();
    let sent = body["input"].as_array().unwrap_or_else(|| panic!("{body}"));
    assert_eq!(sent.len(), 4, "{body}");
    assert_eq!(sent[0]["content"], "old question");

    let kept = inner.get_items(Some(usize::MAX)).await.unwrap();
    assert_eq!(
        kept.last().unwrap().text_content().as_deref(),
        Some("Recap")
    );
    assert!(kept.len() < 4, "history should have shrunk: {kept:?}");
}

#[tokio::test]
async fn compaction_refuses_a_history_over_the_rollback_budget() {
    let inner = Arc::new(InMemorySession::new("s1"));
    inner.add_items(long_history()).await.unwrap();

    // Nothing is sent: the budget is checked before the compaction request.
    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_max_rollback_items(2)
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url("http://127.0.0.1:1"));
    let err = session
        .run_compaction(OpenAIResponsesCompactionArgs {
            response_id: Some("resp_1".into()),
            store: Some(true),
            force: true,
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(err.to_string().contains("max_rollback_items"), "{err}");
    // The history was retained.
    assert_eq!(
        inner.get_items(Some(usize::MAX)).await.unwrap().len(),
        long_history().len()
    );

    // A budget of zero is rejected outright, as in Python.
    assert!(
        OpenAIResponsesCompactionSession::new("s1", inner)
            .unwrap()
            .with_max_rollback_items(0)
            .is_err()
    );
}

#[tokio::test]
async fn compaction_within_the_rollback_budget_still_runs() {
    let (base, captured) = mock_openai(vec![compaction_reply("Recap")]).await;
    let inner = Arc::new(InMemorySession::new("s1"));
    inner.add_items(long_history()).await.unwrap();

    let session = OpenAIResponsesCompactionSession::new("s1", inner.clone())
        .unwrap()
        .with_max_rollback_items(long_history().len())
        .unwrap()
        .with_client(OpenAIClient::new("sk-test").with_base_url(base));
    session
        .run_compaction(OpenAIResponsesCompactionArgs {
            response_id: Some("resp_1".into()),
            store: Some(true),
            force: true,
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(captured.lock().unwrap().len(), 1);
    let kept = inner.get_items(Some(usize::MAX)).await.unwrap();
    assert_eq!(
        kept.last().unwrap().text_content().as_deref(),
        Some("Recap")
    );
}

#[cfg(all(feature = "encrypt", feature = "sqlite"))]
#[tokio::test]
async fn a_pop_that_cannot_authenticate_leaves_the_envelope_in_place() {
    use openai_agents_sdk::memory::SqliteSession;

    let store = Arc::new(SqliteSession::in_memory("s1").unwrap());
    let writer = EncryptedSession::new("s1", store.clone(), TEST_KEY, 600).unwrap();
    writer
        .add_items(vec![InputItem::user("a"), InputItem::user("b")])
        .await
        .unwrap();

    // Another key cannot authenticate the stored envelopes.
    let other_key = "fedcba9876543210fedcba9876543210";
    let intruder = EncryptedSession::new("s1", store.clone(), other_key, 600).unwrap();
    let err = intruder.pop_item().await.unwrap_err();
    assert!(err.to_string().contains("authenticate"), "{err}");
    // SQLite claims and authenticates in one transaction, so nothing was removed.
    assert_eq!(store.get_items(Some(usize::MAX)).await.unwrap().len(), 2);

    // With the right key the pop succeeds and the history shrinks.
    assert_eq!(
        writer
            .pop_item()
            .await
            .unwrap()
            .unwrap()
            .text_content()
            .as_deref(),
        Some("b")
    );
    assert_eq!(store.get_items(Some(usize::MAX)).await.unwrap().len(), 1);
}

#[cfg(all(feature = "encrypt", feature = "sqlite"))]
#[tokio::test]
async fn a_successful_replacement_reclaims_expired_envelopes() {
    use openai_agents_sdk::memory::SqliteSession;

    let store = Arc::new(SqliteSession::in_memory("s1").unwrap());
    // A one-second TTL: these two are expired by the time the snapshot is taken.
    let expiring = EncryptedSession::new("s1", store.clone(), TEST_KEY, 1).unwrap();
    expiring
        .add_items(vec![InputItem::user("old a"), InputItem::user("old b")])
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(2200)).await;
    expiring
        .add_items(vec![InputItem::user("fresh")])
        .await
        .unwrap();

    // Expired envelopes are not history, but their rows are still there.
    assert_eq!(expiring.get_items(None).await.unwrap().len(), 1);
    assert_eq!(store.get_items(Some(usize::MAX)).await.unwrap().len(), 3);

    let snapshot = expiring.compaction_snapshot(10).await.unwrap().unwrap();
    assert_eq!(snapshot.items.len(), 1);
    let replaced = expiring
        .replace_compaction_suffix(&snapshot.handles, vec![InputItem::user("summary")])
        .await
        .unwrap();
    assert!(replaced);

    // The expired prefix was physically reclaimed along with the replaced suffix.
    assert_eq!(store.get_items(Some(usize::MAX)).await.unwrap().len(), 1);
    let left = expiring.get_items(None).await.unwrap();
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].text_content().as_deref(), Some("summary"));
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn advanced_sqlite_reads_any_branch_and_reserves_branch_ids() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("branches.db");
    let session = AdvancedSqliteSession::open("u1", &path).unwrap();
    session
        .add_items(vec![
            InputItem::user("first question"),
            InputItem::assistant("first answer"),
        ])
        .await
        .unwrap();
    session
        .add_items(vec![
            InputItem::user("second question"),
            InputItem::assistant("second answer"),
        ])
        .await
        .unwrap();

    let branch = session
        .create_branch_from_turn(2, Some("alt"))
        .await
        .unwrap();
    assert_eq!(branch, "alt");
    session
        .add_items(vec![InputItem::user("different follow-up")])
        .await
        .unwrap();

    // The current branch is "alt", but "main" is readable without switching to it.
    assert_eq!(session.current_branch(), "alt");
    let main_items = session
        .get_items_for_branch(None, Some("main"))
        .await
        .unwrap();
    assert_eq!(main_items.len(), 4);
    assert_eq!(
        main_items.last().unwrap().text_content().as_deref(),
        Some("second answer")
    );
    let alt_items = session.get_items_for_branch(None, None).await.unwrap();
    assert_eq!(
        alt_items.last().unwrap().text_content().as_deref(),
        Some("different follow-up")
    );

    // A branch id is reserved for good, so it cannot be taken again.
    session.switch_to_branch("main").await.unwrap();
    let err = session
        .create_branch_from_turn(2, Some("alt"))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("already been used"), "{err}");

    // Clearing the session does not release the reservation.
    session.clear_session().await.unwrap();
    session
        .add_items(vec![InputItem::user("q1"), InputItem::assistant("a1")])
        .await
        .unwrap();
    session
        .add_items(vec![InputItem::user("q2")])
        .await
        .unwrap();
    let err = session
        .create_branch_from_turn(2, Some("alt"))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("already been used"), "{err}");
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn another_instance_clearing_the_session_resets_a_stale_branch_pointer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("generations.db");
    let session = AdvancedSqliteSession::open("u1", &path).unwrap();
    session
        .add_items(vec![InputItem::user("q1"), InputItem::assistant("a1")])
        .await
        .unwrap();
    session
        .add_items(vec![InputItem::user("q2")])
        .await
        .unwrap();
    session
        .create_branch_from_turn(2, Some("side"))
        .await
        .unwrap();
    assert_eq!(session.current_branch(), "side");

    // A separate instance on the same file clears the session, deleting every branch.
    let other = AdvancedSqliteSession::open("u1", &path).unwrap();
    other.clear_session().await.unwrap();

    // The first instance notices the bumped generation and falls back to `main` instead of
    // writing into a branch that no longer exists.
    assert!(session.get_items(None).await.unwrap().is_empty());
    assert_eq!(session.current_branch(), "main");
    session
        .add_items(vec![InputItem::user("q3")])
        .await
        .unwrap();
    assert_eq!(
        other
            .get_items_for_branch(None, Some("main"))
            .await
            .unwrap()
            .len(),
        1
    );
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn structure_tables_reject_a_second_base_table_pair() {
    use openai_agents_sdk::memory::SqliteSession;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("owned.db");
    let owner = AdvancedSqliteSession::open("u1", &path).unwrap();
    owner.add_items(vec![InputItem::user("hi")]).await.unwrap();

    // A pair that did not claim the file cannot borrow its structure tables.
    let other_pair =
        SqliteSession::with_tables("u1", &path, "other_sessions", "other_messages").unwrap();
    let err = AdvancedSqliteSession::from_session(other_pair).unwrap_err();
    assert!(err.to_string().contains("already belongs to"), "{err}");

    // Opening the claimed file without creating tables is fine for the owning pair.
    AdvancedSqliteSession::open_with("u2", &path, false).unwrap();
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn opening_an_unclaimed_file_without_creating_tables_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fresh.db");
    let err = AdvancedSqliteSession::open_with("u1", &path, false).unwrap_err();
    assert!(
        err.to_string().contains("create_tables") || err.to_string().contains("missing"),
        "{err}"
    );
}

#[cfg(feature = "sqlx")]
#[tokio::test]
async fn sqlx_session_round_trips_on_sqlite() {
    use openai_agents_sdk::memory::{SqlxDialect, SqlxSession};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sqlx.db");
    let url = format!("sqlite://{}?mode=rwc", path.display());
    assert_eq!(SqlxDialect::from_url(&url).unwrap(), SqlxDialect::Sqlite);

    let session = SqlxSession::from_url("u1", &url, true).await.unwrap();
    session
        .add_items(vec![
            InputItem::user("a"),
            InputItem::assistant("b"),
            InputItem::user("c"),
        ])
        .await
        .unwrap();
    assert_eq!(session.get_items(None).await.unwrap().len(), 3);
    assert_eq!(
        session.get_items(Some(1)).await.unwrap()[0]
            .text_content()
            .as_deref(),
        Some("c")
    );
    assert_eq!(
        session
            .pop_item()
            .await
            .unwrap()
            .unwrap()
            .text_content()
            .as_deref(),
        Some("c")
    );

    // Atomic suffix replacement works on this dialect too.
    let snapshot = session.compaction_snapshot(10).await.unwrap().unwrap();
    assert_eq!(snapshot.items.len(), 2);
    assert!(
        session
            .replace_compaction_suffix(&snapshot.handles[1..], vec![InputItem::assistant("recap")])
            .await
            .unwrap()
    );
    let left: Vec<String> = session
        .get_items(None)
        .await
        .unwrap()
        .iter()
        .filter_map(|i| i.text_content())
        .collect();
    assert_eq!(left, ["a", "recap"]);

    session.clear_session().await.unwrap();
    assert!(session.get_items(None).await.unwrap().is_empty());
}

#[tokio::test]
async fn an_uninitialized_conversations_session_reports_why_it_has_no_id() {
    use openai_agents_sdk::memory::OpenAIConversationsSession;

    let session = OpenAIConversationsSession::with_client(OpenAIClient::new("sk-test"));
    assert_eq!(session.session_id(), "");
    let err = session.try_session_id().unwrap_err();
    assert!(err.to_string().contains("not yet available"), "{err}");

    let resumed =
        OpenAIConversationsSession::from_conversation_id("conv_123", OpenAIClient::new("sk-test"));
    assert_eq!(resumed.try_session_id().unwrap(), "conv_123");
}
