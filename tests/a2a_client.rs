//! The A2A 1.0 JSON-RPC client against a scripted loopback peer: the request it sends, the
//! checks it makes before a mutation, and the errors it reports, which never carry peer text
//! and say whether a mutation may have taken effect.
#![cfg(feature = "a2a")]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use openai_agents_sdk::extensions::a2a::{
    A2AClient, A2AClientOptions, A2AErrorReason, AgentCapabilities, AgentCard, AgentExtension,
    AgentInterface, Part, SendOptions, SendResult, Task, TaskState,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// One request the peer received.
#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Option<Value>,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn rpc_method(&self) -> String {
        self.body.as_ref().map_or(String::new(), |b| {
            b["method"].as_str().unwrap_or_default().to_string()
        })
    }
}

/// How the peer answers.
enum Answer {
    Json(u16, Value),
    Raw(u16, Vec<(String, String)>, Vec<u8>),
    /// Close the connection without answering.
    Drop,
    /// Never answer.
    Hang,
    /// Send the headers and the start of a body, then nothing more.
    Stall,
}

type Handler = Arc<dyn Fn(&Seen) -> Answer + Send + Sync>;

struct Peer {
    base: String,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Peer {
    async fn start(handler: impl Fn(&Seen) -> Answer + Send + Sync + 'static) -> Peer {
        let handler: Handler = Arc::new(handler);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let seen: Arc<Mutex<Vec<Seen>>> = Arc::default();
        let log = seen.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let (handler, log) = (handler.clone(), log.clone());
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 8192];
                    loop {
                        let end = loop {
                            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break p + 4;
                            }
                            match sock.read(&mut tmp).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                            }
                        };
                        let head = String::from_utf8_lossy(&buf[..end]).to_string();
                        let mut lines = head.lines();
                        let first: Vec<&str> =
                            lines.next().unwrap_or_default().split(' ').collect();
                        let headers: Vec<(String, String)> = lines
                            .filter_map(|l| l.split_once(':'))
                            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                            .collect();
                        let len: usize = headers
                            .iter()
                            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                            .and_then(|(_, v)| v.parse().ok())
                            .unwrap_or(0);
                        while buf.len() < end + len {
                            match sock.read(&mut tmp).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                            }
                        }
                        let body = (len > 0)
                            .then(|| serde_json::from_slice(&buf[end..end + len]).ok())
                            .flatten();
                        buf.drain(..end + len);
                        let request = Seen {
                            method: first.first().copied().unwrap_or_default().to_string(),
                            path: first.get(1).copied().unwrap_or_default().to_string(),
                            headers,
                            body,
                        };
                        log.lock().unwrap().push(request.clone());
                        let (status, extra, payload) = match handler(&request) {
                            Answer::Json(status, value) => {
                                (status, Vec::new(), value.to_string().into_bytes())
                            }
                            Answer::Raw(status, headers, payload) => (status, headers, payload),
                            Answer::Drop => return,
                            Answer::Hang => {
                                std::future::pending::<()>().await;
                                return;
                            }
                            Answer::Stall => {
                                let head = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                                            content-length: 100\r\n\r\n{";
                                let _ = sock.write_all(head.as_bytes()).await;
                                std::future::pending::<()>().await;
                                return;
                            }
                        };
                        let mut raw = format!(
                            "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\n\
                             content-length: {}\r\n",
                            payload.len()
                        );
                        for (k, v) in extra {
                            raw.push_str(&format!("{k}: {v}\r\n"));
                        }
                        raw.push_str("\r\n");
                        let mut bytes = raw.into_bytes();
                        bytes.extend(payload);
                        if sock.write_all(&bytes).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });
        Peer { base, seen }
    }

    fn rpc_url(&self) -> String {
        format!("{}/rpc", self.base)
    }

    fn methods(&self) -> Vec<String> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|s| {
                if s.method == "GET" {
                    "GET".to_string()
                } else {
                    s.rpc_method()
                }
            })
            .collect()
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

fn card(rpc_url: &str) -> AgentCard {
    AgentCard {
        supported_interfaces: vec![AgentInterface {
            url: rpc_url.to_string(),
            protocol_binding: "JSONRPC".into(),
            protocol_version: "1.0".into(),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn client(peer: &Peer) -> A2AClient {
    A2AClient::new(A2AClientOptions::with_card(
        peer.rpc_url(),
        card(&peer.rpc_url()),
    ))
    .unwrap()
}

fn envelope(request: &Seen, result: Value) -> Answer {
    let id = request
        .body
        .as_ref()
        .map(|b| b["id"].clone())
        .unwrap_or(Value::Null);
    Answer::Json(200, json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

fn task(state: &str) -> Value {
    json!({"id": "t", "contextId": "c", "status": {"state": format!("TASK_STATE_{state}")}})
}

fn text(value: &str) -> Vec<Part> {
    vec![Part::text(value)]
}

#[tokio::test]
async fn a_message_gets_a_direct_reply() {
    let peer = Peer::start(|request| {
        let message = json!({"role": "ROLE_AGENT", "messageId": "r", "parts": [{"text": "seven"}]});
        envelope(request, json!({"message": message}))
    })
    .await;
    let reply = client(&peer)
        .send_message(text("stock"), SendOptions::default())
        .await
        .unwrap();
    let SendResult::Message(message) = reply else {
        panic!("expected a message: {reply:?}");
    };
    assert_eq!(message.parts[0].as_text(), Some("seven"));
    let sent = &peer.seen()[0];
    assert_eq!(sent.header("A2A-Version"), Some("1.0"));
    assert_eq!(sent.header("Accept-Encoding"), Some("identity"));
    let body = sent.body.as_ref().unwrap();
    assert_eq!(body["method"], "SendMessage");
    assert_eq!(
        body["params"]["message"]["parts"],
        json!([{"text": "stock"}])
    );
    assert_eq!(body["params"]["message"]["role"], "ROLE_USER");
    assert_eq!(body["params"]["configuration"], json!({"historyLength": 0}));
}

#[tokio::test]
async fn a_direct_reply_must_come_from_the_agent_with_content() {
    let replies = [
        json!({"role": "ROLE_USER", "messageId": "r", "contextId": "c", "parts": [{"text": "x"}]}),
        json!({"role": 1, "messageId": "r", "contextId": "c", "parts": [{"text": "x"}]}),
        json!({"role": "ROLE_AGENT", "messageId": " ", "contextId": "c", "parts": [{"text": "x"}]}),
        json!({"role": "ROLE_AGENT", "messageId": "r", "contextId": "c", "parts": [{"text": " "}]}),
        json!({"role": "ROLE_AGENT", "messageId": "r", "contextId": "other", "parts": [{"text": "x"}]}),
        json!({"role": "ROLE_AGENT", "messageId": "r", "parts": [{"text": "x"}]}),
    ];
    for reply in replies {
        let message = reply.clone();
        let peer =
            Peer::start(move |request| envelope(request, json!({"message": message.clone()})))
                .await;
        let error = client(&peer)
            .send_message(
                text("stock"),
                SendOptions {
                    context_id: Some("c".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(error.reason, A2AErrorReason::Protocol, "{reply}");
        assert!(error.outcome_unknown, "{reply}");
    }
    // The integer form of the agent role is accepted.
    let peer = Peer::start(|request| {
        let message = json!({"role": 2, "messageId": "r", "parts": [{"text": "seven"}]});
        envelope(request, json!({"message": message}))
    })
    .await;
    let reply = client(&peer)
        .send_message(text("stock"), SendOptions::default())
        .await
        .unwrap();
    assert!(matches!(reply, SendResult::Message(m) if m.message_id == "r"));
}

#[tokio::test]
async fn a_task_is_continued_after_a_check_and_a_new_turn_starts_fresh() {
    let count = Arc::new(Mutex::new(0usize));
    let counter = count.clone();
    let peer = Peer::start(move |request| {
        let mut n = counter.lock().unwrap();
        *n += 1;
        if request.rpc_method() == "GetTask" {
            return envelope(request, task("INPUT_REQUIRED"));
        }
        let state = if *n == 3 { "FAILED" } else { "INPUT_REQUIRED" };
        envelope(request, json!({"task": task(state)}))
    })
    .await;
    let client = client(&peer);
    let modes = vec!["application/json".to_string()];
    client
        .send_message(
            text("select"),
            SendOptions {
                accepted_output_modes: modes.clone(),
                return_immediately: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let reply = client
        .continue_task(
            vec![Part::data(json!({"site": "east"}))],
            "t",
            SendOptions {
                message_id: Some("answer".into()),
                accepted_output_modes: modes.clone(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let SendResult::Task(failed) = reply else {
        panic!("expected a task");
    };
    assert_eq!(failed.state, TaskState::Failed);
    client
        .send_message(
            text("other"),
            SendOptions {
                context_id: Some("c".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();

    assert_eq!(
        peer.methods(),
        ["SendMessage", "GetTask", "SendMessage", "SendMessage"]
    );
    let params: Vec<Value> = peer
        .seen()
        .iter()
        .map(|s| s.body.as_ref().unwrap()["params"].clone())
        .collect();
    let (first, answer, new) = (&params[0], &params[2], &params[3]);
    assert_eq!(first["configuration"]["returnImmediately"], true);
    assert_eq!(first["configuration"]["acceptedOutputModes"], json!(modes));
    assert_eq!(answer["configuration"]["acceptedOutputModes"], json!(modes));
    assert_eq!(
        answer["message"],
        json!({
            "role": "ROLE_USER",
            "taskId": "t",
            "contextId": "c",
            "messageId": "answer",
            "parts": [{"data": {"site": "east"}}],
        })
    );
    assert!(new["message"].get("taskId").is_none());
    assert_eq!(new["message"]["contextId"], "c");
    assert_ne!(first["message"]["messageId"], new["message"]["messageId"]);
}

#[tokio::test]
async fn tasks_are_checked_before_a_mutation_and_read_back() {
    let peer = Peer::start(|request| {
        let state = if request.rpc_method() == "CancelTask" {
            "CANCELED"
        } else {
            "WORKING"
        };
        envelope(request, task(state))
    })
    .await;
    let client = client(&peer);
    let error = client
        .continue_task(text("east"), "t", SendOptions::default())
        .await
        .unwrap_err();
    assert!(error.message.contains("not waiting"), "{error}");
    assert!(!error.outcome_unknown);
    let error = client.cancel_task("t", Some("other")).await.unwrap_err();
    assert!(!error.outcome_unknown);
    assert!(client.get_task("other", None).await.is_err());
    assert_eq!(peer.methods(), ["GetTask"; 3]);

    assert_eq!(
        client.get_task("t", None).await.unwrap().state,
        TaskState::Working
    );
    let canceled = client.cancel_task("t", Some("c")).await.unwrap();
    assert_eq!(canceled.state, TaskState::Canceled);
    assert_eq!(peer.methods()[3..], ["GetTask", "GetTask", "CancelTask"]);
}

#[tokio::test]
async fn a_failure_after_sending_leaves_the_outcome_unknown() {
    for failure in [
        "rpc",
        "wrong_id",
        "wrong_context",
        "large",
        "lost",
        "timeout",
    ] {
        let peer = Peer::start(move |request| {
            let id = request.body.as_ref().unwrap()["id"].clone();
            match failure {
                "lost" => Answer::Drop,
                "timeout" => Answer::Hang,
                "rpc" => Answer::Json(
                    200,
                    json!({"jsonrpc": "2.0", "id": id,
                           "error": {"code": -32603, "message": "private payload"}}),
                ),
                _ => {
                    let mut response =
                        json!({"jsonrpc": "2.0", "id": id, "result": {"task": task("WORKING")}});
                    if failure == "wrong_id" {
                        response["id"] = json!("other");
                    }
                    if failure == "large" {
                        response["padding"] = json!("x".repeat(1024 * 1024));
                    }
                    Answer::Json(200, response)
                }
            }
        })
        .await;
        let mut options = A2AClientOptions::with_card(peer.rpc_url(), card(&peer.rpc_url()));
        options.timeout = Duration::from_millis(300);
        let context = if failure == "wrong_context" {
            "other"
        } else {
            "c"
        };
        let error = A2AClient::new(options)
            .unwrap()
            .send_message(
                text("stock"),
                SendOptions {
                    context_id: Some(context.into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(error.outcome_unknown, "{failure}");
        let expected = match failure {
            "rpc" => A2AErrorReason::Remote,
            "lost" => A2AErrorReason::Transport,
            "timeout" => A2AErrorReason::Timeout,
            _ => A2AErrorReason::Protocol,
        };
        assert_eq!(error.reason, expected, "{failure}");
        assert!(!error.message.contains("private"), "{failure}");
        assert_eq!(peer.methods(), ["SendMessage"], "{failure}");
    }
}

#[tokio::test]
async fn an_oversized_request_is_never_sent() {
    let peer = Peer::start(|_| Answer::Hang).await;
    let error = client(&peer)
        .send_message(text(&"x".repeat(65536)), SendOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.reason, A2AErrorReason::Request);
    assert!(!error.outcome_unknown);
    assert!(peer.methods().is_empty());
}

#[tokio::test]
async fn a_changed_card_stops_a_continuation_before_it_is_sent() {
    for change in ["url", "version", "extension"] {
        let gets = Arc::new(Mutex::new(0usize));
        let rpc_url = Arc::new(Mutex::new(String::new()));
        let (counter, url) = (gets.clone(), rpc_url.clone());
        let peer = Peer::start(move |request| {
            if request.method == "POST" {
                return envelope(request, task("INPUT_REQUIRED"));
            }
            let mut n = counter.lock().unwrap();
            *n += 1;
            let mut current = card(&url.lock().unwrap());
            if *n > 1 {
                match change {
                    "url" => {
                        current.supported_interfaces[0].url = "https://elsewhere.example".into()
                    }
                    "version" => current.supported_interfaces[0].protocol_version = "2.0".into(),
                    _ => {
                        current.capabilities = AgentCapabilities {
                            extensions: vec![AgentExtension {
                                uri: "urn:example".into(),
                                required: true,
                                ..Default::default()
                            }],
                            ..Default::default()
                        }
                    }
                }
            }
            Answer::Json(200, serde_json::to_value(current).unwrap())
        })
        .await;
        *rpc_url.lock().unwrap() = peer.rpc_url();
        let client = A2AClient::new(A2AClientOptions::with_card_url(
            peer.rpc_url(),
            format!("{}/card", peer.rpc_url()),
        ))
        .unwrap();
        let error = client
            .continue_task(text("east"), "t", SendOptions::default())
            .await
            .unwrap_err();
        assert!(!error.outcome_unknown, "{change}");
        assert_eq!(peer.methods(), ["GET", "GetTask", "GET"], "{change}");
    }
}

#[test]
fn the_configuration_is_checked() {
    let url = "https://warehouse.example/rpc";
    let invalid = [
        A2AClientOptions::with_card_url(url, "https://other.example/card"),
        A2AClientOptions::with_card(
            "http://warehouse.example/rpc",
            card("http://warehouse.example/rpc"),
        ),
        A2AClientOptions {
            card_url: Some(url.into()),
            ..A2AClientOptions::with_card(url, card(url))
        },
        A2AClientOptions::with_card("https://user:pass@warehouse.example/rpc", card(url)),
        A2AClientOptions::with_card("https://warehouse.example/rpc?q=1", card(url)),
        A2AClientOptions::with_card(url, card("https://warehouse.example/other")),
        A2AClientOptions {
            timeout: Duration::ZERO,
            ..A2AClientOptions::with_card(url, card(url))
        },
        A2AClientOptions {
            card_http_client: Some(reqwest::Client::builder()),
            ..A2AClientOptions::with_card(url, card(url))
        },
    ];
    for options in invalid {
        let shown = format!("{options:?}");
        assert!(A2AClient::new(options).is_err(), "{shown}");
    }
    assert!(A2AClient::new(A2AClientOptions::with_card(url, card(url))).is_ok());
    assert!(
        A2AClient::new(A2AClientOptions::with_card(
            "http://127.0.0.1:9/rpc",
            card("http://127.0.0.1:9/rpc")
        ))
        .is_ok()
    );
}

#[tokio::test]
async fn the_card_client_stays_public_and_a_redirect_is_never_followed() {
    let other = Peer::start(|request| envelope(request, task("WORKING"))).await;
    let elsewhere = format!("{}/rpc", other.base);
    let peer = Peer::start(move |request| {
        if request.method == "GET" {
            let url = format!("http://{}/rpc", request.header("host").unwrap());
            return Answer::Json(200, serde_json::to_value(card(&url)).unwrap());
        }
        Answer::Raw(
            307,
            vec![("location".into(), elsewhere.clone())],
            Vec::new(),
        )
    })
    .await;
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("X-Demo", "rpc".parse().unwrap());
    // The caller's configuration asks for redirects; the client refuses them anyway.
    let following = reqwest::Client::builder()
        .default_headers(headers)
        .redirect(reqwest::redirect::Policy::limited(5));
    let client = A2AClient::new(A2AClientOptions {
        http_client: Some(following),
        ..A2AClientOptions::with_card_url(peer.rpc_url(), format!("{}/card", peer.rpc_url()))
    })
    .unwrap();
    let error = client
        .send_message(text("stock"), SendOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.reason, A2AErrorReason::Protocol);
    assert!(error.outcome_unknown);
    let demo: Vec<Option<String>> = peer
        .seen()
        .iter()
        .map(|s| s.header("X-Demo").map(str::to_string))
        .collect();
    assert_eq!(demo, [None, Some("rpc".to_string())]);
    assert!(other.seen().is_empty());
}

#[tokio::test]
async fn a_body_stalled_after_the_headers_times_out() {
    let peer = Peer::start(|_| Answer::Stall).await;
    let mut options = A2AClientOptions::with_card(peer.rpc_url(), card(&peer.rpc_url()));
    options.timeout = Duration::from_millis(200);
    let error = A2AClient::new(options)
        .unwrap()
        .get_task("t", None)
        .await
        .unwrap_err();
    assert_eq!(error.reason, A2AErrorReason::Timeout);
    assert!(error.message.contains("timed out"));
    assert!(!error.outcome_unknown);
}

#[tokio::test]
async fn blank_content_and_a_blank_inherited_context_stop_before_sending() {
    let peer = Peer::start(|request| {
        let mut data = task("INPUT_REQUIRED");
        data["contextId"] = json!(" ");
        envelope(request, data)
    })
    .await;
    let client = client(&peer);
    let invalid_parts = [
        text(""),
        Vec::new(),
        vec![Part(serde_json::from_value(json!({"text": 5})).unwrap())],
        vec![Part(serde_json::from_value(json!({"data": null})).unwrap())],
        vec![Part(
            serde_json::from_value(json!({"text": "a", "url": "b"})).unwrap(),
        )],
        vec![Part(
            serde_json::from_value(json!({"metadata": {}})).unwrap(),
        )],
    ];
    for parts in invalid_parts {
        let shown = format!("{parts:?}");
        let error = client
            .send_message(parts, SendOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.reason, A2AErrorReason::Request, "{shown}");
    }
    let error = client
        .continue_task(text("east"), "t", SendOptions::default())
        .await
        .unwrap_err();
    assert!(!error.outcome_unknown);
    assert_eq!(peer.methods(), ["GetTask"]);
}

#[tokio::test]
async fn an_unknown_task_state_stops_the_mutation() {
    for state in [
        json!(42),
        json!(6.5),
        json!("TASK_STATE_UNSPECIFIED"),
        json!(0),
    ] {
        let reported = state.clone();
        let peer = Peer::start(move |request| {
            let mut data = task("INPUT_REQUIRED");
            data["status"]["state"] = reported.clone();
            envelope(request, data)
        })
        .await;
        let client = client(&peer);
        // A fractional state must not truncate to "input required" before a continuation; any
        // other unknown state must stop a cancellation's precheck.
        let error = if state == json!(6.5) {
            client
                .continue_task(text("east"), "t", SendOptions::default())
                .await
                .unwrap_err()
        } else {
            client.cancel_task("t", Some("c")).await.unwrap_err()
        };
        assert!(!error.outcome_unknown, "{state}");
        assert_eq!(peer.methods(), ["GetTask"], "{state}");
    }
    // An integer state names the same state as its enum name.
    let peer = Peer::start(|request| {
        let mut data = task("WORKING");
        data["status"]["state"] = json!(6);
        envelope(request, data)
    })
    .await;
    assert_eq!(
        client(&peer).get_task("t", None).await.unwrap().state,
        TaskState::InputRequired
    );
}

#[tokio::test]
async fn card_and_rpc_requests_use_their_own_clients() {
    let peer = Peer::start(|request| {
        if request.method == "GET" {
            // A dual-version peer serves its legacy card when the version is absent.
            if request.header("A2A-Version") != Some("1.0") {
                return Answer::Json(200, json!({"protocolVersion": "0.3.0"}));
            }
            let url = format!("http://{}/rpc", request.header("host").unwrap());
            return Answer::Json(200, serde_json::to_value(card(&url)).unwrap());
        }
        envelope(request, task("WORKING"))
    })
    .await;
    let with_role = |role: &str| {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("X-Role", role.parse().unwrap());
        reqwest::Client::builder().default_headers(headers)
    };
    let options = A2AClientOptions {
        http_client: Some(with_role("worker")),
        card_http_client: Some(with_role("reader")),
        ..A2AClientOptions::with_card_url(peer.rpc_url(), format!("{}/card", peer.rpc_url()))
    };
    let client = A2AClient::new(options).unwrap();
    let discovered = client.discover().await.unwrap();
    assert_eq!(discovered, card(&peer.rpc_url()));
    let snapshot = A2AClient::new(A2AClientOptions {
        http_client: Some(with_role("worker")),
        ..A2AClientOptions::with_card(peer.rpc_url(), discovered)
    })
    .unwrap();
    assert_eq!(snapshot.discover().await.unwrap(), card(&peer.rpc_url()));
    let original = client.get_task("t", None).await.unwrap();
    assert_eq!(snapshot.refresh_task(&original).await.unwrap(), original);
    let calls: Vec<(String, String)> = peer
        .seen()
        .iter()
        .map(|s| {
            (
                s.path.clone(),
                s.header("X-Role").unwrap_or_default().to_string(),
            )
        })
        .collect();
    let expected = [
        ("/rpc/card", "reader"),
        ("/rpc/card", "reader"),
        ("/rpc", "worker"),
        ("/rpc", "worker"),
    ];
    assert_eq!(calls, expected.map(|(p, r)| (p.to_string(), r.to_string())));
}

#[tokio::test]
async fn a_refresh_checks_a_known_context_and_allows_a_missing_one() {
    let peer = Peer::start(|request| envelope(request, task("COMPLETED"))).await;
    let client = client(&peer);
    let blank = |context: &str| Task {
        id: "t".into(),
        context_id: context.into(),
        state: TaskState::Working,
        raw: Default::default(),
    };
    assert_eq!(
        client.refresh_task(&blank("")).await.unwrap().context_id,
        "c"
    );
    let error = client.refresh_task(&blank("other")).await.unwrap_err();
    assert_eq!(error.reason, A2AErrorReason::Protocol);
    assert!(!error.outcome_unknown);
}

#[tokio::test]
async fn http_errors_before_and_after_sending() {
    for (status, expected) in [
        (401, A2AErrorReason::Authorization),
        (403, A2AErrorReason::Authorization),
        (503, A2AErrorReason::Remote),
        (302, A2AErrorReason::Protocol),
    ] {
        let peer = Peer::start(move |_| Answer::Raw(status, Vec::new(), b"private".to_vec())).await;
        let clients = [
            (
                A2AClient::new(A2AClientOptions::with_card_url(
                    peer.rpc_url(),
                    format!("{}/card", peer.rpc_url()),
                ))
                .unwrap(),
                false,
            ),
            (client(&peer), true),
        ];
        for (client, dispatched) in clients {
            let error = client
                .send_message(text("stock"), SendOptions::default())
                .await
                .unwrap_err();
            assert_eq!(error.reason, expected, "{status}");
            assert_eq!(error.outcome_unknown, dispatched, "{status}");
            assert!(!error.message.contains("private"));
        }
        assert_eq!(peer.methods(), ["GET", "SendMessage"], "{status}");
    }
}
