//! A Streamable HTTP MCP server for tests: it issues `sess-1`, `sess-2`, ..., expires sessions
//! on request, records every JSON-RPC request and fails calls on demand.
#![allow(dead_code)] // each test file uses part of it

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;

/// A Streamable HTTP MCP server that issues `sess-1`, `sess-2`, ... and answers 404 to any
/// request carrying an expired id.
#[derive(Default)]
pub struct Mock {
    pub sessions: AtomicUsize,
    pub expired: Mutex<HashSet<String>>,
    /// Every JSON-RPC request: method and the session id it carried.
    pub requests: Mutex<Vec<(String, Option<String>)>>,
    /// The tools listed by each session (the latest entry applies to newer sessions).
    pub tools: Mutex<Vec<Value>>,
    /// `tools/call` answers 503 while this is above zero.
    pub failing_calls: AtomicUsize,
    /// `tools/call` answers 404 (whatever the session) while this is above zero.
    pub missing_calls: AtomicUsize,
    /// `tools/call` answers with a JSON-RPC error while this is above zero.
    pub rejected_calls: AtomicUsize,
    /// `initialize` answers 503 while this is above zero.
    pub failing_initializations: AtomicUsize,
    /// `initialize` issues no session id (a stateless server).
    pub stateless: AtomicBool,
    /// The next `tools/call` waits for `release` after signalling `held`.
    pub hold_next_call: AtomicBool,
    pub held: Notify,
    pub release: Notify,
}

/// How the mock answers one request.
enum Reply {
    Status(u16),
    Result(Value, Option<String>),
    RpcError(i64, &'static str),
}

/// Take one from a countdown, if any is left.
pub fn take(counter: &AtomicUsize) -> bool {
    counter
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
}

impl Mock {
    pub fn expire(&self, session: &str) {
        self.expired.lock().unwrap().insert(session.to_string());
    }

    pub fn set_tools(&self, tools: Value) {
        self.tools.lock().unwrap().push(tools);
    }

    pub fn count(&self, method: &str) -> usize {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, _)| m == method)
            .count()
    }

    pub fn sessions_of(&self, method: &str) -> Vec<Option<String>> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, _)| m == method)
            .map(|(_, s)| s.clone())
            .collect()
    }

    async fn reply(&self, method: &str, params: &Value, session: Option<&str>) -> Reply {
        match method {
            "initialize" => {
                if take(&self.failing_initializations) {
                    return Reply::Status(503);
                }
                let id = format!("sess-{}", self.sessions.fetch_add(1, Ordering::SeqCst) + 1);
                let result = json!({
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": {"tools": {}, "prompts": {}},
                    "serverInfo": {"name": "renewal-mock", "version": "1"},
                });
                let issued = (!self.stateless.load(Ordering::SeqCst)).then_some(id);
                Reply::Result(result, issued)
            }
            "tools/list" => {
                let tools = self
                    .tools
                    .lock()
                    .unwrap()
                    .last()
                    .cloned()
                    .unwrap_or(json!([]));
                Reply::Result(json!({"tools": tools}), None)
            }
            "prompts/list" => Reply::Result(json!({"prompts": []}), None),
            "tools/call" => {
                if self.hold_next_call.swap(false, Ordering::SeqCst) {
                    self.held.notify_one();
                    self.release.notified().await;
                }
                if take(&self.failing_calls) {
                    return Reply::Status(503);
                }
                if take(&self.missing_calls) {
                    return Reply::Status(404);
                }
                if take(&self.rejected_calls) {
                    return Reply::RpcError(-32600, "Session terminated");
                }
                let text = format!("ok:{}", session.unwrap_or("none"));
                Reply::Result(json!({"content": [{"type": "text", "text": text}]}), None)
            }
            _ => Reply::Result(json!({}), None),
        }
    }
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

pub async fn spawn(mock: Arc<Mock>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let mock = mock.clone();
            tokio::spawn(async move {
                let mut buf: Vec<u8> = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    let header_end = loop {
                        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break p + 4;
                        }
                        match sock.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => buf.extend_from_slice(&tmp[..n]),
                        }
                    };
                    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let len: usize = header(&head, "content-length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    while buf.len() < header_end + len {
                        match sock.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => buf.extend_from_slice(&tmp[..n]),
                        }
                    }
                    let body = buf[header_end..header_end + len].to_vec();
                    buf.drain(..header_end + len);
                    let status =
                        |code: &str| format!("HTTP/1.1 {code}\r\ncontent-length: 0\r\n\r\n");
                    let session = header(&head, "mcp-session-id").map(str::to_string);
                    let raw = if head.starts_with("GET ") {
                        status("405 Method Not Allowed")
                    } else if head.starts_with("DELETE ") {
                        status("200 OK")
                    } else if session
                        .as_ref()
                        .is_some_and(|s| mock.expired.lock().unwrap().contains(s))
                    {
                        if let Ok(req) = serde_json::from_slice::<Value>(&body)
                            && req.get("id").is_some()
                        {
                            let method = req["method"].as_str().unwrap_or("").to_string();
                            mock.requests
                                .lock()
                                .unwrap()
                                .push((method, session.clone()));
                        }
                        status("404 Not Found")
                    } else {
                        let Ok(req) = serde_json::from_slice::<Value>(&body) else {
                            let _ = sock.write_all(status("400 Bad Request").as_bytes()).await;
                            return;
                        };
                        let method = req["method"].as_str().unwrap_or("").to_string();
                        match req.get("id").cloned() {
                            None => status("202 Accepted"),
                            Some(id) => {
                                mock.requests
                                    .lock()
                                    .unwrap()
                                    .push((method.clone(), session.clone()));
                                let params = req.get("params").cloned().unwrap_or(Value::Null);
                                let (body, issued) =
                                    match mock.reply(&method, &params, session.as_deref()).await {
                                        Reply::Status(code) => {
                                            let raw = status(&format!("{code} Error"));
                                            if sock.write_all(raw.as_bytes()).await.is_err() {
                                                return;
                                            }
                                            continue;
                                        }
                                        Reply::Result(result, issued) => (
                                            json!({"jsonrpc": "2.0", "id": id, "result": result}),
                                            issued,
                                        ),
                                        Reply::RpcError(code, message) => (
                                            json!({"jsonrpc": "2.0", "id": id,
                                                   "error": {"code": code, "message": message}}),
                                            None,
                                        ),
                                    };
                                let payload = body.to_string();
                                let issued = issued
                                    .map(|id| format!("mcp-session-id: {id}\r\n"))
                                    .unwrap_or_default();
                                format!(
                                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                                     {issued}content-length: {}\r\n\r\n{payload}",
                                    payload.len()
                                )
                            }
                        }
                    };
                    if sock.write_all(raw.as_bytes()).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    format!("http://{addr}/mcp")
}
