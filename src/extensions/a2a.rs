//! Explicit calls to an application-approved A2A 1.0 JSON-RPC endpoint. Port of
//! `agents.extensions.a2a`.
//!
//! [`A2AClient`] talks to one fixed RPC URL whose agent card the application approved, either
//! as a snapshot or as a card URL on the same origin that is fetched (and checked again) before
//! each RPC. Every public call is one bounded operation: it fails with an [`A2AError`] that never
//! carries peer payloads or transport details, and that says whether a mutation may already have
//! taken effect ([`A2AError::outcome_unknown`]). Nothing is retried. Dropping a call's future
//! cancels it locally without asking the peer to stop.
//!
//! The A2A types here are the JSON form of the A2A 1.0 protobuf messages (camelCase fields,
//! enum names as strings). Fields this module does not interpret are kept in `extra`.

use std::fmt;
use std::future::Future;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reqwest::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE};
use reqwest::{Client, ClientBuilder, Method, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::{AgentsError, Result};

/// The largest JSON-RPC request body sent.
const REQUEST_LIMIT: usize = 64 * 1024;
/// The largest response body read.
const RESPONSE_LIMIT: usize = 1024 * 1024;

static PROTOCOL_VERSION: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"^1\.0(?:\.[0-9]+)?$").expect("valid pattern"));

/// Why an exchange failed. Mirrors the `reason` of Python's `A2AError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A2AErrorReason {
    /// The request was refused before anything was sent (too large, blank content, a task not
    /// waiting for input).
    Request,
    /// The peer answered 401 or 403.
    Authorization,
    /// The operation ran out of time.
    Timeout,
    /// The HTTP request failed.
    Transport,
    /// The exchange broke the protocol: an invalid or unexpected reply.
    Protocol,
    /// The peer answered with an HTTP error or a JSON-RPC error.
    Remote,
}

impl fmt::Display for A2AErrorReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            A2AErrorReason::Request => "request",
            A2AErrorReason::Authorization => "authorization",
            A2AErrorReason::Timeout => "timeout",
            A2AErrorReason::Transport => "transport",
            A2AErrorReason::Protocol => "protocol",
            A2AErrorReason::Remote => "remote",
        })
    }
}

/// A failed A2A exchange. When [`outcome_unknown`](Self::outcome_unknown) is set, a mutating
/// request was sent and may have taken effect.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct A2AError {
    /// A fixed description; never peer or transport text.
    pub message: String,
    /// Why the exchange failed.
    pub reason: A2AErrorReason,
    /// Whether a mutating request was sent before the failure.
    pub outcome_unknown: bool,
}

/// What a failed step reports before the operation decides about delivery.
struct Failure(A2AErrorReason, &'static str);

/// Any reply that breaks the protocol.
fn invalid() -> Failure {
    Failure(A2AErrorReason::Protocol, "Invalid A2A exchange")
}

/// One interface an agent card offers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentInterface {
    #[serde(default)]
    pub url: String,
    #[serde(default, alias = "protocol_binding")]
    pub protocol_binding: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tenant: String,
    #[serde(default, alias = "protocol_version")]
    pub protocol_version: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One protocol extension an agent declares.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentExtension {
    #[serde(default)]
    pub uri: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// What an agent supports.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentCapabilities {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<AgentExtension>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl AgentCapabilities {
    fn is_empty(&self) -> bool {
        self.extensions.is_empty() && self.extra.is_empty()
    }
}

/// An A2A agent card.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCard {
    #[serde(
        default,
        alias = "supported_interfaces",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub supported_interfaces: Vec<AgentInterface>,
    #[serde(default, skip_serializing_if = "AgentCapabilities::is_empty")]
    pub capabilities: AgentCapabilities,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One part of a message: `text`, `raw`, `url` or `data` content, with optional metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Part(pub Map<String, Value>);

impl Part {
    /// A text part.
    pub fn text(text: impl Into<String>) -> Self {
        Part(Map::from_iter([(
            "text".into(),
            Value::String(text.into()),
        )]))
    }

    /// A structured data part.
    pub fn data(data: Value) -> Self {
        Part(Map::from_iter([("data".into(), data)]))
    }

    /// The text content, when this is a text part.
    pub fn as_text(&self) -> Option<&str> {
        self.0.get("text").and_then(Value::as_str)
    }

    /// Exactly one content field, of the type protobuf accepts: a string for `text`, `raw`
    /// (base64) and `url`, any non-null value for `data`.
    fn has_content(&self) -> bool {
        let content: Vec<(&str, &Value)> = ["text", "raw", "url", "data"]
            .into_iter()
            .filter_map(|key| self.0.get(key).map(|value| (key, value)))
            .collect();
        match content.as_slice() {
            [("data", value)] => !value.is_null(),
            [(_, value)] => value.is_string(),
            _ => false,
        }
    }
}

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Agent,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::User => "ROLE_USER",
            Role::Agent => "ROLE_AGENT",
        }
    }
}

/// A message to or from the peer.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub message_id: String,
    pub context_id: String,
    pub task_id: String,
    pub role: Role,
    pub parts: Vec<Part>,
    /// The other fields of the message, as the peer sent them.
    pub extra: Map<String, Value>,
}

/// The lifecycle state of a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Submitted,
    Working,
    Completed,
    Failed,
    Canceled,
    InputRequired,
    Rejected,
    AuthRequired,
}

const TASK_STATES: [(&str, Option<TaskState>); 9] = [
    ("TASK_STATE_UNSPECIFIED", None),
    ("TASK_STATE_SUBMITTED", Some(TaskState::Submitted)),
    ("TASK_STATE_WORKING", Some(TaskState::Working)),
    ("TASK_STATE_COMPLETED", Some(TaskState::Completed)),
    ("TASK_STATE_FAILED", Some(TaskState::Failed)),
    ("TASK_STATE_CANCELED", Some(TaskState::Canceled)),
    ("TASK_STATE_INPUT_REQUIRED", Some(TaskState::InputRequired)),
    ("TASK_STATE_REJECTED", Some(TaskState::Rejected)),
    ("TASK_STATE_AUTH_REQUIRED", Some(TaskState::AuthRequired)),
];

/// A task the peer runs.
#[derive(Debug, Clone, PartialEq)]
pub struct Task {
    pub id: String,
    /// Empty when the peer did not say.
    pub context_id: String,
    pub state: TaskState,
    /// The task as the peer sent it.
    pub raw: Map<String, Value>,
}

/// What a sent message produced: a direct reply or a task.
#[derive(Debug, Clone, PartialEq)]
pub enum SendResult {
    Message(Message),
    Task(Task),
}

/// Options of a sent message.
#[derive(Debug, Clone, Default)]
pub struct SendOptions {
    /// Continue a known conversation.
    pub context_id: Option<String>,
    /// The message id; a random one when `None`.
    pub message_id: Option<String>,
    /// Ask the peer to answer before the task finishes.
    pub return_immediately: bool,
    /// The output media types the caller accepts.
    pub accepted_output_modes: Vec<String>,
}

/// How an [`A2AClient`] is configured. Supply exactly one of `card` and `card_url`.
#[derive(Debug)]
pub struct A2AClientOptions {
    /// The JSON-RPC endpoint: HTTPS, or HTTP on a loopback address, without credentials, query
    /// or fragment.
    pub rpc_url: String,
    /// An approved card snapshot.
    pub card: Option<AgentCard>,
    /// A card on the RPC origin, fetched and checked before each RPC.
    pub card_url: Option<String>,
    /// The configuration of the RPC client (headers, authentication, TLS). Redirects and
    /// retries are turned off whatever it says. A client without proxy discovery is made when
    /// `None`.
    pub http_client: Option<ClientBuilder>,
    /// The configuration of the card client, kept apart from the RPC client so RPC credentials
    /// never reach card retrieval (only with `card_url`).
    pub card_http_client: Option<ClientBuilder>,
    /// The bound of each public call.
    pub timeout: Duration,
}

impl A2AClientOptions {
    /// Options for `rpc_url` with an approved card snapshot.
    pub fn with_card(rpc_url: impl Into<String>, card: AgentCard) -> Self {
        Self {
            rpc_url: rpc_url.into(),
            card: Some(card),
            card_url: None,
            http_client: None,
            card_http_client: None,
            timeout: Duration::from_secs(30),
        }
    }

    /// Options for `rpc_url` with a card fetched from `card_url` before each RPC.
    pub fn with_card_url(rpc_url: impl Into<String>, card_url: impl Into<String>) -> Self {
        Self {
            card: None,
            card_url: Some(card_url.into()),
            ..Self::with_card(rpc_url, AgentCard::default())
        }
    }
}

/// The origin of an acceptable endpoint URL.
fn origin(value: &str) -> Result<(String, String, Option<u16>)> {
    let refuse =
        || AgentsError::user("Use HTTPS or HTTP loopback without credentials, query or fragment");
    let url = reqwest::Url::parse(value).map_err(|_| refuse())?;
    let loopback = matches!(url.host_str(), Some("127.0.0.1" | "[::1]"));
    if url.host_str().is_none_or(str::is_empty)
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "https" || (url.scheme() == "http" && loopback))
    {
        return Err(refuse());
    }
    Ok((
        url.scheme().to_string(),
        url.host_str().unwrap_or_default().to_string(),
        url.port(),
    ))
}

fn validate_parts(parts: &[Part]) -> bool {
    !parts.iter().any(|p| !p.has_content())
        && !parts
            .iter()
            .all(|p| p.as_text().is_some_and(|t| t.trim().is_empty()))
}

/// Build a client that sends each request once and never follows a redirect, so a request
/// reaches only the approved origin and is never replayed.
fn exchange_client(builder: Option<ClientBuilder>) -> Result<Client> {
    builder
        .unwrap_or_else(|| Client::builder().no_proxy())
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .build()
        .map_err(|_| AgentsError::user("Could not build the A2A HTTP client"))
}

/// A client of one approved A2A 1.0 JSON-RPC peer. Port of Python's `A2AClient`.
#[derive(Debug, Clone)]
pub struct A2AClient {
    rpc_url: String,
    card: Option<AgentCard>,
    card_url: Option<String>,
    http: Client,
    card_http: Client,
    timeout: Duration,
}

impl A2AClient {
    /// Check `options` and build the client.
    pub fn new(options: A2AClientOptions) -> Result<Self> {
        let rpc_origin = origin(&options.rpc_url)?;
        if options.card.is_some() == options.card_url.is_some() {
            return Err(AgentsError::user("Supply exactly one of card and card_url"));
        }
        if let Some(card_url) = &options.card_url
            && origin(card_url)? != rpc_origin
        {
            return Err(AgentsError::user("The card must share the RPC origin"));
        }
        if options.timeout.is_zero() {
            return Err(AgentsError::user("Expected a finite positive timeout"));
        }
        if options.card_http_client.is_some() && options.card_url.is_none() {
            return Err(AgentsError::user(
                "Use a separate card HTTP client with card_url",
            ));
        }
        let client = A2AClient {
            rpc_url: options.rpc_url,
            card: None,
            card_url: options.card_url,
            http: exchange_client(options.http_client)?,
            card_http: exchange_client(options.card_http_client)?,
            timeout: options.timeout,
        };
        let card = match options.card {
            Some(card) => {
                if !client.card_is_valid(&card) {
                    return Err(AgentsError::user(
                        "Expected the approved A2A 1.0 JSON-RPC interface without required \
                         extensions",
                    ));
                }
                Some(card)
            }
            None => None,
        };
        Ok(A2AClient { card, ..client })
    }

    fn card_is_valid(&self, card: &AgentCard) -> bool {
        !card.capabilities.extensions.iter().any(|e| e.required)
            && card.supported_interfaces.iter().any(|i| {
                i.url == self.rpc_url
                    && i.protocol_binding == "JSONRPC"
                    && PROTOCOL_VERSION.is_match(&i.protocol_version)
                    && i.tenant.is_empty()
            })
    }

    /// Fetch and check the current card, or return the configured snapshot.
    pub async fn discover(&self) -> std::result::Result<AgentCard, A2AError> {
        let operation = Operation::new(self);
        operation.run(operation.discover()).await
    }

    /// Start a request, optionally in a known conversation. The peer may reply directly.
    pub async fn send_message(
        &self,
        parts: Vec<Part>,
        options: SendOptions,
    ) -> std::result::Result<SendResult, A2AError> {
        let request = build_request(parts, None, options)?;
        let operation = Operation::new(self);
        operation.run(operation.send(request)).await
    }

    /// Answer a task's input request. The peer may change state after the preliminary check.
    pub async fn continue_task(
        &self,
        parts: Vec<Part>,
        task_id: &str,
        options: SendOptions,
    ) -> std::result::Result<SendResult, A2AError> {
        let request = build_request(parts, Some(task_id), options)?;
        let operation = Operation::new(self);
        operation.run(operation.send(request)).await
    }

    /// Read a task once, checking its conversation when `context_id` is given.
    pub async fn get_task(
        &self,
        task_id: &str,
        context_id: Option<&str>,
    ) -> std::result::Result<Task, A2AError> {
        check_identifiers(task_id, context_id)?;
        let operation = Operation::new(self);
        operation
            .run(operation.read(task_id, context_id.unwrap_or_default()))
            .await
    }

    /// Read a task from this peer again, checking its conversation when it has one.
    pub async fn refresh_task(&self, task: &Task) -> std::result::Result<Task, A2AError> {
        let context = (!task.context_id.is_empty()).then_some(task.context_id.as_str());
        self.get_task(&task.id, context).await
    }

    /// Ask the peer to cancel a task, checking a given conversation first. Inspect the returned
    /// state to confirm the cancellation.
    pub async fn cancel_task(
        &self,
        task_id: &str,
        context_id: Option<&str>,
    ) -> std::result::Result<Task, A2AError> {
        check_identifiers(task_id, context_id)?;
        let operation = Operation::new(self);
        operation.run(operation.cancel(task_id, context_id)).await
    }
}

fn request_error(message: &'static str) -> A2AError {
    A2AError {
        message: message.to_string(),
        reason: A2AErrorReason::Request,
        outcome_unknown: false,
    }
}

fn check_identifiers(task_id: &str, context_id: Option<&str>) -> std::result::Result<(), A2AError> {
    if task_id.trim().is_empty() || context_id.is_some_and(|c| c.trim().is_empty()) {
        return Err(request_error("Expected a nonempty identifier"));
    }
    Ok(())
}

/// A `SendMessage` request: the message and its configuration.
struct SendRequest {
    message: Map<String, Value>,
    configuration: Map<String, Value>,
}

fn build_request(
    parts: Vec<Part>,
    task_id: Option<&str>,
    options: SendOptions,
) -> std::result::Result<SendRequest, A2AError> {
    if !validate_parts(&parts) {
        return Err(request_error("Expected nonempty message content"));
    }
    let message_id = match options.message_id {
        Some(id) => id,
        None => uuid::Uuid::new_v4().simple().to_string(),
    };
    check_identifiers(&message_id, options.context_id.as_deref())?;
    if let Some(task_id) = task_id {
        check_identifiers(task_id, None)?;
    }
    let mut message = Map::new();
    message.insert("messageId".into(), json!(message_id));
    if let Some(context_id) = options.context_id {
        message.insert("contextId".into(), json!(context_id));
    }
    if let Some(task_id) = task_id {
        message.insert("taskId".into(), json!(task_id));
    }
    message.insert("role".into(), json!(Role::User.name()));
    message.insert("parts".into(), json!(parts));
    // Protobuf JSON leaves out empty lists and `false`; the history length is always sent.
    let mut configuration = Map::new();
    if !options.accepted_output_modes.is_empty() {
        configuration.insert(
            "acceptedOutputModes".into(),
            json!(options.accepted_output_modes),
        );
    }
    configuration.insert("historyLength".into(), json!(0));
    if options.return_immediately {
        configuration.insert("returnImmediately".into(), json!(true));
    }
    Ok(SendRequest {
        message,
        configuration,
    })
}

/// One public call: its deadline and whether a mutating request went out.
struct Operation<'a> {
    client: &'a A2AClient,
    outcome_unknown: AtomicBool,
    deadline: tokio::time::Instant,
}

impl<'a> Operation<'a> {
    fn new(client: &'a A2AClient) -> Self {
        Operation {
            client,
            outcome_unknown: AtomicBool::new(false),
            deadline: tokio::time::Instant::now() + client.timeout,
        }
    }

    /// Bound `call` by the operation's deadline and turn its failure into an [`A2AError`].
    async fn run<T>(
        &self,
        call: impl Future<Output = std::result::Result<T, Failure>>,
    ) -> std::result::Result<T, A2AError> {
        let deadline = self.deadline;
        let outcome = tokio::time::timeout_at(deadline, call).await;
        let failure = match outcome {
            Ok(Ok(value)) if tokio::time::Instant::now() < deadline => return Ok(value),
            Ok(Ok(_)) | Err(_) => Failure(A2AErrorReason::Timeout, "A2A operation timed out"),
            Ok(Err(failure)) => failure,
        };
        Err(A2AError {
            message: failure.1.to_string(),
            reason: failure.0,
            outcome_unknown: self.outcome_unknown.load(Ordering::SeqCst),
        })
    }

    /// One HTTP exchange returning a JSON object. A POST of a mutating method marks the
    /// outcome unknown once it is sent.
    async fn fetch(
        &self,
        http: &Client,
        url: &str,
        body: Option<Vec<u8>>,
        mutating: bool,
    ) -> std::result::Result<Map<String, Value>, Failure> {
        if tokio::time::Instant::now() >= self.deadline {
            return Err(Failure(A2AErrorReason::Timeout, "A2A operation timed out"));
        }
        let remaining = self
            .deadline
            .saturating_duration_since(tokio::time::Instant::now());
        let method = if body.is_some() {
            Method::POST
        } else {
            Method::GET
        };
        let mut request = http
            .request(method, url)
            .header(ACCEPT_ENCODING, "identity")
            .header("A2A-Version", "1.0")
            .timeout(remaining);
        if let Some(body) = body {
            request = request.header(CONTENT_TYPE, "application/json").body(body);
            self.outcome_unknown.store(mutating, Ordering::SeqCst);
        }
        let transport = |error: reqwest::Error| {
            if error.is_timeout() {
                Failure(A2AErrorReason::Timeout, "A2A operation timed out")
            } else {
                Failure(A2AErrorReason::Transport, "A2A HTTP request failed")
            }
        };
        let mut response = request.send().await.map_err(transport)?;
        let status = response.status();
        if !status.is_success() {
            return Err(match status {
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                    Failure(A2AErrorReason::Authorization, "A2A access denied")
                }
                s if s.is_client_error() || s.is_server_error() => {
                    Failure(A2AErrorReason::Remote, "A2A peer returned an HTTP error")
                }
                _ => Failure(A2AErrorReason::Protocol, "Unexpected A2A HTTP status"),
            });
        }
        let encoding = response
            .headers()
            .get(CONTENT_ENCODING)
            .map(|v| v.to_str().unwrap_or_default().to_ascii_lowercase());
        if encoding.is_some_and(|e| e != "identity") {
            return Err(invalid());
        }
        let mut data = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(transport)? {
            if data.len() + chunk.len() > RESPONSE_LIMIT {
                return Err(invalid());
            }
            data.extend_from_slice(&chunk);
        }
        match serde_json::from_slice(&data) {
            Ok(Value::Object(object)) => Ok(object),
            _ => Err(invalid()),
        }
    }

    async fn discover(&self) -> std::result::Result<AgentCard, Failure> {
        let Some(card_url) = self.client.card_url.clone() else {
            return Ok(self.client.card.clone().unwrap_or_default());
        };
        let http = self.client.card_http.clone();
        let data = self.fetch(&http, &card_url, None, false).await?;
        let card: AgentCard = serde_json::from_value(Value::Object(data)).map_err(|_| invalid())?;
        if !self.client.card_is_valid(&card) {
            return Err(invalid());
        }
        Ok(card)
    }

    async fn rpc(
        &self,
        method: &str,
        params: Value,
    ) -> std::result::Result<Map<String, Value>, Failure> {
        let rpc_id = uuid::Uuid::new_v4().simple().to_string();
        let body = serde_json::to_vec(
            &json!({"jsonrpc": "2.0", "method": method, "id": rpc_id, "params": params}),
        )
        .map_err(|_| invalid())?;
        if body.len() > REQUEST_LIMIT {
            return Err(Failure(
                A2AErrorReason::Request,
                "A2A request exceeds 64 KiB",
            ));
        }
        if self.client.card_url.is_some() {
            self.discover().await?;
        }
        let http = self.client.http.clone();
        let url = self.client.rpc_url.clone();
        let reply = self
            .fetch(&http, &url, Some(body), method != "GetTask")
            .await?;
        if reply.get("jsonrpc") != Some(&json!("2.0")) || reply.get("id") != Some(&json!(rpc_id)) {
            return Err(invalid());
        }
        if let Some(error) = reply.get("error") {
            if reply.contains_key("result") || !error.is_object() {
                return Err(invalid());
            }
            return Err(Failure(
                A2AErrorReason::Remote,
                "A2A peer returned an RPC error",
            ));
        }
        match reply.get("result") {
            Some(Value::Object(result)) => Ok(result.clone()),
            _ => Err(invalid()),
        }
    }

    async fn read(&self, task_id: &str, context_id: &str) -> std::result::Result<Task, Failure> {
        let result = self
            .rpc("GetTask", json!({"id": task_id, "historyLength": 0}))
            .await?;
        parse_task(&Value::Object(result), task_id, context_id)
    }

    async fn cancel(
        &self,
        task_id: &str,
        context_id: Option<&str>,
    ) -> std::result::Result<Task, Failure> {
        if let Some(context_id) = context_id {
            self.read(task_id, context_id).await?;
        }
        let result = self.rpc("CancelTask", json!({"id": task_id})).await?;
        parse_task(
            &Value::Object(result),
            task_id,
            context_id.unwrap_or_default(),
        )
    }

    async fn send(&self, mut request: SendRequest) -> std::result::Result<SendResult, Failure> {
        let field = |message: &Map<String, Value>, key: &str| {
            message
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string()
        };
        let task_id = field(&request.message, "taskId");
        let mut context_id = field(&request.message, "contextId");
        if !task_id.is_empty() {
            let task = self.read(&task_id, &context_id).await?;
            if task.state != TaskState::InputRequired {
                return Err(Failure(
                    A2AErrorReason::Request,
                    "Task is not waiting for input",
                ));
            }
            if !task.context_id.is_empty() {
                context_id = task.context_id;
                request
                    .message
                    .insert("contextId".into(), json!(context_id));
            }
        }
        let params = json!({"message": request.message, "configuration": request.configuration});
        let result = self.rpc("SendMessage", params).await?;
        match (result.get("task"), result.get("message")) {
            (Some(task), None) => Ok(SendResult::Task(parse_task(task, &task_id, &context_id)?)),
            (None, Some(message)) => Ok(SendResult::Message(parse_reply(
                message,
                &task_id,
                &context_id,
            )?)),
            _ => Err(invalid()),
        }
    }
}

/// Read a string field; absent is empty, anything but a string is invalid.
fn string_field(
    object: &Map<String, Value>,
    camel: &str,
    snake: &str,
) -> std::result::Result<String, Failure> {
    match object.get(camel).or_else(|| object.get(snake)) {
        None => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(invalid()),
    }
}

/// Port of `_parse_task`: a known state, a nonblank id matching the one asked about, and a
/// matching conversation when both are known.
fn parse_task(data: &Value, task_id: &str, context_id: &str) -> std::result::Result<Task, Failure> {
    let object = data.as_object().ok_or_else(invalid)?;
    let state = match object.get("status").and_then(|s| s.get("state")) {
        Some(Value::String(name)) => {
            TASK_STATES
                .iter()
                .find(|(known, _)| known == name)
                .ok_or_else(invalid)?
                .1
        }
        // An integer enum value; a fractional number is not one.
        Some(Value::Number(n)) => {
            let index = n.as_u64().ok_or_else(invalid)?;
            TASK_STATES.get(index as usize).ok_or_else(invalid)?.1
        }
        _ => return Err(invalid()),
    };
    let id = string_field(object, "id", "id")?;
    let task_context = string_field(object, "contextId", "context_id")?;
    let Some(state) = state else {
        return Err(invalid());
    };
    if id.trim().is_empty()
        || (!task_context.is_empty() && task_context.trim().is_empty())
        || (!task_id.is_empty() && id != task_id)
        || (!context_id.is_empty() && task_context != context_id)
    {
        return Err(invalid());
    }
    Ok(Task {
        id,
        context_id: task_context,
        state,
        raw: object.clone(),
    })
}

/// A direct reply: from the agent, with content, in the asked task and conversation.
fn parse_reply(
    data: &Value,
    task_id: &str,
    context_id: &str,
) -> std::result::Result<Message, Failure> {
    let object = data.as_object().ok_or_else(invalid)?;
    match object.get("role") {
        Some(Value::String(role)) if role == "ROLE_AGENT" => {}
        Some(Value::Number(n)) if n.as_u64() == Some(2) => {}
        _ => return Err(invalid()),
    }
    let message_id = string_field(object, "messageId", "message_id")?;
    let reply_context = string_field(object, "contextId", "context_id")?;
    let reply_task = string_field(object, "taskId", "task_id")?;
    let parts: Vec<Part> = match object.get("parts") {
        None => Vec::new(),
        Some(parts) => serde_json::from_value(parts.clone()).map_err(|_| invalid())?,
    };
    if message_id.trim().is_empty()
        || (!reply_context.is_empty() && reply_context.trim().is_empty())
        || (!task_id.is_empty() && reply_task != task_id)
        || (!context_id.is_empty() && reply_context != context_id)
        || !validate_parts(&parts)
    {
        return Err(invalid());
    }
    let mut extra = object.clone();
    for key in [
        "messageId",
        "message_id",
        "contextId",
        "context_id",
        "taskId",
        "task_id",
        "role",
        "parts",
    ] {
        extra.remove(key);
    }
    Ok(Message {
        message_id,
        context_id: reply_context,
        task_id: reply_task,
        role: Role::Agent,
        parts,
        extra,
    })
}
