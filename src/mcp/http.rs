//! The Streamable HTTP client the `MCPServerStreamableHttp` transport runs on.
//!
//! `rmcp` builds its own `reqwest::Client` and exposes no session id after the transport is
//! handed to the service. [`ObservedHttpClient`] wraps the client Python's
//! `httpx_client_factory` would have produced and adds the three behaviours Python's parameters
//! control: it records the `Mcp-Session-Id` the server hands out
//! ([`crate::mcp::MCPServer::session_id`]), it can skip the session-ending `DELETE`
//! (`terminate_on_close`), and it can treat a rejected `notifications/initialized` as success
//! (`ignore_initialized_notification_failure`). With session renewal it also notices the 404
//! that tells a client its server-issued session expired.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use reqwest::header::{HeaderName, HeaderValue};
use rmcp::model::ClientJsonRpcMessage;
use rmcp::transport::common::client_side_sse::BoxedSseResponse;
use rmcp::transport::streamable_http_client::{
    StreamableHttpClient, StreamableHttpError, StreamableHttpPostResponse,
};

/// The JSON-RPC method of the notification a strict server may reject.
const INITIALIZED_NOTIFICATION: &str = "notifications/initialized";

#[derive(Clone)]
pub(crate) struct ObservedHttpClient {
    inner: reqwest::Client,
    session_id: Arc<Mutex<Option<String>>>,
    terminate_on_close: bool,
    ignore_initialized_notification_failure: bool,
    /// Set when a request sent with the server-issued session id is answered with HTTP 404.
    expired: Option<Arc<AtomicBool>>,
}

impl ObservedHttpClient {
    pub(crate) fn new(
        inner: reqwest::Client,
        session_id: Arc<Mutex<Option<String>>>,
        terminate_on_close: bool,
        ignore_initialized_notification_failure: bool,
    ) -> Self {
        ObservedHttpClient {
            inner,
            session_id,
            terminate_on_close,
            ignore_initialized_notification_failure,
            expired: None,
        }
    }

    /// Flag `expired` when the server reports that the session it issued is gone.
    pub(crate) fn with_expiry_flag(mut self, expired: Arc<AtomicBool>) -> Self {
        self.expired = Some(expired);
        self
    }

    /// Port of the 404 branch of `_observe_session`: only a request (not a notification or the
    /// `initialize` handshake) that carried the id this server issued expires the session.
    fn note_failure(
        &self,
        message: &ClientJsonRpcMessage,
        session_id: Option<&Arc<str>>,
        error: &StreamableHttpError<reqwest::Error>,
    ) {
        let Some(expired) = &self.expired else {
            return;
        };
        if !matches!(error, StreamableHttpError::SessionExpired) {
            return;
        }
        let issued = self.session_id.lock().ok().and_then(|slot| slot.clone());
        let Some(sent) = session_id else {
            return;
        };
        if issued.as_deref() != Some(&**sent) {
            return;
        }
        let payload = serde_json::to_value(message).unwrap_or_default();
        let is_request = payload.get("id").is_some()
            && payload
                .get("method")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|method| method != "initialize");
        if is_request {
            expired.store(true, Ordering::SeqCst);
        }
    }

    fn record(&self, session_id: Option<&String>) {
        if let Some(id) = session_id
            && let Ok(mut slot) = self.session_id.lock()
        {
            *slot = Some(id.clone());
        }
    }

    fn observe(&self, response: StreamableHttpPostResponse) -> StreamableHttpPostResponse {
        match &response {
            StreamableHttpPostResponse::Json(_, id) | StreamableHttpPostResponse::Sse(_, id) => {
                self.record(id.as_ref());
            }
            _ => {}
        }
        response
    }

    /// Whether this message is the `initialized` notification whose failure may be ignored.
    fn is_ignorable_initialized(&self, message: &ClientJsonRpcMessage) -> bool {
        self.ignore_initialized_notification_failure
            && serde_json::to_value(message)
                .ok()
                .and_then(|v| {
                    v.get("method")
                        .and_then(serde_json::Value::as_str)
                        .map(|m| m == INITIALIZED_NOTIFICATION)
                })
                .unwrap_or(false)
    }
}

/// A fixed description of a failed POST for a warning: its HTTP status, a lost connection, a
/// timeout, or a bare failure. Never the error's own text, which can carry the request URL and
/// the credentials in it. Port of `_log_transport_warning`.
fn transport_diagnostic(error: &StreamableHttpError<reqwest::Error>) -> String {
    let status = match error {
        StreamableHttpError::HttpStatus(status) => Some(status.status),
        StreamableHttpError::Client(cause) => cause.status().map(|status| status.as_u16()),
        other => super::http_status_in(&other.to_string()),
    };
    if let Some(code) = status {
        return format!("HTTP error {code}");
    }
    match error {
        StreamableHttpError::Client(cause) if cause.is_connect() => {
            "Connection lost. The server may have disconnected.".to_string()
        }
        StreamableHttpError::Client(cause) if cause.is_timeout() => {
            "Connection timeout.".to_string()
        }
        _ => "Request failed.".to_string(),
    }
}

impl StreamableHttpClient for ObservedHttpClient {
    type Error = reqwest::Error;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        let ignorable = self.is_ignorable_initialized(&message);
        let sent = self
            .expired
            .is_some()
            .then(|| (message.clone(), session_id.clone()));
        let result = self
            .inner
            .post_message(uri, message, session_id, auth_header, custom_headers)
            .await;
        if let (Err(e), Some((message, session_id))) = (&result, &sent) {
            self.note_failure(message, session_id.as_ref(), e);
        }
        match result {
            Ok(response) => Ok(self.observe(response)),
            Err(e) if ignorable => {
                log::warn!(
                    target: crate::logger::LOG_TARGET,
                    "Ignoring failed MCP initialized notification: {}",
                    transport_diagnostic(&e)
                );
                Ok(StreamableHttpPostResponse::Accepted)
            }
            Err(e) => Err(e),
        }
    }

    async fn post_message_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        let ignorable = self.is_ignorable_initialized(&message);
        let sent = self
            .expired
            .is_some()
            .then(|| (message.clone(), session_id.clone()));
        let result = self
            .inner
            .post_message_with_max_sse_event_size(
                uri,
                message,
                session_id,
                auth_header,
                custom_headers,
                max_sse_event_size,
            )
            .await;
        if let (Err(e), Some((message, session_id))) = (&result, &sent) {
            self.note_failure(message, session_id.as_ref(), e);
        }
        match result {
            Ok(response) => Ok(self.observe(response)),
            Err(e) if ignorable => {
                log::warn!(
                    target: crate::logger::LOG_TARGET,
                    "Ignoring failed MCP initialized notification: {}",
                    transport_diagnostic(&e)
                );
                Ok(StreamableHttpPostResponse::Accepted)
            }
            Err(e) => Err(e),
        }
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<Self::Error>> {
        if !self.terminate_on_close {
            return Ok(());
        }
        self.inner
            .delete_session(uri, session_id, auth_header, custom_headers)
            .await
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<BoxedSseResponse, StreamableHttpError<Self::Error>> {
        self.inner
            .get_stream(uri, session_id, last_event_id, auth_header, custom_headers)
            .await
    }

    async fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<BoxedSseResponse, StreamableHttpError<Self::Error>> {
        self.inner
            .get_stream_with_max_sse_event_size(
                uri,
                session_id,
                last_event_id,
                auth_header,
                custom_headers,
                max_sse_event_size,
            )
            .await
    }
}
