//! Trace processors and exporters. Mirrors `agents.tracing.processors`.
//!
//! The default [`BatchTraceProcessor`] runs on a dedicated OS thread with its own small tokio
//! runtime, so exports survive the caller's runtime being dropped (for example after
//! `Runner::run_sync`). Rust has no automatic flush at process exit: call
//! [`crate::tracing::flush_traces`] before exiting to make sure buffered traces are sent.

use std::collections::BTreeMap;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::spans::{Span, Trace};

/// The OpenAI traces ingest endpoint.
pub const OPENAI_TRACING_INGEST_ENDPOINT: &str = "https://api.openai.com/v1/traces/ingest";
const MAX_FIELD_BYTES: usize = 100_000;
const TRUNCATION_SUFFIX: &str = "... [truncated]";
/// Attempts to make on a status the server marks as transient (in addition to 5xx).
const RETRYABLE_CLIENT_STATUS_CODES: [u16; 3] = [408, 409, 429];

/// Receives trace and span lifecycle events.
pub trait TracingProcessor: Send + Sync + fmt::Debug {
    fn on_trace_start(&self, trace: &Trace);
    fn on_trace_end(&self, trace: &Trace);
    fn on_span_start(&self, span: &Span);
    fn on_span_end(&self, span: &Span);
    /// Export everything buffered and stop.
    fn shutdown(&self) {}
    /// Export everything buffered and stop, giving up once `timeout` has elapsed. Mirrors
    /// `shutdown(timeout=...)`; processors without a background queue ignore the timeout.
    fn shutdown_with_timeout(&self, _timeout: Duration) {
        self.shutdown();
    }
    /// Export everything buffered and wait for completion.
    fn force_flush(&self) {}
    /// Receive the model's call ID for a function tool the runner is about to run, after
    /// [`on_span_start`](Self::on_span_start) for its span. Override it to opt in; the default
    /// ignores it.
    ///
    /// Offered by the built-in trace provider even when sensitive trace data is excluded, so
    /// treat the ID as untrusted and possibly sensitive. It is not added to the span or its
    /// export. Match calls by span: a guardrail or an approval can still stop the tool, and a
    /// call that runs after approval gets a new span with the same ID. Manual spans, other kinds
    /// of tools and runs with tracing disabled are not reported. Port of Python's
    /// `TracingProcessor.on_function_tool_call_id`.
    fn on_function_tool_call_id(&self, _span: &Span, _call_id: &str) {}
}

/// The live trace or span an [`ExportItem`] was built from.
#[derive(Debug, Clone)]
pub enum ExportedObject {
    /// A trace, from `on_trace_start`.
    Trace(Trace),
    /// A finished span, from `on_span_end`.
    Span(Span),
}

/// A trace or span ready for export.
///
/// `payload` is the wire format; `object` is the live object it came from, so a custom
/// exporter can read typed span data (`SpanData`, the recorded error, the parent id) instead of
/// re-parsing JSON. It is `None` for items an application built by hand.
#[derive(Debug, Clone, Default)]
pub struct ExportItem {
    /// The exported payload (`object: trace` or `object: trace.span`).
    pub payload: Value,
    /// Per-trace API key override.
    pub api_key: Option<String>,
    /// The live object behind `payload`. Mirrors Python's `TracingExporter.export(items)`
    /// receiving `Trace | Span` rather than dictionaries.
    pub object: Option<ExportedObject>,
}

/// Two items are the same when they export the same payload under the same key; the live
/// object is a view on that payload, not extra state.
impl PartialEq for ExportItem {
    fn eq(&self, other: &Self) -> bool {
        self.payload == other.payload && self.api_key == other.api_key
    }
}

impl ExportItem {
    /// An item carrying only a payload (no live object).
    pub fn new(payload: Value, api_key: Option<String>) -> Self {
        ExportItem {
            payload,
            api_key,
            object: None,
        }
    }

    /// The span this item came from, when it is a span.
    pub fn span(&self) -> Option<&Span> {
        match &self.object {
            Some(ExportedObject::Span(s)) => Some(s),
            _ => None,
        }
    }

    /// The trace this item came from, when it is a trace.
    pub fn trace(&self) -> Option<&Trace> {
        match &self.object {
            Some(ExportedObject::Trace(t)) => Some(t),
            _ => None,
        }
    }

    /// The typed span data, when this item is a span.
    pub fn span_data(&self) -> Option<super::span_data::SpanData> {
        self.span().map(Span::data)
    }
}

/// Sends batches of exported items somewhere. Called on the processor's background thread.
pub trait TracingExporter: Send + Sync + fmt::Debug {
    fn export(&self, items: Vec<ExportItem>);

    /// Export a batch that must finish by `deadline` (set when the processor is shut down with a
    /// timeout). Exporters without retries can ignore the deadline, as the default does.
    fn export_with_deadline(&self, items: Vec<ExportItem>, _deadline: Option<Instant>) {
        self.export(items);
    }

    /// Ask an in-progress export to stop waiting between retries. Called when a processor is shut
    /// down with a timeout.
    fn request_shutdown(&self) {}
}

/// Prints exported items to stdout.
#[derive(Debug, Default, Clone, Copy)]
pub struct ConsoleSpanExporter;

impl ConsoleSpanExporter {
    /// Write one line per item to `out`, redacting the data when model or tool data logging is
    /// turned off. Mirrors `ConsoleSpanExporter.export`, which `export` calls with stdout.
    pub fn write_items(
        &self,
        items: &[ExportItem],
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let redacted = crate::debug::dont_log_model_data() || crate::debug::dont_log_tool_data();
        for item in items {
            let is_trace = item.payload.get("object").and_then(Value::as_str) == Some("trace");
            match (is_trace, redacted) {
                (true, true) => writeln!(out, "[Exporter] Export trace. Trace data is redacted.")?,
                (false, true) => writeln!(out, "[Exporter] Export span. Span data is redacted.")?,
                (true, false) => writeln!(
                    out,
                    "[Exporter] Export trace_id={}, name={}",
                    item.payload["id"], item.payload["workflow_name"]
                )?,
                (false, false) => writeln!(out, "[Exporter] Export span: {}", item.payload)?,
            }
        }
        Ok(())
    }
}

impl TracingExporter for ConsoleSpanExporter {
    fn export(&self, items: Vec<ExportItem>) {
        let _ = self.write_items(&items, &mut std::io::stdout().lock());
    }
}

/// Wakes a backoff sleep when the exporter is asked to shut down.
#[derive(Debug, Default)]
struct ShutdownSignal {
    requested: Mutex<bool>,
    wake: Condvar,
}

impl ShutdownSignal {
    fn request(&self) {
        *self.requested.lock().expect("shutdown signal poisoned") = true;
        self.wake.notify_all();
    }

    /// Sleep for `duration`, returning `true` if shutdown was requested first.
    fn wait(&self, duration: Duration) -> bool {
        let guard = self.requested.lock().expect("shutdown signal poisoned");
        let (guard, _) = self
            .wake
            .wait_timeout_while(guard, duration, |requested| !*requested)
            .expect("shutdown signal poisoned");
        *guard
    }
}

/// The wait before retry `delay`: the backoff plus up to 10% jitter, raised to the server's
/// `Retry-After` when one was sent, and never above `max_delay`. Mirrors the sleep computation in
/// `BackendSpanExporter._export_with_deadline`.
fn retry_wait(delay: Duration, retry_after: Option<f64>, max_delay: Duration) -> Duration {
    use rand::Rng;
    let jitter = rand::rng().random_range(0.0..=0.1) * delay.as_secs_f64();
    let sleep = delay.as_secs_f64() + jitter;
    let cap = max_delay.as_secs_f64();
    let wait = match retry_after {
        Some(secs) => sleep.max(secs).min(cap),
        None => sleep,
    };
    Duration::from_secs_f64(wait.min(cap.max(sleep)))
}

/// Exports traces and spans to the OpenAI traces backend.
#[derive(Clone)]
pub struct BackendSpanExporter {
    endpoint: String,
    /// The explicit key, shared by every clone so `set_api_key` is visible through all of them.
    api_key: Arc<RwLock<Option<String>>>,
    organization: Option<String>,
    project: Option<String>,
    max_retries: u32,
    base_delay: Duration,
    max_delay: Duration,
    runtime: Arc<Mutex<Option<tokio::runtime::Runtime>>>,
    http: reqwest::Client,
    shutdown: Arc<ShutdownSignal>,
}

impl fmt::Debug for BackendSpanExporter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackendSpanExporter")
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

impl Default for BackendSpanExporter {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendSpanExporter {
    /// Exporter to the OpenAI traces endpoint using the default API key resolution.
    pub fn new() -> Self {
        BackendSpanExporter {
            endpoint: OPENAI_TRACING_INGEST_ENDPOINT.to_string(),
            api_key: Arc::new(RwLock::new(None)),
            organization: std::env::var("OPENAI_ORG_ID").ok(),
            project: std::env::var("OPENAI_PROJECT_ID").ok(),
            max_retries: 3,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(30),
            runtime: Arc::new(Mutex::new(None)),
            http: crate::util::http_client(),
            shutdown: Arc::new(ShutdownSignal::default()),
        }
    }

    /// Use a fixed API key.
    pub fn with_api_key(self, key: impl Into<String>) -> Self {
        self.set_api_key(key);
        self
    }

    /// Replace the explicit API key. Mirrors `BackendSpanExporter.set_api_key`.
    ///
    /// An empty key clears the explicit value, so the environment fallback applies again.
    pub fn set_api_key(&self, key: impl Into<String>) {
        let key = key.into();
        *self.api_key.write().expect("exporter api key poisoned") =
            Some(key).filter(|k| !k.is_empty());
    }

    /// The key this exporter would authenticate with right now.
    ///
    /// Mirrors the `api_key` property: a key found in the environment is remembered, but a
    /// missing one is not, so a key that appears after a keyless export is still picked up.
    pub fn api_key(&self) -> Option<String> {
        self.resolve_api_key()
    }

    /// Use a custom endpoint.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Send every request through `http`. The SDK never sets this; tests use it to route the
    /// official ingest host to a local server, the way Python's tests swap `exporter._client`.
    #[doc(hidden)]
    pub fn with_http_client(mut self, http: reqwest::Client) -> Self {
        self.http = http;
        self
    }

    /// Set the OpenAI organization header.
    pub fn with_organization(mut self, organization: impl Into<String>) -> Self {
        self.organization = Some(organization.into());
        self
    }

    /// Set the OpenAI project header.
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// How many times a failed batch is retried (default 3).
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// The first backoff delay, doubled on each retry (default 1s).
    pub fn with_base_delay(mut self, base_delay: Duration) -> Self {
        self.base_delay = base_delay;
        self
    }

    /// The backoff ceiling, which also bounds a server-sent `Retry-After` (default 30s).
    pub fn with_max_delay(mut self, max_delay: Duration) -> Self {
        self.max_delay = max_delay;
        self
    }

    fn resolve_api_key(&self) -> Option<String> {
        if let Some(explicit) = self
            .api_key
            .read()
            .expect("exporter api key poisoned")
            .clone()
        {
            return Some(explicit);
        }
        if let Some(key) = super::provider::tracing_export_api_key() {
            return Some(key);
        }
        if let Some(key) = crate::models::default_openai_key() {
            return Some(key);
        }
        let from_env = std::env::var("OPENAI_API_KEY")
            .ok()
            .filter(|k| !k.is_empty());
        if let Some(key) = &from_env {
            // Keep a key once the environment has one, as the `api_key` property does; a lookup
            // that finds nothing writes nothing, so it cannot discard a concurrent `set_api_key`.
            *self.api_key.write().expect("exporter api key poisoned") = Some(key.clone());
        }
        from_env
    }

    /// Whether the exporter sends to the hosted ingest endpoint. Compared by URL parts, so a
    /// trailing slash, a trailing dot on the host or an explicit default port still count.
    fn is_openai_endpoint(&self) -> bool {
        let (Ok(endpoint), Ok(hosted)) = (
            reqwest::Url::parse(&self.endpoint),
            reqwest::Url::parse(OPENAI_TRACING_INGEST_ENDPOINT),
        ) else {
            return false;
        };
        endpoint.scheme() == hosted.scheme()
            && endpoint.host_str().map(|h| h.trim_end_matches('.')) == hosted.host_str()
            && endpoint.port() == hosted.port()
            && endpoint.path().trim_end_matches('/') == hosted.path()
    }

    /// Whether a response with this status and headers may be retried.
    ///
    /// Mirrors `BackendSpanExporter._server_allows_retry`: an explicit `x-should-retry: false`
    /// wins over the status classification, as in the OpenAI client.
    fn server_allows_retry(headers: &BTreeMap<String, String>) -> bool {
        headers
            .get("x-should-retry")
            .map(|v| !v.trim().eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    }

    /// Wait before the next attempt. Returns `false` when the export should stop instead: the
    /// deadline has passed, or shutdown was requested while no deadline bounds the wait.
    ///
    /// Mirrors `BackendSpanExporter._sleep_before_retry`.
    fn sleep_before_retry(&self, wait: Duration, deadline: Option<Instant>) -> bool {
        let Some(deadline) = deadline else {
            if self.shutdown.wait(wait) {
                log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: shutdown requested during retry backoff, giving up.");
                return false;
            }
            return true;
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: export deadline reached before retry, giving up.");
            return false;
        }
        // The final drain runs after shutdown is requested, so its deadline bounds the backoff.
        thread::sleep(wait.min(remaining));
        if wait >= remaining || Instant::now() >= deadline {
            log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: export deadline reached during retry backoff, giving up.");
            return false;
        }
        true
    }

    fn send(&self, api_key: &str, data: Vec<Value>, deadline: Option<Instant>) {
        let body = json!({"data": data});
        let mut guard = self.runtime.lock().expect("exporter runtime poisoned");
        if guard.is_none() {
            match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => *guard = Some(rt),
                Err(e) => {
                    log::error!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: failed to build export runtime: {e}");
                    return;
                }
            }
        }
        let rt = guard.as_ref().expect("runtime");
        let redacted = crate::debug::dont_log_model_data() || crate::debug::dont_log_tool_data();
        let mut delay = self.base_delay;
        // `max_retries` bounds the total number of requests, as in Python.
        let mut attempt: u32 = 0;
        loop {
            // A request runs only until the deadline, when one was given.
            let timeout = match deadline {
                None => Duration::from_secs(30),
                Some(deadline) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: export deadline reached, giving up on this batch.");
                        return;
                    }
                    remaining
                }
            };
            attempt += 1;
            let mut req = self
                .http
                .post(&self.endpoint)
                .bearer_auth(api_key)
                .header("OpenAI-Beta", "traces=v1")
                .timeout(timeout)
                .json(&body);
            if let Some(o) = &self.organization {
                req = req.header("OpenAI-Organization", o);
            }
            if let Some(p) = &self.project {
                req = req.header("OpenAI-Project", p);
            }
            let result = rt.block_on(async move {
                let resp = req.send().await?;
                let status = resp.status();
                let headers: BTreeMap<String, String> = resp
                    .headers()
                    .iter()
                    .filter_map(|(k, v)| {
                        v.to_str()
                            .ok()
                            .map(|v| (k.as_str().to_lowercase(), v.into()))
                    })
                    .collect();
                // The body is only read when it will be logged; redacted logging never shows it.
                let text = if redacted {
                    String::new()
                } else {
                    resp.text().await.unwrap_or_default()
                };
                Ok::<_, reqwest::Error>((status, headers, text))
            });
            let mut retry_after = None;
            match result {
                Ok((status, _, _)) if status.as_u16() < 300 => {
                    log::debug!(target: crate::logger::LOG_TARGET, "Exported {} items", data_len(&body));
                    return;
                }
                Ok((status, headers, text)) => {
                    let code = status.as_u16();
                    let allows_retry = Self::server_allows_retry(&headers);
                    if RETRYABLE_CLIENT_STATUS_CODES.contains(&code) && allows_retry {
                        // Only the transient client statuses honour the advertised Retry-After.
                        retry_after = crate::retry::parse_retry_after(&headers)
                            .filter(|secs| secs.is_finite());
                        log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: client error {code}, retrying.");
                    } else if (400..500).contains(&code) {
                        if redacted {
                            log::error!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing client error {code}. Response data is redacted.");
                        } else {
                            log::error!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing client error {code}: {text}");
                        }
                        return;
                    } else if !allows_retry {
                        log::error!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: server forbade retry for {code}.");
                        return;
                    } else {
                        // 5xx or another unexpected code: transient.
                        log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: server error {code}, retrying.");
                    }
                }
                Err(e) => {
                    log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: request failed: {e}")
                }
            }
            if attempt >= self.max_retries {
                log::error!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: max retries reached, giving up on this batch.");
                return;
            }
            let wait = retry_wait(delay, retry_after, self.max_delay);
            if !self.sleep_before_retry(wait, deadline) {
                return;
            }
            delay = (delay * 2).min(self.max_delay);
        }
    }
}

fn data_len(body: &Value) -> usize {
    body["data"].as_array().map(Vec::len).unwrap_or(0)
}

/// Serialized JSON size of `value`.
fn json_size(value: &Value) -> usize {
    value.to_string().len()
}

/// Serialized size of one character inside a JSON string (escapes included).
fn json_char_size(c: char) -> usize {
    match c {
        '"' | '\\' | '\u{8}' | '\u{c}' | '\n' | '\r' | '\t' => 2,
        c if (c as u32) < 0x20 => 6,
        c => c.len_utf8(),
    }
}

/// Truncate `s` so its serialized form, quotes and escapes included, fits in `max_bytes`.
///
/// Returns an empty string when even the suffix does not fit, as Python does.
fn truncate_string_for_limit(s: &str, max_bytes: usize) -> Value {
    let suffix_size = json_size(&Value::String(TRUNCATION_SUFFIX.to_string()));
    if suffix_size > max_bytes {
        return Value::String(String::new());
    }
    let budget = max_bytes - suffix_size;
    let mut used = 0usize;
    let mut cut = 0usize;
    for (index, c) in s.char_indices() {
        let size = json_char_size(c);
        if used + size > budget {
            break;
        }
        used += size;
        cut = index + c.len_utf8();
    }
    Value::String(format!("{}{}", &s[..cut], TRUNCATION_SUFFIX))
}

/// Shrink `value` until its serialized form fits in `max_bytes`.
///
/// Mappings and lists are truncated recursively, largest child first, so a span whose input is a
/// list of messages keeps its structure instead of becoming one truncated string. Child sizes are
/// cached and the running total is updated incrementally, so a long input is not re-serialized
/// once per removal.
fn truncate_value_for_limit(value: &Value, max_bytes: usize) -> Value {
    if json_size(value) <= max_bytes {
        return value.clone();
    }
    match value {
        Value::String(s) => truncate_string_for_limit(s, max_bytes),
        Value::Object(map) => {
            let mut truncated = map.clone();
            // `{` + `}` plus, per entry, the quoted key, `:` and a separating `,`.
            let overhead = |keys: &serde_json::Map<String, Value>| {
                2 + keys
                    .keys()
                    .map(|k| json_size(&Value::String(k.clone())) + 1)
                    .sum::<usize>()
                    + keys.len().saturating_sub(1)
            };
            let mut sizes: Vec<(String, usize)> = truncated
                .iter()
                .map(|(k, v)| (k.clone(), json_size(v)))
                .collect();
            let mut current = overhead(&truncated) + sizes.iter().map(|(_, s)| *s).sum::<usize>();
            while !sizes.is_empty() && current > max_bytes {
                let pos = sizes
                    .iter()
                    .enumerate()
                    .max_by(|(ia, (_, sa)), (ib, (_, sb))| sa.cmp(sb).then(ib.cmp(ia)))
                    .map(|(i, _)| i)
                    .expect("non-empty");
                let (key, child_size) = sizes[pos].clone();
                let child = truncated[&key].clone();
                let budget = max_bytes.saturating_sub(current - child_size);
                let new_child = truncate_value_for_limit(&child, budget);
                let new_size = json_size(&new_child);
                if new_child == child || new_size >= child_size {
                    // Order-preserving removal: the surviving keys keep their insertion order, as Python's dict does.
                    truncated.shift_remove(&key);
                    sizes.remove(pos);
                    current = overhead(&truncated) + sizes.iter().map(|(_, s)| *s).sum::<usize>();
                } else {
                    truncated.insert(key, new_child);
                    sizes[pos].1 = new_size;
                    current = current - child_size + new_size;
                }
            }
            Value::Object(truncated)
        }
        Value::Array(items) => {
            let mut truncated: Vec<Option<Value>> = items.iter().cloned().map(Some).collect();
            let mut sizes: Vec<(usize, usize)> = items
                .iter()
                .enumerate()
                .map(|(i, v)| (i, json_size(v)))
                .collect();
            // `[` + `]` plus a separating `,` between entries.
            let overhead = |count: usize| 2 + count.saturating_sub(1);
            let mut current = overhead(sizes.len()) + sizes.iter().map(|(_, s)| *s).sum::<usize>();
            while !sizes.is_empty() && current > max_bytes {
                let pos = sizes
                    .iter()
                    .enumerate()
                    .max_by(|(ia, (_, sa)), (ib, (_, sb))| sa.cmp(sb).then(ib.cmp(ia)))
                    .map(|(i, _)| i)
                    .expect("non-empty");
                let (index, child_size) = sizes[pos];
                let child = truncated[index].clone().expect("live entry");
                let budget = max_bytes.saturating_sub(current - child_size);
                let new_child = truncate_value_for_limit(&child, budget);
                let new_size = json_size(&new_child);
                if new_child == child || new_size >= child_size {
                    truncated[index] = None;
                    sizes.remove(pos);
                    current = overhead(sizes.len()) + sizes.iter().map(|(_, s)| *s).sum::<usize>();
                } else {
                    truncated[index] = Some(new_child);
                    sizes[pos].1 = new_size;
                    current = current - child_size + new_size;
                }
            }
            Value::Array(truncated.into_iter().flatten().collect())
        }
        other => truncate_string_for_limit(&other.to_string(), max_bytes),
    }
}

fn truncate_value(value: &Value) -> Value {
    truncate_value_for_limit(value, MAX_FIELD_BYTES)
}

/// Drop reasoning from generation span input/output before export.
///
/// The OpenAI traces dashboard does not render reasoning, and replayed thinking blocks are
/// provider-signed data that does not belong in a trace. Mirrors `_omit_generation_reasoning`;
/// the untouched span is still delivered to custom processors.
fn omit_generation_reasoning(value: &Value) -> Value {
    fn omit_message_reasoning(item: &Value) -> Value {
        let Some(map) = item.as_object() else {
            return item.clone();
        };
        if map.get("role").and_then(Value::as_str) != Some("assistant") {
            return item.clone();
        }
        let mut map = map.clone();
        for key in [
            "reasoning",
            "reasoning_content",
            "thinking_blocks",
            "thinking",
        ] {
            map.remove(key);
        }
        if let Some(Value::Array(parts)) = map.get("content") {
            // Legacy thinking replay uses inline Anthropic content blocks.
            let kept: Vec<Value> = parts
                .iter()
                .filter(|p| {
                    !matches!(
                        p.get("type").and_then(Value::as_str),
                        Some("thinking" | "redacted_thinking")
                    )
                })
                .cloned()
                .collect();
            map.insert("content".into(), Value::Array(kept));
        }
        Value::Object(map)
    }

    fn omit_items(items: &[Value]) -> Vec<Value> {
        items
            .iter()
            .filter(|i| i.get("type").and_then(Value::as_str) != Some("reasoning"))
            .map(omit_message_reasoning)
            .collect()
    }

    let Some(items) = value.as_array() else {
        return value.clone();
    };
    Value::Array(
        omit_items(items)
            .into_iter()
            .map(|item| {
                let is_response = item.get("object").and_then(Value::as_str) == Some("response");
                match (is_response, item.get("output").and_then(Value::as_array)) {
                    (true, Some(output)) => {
                        let mut item = item.clone();
                        item["output"] = Value::Array(omit_items(output));
                        item
                    }
                    _ => item,
                }
            })
            .collect(),
    )
}

/// Reduce a generation span's usage to what the OpenAI traces API accepts.
///
/// Mirrors `_sanitize_generation_usage_for_openai_tracing_api`: both token counts must be
/// numbers, they stay top-level, and every other non-null key (including the contents of an
/// existing `details` object) moves under `details`.
fn sanitize_generation_usage(usage: &Value) -> Option<Value> {
    let usage = usage.as_object()?;
    let input = usage.get("input_tokens").filter(|v| v.is_number())?;
    let output = usage.get("output_tokens").filter(|v| v.is_number())?;
    let mut details = serde_json::Map::new();
    if let Some(existing) = usage.get("details").and_then(Value::as_object) {
        details.extend(existing.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    for (key, value) in usage {
        if matches!(key.as_str(), "input_tokens" | "output_tokens" | "details") || value.is_null() {
            continue;
        }
        details.insert(key.clone(), value.clone());
    }
    let mut clean = serde_json::Map::new();
    clean.insert("input_tokens".into(), input.clone());
    clean.insert("output_tokens".into(), output.clone());
    if !details.is_empty() {
        clean.insert("details".into(), Value::Object(details));
    }
    Some(Value::Object(clean))
}

/// The filter [`BackendSpanExporter`] applies to a span payload bound for the OpenAI traces
/// endpoint: large fields are truncated, usage is kept only on generation spans, and a
/// generation span's assistant reasoning is dropped.
///
/// The reasoning stays in the span itself, so the next turn can still replay it; only the copy
/// that leaves the process is filtered. A custom endpoint receives the payload unfiltered, which
/// is why this is applied by the exporter rather than by the span.
pub fn sanitize_for_openai(mut payload: Value) -> Value {
    let Some(span_data) = payload.get_mut("span_data").and_then(Value::as_object_mut) else {
        return payload;
    };
    let is_generation = span_data.get("type").and_then(Value::as_str) == Some("generation");
    // Custom processors can use the offered tool schemas; the hosted ingest payload stays as
    // it was.
    if is_generation {
        span_data.remove("tools");
    }
    for field in ["input", "output"] {
        if let Some(v) = span_data.get(field) {
            let v = if is_generation {
                omit_generation_reasoning(v)
            } else {
                v.clone()
            };
            let t = truncate_value(&v);
            span_data.insert(field.into(), t);
        }
    }
    if !is_generation {
        span_data.remove("usage");
    } else if let Some(usage) = span_data.get("usage").filter(|u| u.is_object()).cloned() {
        // A usage value that is not an object is left as the span recorded it, as in Python.
        match sanitize_generation_usage(&usage) {
            Some(clean) => {
                span_data.insert("usage".into(), clean);
            }
            None => {
                span_data.remove("usage");
            }
        }
    }
    payload
}

impl TracingExporter for BackendSpanExporter {
    fn export(&self, items: Vec<ExportItem>) {
        self.export_with_deadline(items, None);
    }

    fn export_with_deadline(&self, items: Vec<ExportItem>, deadline: Option<Instant>) {
        let mut grouped: BTreeMap<Option<String>, Vec<Value>> = BTreeMap::new();
        for item in items {
            let payload = if self.is_openai_endpoint() {
                sanitize_for_openai(item.payload)
            } else {
                item.payload
            };
            grouped.entry(item.api_key).or_default().push(payload);
        }
        for (key, data) in grouped {
            let Some(api_key) = key.or_else(|| self.resolve_api_key()) else {
                log::warn!(target: crate::logger::LOG_TARGET, "OPENAI_API_KEY is not set, skipping trace export");
                continue;
            };
            for chunk in data.chunks(100) {
                self.send(&api_key, chunk.to_vec(), deadline);
            }
        }
    }

    fn request_shutdown(&self) {
        self.shutdown.request();
    }
}

enum Message {
    Item(ExportItem),
    Kick,
    Flush(mpsc::Sender<()>),
    /// Export what is queued, then stop. The deadline, when set, bounds that final export.
    Shutdown(Option<Instant>, mpsc::Sender<()>),
}

/// Buffers traces and spans and exports them in batches from a background thread.
pub struct BatchTraceProcessor {
    sender: Mutex<Option<mpsc::Sender<Message>>>,
    exporter: Arc<dyn TracingExporter>,
    max_queue_size: usize,
    max_batch_size: usize,
    schedule_delay: Duration,
    export_trigger_size: usize,
    /// Items accepted but not yet handed to the exporter. Bounds the queue at `max_queue_size`,
    /// as Python's bounded `Queue` does: an item arriving at a full queue is dropped.
    pending: Arc<AtomicUsize>,
}

impl fmt::Debug for BatchTraceProcessor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchTraceProcessor")
            .field("exporter", &self.exporter)
            .field("max_queue_size", &self.max_queue_size)
            .finish_non_exhaustive()
    }
}

impl BatchTraceProcessor {
    /// A batch processor with default limits (queue 8192, batch 128, every 5 seconds).
    pub fn new(exporter: Arc<dyn TracingExporter>) -> Self {
        Self::with_options(exporter, 8192, 128, Duration::from_secs(5), 0.7)
    }

    /// A batch processor with custom limits.
    pub fn with_options(
        exporter: Arc<dyn TracingExporter>,
        max_queue_size: usize,
        max_batch_size: usize,
        schedule_delay: Duration,
        export_trigger_ratio: f64,
    ) -> Self {
        BatchTraceProcessor {
            sender: Mutex::new(None),
            exporter,
            max_queue_size,
            max_batch_size: max_batch_size.max(1),
            schedule_delay,
            export_trigger_size: ((max_queue_size as f64 * export_trigger_ratio) as usize).max(1),
            pending: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Queue an item, or drop it with a warning when the queue is full.
    fn enqueue(&self, item: ExportItem) {
        // A compare-exchange loop rather than `fetch_update`, which newer toolchains deprecate
        // in favour of `try_update`, a name the 1.89 MSRV does not have.
        let mut current = self.pending.load(Ordering::SeqCst);
        let accepted = loop {
            if current >= self.max_queue_size {
                break false;
            }
            match self.pending.compare_exchange_weak(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break true,
                Err(observed) => current = observed,
            }
        };
        if !accepted {
            log::warn!(target: crate::logger::LOG_TARGET, "Queue is full, dropping trace item.");
            return;
        }
        self.send(Message::Item(item));
    }

    fn send(&self, msg: Message) -> bool {
        let mut guard = self.sender.lock().expect("processor poisoned");
        if guard.is_none() {
            let (tx, rx) = mpsc::channel::<Message>();
            let exporter = self.exporter.clone();
            let max_batch = self.max_batch_size;
            let delay = self.schedule_delay;
            let trigger = self.export_trigger_size;
            let pending = self.pending.clone();
            let spawned = thread::Builder::new()
                .name("agents-trace-exporter".into())
                .spawn(move || worker(rx, exporter, pending, max_batch, delay, trigger));
            if spawned.is_err() {
                log::error!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: failed to spawn exporter thread");
                return false;
            }
            *guard = Some(tx);
        }
        guard
            .as_ref()
            .map(|tx| tx.send(msg).is_ok())
            .unwrap_or(false)
    }

    /// Send a control message and wait for the worker to acknowledge it. Returns `false` only when
    /// `timeout` elapsed first. With no worker running there is nothing to wait for.
    fn wait(
        &self,
        make: impl FnOnce(mpsc::Sender<()>) -> Message,
        timeout: Option<Duration>,
    ) -> bool {
        if self.sender.lock().expect("processor poisoned").is_none() {
            return true;
        }
        let (ack_tx, ack_rx) = mpsc::channel();
        if !self.send(make(ack_tx)) {
            return true;
        }
        match timeout {
            None => {
                let _ = ack_rx.recv();
                true
            }
            Some(timeout) => {
                !matches!(ack_rx.recv_timeout(timeout), Err(RecvTimeoutError::Timeout))
            }
        }
    }

    fn shutdown_with_limit(&self, timeout: Option<Duration>) {
        if timeout.is_some() {
            // Stop any retry backoff that has no deadline, so the final export can finish in time.
            self.exporter.request_shutdown();
        }
        let deadline = timeout.map(|t| Instant::now() + t);
        if !self.wait(|ack| Message::Shutdown(deadline, ack), timeout) {
            log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: shutdown timeout reached; dropping queued traces.");
        }
        *self.sender.lock().expect("processor poisoned") = None;
    }
}

/// Hand the queued items to the exporter in batches of at most `max_batch`.
///
/// A panicking exporter drops only its own batch: the worker keeps running, so later spans are
/// still exported. Mirrors `BatchTraceProcessor._export_batches`. Once `deadline` has passed the
/// remaining items are dropped instead of exported.
fn export_queued(
    queue: &mut Vec<ExportItem>,
    exporter: &Arc<dyn TracingExporter>,
    pending: &AtomicUsize,
    max_batch: usize,
    deadline: Option<Instant>,
) {
    while !queue.is_empty() {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            log::warn!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing: export deadline reached; dropping queued traces.");
            pending.fetch_sub(queue.len(), Ordering::SeqCst);
            queue.clear();
            return;
        }
        let n = queue.len().min(max_batch);
        let batch: Vec<ExportItem> = queue.drain(..n).collect();
        pending.fetch_sub(batch.len(), Ordering::SeqCst);
        let count = batch.len();
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
            exporter.export_with_deadline(batch, deadline)
        }));
        if outcome.is_err() {
            log::error!(target: crate::logger::LOG_TARGET, "[non-fatal] Tracing exporter failed; dropping batch of {count} items");
        }
    }
}

fn worker(
    rx: mpsc::Receiver<Message>,
    exporter: Arc<dyn TracingExporter>,
    pending: Arc<AtomicUsize>,
    max_batch: usize,
    delay: Duration,
    trigger: usize,
) {
    let mut queue: Vec<ExportItem> = Vec::new();
    let mut next_export = Instant::now() + delay;
    loop {
        let timeout = next_export.saturating_duration_since(Instant::now());
        match rx.recv_timeout(timeout) {
            Ok(Message::Item(item)) => {
                queue.push(item);
                if queue.len() >= trigger {
                    export_queued(&mut queue, &exporter, &pending, max_batch, None);
                    next_export = Instant::now() + delay;
                }
            }
            Ok(Message::Kick) => {
                export_queued(&mut queue, &exporter, &pending, max_batch, None);
                next_export = Instant::now() + delay;
            }
            Ok(Message::Flush(ack)) => {
                export_queued(&mut queue, &exporter, &pending, max_batch, None);
                let _ = ack.send(());
            }
            Ok(Message::Shutdown(deadline, ack)) => {
                export_queued(&mut queue, &exporter, &pending, max_batch, deadline);
                let _ = ack.send(());
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                export_queued(&mut queue, &exporter, &pending, max_batch, None);
                next_export = Instant::now() + delay;
            }
            Err(RecvTimeoutError::Disconnected) => {
                export_queued(&mut queue, &exporter, &pending, max_batch, None);
                return;
            }
        }
    }
}

impl TracingProcessor for BatchTraceProcessor {
    fn on_trace_start(&self, trace: &Trace) {
        if let Some(payload) = trace.export() {
            self.enqueue(ExportItem {
                payload,
                api_key: trace.tracing_api_key().map(str::to_string),
                object: Some(ExportedObject::Trace(trace.clone())),
            });
        }
    }

    fn on_trace_end(&self, _trace: &Trace) {
        self.send(Message::Kick);
    }

    fn on_span_start(&self, _span: &Span) {}

    fn on_span_end(&self, span: &Span) {
        if let Some(payload) = span.export() {
            self.enqueue(ExportItem {
                payload,
                api_key: span.tracing_api_key().map(str::to_string),
                object: Some(ExportedObject::Span(span.clone())),
            });
        }
    }

    fn shutdown(&self) {
        self.shutdown_with_limit(None);
    }

    fn shutdown_with_timeout(&self, timeout: Duration) {
        self.shutdown_with_limit(Some(timeout));
    }

    fn force_flush(&self) {
        self.wait(Message::Flush, Some(Duration::from_secs(60)));
    }
}

/// A processor that records exported payloads in memory (useful for tests).
#[derive(Debug, Default)]
pub struct InMemoryTraceProcessor {
    items: Mutex<Vec<Value>>,
}

impl InMemoryTraceProcessor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Exported traces and spans, in order of arrival.
    pub fn items(&self) -> Vec<Value> {
        self.items.lock().expect("poisoned").clone()
    }

    /// Clear recorded items.
    pub fn clear(&self) {
        self.items.lock().expect("poisoned").clear();
    }
}

impl TracingProcessor for InMemoryTraceProcessor {
    fn on_trace_start(&self, trace: &Trace) {
        if let Some(p) = trace.export() {
            self.items.lock().expect("poisoned").push(p);
        }
    }
    fn on_trace_end(&self, _trace: &Trace) {}
    fn on_span_start(&self, _span: &Span) {}
    fn on_span_end(&self, span: &Span) {
        if let Some(p) = span.export() {
            self.items.lock().expect("poisoned").push(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosted_export_drops_offered_generation_tools() {
        let tools = json!([{"type": "function", "function": {"name": "lookup"}}]);
        let payload = json!({"span_data": {"type": "generation", "tools": tools}});
        assert!(
            sanitize_for_openai(payload)
                .pointer("/span_data/tools")
                .is_none()
        );
        // Other span types are not generations, so a `tools` key there is the caller's data.
        let custom = json!({"span_data": {"type": "custom", "data": {"tools": tools}}});
        assert_eq!(sanitize_for_openai(custom.clone()), custom);
    }

    #[test]
    fn hosted_endpoint_is_recognised_by_url_parts() {
        let hosted = |endpoint: &str| {
            BackendSpanExporter::new()
                .with_endpoint(endpoint)
                .is_openai_endpoint()
        };
        assert!(hosted("https://api.openai.com/v1/traces/ingest"));
        assert!(hosted("https://api.openai.com/v1/traces/ingest/"));
        assert!(hosted("https://api.openai.com.:443/v1/traces/ingest"));
        assert!(hosted("https://API.OPENAI.COM/v1/traces/ingest"));
        assert!(!hosted("http://api.openai.com/v1/traces/ingest"));
        assert!(!hosted("https://api.openai.com:8443/v1/traces/ingest"));
        assert!(!hosted("https://api.openai.com/v1/traces"));
        assert!(!hosted("https://proxy.example/v1/traces/ingest"));
    }

    #[test]
    fn sanitizes_usage_and_truncates() {
        let p = json!({"span_data": {"type": "function", "usage": {"a": 1}, "input": "x".repeat(200_000)}});
        let s = sanitize_for_openai(p);
        assert!(s["span_data"].get("usage").is_none());
        let input = s["span_data"]["input"].as_str().unwrap();
        assert!(input.len() <= MAX_FIELD_BYTES && input.ends_with(TRUNCATION_SUFFIX));
        let g = json!({"span_data": {"type": "generation", "usage": {"input_tokens": 1, "output_tokens": 2}}});
        assert!(sanitize_for_openai(g)["span_data"]["usage"].is_object());
    }

    #[test]
    fn truncates_structures_recursively() {
        let big = "x".repeat(MAX_FIELD_BYTES);
        let payload = json!({"span_data": {"type": "generation", "input": [
            {"role": "user", "content": big.clone()},
            {"role": "user", "content": "short"},
        ]}});
        let input = sanitize_for_openai(payload)["span_data"]["input"].clone();
        assert!(input.is_array(), "the list structure is kept: {input}");
        assert!(input.to_string().len() <= MAX_FIELD_BYTES);
        let first = &input[0];
        assert_eq!(first["role"], "user");
        assert!(
            first["content"]
                .as_str()
                .unwrap()
                .ends_with(TRUNCATION_SUFFIX),
            "{first}"
        );
    }

    #[test]
    fn omits_reasoning_from_generation_spans() {
        let payload = json!({"span_data": {"type": "generation", "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "secret"}]},
            {"role": "assistant", "content": "hi", "reasoning_content": "secret",
             "thinking_blocks": [{"signature": "s"}]},
            {"object": "response", "output": [
                {"type": "reasoning", "summary": []},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "secret"},
                    {"type": "text", "text": "kept"},
                ]},
            ]},
        ], "usage": {"input_tokens": 1, "output_tokens": 1}}});
        let out = sanitize_for_openai(payload)["span_data"]["output"].clone();
        assert_eq!(out.as_array().unwrap().len(), 2, "{out}");
        assert_eq!(out[0]["content"], "hi");
        assert!(out[0].get("reasoning_content").is_none());
        assert!(out[0].get("thinking_blocks").is_none());
        let nested = &out[1]["output"];
        assert_eq!(nested.as_array().unwrap().len(), 1, "{nested}");
        assert_eq!(
            nested[0]["content"],
            json!([{"type": "text", "text": "kept"}])
        );
        // Non-generation spans are untouched.
        let other = json!({"span_data": {"type": "function",
            "output": [{"type": "reasoning", "summary": []}]}});
        assert_eq!(
            sanitize_for_openai(other)["span_data"]["output"],
            json!([{"type": "reasoning", "summary": []}])
        );
    }

    #[test]
    fn truncation_keeps_nested_structure_within_the_limit() {
        let big = "y".repeat(MAX_FIELD_BYTES * 2);
        let value = json!({"keep": "small", "big": {"inner": big}});
        let out = truncate_value(&value);
        assert!(
            out.to_string().len() <= MAX_FIELD_BYTES,
            "{}",
            out.to_string().len()
        );
        assert_eq!(out["keep"], "small");
        assert!(
            out["big"]["inner"]
                .as_str()
                .unwrap()
                .ends_with(TRUNCATION_SUFFIX),
            "{out}"
        );
    }

    #[derive(Debug, Default)]
    struct Collect(Mutex<Vec<ExportItem>>);
    impl TracingExporter for Collect {
        fn export(&self, items: Vec<ExportItem>) {
            self.0.lock().unwrap().extend(items);
        }
    }

    #[test]
    fn batch_processor_flushes_on_demand() {
        let exporter = Arc::new(Collect::default());
        let p = BatchTraceProcessor::with_options(
            exporter.clone(),
            100,
            10,
            Duration::from_secs(3600),
            0.9,
        );
        let t = Trace::new("w".into(), None, None, None, None, false);
        p.on_trace_start(&t);
        p.force_flush();
        assert_eq!(exporter.0.lock().unwrap().len(), 1);
        p.shutdown();
    }
}

#[cfg(test)]
mod backoff_and_truncation_tests {
    use super::*;
    use std::collections::BTreeMap;

    fn headers(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn retry_after_seconds_raise_the_wait_but_stay_within_the_cap() {
        let base = Duration::from_millis(100);
        let cap = Duration::from_secs(5);
        let honoured = retry_wait(base, Some(3.0), cap);
        assert!((honoured.as_secs_f64() - 3.0).abs() < 1e-9, "{honoured:?}");
        let capped = retry_wait(base, Some(600.0), cap);
        assert!((capped.as_secs_f64() - 5.0).abs() < 1e-9, "{capped:?}");
    }

    #[test]
    fn without_retry_after_the_wait_is_the_backoff_plus_up_to_ten_percent() {
        let base = Duration::from_millis(100);
        for _ in 0..50 {
            let wait = retry_wait(base, None, Duration::from_secs(5)).as_secs_f64();
            assert!((0.1..=0.11 + 1e-9).contains(&wait), "{wait}");
        }
    }

    #[test]
    fn retry_after_headers_parse_milliseconds_seconds_and_reject_bad_values() {
        assert_eq!(
            crate::retry::parse_retry_after(&headers(&[("retry-after", "3")])),
            Some(3.0)
        );
        assert_eq!(
            crate::retry::parse_retry_after(&headers(&[("retry-after-ms", "1500")])),
            Some(1.5)
        );
        assert_eq!(
            crate::retry::parse_retry_after(&headers(&[("retry-after", "soon")])),
            None
        );
        assert_eq!(
            crate::retry::parse_retry_after(&headers(&[("retry-after", "-1")])),
            None
        );
    }

    #[test]
    fn string_truncation_returns_the_suffix_when_the_limit_equals_it() {
        let suffix_size = json_size(&Value::String(TRUNCATION_SUFFIX.to_string()));
        assert_eq!(
            truncate_string_for_limit(&"x".repeat(100), suffix_size),
            Value::String(TRUNCATION_SUFFIX.to_string())
        );
    }

    #[test]
    fn string_truncation_returns_empty_when_the_suffix_does_not_fit() {
        let suffix_size = json_size(&Value::String(TRUNCATION_SUFFIX.to_string()));
        assert_eq!(
            truncate_string_for_limit(&"x".repeat(100), suffix_size - 1),
            Value::String(String::new())
        );
    }

    #[test]
    fn string_truncation_counts_escapes_against_the_limit() {
        let value = format!("{}tail", "\\\"".repeat(40_000));
        let out = truncate_value_for_limit(&Value::String(value), MAX_FIELD_BYTES);
        assert!(json_size(&out) <= MAX_FIELD_BYTES, "{}", json_size(&out));
        assert!(out.as_str().unwrap().ends_with(TRUNCATION_SUFFIX));
    }

    #[test]
    fn a_value_within_the_limit_is_returned_unchanged() {
        let value = Value::String("hello".into());
        let limit = json_size(&value);
        assert_eq!(truncate_value_for_limit(&value, limit), value);
    }

    #[test]
    fn an_object_under_a_zero_budget_is_reduced_to_an_empty_object() {
        let value = json!({"preview": "some text"});
        assert_eq!(truncate_value_for_limit(&value, 0), json!({}));
    }
}
