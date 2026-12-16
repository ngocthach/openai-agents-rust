//! Token usage tracking. Mirrors `agents.usage`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Details about the input tokens of a request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTokensDetails {
    /// Tokens served from the prompt cache.
    #[serde(default)]
    pub cached_tokens: u64,
    /// Tokens written to the prompt cache.
    #[serde(default)]
    pub cache_write_tokens: u64,
}

impl InputTokensDetails {
    /// The details as Python serializes them: the `openai` package's model (from 3.48) also
    /// declares the cache-write breakdown, so the key is always present, and null without one.
    pub(crate) fn to_python_json(&self) -> Value {
        serde_json::json!({
            "cached_tokens": self.cached_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cache_write_tokens_details": null,
        })
    }
}

/// Details about the output tokens of a request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputTokensDetails {
    /// Tokens spent on reasoning.
    #[serde(default)]
    pub reasoning_tokens: u64,
}

/// Usage of a single model request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    #[serde(default)]
    pub input_tokens_details: InputTokensDetails,
    #[serde(default)]
    pub output_tokens_details: OutputTokensDetails,
}

/// Aggregated usage across a run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Number of model requests.
    #[serde(default)]
    pub requests: u64,
    /// Total input tokens.
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub input_tokens_details: InputTokensDetails,
    /// Total output tokens.
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub output_tokens_details: OutputTokensDetails,
    /// Total tokens (input + output).
    #[serde(default)]
    pub total_tokens: u64,
    /// Per-request breakdown.
    #[serde(default)]
    pub request_usage_entries: Vec<RequestUsage>,
}

impl From<&Usage> for RequestUsage {
    fn from(usage: &Usage) -> Self {
        RequestUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            total_tokens: usage.total_tokens,
            input_tokens_details: usage.input_tokens_details.clone(),
            output_tokens_details: usage.output_tokens_details.clone(),
        }
    }
}

impl Usage {
    /// Usage for a single request with the given token counts.
    pub fn single(input_tokens: u64, output_tokens: u64) -> Self {
        Usage {
            requests: 1,
            input_tokens,
            output_tokens,
            total_tokens: input_tokens + output_tokens,
            ..Default::default()
        }
    }

    /// Add another usage into this one, preserving per-request entries.
    pub fn add(&mut self, other: &Usage) {
        self.requests += other.requests;
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.total_tokens += other.total_tokens;
        self.input_tokens_details.cached_tokens += other.input_tokens_details.cached_tokens;
        self.input_tokens_details.cache_write_tokens +=
            other.input_tokens_details.cache_write_tokens;
        self.output_tokens_details.reasoning_tokens += other.output_tokens_details.reasoning_tokens;

        if !other.request_usage_entries.is_empty() {
            self.request_usage_entries
                .extend(other.request_usage_entries.iter().cloned());
        } else if other.requests == 1
            && (other.input_tokens > 0 || other.output_tokens > 0 || other.total_tokens > 0)
        {
            self.request_usage_entries.push(RequestUsage {
                input_tokens: other.input_tokens,
                output_tokens: other.output_tokens,
                total_tokens: other.total_tokens,
                input_tokens_details: other.input_tokens_details.clone(),
                output_tokens_details: other.output_tokens_details.clone(),
            });
        }
    }

    /// Account for model-call attempts that failed before this usage was produced.
    ///
    /// Each failed attempt still consumed a request, so it is counted and gets a zero-token
    /// [`RequestUsage`] entry ahead of the successful one. Mirrors `apply_retry_attempt_usage`.
    pub fn apply_retry_attempt_usage(&mut self, failed_attempts: u64) {
        self.apply_retry_attempt_usage_with(failed_attempts, &BTreeMap::new());
    }

    /// [`apply_retry_attempt_usage`](Self::apply_retry_attempt_usage) where some failed
    /// attempts reported their own usage (a `response.failed` or `response.incomplete`
    /// response carries the tokens it consumed), keyed by 1-based attempt number. Those attempts
    /// are counted with their tokens instead of a zero entry.
    pub fn apply_retry_attempt_usage_with(
        &mut self,
        failed_attempts: u64,
        reported: &BTreeMap<u64, Usage>,
    ) {
        if failed_attempts == 0 {
            return;
        }
        let mut successful = std::mem::take(&mut self.request_usage_entries);
        if successful.is_empty() {
            successful.push(RequestUsage::from(&*self));
        }
        self.requests = self.requests.max(1);
        for attempt in 1..=failed_attempts {
            match reported.get(&attempt) {
                None => {
                    self.requests += 1;
                    self.request_usage_entries.push(RequestUsage::default());
                }
                Some(usage) => {
                    let before = self.request_usage_entries.len();
                    self.add(usage);
                    if self.request_usage_entries.len() == before {
                        self.request_usage_entries.push(RequestUsage::from(usage));
                    }
                }
            }
        }
        self.request_usage_entries.extend(successful);
    }

    /// Build a single-request usage from a Responses API `usage` object.
    pub fn from_responses_usage(value: &Value) -> Usage {
        let get = |k: &str| value.get(k).and_then(Value::as_u64).unwrap_or(0);
        let input_tokens = get("input_tokens");
        let output_tokens = get("output_tokens");
        let total_tokens = {
            let t = get("total_tokens");
            if t == 0 {
                input_tokens + output_tokens
            } else {
                t
            }
        };
        let cached = value
            .pointer("/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_write = value
            .pointer("/input_tokens_details/cache_write_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let reasoning = value
            .pointer("/output_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Usage {
            requests: 1,
            input_tokens,
            output_tokens,
            total_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: cached,
                cache_write_tokens: cache_write,
            },
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: reasoning,
            },
            request_usage_entries: Vec::new(),
        }
    }

    /// Build a single-request usage from a Chat Completions `usage` object.
    pub fn from_chat_usage(value: &Value) -> Usage {
        let get = |k: &str| value.get(k).and_then(Value::as_u64).unwrap_or(0);
        let input_tokens = get("prompt_tokens");
        let output_tokens = get("completion_tokens");
        let total_tokens = {
            let t = get("total_tokens");
            if t == 0 {
                input_tokens + output_tokens
            } else {
                t
            }
        };
        let cached = value
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let reasoning = value
            .pointer("/completion_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Usage {
            requests: 1,
            input_tokens,
            output_tokens,
            total_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: cached,
                cache_write_tokens: 0,
            },
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: reasoning,
            },
            request_usage_entries: Vec::new(),
        }
    }

    /// Usage in the shape tracing span data carries. Mirrors `model_usage_to_span_usage`: a flat
    /// object with the request count, the token totals and both detail objects.
    ///
    /// The OpenAI traces exporter folds everything except the input/output token counts under a
    /// `details` key on the wire (see `tracing::processors::sanitize_for_openai`); the span keeps
    /// the full shape for custom processors.
    pub fn to_span_usage(&self) -> Value {
        serde_json::json!({
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "input_tokens_details": self.input_tokens_details.to_python_json(),
            "output_tokens_details": {
                "reasoning_tokens": self.output_tokens_details.reasoning_tokens,
            },
        })
    }
}

/// The aggregate counters of `usage`, without the per-request breakdown.
fn totals(usage: &Usage) -> Usage {
    Usage {
        request_usage_entries: Vec::new(),
        ..usage.clone()
    }
}

/// `end - start` for every aggregate counter, never below zero. Port of `_usage_delta`.
pub(crate) fn usage_delta(start: &Usage, end: &Usage) -> Usage {
    let d = |end: u64, start: u64| end.saturating_sub(start);
    Usage {
        requests: d(end.requests, start.requests),
        input_tokens: d(end.input_tokens, start.input_tokens),
        output_tokens: d(end.output_tokens, start.output_tokens),
        total_tokens: d(end.total_tokens, start.total_tokens),
        input_tokens_details: InputTokensDetails {
            cached_tokens: d(
                end.input_tokens_details.cached_tokens,
                start.input_tokens_details.cached_tokens,
            ),
            cache_write_tokens: d(
                end.input_tokens_details.cache_write_tokens,
                start.input_tokens_details.cache_write_tokens,
            ),
        },
        output_tokens_details: OutputTokensDetails {
            reasoning_tokens: d(
                end.output_tokens_details.reasoning_tokens,
                start.output_tokens_details.reasoning_tokens,
            ),
        },
        request_usage_entries: Vec::new(),
    }
}

/// Usage added under one run that measures task and turn spans, keyed by usage accumulator.
type SpanUsageScope = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<usize, Usage>>>;

/// The span usage scopes of the current run and the runs enclosing it, outermost first.
pub(crate) type SpanUsageScopes = std::sync::Arc<Vec<SpanUsageScope>>;

tokio::task_local! {
    static SPAN_USAGE_SCOPES: SpanUsageScopes;
}

/// The span usage scopes of the current task, to carry into a spawned task.
pub(crate) fn span_usage_scopes() -> Option<SpanUsageScopes> {
    SPAN_USAGE_SCOPES.try_with(Clone::clone).ok()
}

/// Run `fut` with `scopes` (captured by [`span_usage_scopes`]) as its span usage scopes.
pub(crate) async fn with_span_usage_scopes<F: std::future::Future>(
    scopes: Option<SpanUsageScopes>,
    fut: F,
) -> F::Output {
    match scopes {
        Some(scopes) => SPAN_USAGE_SCOPES.scope(scopes, fut).await,
        None => fut.await,
    }
}

/// The current scopes plus a new one for a run, so the usage that run and its descendants add
/// can be told apart from what parallel sibling runs add. Run the run's work under them with
/// [`with_span_usage_scopes`]. Port of `track_span_usage`.
pub(crate) fn nested_span_usage_scopes() -> SpanUsageScopes {
    let mut scopes: Vec<SpanUsageScope> = span_usage_scopes()
        .map(|scopes| scopes.as_ref().clone())
        .unwrap_or_default();
    scopes.push(SpanUsageScope::default());
    std::sync::Arc::new(scopes)
}

/// Record usage added to the accumulator `key` in every enclosing scope that measures it. Port
/// of the scope bookkeeping in `Usage.add`.
pub(crate) fn record_span_usage(key: usize, added: &Usage) {
    let Some(scopes) = span_usage_scopes() else {
        return;
    };
    for scope in scopes.iter() {
        if let Some(total) = scope.lock().expect("span usage scope").get_mut(&key) {
            total.add(&totals(added));
            total.request_usage_entries.clear();
        }
    }
}

/// The usage a task or turn span reports: what the accumulator gained since the span started,
/// less what attributable parallel sibling runs added meanwhile. Additions with no known owner
/// keep their timing. Port of `start_span_usage`.
pub(crate) struct SpanUsage {
    start: Usage,
    /// The outermost and the current scope, with how far they differed at the start.
    tracked: Option<(SpanUsageScope, SpanUsageScope, Usage)>,
    key: usize,
}

impl SpanUsage {
    /// Start measuring the accumulator `key`, whose current value is `usage`, under the current
    /// task's scopes.
    pub(crate) fn start(key: usize, usage: &Usage) -> Self {
        Self::start_in(span_usage_scopes(), key, usage)
    }

    /// Like [`start`](Self::start), under `scopes`: a run measures its task span under the
    /// scopes its work is about to run in.
    pub(crate) fn start_in(scopes: Option<SpanUsageScopes>, key: usize, usage: &Usage) -> Self {
        let tracked = scopes.filter(|scopes| scopes.len() >= 2).map(|scopes| {
            let root = scopes[0].clone();
            let local = scopes[scopes.len() - 1].clone();
            root.lock()
                .expect("span usage scope")
                .entry(key)
                .or_default();
            local
                .lock()
                .expect("span usage scope")
                .entry(key)
                .or_default();
            let outside = Self::outside(&root, &local, key);
            (root, local, outside)
        });
        SpanUsage {
            start: totals(usage),
            tracked,
            key,
        }
    }

    /// What the outermost run saw added that this run did not add itself.
    fn outside(root: &SpanUsageScope, local: &SpanUsageScope, key: usize) -> Usage {
        let root = root.lock().expect("span usage scope")[&key].clone();
        let local = local.lock().expect("span usage scope")[&key].clone();
        usage_delta(&local, &root)
    }

    /// The usage to report when the accumulator's value has become `end`.
    pub(crate) fn delta(&self, end: &Usage) -> Usage {
        let shared = usage_delta(&self.start, end);
        match &self.tracked {
            None => shared,
            Some((root, local, outside_start)) => {
                let outside = usage_delta(outside_start, &Self::outside(root, local, self.key));
                usage_delta(&outside, &shared)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_preserves_request_entries() {
        let mut total = Usage::default();
        total.add(&Usage::single(100, 10));
        total.add(&Usage::single(50, 5));
        assert_eq!(total.requests, 2);
        assert_eq!(total.input_tokens, 150);
        assert_eq!(total.total_tokens, 165);
        assert_eq!(total.request_usage_entries.len(), 2);
        assert_eq!(total.request_usage_entries[1].input_tokens, 50);
    }

    #[test]
    fn parses_responses_usage() {
        let v = serde_json::json!({
            "input_tokens": 12, "output_tokens": 3, "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 4},
            "output_tokens_details": {"reasoning_tokens": 2}
        });
        let u = Usage::from_responses_usage(&v);
        assert_eq!(u.requests, 1);
        assert_eq!(u.input_tokens_details.cached_tokens, 4);
        assert_eq!(u.output_tokens_details.reasoning_tokens, 2);
    }
}
