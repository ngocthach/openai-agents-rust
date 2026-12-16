//! Error types raised by the SDK. Mirrors `agents.exceptions` in the Python SDK.

use crate::guardrail::{InputGuardrailResult, OutputGuardrailResult};
use crate::items::{InputItem, ModelResponse, RunItem};
use crate::tool_guardrails::{
    ToolGuardrailFunctionOutput, ToolInputGuardrailResult, ToolOutputGuardrailResult,
};
use crate::usage::Usage;

/// Convenience alias used throughout the crate.
pub type Result<T> = std::result::Result<T, AgentsError>;

/// The message of an output validation error raised without its payload.
pub const REDACTED_INVALID_JSON_MESSAGE: &str = "Invalid JSON when parsing model output";

/// The message of an error that replaced a failure whose details are redacted.
pub const DATA_REDACTED_ERROR_MESSAGE: &str = "Error details are redacted.";

/// The message of the error raised when a run state that requires
/// `RunConfig::run_handoff_input_guardrails` is resumed without it. Only the application can
/// correct this, so it reaches the caller through every agent tool instead of becoming a tool
/// output, and the same state can be retried with the option.
pub const HANDOFF_GUARDRAIL_CONFIG_ERROR_MESSAGE: &str = "This RunState requires RunConfig::run_handoff_input_guardrails. Pass the original \
     configuration and retry.";

/// Snapshot of the run captured when the runner raises an error.
#[derive(Debug, Clone, Default)]
pub struct RunErrorDetails {
    /// The original input of the run.
    pub input: Vec<InputItem>,
    /// Items generated before the failure.
    pub new_items: Vec<RunItem>,
    /// Raw model responses received before the failure.
    pub raw_responses: Vec<ModelResponse>,
    /// Name of the agent that was active when the run failed.
    pub last_agent: String,
    /// Usage accumulated before the failure.
    pub usage: Usage,
    /// Input guardrail results completed before the failure.
    pub input_guardrail_results: Vec<InputGuardrailResult>,
    /// Output guardrail results completed before the failure.
    pub output_guardrail_results: Vec<OutputGuardrailResult>,
    /// Tool input guardrail results completed before the failure.
    pub tool_input_guardrail_results: Vec<ToolInputGuardrailResult>,
    /// Tool output guardrail results completed before the failure.
    pub tool_output_guardrail_results: Vec<ToolOutputGuardrailResult>,
}

impl RunErrorDetails {
    /// The multi-line summary Python's `pretty_print_run_error_details` builds for `str(details)`.
    /// Terminal control characters, as in an agent name, are escaped so printing the summary
    /// cannot drive the terminal.
    pub fn pretty_print(&self) -> String {
        crate::result::escape_terminal_controls(&format!(
            "RunErrorDetails:\n- Last agent: Agent(name=\"{}\", ...)\n- {} new item(s)\n- {} raw response(s)\n- {} input guardrail result(s)\n- {} output guardrail result(s)\n- {} tool input guardrail result(s)\n- {} tool output guardrail result(s)\n(See `RunErrorDetails` for more details)",
            self.last_agent,
            self.new_items.len(),
            self.raw_responses.len(),
            self.input_guardrail_results.len(),
            self.output_guardrail_results.len(),
            self.tool_input_guardrail_results.len(),
            self.tool_output_guardrail_results.len(),
        ))
    }
}

impl std::fmt::Display for RunErrorDetails {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.pretty_print())
    }
}

/// All errors raised by the SDK.
#[derive(Debug, thiserror::Error)]
pub enum AgentsError {
    /// The run exceeded `max_turns`.
    #[error("{message}")]
    MaxTurnsExceeded {
        message: String,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// The model produced malformed or unexpected output (bad JSON, unknown tool, ...).
    #[error("{message}")]
    ModelBehaviorError {
        message: String,
        run_data: Option<Box<RunErrorDetails>>,
        /// Usage the provider reported on the failed or incomplete response behind this error,
        /// so the run still counts the tokens it consumed.
        terminal_usage: Option<Box<Usage>>,
    },

    /// The model refused to answer while a structured output type was requested.
    #[error("Model refused to produce the requested output: {refusal}")]
    ModelRefusalError {
        refusal: String,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// A model call attempt exceeded `ModelSettings::timeout`.
    #[error("Model call timed out after {timeout_seconds} seconds.")]
    ModelTimeoutError {
        timeout_seconds: f64,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// The SDK was used incorrectly (invalid configuration, misuse of the API, ...).
    #[error("{message}")]
    UserError {
        message: String,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// A function tool exceeded its timeout and was configured to raise.
    #[error("Tool '{tool_name}' timed out after {timeout_seconds} seconds.")]
    ToolTimeoutError {
        tool_name: String,
        timeout_seconds: f64,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// An MCP tool call was cancelled inside the client before it produced a result (Python's
    /// `MCPToolCancellationError`). The function-tool failure pipeline reports it to the model
    /// like any other tool failure; it is never routed to the run's `tool_error_formatter`.
    #[error("{message}")]
    MCPToolCancellationError {
        message: String,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// An input guardrail tripwire was triggered.
    #[error("Guardrail {} triggered tripwire", guardrail_result.guardrail_name)]
    InputGuardrailTripwireTriggered {
        guardrail_result: Box<InputGuardrailResult>,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// An output guardrail tripwire was triggered.
    #[error("Guardrail {} triggered tripwire", guardrail_result.guardrail_name)]
    OutputGuardrailTripwireTriggered {
        guardrail_result: Box<OutputGuardrailResult>,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// A tool input guardrail tripwire was triggered.
    #[error("Tool input guardrail {guardrail_name} triggered tripwire")]
    ToolInputGuardrailTripwireTriggered {
        guardrail_name: String,
        output: Box<ToolGuardrailFunctionOutput>,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// A tool output guardrail tripwire was triggered.
    #[error("Tool output guardrail {guardrail_name} triggered tripwire")]
    ToolOutputGuardrailTripwireTriggered {
        guardrail_name: String,
        output: Box<ToolGuardrailFunctionOutput>,
        run_data: Option<Box<RunErrorDetails>>,
    },

    /// The OpenAI (or compatible) API returned a non-success status.
    #[error("API error (status {status}): {message}")]
    ApiError {
        status: u16,
        message: String,
        body: Option<Box<serde_json::Value>>,
        request_id: Option<String>,
        /// Selected response headers (lowercase names), e.g. `retry-after`, `retry-after-ms`
        /// and `x-should-retry`.
        headers: Option<std::collections::BTreeMap<String, String>>,
    },

    /// Transport-level HTTP failure.
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    /// JSON (de)serialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// An I/O failure (sessions, MCP processes, ...).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A sandbox session, client, manifest entry or mount failed.
    ///
    /// `code` is the stable machine-readable code of the failure (one of
    /// `sandbox::ErrorCode::as_str` when the `sandbox` feature is on), so callers can branch on
    /// the cause without parsing the message.
    #[error("[{code}] {message}")]
    Sandbox {
        /// Stable machine-readable error code, for example `exec_timeout`.
        code: String,
        /// Human-readable description of the failure.
        message: String,
    },

    /// A failure in a user-provided tool, hook, guardrail or callback.
    #[error("{0}")]
    Other(String),
}

impl AgentsError {
    /// Create a [`AgentsError::UserError`].
    pub fn user(message: impl Into<String>) -> Self {
        AgentsError::UserError {
            message: message.into(),
            run_data: None,
        }
    }

    /// Create a [`AgentsError::ModelBehaviorError`].
    pub fn model_behavior(message: impl Into<String>) -> Self {
        AgentsError::ModelBehaviorError {
            message: message.into(),
            run_data: None,
            terminal_usage: None,
        }
    }

    /// Record the usage the provider reported on the response this error ended.
    pub(crate) fn with_terminal_usage(mut self, usage: Usage) -> Self {
        if let AgentsError::ModelBehaviorError { terminal_usage, .. } = &mut self {
            *terminal_usage = Some(Box::new(usage));
        }
        self
    }

    /// The usage reported on the failed or incomplete response behind this error, if any.
    pub fn terminal_usage(&self) -> Option<&Usage> {
        match self {
            AgentsError::ModelBehaviorError { terminal_usage, .. } => terminal_usage.as_deref(),
            _ => None,
        }
    }

    /// Create a [`AgentsError::MCPToolCancellationError`].
    pub fn mcp_tool_cancelled(message: impl Into<String>) -> Self {
        AgentsError::MCPToolCancellationError {
            message: message.into(),
            run_data: None,
        }
    }

    /// Create a [`AgentsError::Other`].
    pub fn other(message: impl Into<String>) -> Self {
        AgentsError::Other(message.into())
    }

    /// Create a [`AgentsError::Sandbox`].
    pub fn sandbox(code: impl Into<String>, message: impl Into<String>) -> Self {
        AgentsError::Sandbox {
            code: code.into(),
            message: message.into(),
        }
    }

    /// The sandbox error code, when this is a [`AgentsError::Sandbox`].
    pub fn sandbox_code(&self) -> Option<&str> {
        match self {
            AgentsError::Sandbox { code, .. } => Some(code),
            _ => None,
        }
    }

    /// The error for output that fails to parse or validate. Port of `util._json.validate_json`.
    ///
    /// The payload (and the parser detail, which echoes it) only reaches the message when the
    /// model data policy, and for tool data also the tool data policy, allow it. Otherwise the
    /// error is the fixed, data-redacted [`REDACTED_INVALID_JSON_MESSAGE`].
    pub(crate) fn invalid_json(
        json_str: &str,
        target: &str,
        detail: &dyn std::fmt::Display,
        contains_tool_data: bool,
    ) -> Self {
        if crate::logger::may_log_model_data(contains_tool_data) {
            AgentsError::model_behavior(format!(
                "Invalid JSON when parsing {json_str} for {target}; {detail}"
            ))
        } else {
            AgentsError::model_behavior(REDACTED_INVALID_JSON_MESSAGE)
        }
    }

    /// The payload-free error that replaces a failure following a data-redacted error.
    /// Port of `_prepare_data_redacted_error`.
    pub(crate) fn data_redacted() -> Self {
        AgentsError::user(DATA_REDACTED_ERROR_MESSAGE)
    }

    /// A protected run state was resumed without `RunConfig::run_handoff_input_guardrails`.
    pub(crate) fn handoff_guardrail_config() -> Self {
        AgentsError::user(HANDOFF_GUARDRAIL_CONFIG_ERROR_MESSAGE)
    }

    /// Whether this is [`Self::handoff_guardrail_config`], which no tool error handler may turn
    /// into a tool output (Python's `_HandoffGuardrailConfigError`).
    pub(crate) fn is_handoff_guardrail_config(&self) -> bool {
        matches!(
            self,
            AgentsError::UserError { message, .. } if message == HANDOFF_GUARDRAIL_CONFIG_ERROR_MESSAGE
        )
    }

    /// Whether the error was raised without its data because the logging policy redacts it
    /// (Python's `_is_error_data_redacted`). Such an error carries no run data, and a later
    /// failure (a session write, an error handler) is replaced by [`Self::data_redacted`]
    /// instead of surfacing its own payload.
    pub(crate) fn is_data_redacted(&self) -> bool {
        match self {
            AgentsError::ModelBehaviorError { message, .. } => {
                message == REDACTED_INVALID_JSON_MESSAGE || message == DATA_REDACTED_ERROR_MESSAGE
            }
            AgentsError::UserError { message, .. } => message == DATA_REDACTED_ERROR_MESSAGE,
            _ => false,
        }
    }

    /// Whether this is a tool argument or output validation failure (invalid tool input JSON, a
    /// tool output that does not match its declared type, an unparseable `apply_patch` call).
    /// Under tool-data redaction Python marks these as data-redacted, so the run attaches none of
    /// its own data to them either.
    pub(crate) fn is_tool_validation_error(&self) -> bool {
        match self {
            AgentsError::ModelBehaviorError { message, .. } => {
                message.starts_with("Invalid JSON input for tool ")
                    || message == "Invalid apply_patch input JSON."
            }
            AgentsError::UserError { message, .. } => {
                message.starts_with("Function tool ")
                    && message.contains(" returned an output that does not match its declared ")
            }
            _ => false,
        }
    }

    /// Replace `later`, a failure raised while handling `self`, when `self` is data-redacted.
    pub(crate) fn redact_follow_up(&self, later: AgentsError) -> AgentsError {
        if self.is_data_redacted() {
            AgentsError::data_redacted()
        } else {
            later
        }
    }

    /// Attach run details to an error raised inside the runner.
    pub(crate) fn with_run_data(mut self, details: RunErrorDetails) -> Self {
        let boxed = Some(Box::new(details));
        match &mut self {
            AgentsError::MaxTurnsExceeded { run_data, .. }
            | AgentsError::ModelBehaviorError { run_data, .. }
            | AgentsError::ModelRefusalError { run_data, .. }
            | AgentsError::ModelTimeoutError { run_data, .. }
            | AgentsError::UserError { run_data, .. }
            | AgentsError::ToolTimeoutError { run_data, .. }
            | AgentsError::MCPToolCancellationError { run_data, .. }
            | AgentsError::InputGuardrailTripwireTriggered { run_data, .. }
            | AgentsError::OutputGuardrailTripwireTriggered { run_data, .. }
            | AgentsError::ToolInputGuardrailTripwireTriggered { run_data, .. }
            | AgentsError::ToolOutputGuardrailTripwireTriggered { run_data, .. }
                if run_data.is_none() =>
            {
                *run_data = boxed;
            }
            _ => {}
        }
        self
    }

    /// The run details attached to this error, if the runner raised it.
    pub fn run_data(&self) -> Option<&RunErrorDetails> {
        match self {
            AgentsError::MaxTurnsExceeded { run_data, .. }
            | AgentsError::ModelBehaviorError { run_data, .. }
            | AgentsError::ModelRefusalError { run_data, .. }
            | AgentsError::ModelTimeoutError { run_data, .. }
            | AgentsError::UserError { run_data, .. }
            | AgentsError::ToolTimeoutError { run_data, .. }
            | AgentsError::MCPToolCancellationError { run_data, .. }
            | AgentsError::InputGuardrailTripwireTriggered { run_data, .. }
            | AgentsError::OutputGuardrailTripwireTriggered { run_data, .. }
            | AgentsError::ToolInputGuardrailTripwireTriggered { run_data, .. }
            | AgentsError::ToolOutputGuardrailTripwireTriggered { run_data, .. } => {
                run_data.as_deref()
            }
            _ => None,
        }
    }

    /// True for `MaxTurnsExceeded`.
    pub fn is_max_turns_exceeded(&self) -> bool {
        matches!(self, AgentsError::MaxTurnsExceeded { .. })
    }

    /// True for either input or output guardrail tripwire errors.
    pub fn is_guardrail_tripwire(&self) -> bool {
        matches!(
            self,
            AgentsError::InputGuardrailTripwireTriggered { .. }
                | AgentsError::OutputGuardrailTripwireTriggered { .. }
        )
    }
}

impl From<String> for AgentsError {
    fn from(value: String) -> Self {
        AgentsError::Other(value)
    }
}

impl From<&str> for AgentsError {
    fn from(value: &str) -> Self {
        AgentsError::Other(value.to_string())
    }
}

impl From<Box<dyn std::error::Error + Send + Sync>> for AgentsError {
    fn from(value: Box<dyn std::error::Error + Send + Sync>) -> Self {
        AgentsError::Other(value.to_string())
    }
}
