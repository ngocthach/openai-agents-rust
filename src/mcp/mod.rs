//! Model Context Protocol servers (feature `mcp`). Mirrors `agents.mcp`.
//!
//! Local MCP servers run their tools through the SDK: the runner lists the server's tools on
//! each run and calls them as function tools. Supported transports: stdio
//! ([`MCPServerStdio`]), Streamable HTTP ([`MCPServerStreamableHttp`]) and the deprecated
//! HTTP+SSE transport ([`MCPServerSse`]). For OpenAI-hosted MCP, use
//! [`crate::tool::HostedMCPTool`] instead.

mod handler;
mod http;
pub mod logging;
mod sse;
mod stdio;
pub mod util;

pub use logging::{
    MCPToolMetadata, collect_mcp_list_tools_metadata, extract_mcp_tool_metadata,
    extract_mcp_tool_metadata_value, get_mcp_server_log_message, get_mcp_server_log_name,
    redact_credentials, resolve_mcp_tool_description, resolve_mcp_tool_description_for_model,
    resolve_mcp_tool_description_for_model_value, resolve_mcp_tool_description_value,
    resolve_mcp_tool_title, resolve_mcp_tool_title_value,
};

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::future::BoxFuture;
use rmcp::service::RunningService;
use rmcp::transport::{ConfigureCommandExt, StreamableHttpClientTransport, TokioChildProcess};
use rmcp::{RoleClient, ServiceExt};
use serde_json::{Map, Value, json};
use tokio::sync::Mutex;

use crate::error::{AgentsError, Result};

/// A tool advertised by an MCP server.
#[derive(Debug, Clone, PartialEq)]
pub struct MCPTool {
    pub name: String,
    pub title: Option<String>,
    pub description: Option<String>,
    /// JSON schema of the arguments.
    pub input_schema: Value,
    /// Advisory annotations (`readOnlyHint`, `destructiveHint`, ...).
    pub annotations: Option<Value>,
    /// The tool's static `_meta`, sent as request metadata on every call (Python's
    /// `MCPUtil._extract_static_meta`). Each call gets its own copy, so a server that mutates the
    /// metadata it receives cannot change what the next call sends.
    pub meta: Option<Map<String, Value>>,
}

impl MCPTool {
    fn from_value(v: &Value) -> Option<Self> {
        Some(MCPTool {
            name: v.get("name")?.as_str()?.to_string(),
            title: v.get("title").and_then(Value::as_str).map(str::to_string),
            description: v
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
            input_schema: v
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            annotations: v.get("annotations").cloned(),
            meta: v.get("_meta").and_then(Value::as_object).cloned(),
        })
    }
}

/// Context passed to a dynamic tool filter. Mirrors `agents.mcp.util.ToolFilterContext`.
///
/// `run_context` and `agent` are type-erased because [`MCPServer`] is not generic over the run
/// context type: making it generic would change every `Arc<dyn MCPServer>` in the crate.
/// Python types both fields `Any` for the same reason, and
/// [`ToolFilterContext::run_context`] / [`ToolFilterContext::agent`] recover the concrete type.
#[derive(Clone)]
pub struct ToolFilterContext {
    pub agent_name: String,
    pub server_name: String,
    /// The active [`crate::run_context::RunContext<C>`], when the caller supplied one.
    pub run_context_any: Option<Arc<dyn Any + Send + Sync>>,
    /// The agent whose tools are being listed, when the caller supplied it.
    pub agent_any: Option<Arc<dyn Any + Send + Sync>>,
}

impl fmt::Debug for ToolFilterContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolFilterContext")
            .field("agent_name", &self.agent_name)
            .field("server_name", &self.server_name)
            .field("run_context", &self.run_context_any.is_some())
            .field("agent", &self.agent_any.is_some())
            .finish()
    }
}

impl ToolFilterContext {
    /// A context with no run context and no agent attached.
    pub fn new(agent_name: impl Into<String>, server_name: impl Into<String>) -> Self {
        ToolFilterContext {
            agent_name: agent_name.into(),
            server_name: server_name.into(),
            run_context_any: None,
            agent_any: None,
        }
    }

    /// The run context, when it was supplied and `C` is the run's context type.
    pub fn run_context<C: Send + Sync + 'static>(
        &self,
    ) -> Option<&crate::run_context::RunContext<C>> {
        self.run_context_any
            .as_ref()?
            .downcast_ref::<crate::run_context::RunContext<C>>()
    }

    /// The agent, when it was supplied and `C` is the run's context type.
    pub fn agent<C: Send + Sync + 'static>(&self) -> Option<&Arc<crate::agent::Agent<C>>> {
        self.agent_any
            .as_ref()?
            .downcast_ref::<Arc<crate::agent::Agent<C>>>()
    }
}

type DynamicFilter =
    Arc<dyn Fn(&ToolFilterContext, &MCPTool) -> BoxFuture<'static, bool> + Send + Sync>;

/// Which tools of a server are exposed.
#[derive(Clone, Default)]
pub enum ToolFilter {
    /// Expose all tools.
    #[default]
    All,
    /// Allow-list first, then block-list.
    Static {
        allowed_tool_names: Option<Vec<String>>,
        blocked_tool_names: Option<Vec<String>>,
    },
    /// Decide per tool.
    Dynamic(DynamicFilter),
}

impl fmt::Debug for ToolFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToolFilter::All => write!(f, "All"),
            ToolFilter::Static {
                allowed_tool_names,
                blocked_tool_names,
            } => f
                .debug_struct("Static")
                .field("allowed_tool_names", allowed_tool_names)
                .field("blocked_tool_names", blocked_tool_names)
                .finish(),
            ToolFilter::Dynamic(_) => write!(f, "Dynamic(..)"),
        }
    }
}

/// Build a static allow/block filter.
pub fn create_static_tool_filter(
    allowed_tool_names: Option<Vec<String>>,
    blocked_tool_names: Option<Vec<String>>,
) -> ToolFilter {
    ToolFilter::Static {
        allowed_tool_names,
        blocked_tool_names,
    }
}

impl ToolFilter {
    /// A dynamic filter from a synchronous predicate.
    pub fn dynamic<F>(f: F) -> Self
    where
        F: Fn(&ToolFilterContext, &MCPTool) -> bool + Send + Sync + 'static,
    {
        ToolFilter::Dynamic(Arc::new(move |ctx, tool| {
            let allowed = f(ctx, tool);
            Box::pin(async move { allowed })
        }))
    }

    /// A dynamic filter that may await, as Python's `ToolFilterCallable` may be a coroutine.
    pub fn dynamic_async<F, Fut>(f: F) -> Self
    where
        F: Fn(&ToolFilterContext, &MCPTool) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = bool> + Send + 'static,
    {
        ToolFilter::Dynamic(Arc::new(move |ctx, tool| Box::pin(f(ctx, tool))))
    }

    async fn allows(&self, ctx: &ToolFilterContext, tool: &MCPTool) -> bool {
        match self {
            ToolFilter::All => true,
            ToolFilter::Static {
                allowed_tool_names,
                blocked_tool_names,
            } => {
                if let Some(a) = allowed_tool_names
                    && !a.contains(&tool.name)
                {
                    return false;
                }
                if let Some(b) = blocked_tool_names
                    && b.contains(&tool.name)
                {
                    return false;
                }
                true
            }
            ToolFilter::Dynamic(f) => f(ctx, tool).await,
        }
    }
}

type ApprovalFn = Arc<dyn Fn(&str, &MCPTool) -> BoxFuture<'static, bool> + Send + Sync>;

/// An approval policy that also receives the run context, type-erased because [`MCPServer`] is
/// not generic over the context type. The first argument holds a `RunContext<C>`.
type ContextApprovalFn = Arc<
    dyn Fn(Arc<dyn Any + Send + Sync>, &str, &MCPTool) -> BoxFuture<'static, bool> + Send + Sync,
>;

/// Approval policy for local MCP tools.
#[derive(Clone, Default)]
pub enum RequireApproval {
    /// Never require approval (default).
    #[default]
    Never,
    /// Always require approval.
    Always,
    /// Per-tool policy: `true` requires approval. Unlisted tools do not.
    PerTool(HashMap<String, bool>),
    /// Decide per tool from `(agent_name, tool)`.
    Dynamic(ApprovalFn),
    /// Decide per call from `(run_context, agent_name, tool)`, evaluated when the tool is
    /// called with that run's context. Build it with [`RequireApproval::dynamic_with_context`].
    DynamicWithContext(ContextApprovalFn),
}

impl fmt::Debug for RequireApproval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RequireApproval::Never => write!(f, "Never"),
            RequireApproval::Always => write!(f, "Always"),
            RequireApproval::PerTool(m) => f.debug_tuple("PerTool").field(m).finish(),
            RequireApproval::Dynamic(_) => write!(f, "Dynamic(..)"),
            RequireApproval::DynamicWithContext(_) => write!(f, "DynamicWithContext(..)"),
        }
    }
}

impl RequireApproval {
    /// A per-call policy from a synchronous predicate.
    pub fn dynamic<F>(f: F) -> Self
    where
        F: Fn(&str, &MCPTool) -> bool + Send + Sync + 'static,
    {
        RequireApproval::Dynamic(Arc::new(move |agent_name, tool| {
            let needed = f(agent_name, tool);
            Box::pin(async move { needed })
        }))
    }

    /// A per-call policy that may await, as Python's approval callable may be a coroutine.
    pub fn dynamic_async<F, Fut>(f: F) -> Self
    where
        F: Fn(&str, &MCPTool) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = bool> + Send + 'static,
    {
        RequireApproval::Dynamic(Arc::new(move |agent_name, tool| {
            Box::pin(f(agent_name, tool))
        }))
    }

    /// A per-call policy that sees the run's context, as Python's
    /// `(run_context, agent, tool)` approval callable does. `C` is the run's context type; a run
    /// with another context type never requires approval from this policy.
    pub fn dynamic_with_context<C, F, Fut>(f: F) -> Self
    where
        C: Send + Sync + 'static,
        F: Fn(crate::run_context::RunContext<C>, &str, &MCPTool) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = bool> + Send + 'static,
    {
        RequireApproval::DynamicWithContext(Arc::new(move |context, agent_name, tool| {
            match context.downcast::<crate::run_context::RunContext<C>>() {
                Ok(context) => Box::pin(f((*context).clone(), agent_name, tool)),
                Err(_) => Box::pin(async { false }),
            }
        }))
    }

    /// Whether `tool` requires approval for `agent_name`, without a run context. A policy that
    /// needs the run context is evaluated per call instead and reports `false` here.
    pub async fn requires(&self, agent_name: &str, tool: &MCPTool) -> bool {
        match self {
            RequireApproval::DynamicWithContext(_) => false,
            RequireApproval::Never => false,
            RequireApproval::Always => true,
            RequireApproval::PerTool(m) => m.get(&tool.name).copied().unwrap_or(false),
            RequireApproval::Dynamic(f) => f(agent_name, tool).await,
        }
    }
}

/// What a [`MCPToolMetaResolver`] is told about the call it is producing `_meta` for.
#[derive(Debug, Clone)]
pub struct MCPToolMetaContext {
    /// The server's name, as configured.
    pub server_name: String,
    /// The tool's name on the server (never the exposed function-tool name).
    pub tool_name: String,
    /// The arguments the model produced, when the call has any.
    pub arguments: Option<Map<String, Value>>,
}

/// Produces protocol-level request metadata (`_meta`) for a tool call.
///
/// The SDK calls it before `call_tool`; returning `None` sends no `_meta`.
pub type MCPToolMetaResolver =
    Arc<dyn Fn(&MCPToolMetaContext) -> Option<Map<String, Value>> + Send + Sync>;

/// Decides, per call, whether an agent asks for approval of a local MCP tool: receives the run
/// context, the server and the tool definition as the server listed it (unprefixed name).
pub type MCPToolApprovalFn<C> = Arc<
    dyn Fn(
            crate::run_context::RunContext<C>,
            Arc<dyn MCPServer>,
            MCPTool,
        ) -> BoxFuture<'static, bool>
        + Send
        + Sync,
>;

/// An agent's own approval policy for the local MCP tools it uses
/// (`MCPConfig::tool_needs_approval`). Port of `MCPToolApprovalPolicy`.
///
/// It is combined with the server's `require_approval`: a call needs approval when either asks
/// for it. A tool under a policy other than [`MCPToolApprovalPolicy::Never`] is bound to the
/// definition the policy saw, and each call of it is sent once (never retried or replayed on
/// another session), and only while the server still lists that exact definition.
pub enum MCPToolApprovalPolicy<C> {
    /// The agent never asks (the default); the server's policy alone decides.
    Never,
    /// The agent asks for approval of every call.
    Always,
    /// The agent decides per call.
    Callback(MCPToolApprovalFn<C>),
}

impl<C> MCPToolApprovalPolicy<C> {
    /// Build a per-call policy.
    pub fn callback<F, Fut>(f: F) -> Self
    where
        F: Fn(crate::run_context::RunContext<C>, Arc<dyn MCPServer>, MCPTool) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: std::future::Future<Output = bool> + Send + 'static,
    {
        MCPToolApprovalPolicy::Callback(Arc::new(move |ctx, server, tool| {
            Box::pin(f(ctx, server, tool))
        }))
    }
}

impl<C> Clone for MCPToolApprovalPolicy<C> {
    fn clone(&self) -> Self {
        match self {
            MCPToolApprovalPolicy::Never => MCPToolApprovalPolicy::Never,
            MCPToolApprovalPolicy::Always => MCPToolApprovalPolicy::Always,
            MCPToolApprovalPolicy::Callback(f) => MCPToolApprovalPolicy::Callback(f.clone()),
        }
    }
}

// A derived `Default` would require `C: Default`.
#[allow(clippy::derivable_impls)]
impl<C> Default for MCPToolApprovalPolicy<C> {
    fn default() -> Self {
        MCPToolApprovalPolicy::Never
    }
}

impl<C> From<bool> for MCPToolApprovalPolicy<C> {
    fn from(value: bool) -> Self {
        if value {
            MCPToolApprovalPolicy::Always
        } else {
            MCPToolApprovalPolicy::Never
        }
    }
}

impl<C> fmt::Debug for MCPToolApprovalPolicy<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MCPToolApprovalPolicy::Never => write!(f, "Never"),
            MCPToolApprovalPolicy::Always => write!(f, "Always"),
            MCPToolApprovalPolicy::Callback(_) => write!(f, "Callback(..)"),
        }
    }
}

/// A notification delivered by an MCP server, as raw JSON.
///
/// Mirrors Python's `message_handler`, which receives whatever the session delivers.
pub type MCPMessageHandler = Arc<dyn Fn(&Value) + Send + Sync>;

/// Per-server tool policy: the settings that depend on the run context type.
///
/// Python keeps `failure_error_function`, `tool_input_guardrails`, `tool_output_guardrails` and
/// `custom_data_extractor` directly on the server, typed `Any`. [`MCPServer`] is not generic
/// over `C`, so this port keeps them in one typed struct that
/// [`MCPServerConfig::tool_policy`] stores type-erased; the tool builder recovers it with a
/// downcast for the concrete `C` of the run.
pub struct MCPToolPolicy<C> {
    /// Turns a failure of any tool on this server into a model-visible message.
    ///
    /// `None` re-raises. Leave [`MCPToolPolicy::failure_error_function_set`] `false` to inherit
    /// the agent's `MCPConfig::failure_error_function`, which is Python's `_UNSET` default.
    pub failure_error_function: Option<crate::tool::ToolErrorFn<C>>,
    /// Whether `failure_error_function` was set explicitly (Python's `_UNSET` sentinel).
    pub failure_error_function_set: bool,
    /// Guardrails applied to every tool on this server.
    pub tool_input_guardrails: Vec<crate::tool_guardrails::ToolInputGuardrail<C>>,
    /// Guardrails applied to every tool result from this server.
    pub tool_output_guardrails: Vec<crate::tool_guardrails::ToolOutputGuardrail<C>>,
    /// Produces SDK-only custom data for every tool on this server.
    pub custom_data_extractor: Option<crate::tool::CustomDataExtractor<C>>,
}

impl<C> Default for MCPToolPolicy<C> {
    fn default() -> Self {
        MCPToolPolicy {
            failure_error_function: None,
            failure_error_function_set: false,
            tool_input_guardrails: Vec::new(),
            tool_output_guardrails: Vec::new(),
            custom_data_extractor: None,
        }
    }
}

impl<C> Clone for MCPToolPolicy<C> {
    fn clone(&self) -> Self {
        MCPToolPolicy {
            failure_error_function: self.failure_error_function.clone(),
            failure_error_function_set: self.failure_error_function_set,
            tool_input_guardrails: self.tool_input_guardrails.clone(),
            tool_output_guardrails: self.tool_output_guardrails.clone(),
            custom_data_extractor: self.custom_data_extractor.clone(),
        }
    }
}

impl<C> fmt::Debug for MCPToolPolicy<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MCPToolPolicy")
            .field(
                "failure_error_function",
                &self.failure_error_function.is_some(),
            )
            .field(
                "failure_error_function_set",
                &self.failure_error_function_set,
            )
            .field("tool_input_guardrails", &self.tool_input_guardrails.len())
            .field("tool_output_guardrails", &self.tool_output_guardrails.len())
            .field(
                "custom_data_extractor",
                &self.custom_data_extractor.is_some(),
            )
            .finish()
    }
}

impl<C: Send + Sync + 'static> MCPToolPolicy<C> {
    /// An empty policy.
    pub fn new() -> Self {
        MCPToolPolicy::default()
    }

    /// Set the failure formatter (Python's explicit `failure_error_function=`).
    pub fn with_failure_error_function(mut self, f: Option<crate::tool::ToolErrorFn<C>>) -> Self {
        self.failure_error_function = f;
        self.failure_error_function_set = true;
        self
    }

    /// Apply `guardrails` to every tool on the server.
    pub fn with_tool_input_guardrails(
        mut self,
        guardrails: Vec<crate::tool_guardrails::ToolInputGuardrail<C>>,
    ) -> Self {
        self.tool_input_guardrails = guardrails;
        self
    }

    /// Apply `guardrails` to every tool result from the server.
    pub fn with_tool_output_guardrails(
        mut self,
        guardrails: Vec<crate::tool_guardrails::ToolOutputGuardrail<C>>,
    ) -> Self {
        self.tool_output_guardrails = guardrails;
        self
    }

    /// Attach SDK-only custom data to every tool result from the server.
    pub fn with_custom_data_extractor(
        mut self,
        extractor: Option<crate::tool::CustomDataExtractor<C>>,
    ) -> Self {
        self.custom_data_extractor = extractor;
        self
    }
}

/// Settings shared by local MCP servers.
#[derive(Clone)]
pub struct MCPServerConfig {
    /// Cache `list_tools` results (call `invalidate_tools_cache` to refresh).
    pub cache_tools_list: bool,
    /// Which tools are exposed.
    pub tool_filter: ToolFilter,
    /// Approval policy.
    pub require_approval: RequireApproval,
    /// Timeout of each MCP request.
    pub client_session_timeout: Option<Duration>,
    /// Retries for `list_tools` and `call_tool`. A negative value retries forever, as Python's
    /// `max_retry_attempts = -1` does.
    pub max_retry_attempts: i32,
    /// Base backoff between retries.
    pub retry_backoff_seconds_base: f64,
    /// Upper bound on the backoff between retries (`None` leaves it uncapped).
    pub retry_backoff_seconds_max: Option<f64>,
    /// Maximum successful pages fetched by one automatic `list_tools`/`list_prompts` call.
    ///
    /// `None`, the default, applies no page limit. A list that reaches the limit on its final
    /// page succeeds; otherwise the call fails rather than returning a partial list.
    pub max_list_pages: Option<usize>,
    /// Prefer `structuredContent` over content blocks.
    pub use_structured_content: bool,
    /// Optional source of protocol-level request metadata (`_meta`) for tool calls.
    pub tool_meta_resolver: Option<MCPToolMetaResolver>,
    /// Called for every notification the server sends. Mirrors `message_handler`.
    pub message_handler: Option<MCPMessageHandler>,
    /// A type-erased [`MCPToolPolicy<C>`]; set it with
    /// [`MCPServerConfig::with_tool_policy`].
    pub tool_policy: Option<Arc<dyn Any + Send + Sync>>,
}

impl fmt::Debug for MCPServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MCPServerConfig")
            .field("cache_tools_list", &self.cache_tools_list)
            .field("tool_filter", &self.tool_filter)
            .field("require_approval", &self.require_approval)
            .field("client_session_timeout", &self.client_session_timeout)
            .field("max_retry_attempts", &self.max_retry_attempts)
            .field(
                "retry_backoff_seconds_base",
                &self.retry_backoff_seconds_base,
            )
            .field("retry_backoff_seconds_max", &self.retry_backoff_seconds_max)
            .field("max_list_pages", &self.max_list_pages)
            .field("use_structured_content", &self.use_structured_content)
            .field(
                "tool_meta_resolver",
                &self.tool_meta_resolver.as_ref().map(|_| "Fn(..)"),
            )
            .field("message_handler", &self.message_handler.is_some())
            .field("tool_policy", &self.tool_policy.is_some())
            .finish()
    }
}

impl MCPServerConfig {
    /// Store the per-server tool policy for runs whose context type is `C`.
    pub fn with_tool_policy<C: Send + Sync + 'static>(mut self, policy: MCPToolPolicy<C>) -> Self {
        self.tool_policy = Some(Arc::new(policy));
        self
    }

    /// The per-server tool policy, when one was set for context type `C`.
    pub fn tool_policy<C: Send + Sync + 'static>(&self) -> Option<&MCPToolPolicy<C>> {
        self.tool_policy
            .as_ref()?
            .downcast_ref::<MCPToolPolicy<C>>()
    }
}

impl Default for MCPServerConfig {
    fn default() -> Self {
        MCPServerConfig {
            cache_tools_list: false,
            tool_filter: ToolFilter::All,
            require_approval: RequireApproval::Never,
            client_session_timeout: Some(Duration::from_secs(5)),
            max_retry_attempts: 0,
            retry_backoff_seconds_base: 1.0,
            retry_backoff_seconds_max: None,
            max_list_pages: None,
            use_structured_content: false,
            tool_meta_resolver: None,
            message_handler: None,
            tool_policy: None,
        }
    }
}

/// A Model Context Protocol server.
#[async_trait]
pub trait MCPServer: Send + Sync + fmt::Debug {
    /// Readable server name.
    fn name(&self) -> &str;
    /// Server settings.
    fn config(&self) -> &MCPServerConfig;
    /// Connect (spawn the process / open the session).
    async fn connect(&self) -> Result<()>;
    /// Close the connection.
    async fn cleanup(&self) -> Result<()>;
    /// All tools advertised by the server (unfiltered).
    async fn list_tools(&self) -> Result<Vec<MCPTool>>;
    /// Call a tool; returns the `CallToolResult` as JSON.
    async fn call_tool(
        &self,
        tool_name: &str,
        arguments: Option<Map<String, Value>>,
    ) -> Result<Value>;
    /// Call a tool, attaching protocol-level request metadata (`_meta`).
    ///
    /// The default implementation delegates to [`MCPServer::call_tool`] when `meta` is `None`
    /// and reports that the server cannot carry `_meta` otherwise.
    async fn call_tool_with_meta(
        &self,
        tool_name: &str,
        arguments: Option<Map<String, Value>>,
        meta: Option<Map<String, Value>>,
    ) -> Result<Value> {
        if meta.is_some() {
            return Err(AgentsError::user(format!(
                "MCP server '{}' does not support request metadata (_meta).",
                get_mcp_server_log_name(self.name())
            )));
        }
        self.call_tool(tool_name, arguments).await
    }
    /// The most recently fetched tool list, when one is cached.
    ///
    /// Returns `None` when tools were never fetched or caching is disabled.
    async fn cached_tools(&self) -> Option<Vec<MCPTool>> {
        None
    }
    /// The server's `initialize` result, available once the server is connected.
    async fn server_initialize_result(&self) -> Option<Value> {
        None
    }
    /// The transport-level session id, for transports that have one.
    async fn session_id(&self) -> Option<String> {
        None
    }
    /// List the resources the server exposes.
    ///
    /// `cursor` is an opaque pagination cursor returned as `nextCursor` by a previous call;
    /// `None` fetches the first page. Servers that do not support resources return an error.
    async fn list_resources(&self, _cursor: Option<&str>) -> Result<Value> {
        Err(AgentsError::user(format!(
            "MCP server '{}' does not support list_resources.",
            get_mcp_server_log_name(self.name())
        )))
    }
    /// List the resource templates the server exposes. See [`MCPServer::list_resources`].
    async fn list_resource_templates(&self, _cursor: Option<&str>) -> Result<Value> {
        Err(AgentsError::user(format!(
            "MCP server '{}' does not support list_resource_templates.",
            get_mcp_server_log_name(self.name())
        )))
    }
    /// Read the contents of one resource by URI.
    async fn read_resource(&self, _uri: &str) -> Result<Value> {
        Err(AgentsError::user(format!(
            "MCP server '{}' does not support read_resource.",
            get_mcp_server_log_name(self.name())
        )))
    }
    /// List prompt templates.
    async fn list_prompts(&self) -> Result<Vec<Value>>;
    /// Fetch a prompt.
    async fn get_prompt(
        &self,
        name: &str,
        arguments: Option<BTreeMap<String, String>>,
    ) -> Result<Value>;
    /// Drop cached tools.
    async fn invalidate_tools_cache(&self) {}
}

#[derive(Debug, Clone)]
enum TransportSpec {
    Stdio(MCPServerStdioParams),
    StreamableHttp(MCPServerStreamableHttpParams),
    Sse(MCPServerSseParams),
}

/// Produces the bearer token sent as `Authorization: Bearer <token>` on every HTTP MCP request.
///
/// Python passes an `httpx.Auth` object; the Rust equivalent is a callback consulted when the
/// transport is built, so a short-lived credential can be refreshed by reconnecting. A value
/// that already starts with `Bearer ` is accepted and not doubled up.
pub type MCPAuthProvider = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// The bare token of a credential that may or may not already carry the `Bearer ` prefix.
pub(crate) fn bearer_token(value: &str) -> &str {
    value.strip_prefix("Bearer ").unwrap_or(value)
}

/// Parameters for an HTTP+SSE MCP server.
#[derive(Clone)]
pub struct MCPServerSseParams {
    /// The SSE endpoint URL.
    pub url: String,
    /// Extra headers sent on the SSE request and on every POST.
    pub headers: HashMap<String, String>,
    /// Connection timeout (default 5 seconds).
    pub timeout: Duration,
    /// How long to wait for a new SSE event (default 5 minutes).
    pub sse_read_timeout: Duration,
    /// Supplies the `Authorization` header. Mirrors the `auth` parameter.
    pub auth: Option<MCPAuthProvider>,
    /// A caller-built HTTP client, in place of the one the transport would build.
    /// Mirrors `httpx_client_factory`.
    pub http_client: Option<reqwest::Client>,
}

impl fmt::Debug for MCPServerSseParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MCPServerSseParams")
            .field("url", &get_mcp_server_log_name(&self.url))
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("timeout", &self.timeout)
            .field("sse_read_timeout", &self.sse_read_timeout)
            .field("auth", &self.auth.is_some())
            .field("http_client", &self.http_client.is_some())
            .finish()
    }
}

impl Default for MCPServerSseParams {
    fn default() -> Self {
        MCPServerSseParams {
            url: String::new(),
            headers: HashMap::new(),
            timeout: Duration::from_secs(5),
            sse_read_timeout: Duration::from_secs(300),
            auth: None,
            http_client: None,
        }
    }
}

/// What to do with bytes a stdio server writes that are not valid UTF-8.
///
/// Mirrors Python's `encoding_error_handler`. The MCP spec requires UTF-8 on stdio, so the
/// `encoding` parameter itself has no Rust counterpart (see [`MCPServerStdioParams::encoding`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EncodingErrorHandler {
    /// Fail the connection when the server writes invalid UTF-8 (Python's default).
    #[default]
    Strict,
    /// Drop the invalid bytes.
    Ignore,
    /// Replace each invalid sequence with U+FFFD.
    Replace,
}

/// Parameters for a stdio MCP server.
#[derive(Debug, Clone)]
pub struct MCPServerStdioParams {
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub cwd: Option<String>,
    /// The text encoding of the server's stream. Only `utf-8` is accepted: the MCP stdio
    /// transport mandates UTF-8 and Rust strings are UTF-8, so any other value is a
    /// configuration error rather than a silent transcoding. Mirrors Python's `encoding`,
    /// which also defaults to `utf-8`.
    pub encoding: String,
    /// How invalid UTF-8 from the server is handled.
    pub encoding_error_handler: EncodingErrorHandler,
}

impl Default for MCPServerStdioParams {
    fn default() -> Self {
        MCPServerStdioParams {
            command: String::new(),
            args: Vec::new(),
            env: HashMap::new(),
            cwd: None,
            encoding: "utf-8".to_string(),
            encoding_error_handler: EncodingErrorHandler::Strict,
        }
    }
}

/// Parameters for a Streamable HTTP MCP server.
#[derive(Clone)]
pub struct MCPServerStreamableHttpParams {
    pub url: String,
    /// Extra headers. An `Authorization: Bearer <token>` header is used as the bearer token.
    pub headers: HashMap<String, String>,
    /// Timeout of one HTTP request (default 5 seconds).
    pub timeout: Duration,
    /// How long to wait for a new SSE event on a response stream (default 5 minutes).
    pub sse_read_timeout: Duration,
    /// Send `DELETE <url>` to end the server-side session on close (default `true`).
    pub terminate_on_close: bool,
    /// Treat a failed `notifications/initialized` POST as success, for servers that reject it.
    pub ignore_initialized_notification_failure: bool,
    /// Supplies the `Authorization` header. Mirrors the `auth` parameter.
    pub auth: Option<MCPAuthProvider>,
    /// A caller-built HTTP client. Mirrors `httpx_client_factory`.
    pub http_client: Option<reqwest::Client>,
    /// Renew a session the server reports as expired (default `false`). Mirrors
    /// `renew_expired_session`.
    ///
    /// After a request sent with a server-issued session id receives HTTP 404, that request
    /// fails without a retry, and the next operation, once no request is in flight, opens a
    /// new session. Server-side state may be lost. A tool invoked through an agent must still
    /// match its discovered definition on the renewed session (and on an isolated retry):
    /// rediscover tools after a change.
    ///
    /// Without it, an expired session keeps failing until the server is reconnected.
    pub renew_expired_session: bool,
}

impl fmt::Debug for MCPServerStreamableHttpParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MCPServerStreamableHttpParams")
            .field("url", &get_mcp_server_log_name(&self.url))
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("timeout", &self.timeout)
            .field("sse_read_timeout", &self.sse_read_timeout)
            .field("terminate_on_close", &self.terminate_on_close)
            .field(
                "ignore_initialized_notification_failure",
                &self.ignore_initialized_notification_failure,
            )
            .field("auth", &self.auth.is_some())
            .field("http_client", &self.http_client.is_some())
            .field("renew_expired_session", &self.renew_expired_session)
            .finish()
    }
}

impl Default for MCPServerStreamableHttpParams {
    fn default() -> Self {
        MCPServerStreamableHttpParams {
            url: String::new(),
            headers: HashMap::new(),
            timeout: Duration::from_secs(5),
            sse_read_timeout: Duration::from_secs(300),
            terminate_on_close: true,
            ignore_initialized_notification_failure: false,
            auth: None,
            http_client: None,
            renew_expired_session: false,
        }
    }
}

/// One live connection to a server.
///
/// `child` is only set for a stdio server whose decoder is not
/// [`EncodingErrorHandler::Strict`]: that path spawns the process here so the output can be
/// sanitized before the JSON-RPC codec sees it, which also means this port owns the child's
/// lifetime instead of `rmcp`.
struct Connection {
    service: RunningService<RoleClient, handler::MCPClientHandler>,
    child: Option<tokio::process::Child>,
}

impl Connection {
    async fn close(self) {
        let _ = self.service.cancel().await;
        if let Some(mut child) = self.child {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
    }
}

struct Core {
    name: String,
    transport: TransportSpec,
    config: MCPServerConfig,
    connection: Mutex<Option<Connection>>,
    tools_cache: Mutex<Option<Vec<MCPTool>>>,
    cache_state: std::sync::Mutex<ToolsCacheState>,
    session_id: Arc<std::sync::Mutex<Option<String>>>,
    /// Set only for a Streamable HTTP server with `renew_expired_session`.
    renewal: Option<Renewal>,
    /// The last tool list of the shared session, whether or not lists are cached (Python's
    /// `_tools_list`). Cleared when the session changes or the cache is invalidated.
    listed: std::sync::Mutex<Option<Vec<MCPTool>>>,
}

/// Bookkeeping of opt-in session renewal. Port of `_HttpSession`.
#[derive(Default)]
struct Renewal {
    /// The shared session's server-issued id was answered with HTTP 404.
    expired: Arc<AtomicBool>,
    /// The shared session was opened by a renewal rather than by `connect()`.
    renewed: AtomicBool,
    /// Requests in flight on the shared session.
    active: Arc<AtomicUsize>,
}

impl Renewal {
    /// The renewal state a transport needs, if any.
    fn for_transport(transport: &TransportSpec) -> Option<Renewal> {
        match transport {
            TransportSpec::StreamableHttp(p) if p.renew_expired_session => Some(Renewal::default()),
            _ => None,
        }
    }

    fn reset(&self) {
        self.expired.store(false, Ordering::SeqCst);
        self.renewed.store(false, Ordering::SeqCst);
    }
}

/// A handle on the shared session that counts as an in-flight request while it is held.
struct SessionPeer {
    peer: rmcp::service::Peer<RoleClient>,
    _active: Option<ActiveRequest>,
}

impl std::ops::Deref for SessionPeer {
    type Target = rmcp::service::Peer<RoleClient>;
    fn deref(&self) -> &Self::Target {
        &self.peer
    }
}

struct ActiveRequest(Arc<AtomicUsize>);

impl ActiveRequest {
    fn new(active: &Arc<AtomicUsize>) -> Self {
        active.fetch_add(1, Ordering::SeqCst);
        ActiveRequest(active.clone())
    }
}

impl Drop for ActiveRequest {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The tool an invocation calls, as it was discovered, and the server it came from (by
/// address). Port of `_MCPInvocationTool`.
#[derive(Clone)]
pub(crate) struct MCPInvocation {
    pub(crate) server: usize,
    pub(crate) tool: MCPTool,
    /// Set for a tool bound to an agent's `tool_needs_approval` policy: the digest of the
    /// definition that policy saw. Such a call is sent once, to that definition only.
    pub(crate) approval_digest: Option<String>,
}

tokio::task_local! {
    /// The invocation in progress. Port of `_mcp_invocation_tool`.
    pub(crate) static MCP_INVOCATION: MCPInvocation;
}

/// The invocation of `tool_name` on `server`, when one is in progress.
fn current_invocation(server: usize, tool_name: &str) -> Option<MCPInvocation> {
    MCP_INVOCATION
        .try_with(|invocation| {
            (invocation.server == server && invocation.tool.name == tool_name)
                .then(|| invocation.clone())
        })
        .ok()
        .flatten()
}

/// The digest of a tool definition, as Python's `_tool_definition_digest` computes it from the
/// fields the server set. Only the fields [`MCPTool`] keeps are covered.
pub(crate) fn tool_definition_digest(tool: &MCPTool) -> String {
    let mut definition = Map::new();
    definition.insert("name".into(), Value::String(tool.name.clone()));
    if let Some(title) = &tool.title {
        definition.insert("title".into(), Value::String(title.clone()));
    }
    if let Some(description) = &tool.description {
        definition.insert("description".into(), Value::String(description.clone()));
    }
    definition.insert("inputSchema".into(), tool.input_schema.clone());
    if let Some(annotations) = &tool.annotations {
        definition.insert("annotations".into(), annotations.clone());
    }
    if let Some(meta) = &tool.meta {
        definition.insert("_meta".into(), Value::Object(meta.clone()));
    }
    crate::run_internal::tool_invocation::canonical_ascii_digest(&Value::Object(definition))
}

/// The error of an approved call whose definition the server no longer lists as approved.
const DEFINITION_UNAVAILABLE: &str =
    "Local MCP tool definition changed or is unavailable. Rediscover the tools.";

/// Logged when an approved call failed: it was sent once and may have taken effect.
const DELIVERY_UNCERTAIN: &str = "The approved MCP tool call failed and may already have \
     completed. It was not retried. Reconcile the action before making a new request.";

/// Bookkeeping that keeps concurrent `tools/list` refreshes and invalidations ordered: only the
/// newest refresh that started after the latest invalidation may publish its result. Mirrors
/// `_cache_dirty`, `_tools_cache_generation`, `_tools_refresh_sequence` and
/// `_tools_last_published_refresh_sequence`.
struct ToolsCacheState {
    dirty: bool,
    generation: u64,
    refresh_sequence: u64,
    last_published_sequence: u64,
}

impl Default for ToolsCacheState {
    fn default() -> Self {
        ToolsCacheState {
            dirty: true,
            generation: 0,
            refresh_sequence: 0,
            last_published_sequence: 0,
        }
    }
}

/// Turn an `rmcp` failure into an `AgentsError`, removing any credential it embeds.
///
/// A transport error carries the request URL, which is exactly where an MCP credential lives.
/// This is the Rust counterpart of Python's `_credential_safe_exception_group`.
fn svc_err(e: impl fmt::Display) -> AgentsError {
    AgentsError::other(redact_credentials(&format!("MCP error: {e}")))
}

/// The status code in a transport failure's text (`HTTP 503`), when it names one.
fn http_status_in(text: &str) -> Option<u16> {
    let rest = text.split("HTTP ").nth(1)?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok().filter(|code| (100..600).contains(code))
}

/// The `reqwest` error behind a failed HTTP transport call, when there is one.
///
/// `rmcp` wraps the HTTP client's error in a transport error whose text is all a caller sees;
/// the class of the failure (a refused connection, a timeout) lives in the wrapped error.
fn transport_http_cause(error: &rmcp::transport::DynamicTransportError) -> Option<&reqwest::Error> {
    use rmcp::transport::streamable_http_client::StreamableHttpError;
    if let Some(StreamableHttpError::Client(cause)) = error
        .error
        .downcast_ref::<StreamableHttpError<reqwest::Error>>()
    {
        return Some(cause);
    }
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(&*error.error);
    while let Some(err) = current {
        if let Some(cause) = err.downcast_ref::<reqwest::Error>() {
            return Some(cause);
        }
        current = err.source();
    }
    None
}

/// Turn a failed HTTP or SSE connect into the credential-free message Python raises for it.
///
/// A failure that is not a transport failure keeps its (redacted) text.
fn connect_failure(name: &str, e: rmcp::service::ClientInitializeError) -> AgentsError {
    let text = e.to_string();
    let cause = match &e {
        rmcp::service::ClientInitializeError::TransportError { error, .. } => {
            transport_http_cause(error)
        }
        _ => None,
    };
    let reason = if let Some(code) = http_status_in(&text) {
        match reqwest::StatusCode::from_u16(code)
            .ok()
            .and_then(|s| s.canonical_reason())
        {
            Some(phrase) => format!("HTTP error {code} ({phrase})"),
            None => format!("HTTP error {code}"),
        }
    } else if let Some(cause) = cause {
        if cause.is_connect() {
            "Could not reach the server.".to_string()
        } else if cause.is_timeout() {
            "Connection timeout.".to_string()
        } else {
            "Request failed.".to_string()
        }
    } else if text.contains("error sending request") || text.to_lowercase().contains("connect") {
        "Could not reach the server.".to_string()
    } else if text.to_lowercase().contains("timed out") || text.contains("Timeout") {
        "Connection timeout.".to_string()
    } else {
        return svc_err(text);
    };
    AgentsError::user(format!(
        "Failed to connect to MCP server '{name}': {reason}"
    ))
}

/// Turn a failed MCP request into the credential-free message Python raises for it.
///
/// `prefix` is the part before the reason, for example
/// `Failed to list tools from MCP server 'name'`. A transport failure is reduced to its HTTP
/// status, a lost connection, a timeout or a bare "Request failed."; the server's own
/// JSON-RPC errors keep their text.
fn request_failure(prefix: &str, e: rmcp::ServiceError) -> AgentsError {
    let reason = match &e {
        rmcp::ServiceError::McpError(_) => return svc_err(e),
        rmcp::ServiceError::Timeout { .. } => "Connection timeout.".to_string(),
        rmcp::ServiceError::TransportClosed => {
            "Connection lost. The server may have disconnected.".to_string()
        }
        other => {
            let text = other.to_string();
            let cause = match other {
                rmcp::ServiceError::TransportSend(error) => transport_http_cause(error),
                _ => None,
            };
            match http_status_in(&text) {
                Some(code) => format!("HTTP error {code}"),
                None if cause.is_some_and(reqwest::Error::is_connect) => {
                    "Connection lost. The server may have disconnected.".to_string()
                }
                None if cause.is_some_and(reqwest::Error::is_timeout) => {
                    "Connection timeout.".to_string()
                }
                None if cause.is_some() => "Request failed.".to_string(),
                None if text.to_lowercase().contains("connect") => {
                    "Connection lost. The server may have disconnected.".to_string()
                }
                None => "Request failed.".to_string(),
            }
        }
    };
    AgentsError::user(format!("{prefix}: {reason}"))
}

/// Whether a failed request should be retried on a freshly opened session.
///
/// Port of `_should_retry_in_isolated_session`: a transport that was cancelled, closed, timed
/// out or failed to send is worth a second session; a server-side JSON-RPC error is not.
fn should_retry_in_isolated_session(e: &rmcp::ServiceError) -> bool {
    // A server that reports its own request timeout (JSON-RPC code 408) is as retryable as one
    // that timed out client-side; every other server-side error is final.
    if let rmcp::ServiceError::McpError(error) = e {
        return error.code.0 == 408;
    }
    // An HTTP status is worth a second session only when the server failed (5xx); a 404 for an
    // expired session in particular is never replayed on a new one.
    if let rmcp::ServiceError::TransportSend(error) = e
        && let Some(code) = http_status_in(&error.to_string())
    {
        return code >= 500;
    }
    matches!(
        e,
        rmcp::ServiceError::TransportSend(_)
            | rmcp::ServiceError::TransportClosed
            | rmcp::ServiceError::Cancelled { .. }
            | rmcp::ServiceError::Timeout { .. }
    )
}

/// A failed `call_tool` attempt, and whether the failure came from the isolated retry.
enum CallFailure {
    /// The shared session failed and no isolated retry was attempted.
    Shared(AgentsError),
    /// The isolated retry was attempted and also failed.
    Isolated(AgentsError),
    /// The isolated session refused the call before sending it (the tool is missing or
    /// changed there); retrying cannot help.
    Refused(AgentsError),
}

impl CallFailure {
    fn into_error(self) -> AgentsError {
        match self {
            CallFailure::Shared(e) | CallFailure::Isolated(e) | CallFailure::Refused(e) => e,
        }
    }
}

impl Core {
    /// Open a new connection to the server, without touching the shared one.
    ///
    /// An `isolated` connection (an isolated retry) keeps its session id to itself and never
    /// marks the shared session expired.
    async fn build_connection(&self, isolated: bool) -> Result<Connection> {
        let client = handler::MCPClientHandler::new(self.config.message_handler.clone());
        let connection = match &self.transport {
            TransportSpec::Stdio(p) => {
                if !stdio::is_utf8_encoding(&p.encoding) {
                    return Err(AgentsError::user(format!(
                        "MCP stdio server '{}' requested encoding '{}'. The MCP stdio transport \
                         is UTF-8 only.",
                        self.log_name(),
                        p.encoding
                    )));
                }
                if p.encoding_error_handler == EncodingErrorHandler::Strict {
                    let p = p.clone();
                    let cmd = tokio::process::Command::new(&p.command).configure(move |c| {
                        c.args(&p.args);
                        c.envs(&p.env);
                        if let Some(cwd) = &p.cwd {
                            c.current_dir(cwd);
                        }
                    });
                    let transport = TokioChildProcess::new(cmd)?;
                    Connection {
                        service: client.serve(transport).await.map_err(svc_err)?,
                        child: None,
                    }
                } else {
                    let mut command = tokio::process::Command::new(&p.command);
                    command
                        .args(&p.args)
                        .envs(&p.env)
                        .stdin(std::process::Stdio::piped())
                        .stdout(std::process::Stdio::piped())
                        .kill_on_drop(true);
                    if let Some(cwd) = &p.cwd {
                        command.current_dir(cwd);
                    }
                    let mut child = command.spawn()?;
                    let stdin = child.stdin.take().ok_or_else(|| {
                        AgentsError::other("MCP stdio server has no stdin pipe".to_string())
                    })?;
                    let stdout = child.stdout.take().ok_or_else(|| {
                        AgentsError::other("MCP stdio server has no stdout pipe".to_string())
                    })?;
                    let reader = stdio::Utf8Sanitizer::new(stdout, p.encoding_error_handler);
                    Connection {
                        service: client.serve((reader, stdin)).await.map_err(svc_err)?,
                        child: Some(child),
                    }
                }
            }
            TransportSpec::StreamableHttp(p) => {
                let mut config =
                    rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig::with_uri(
                        p.url.clone(),
                    );
                let mut custom = HashMap::new();
                for (k, v) in &p.headers {
                    if k.eq_ignore_ascii_case("authorization")
                        && let Some(token) = v.strip_prefix("Bearer ")
                    {
                        config = config.auth_header(token.to_string());
                        continue;
                    }
                    let name = reqwest::header::HeaderName::from_bytes(k.as_bytes())
                        .map_err(|e| AgentsError::user(format!("Invalid header {k}: {e}")))?;
                    let value = reqwest::header::HeaderValue::from_str(v).map_err(|e| {
                        AgentsError::user(format!("Invalid header value for {k}: {e}"))
                    })?;
                    custom.insert(name, value);
                }
                config = config.custom_headers(custom);
                // Python never replays a request on a new session behind the caller's back;
                // renewal, when enabled, happens on the next operation instead.
                config = config.reinit_on_expired_session(false);
                if let Some(auth) = &p.auth
                    && let Some(value) = auth()
                {
                    config = config.auth_header(bearer_token(&value).to_string());
                }
                let http = match &p.http_client {
                    Some(c) => c.clone(),
                    None => {
                        crate::util::ensure_crypto_provider();
                        // The default client never follows a redirect, as Python's hardened
                        // `_create_default_streamable_http_client` (`follow_redirects=False`): a
                        // redirect would carry the caller's credential headers to another origin.
                        reqwest::Client::builder()
                            .connect_timeout(p.timeout)
                            .read_timeout(p.sse_read_timeout)
                            .redirect(reqwest::redirect::Policy::none())
                            .build()?
                    }
                };
                let session_slot = if isolated {
                    Arc::new(std::sync::Mutex::new(None))
                } else {
                    self.session_id.clone()
                };
                let mut client_wrapper = http::ObservedHttpClient::new(
                    http,
                    session_slot,
                    p.terminate_on_close,
                    p.ignore_initialized_notification_failure,
                );
                if let (Some(renewal), false) = (&self.renewal, isolated) {
                    client_wrapper = client_wrapper.with_expiry_flag(renewal.expired.clone());
                }
                let transport = StreamableHttpClientTransport::with_client(client_wrapper, config);
                Connection {
                    service: client
                        .serve(transport)
                        .await
                        .map_err(|e| connect_failure(&self.log_name(), e))?,
                    child: None,
                }
            }
            TransportSpec::Sse(p) => {
                let transport = sse::connect(p).await?;
                Connection {
                    service: client
                        .serve(transport)
                        .await
                        .map_err(|e| connect_failure(&self.log_name(), e))?,
                    child: None,
                }
            }
        };
        Ok(connection)
    }

    async fn connect(&self) -> Result<()> {
        // Python rejects a non-positive page limit when the server is built; the builder here
        // cannot fail, so the same error is raised before anything is opened.
        if self.config.max_list_pages == Some(0) {
            return Err(AgentsError::user(
                "max_list_pages must be a positive integer or None.",
            ));
        }
        if self
            .config
            .retry_backoff_seconds_max
            .is_some_and(|max| !max.is_finite() || max < 0.0)
        {
            return Err(AgentsError::user(
                "retry_backoff_seconds_max must be a non-negative finite number of seconds or None.",
            ));
        }
        let mut guard = self.connection.lock().await;
        if guard.is_some() {
            return Ok(());
        }
        *guard = Some(self.build_connection(false).await?);
        if let Some(renewal) = &self.renewal {
            renewal.reset();
        }
        *self.listed.lock().unwrap() = None;
        Ok(())
    }

    async fn cleanup(&self) -> Result<()> {
        let mut guard = self.connection.lock().await;
        if let Some(c) = guard.take() {
            c.close().await;
        }
        if let Ok(mut slot) = self.session_id.lock() {
            *slot = None;
        }
        if let Some(renewal) = &self.renewal {
            renewal.reset();
        }
        *self.listed.lock().unwrap() = None;
        Ok(())
    }

    /// Whether the shared session expired and must not be retried.
    fn session_expired(&self) -> bool {
        self.renewal
            .as_ref()
            .is_some_and(|r| r.expired.load(Ordering::SeqCst))
    }

    /// Forget every tool list: the session they came from is gone.
    async fn forget_tools(&self) {
        {
            let mut state = self.cache_state.lock().unwrap();
            state.generation += 1;
            state.dirty = true;
        }
        *self.tools_cache.lock().await = None;
        *self.listed.lock().unwrap() = None;
    }

    /// Replace an expired shared session with a new one. Port of the renewal in
    /// `_session_for_request`: refused while a request is in flight, and a failed attempt
    /// leaves the session expired so the next operation tries again.
    async fn renew(&self, renewal: &Renewal, guard: &mut Option<Connection>) -> Result<()> {
        if renewal.active.load(Ordering::SeqCst) > 0 {
            return Err(AgentsError::user(
                "Cannot renew the MCP session while requests are in flight.",
            ));
        }
        if let Some(old) = guard.take() {
            old.close().await;
        }
        if let Ok(mut slot) = self.session_id.lock() {
            *slot = None;
        }
        self.forget_tools().await;
        *guard = Some(self.build_connection(false).await?);
        renewal.expired.store(false, Ordering::SeqCst);
        renewal.renewed.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// The server name with URL credentials, query and fragment removed.
    fn log_name(&self) -> String {
        get_mcp_server_log_name(&self.name)
    }

    fn operation_prefix(&self, operation: &str) -> String {
        format!("Failed to {operation} on MCP server '{}'", self.log_name())
    }

    fn call_prefix(&self, params: &rmcp::model::CallToolRequestParams) -> String {
        format!(
            "Failed to call tool '{}' on MCP server '{}'",
            params.name,
            self.log_name()
        )
    }

    fn timeout_error(&self) -> AgentsError {
        AgentsError::other(format!("MCP request to '{}' timed out", self.log_name()))
    }

    async fn with_timeout<T>(
        &self,
        fut: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        match self.config.client_session_timeout {
            Some(d) if !d.is_zero() => tokio::time::timeout(d, fut)
                .await
                .unwrap_or_else(|_| Err(self.timeout_error())),
            _ => fut.await,
        }
    }

    /// A handle on the live session that does not hold the connection lock, so requests run
    /// concurrently on one session as they do in Python (a slow tool call must not queue every
    /// other request behind it). An expired session is renewed first, when renewal is enabled.
    async fn peer(&self) -> Result<SessionPeer> {
        let mut guard = self.connection.lock().await;
        if let Some(renewal) = &self.renewal
            && renewal.expired.load(Ordering::SeqCst)
        {
            self.renew(renewal, &mut guard).await?;
        }
        let Some(connection) = guard.as_ref() else {
            return Err(AgentsError::user(
                "Server not initialized. Make sure you call `connect()` first.".to_string(),
            ));
        };
        Ok(SessionPeer {
            peer: connection.service.peer().clone(),
            _active: self.renewal.as_ref().map(|r| ActiveRequest::new(&r.active)),
        })
    }

    /// Whether the retry budget is unlimited (Python's `max_retry_attempts == -1`).
    fn unlimited_retries(&self) -> bool {
        self.config.max_retry_attempts < 0
    }

    /// Wait out the backoff for the `n`-th retry already taken.
    async fn backoff(&self, taken: u32) {
        tokio::time::sleep(backoff_delay(
            self.config.retry_backoff_seconds_base,
            self.config.retry_backoff_seconds_max,
            taken,
        ))
        .await;
    }

    fn log_retry(&self, e: &AgentsError) {
        crate::logger::log_tool_action_warning(
            &get_mcp_server_log_message("Retrying failed request to MCP server", &self.name),
            e,
        );
    }

    /// Run `f`, retrying a failure while the budget lasts. `attempt` counts the retries already
    /// taken, so several calls that pass the same counter (the pages of one listing) draw on one
    /// budget, as Python's single `_run_with_retries` around the whole page loop does.
    async fn retry<T, F, Fut>(&self, attempt: &mut i32, mut f: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T>>,
    {
        loop {
            match self.with_timeout(f()).await {
                Ok(v) => return Ok(v),
                // A request the server answered with "session expired" is not retried.
                Err(e) if self.session_expired() => return Err(e),
                Err(e) if self.unlimited_retries() || *attempt < self.config.max_retry_attempts => {
                    self.log_retry(&e);
                    self.backoff((*attempt).max(0) as u32).await;
                    *attempt = attempt.saturating_add(1);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Decide whether a paginated list continues, bounded by `max_list_pages`.
    ///
    /// Returns the next cursor, or `None` when the listing is complete. A server that repeats a
    /// cursor, or one that still has pages left when the page budget runs out, fails the call
    /// rather than returning a partial list.
    ///
    /// `operation` is `tools` or `prompts`; the messages are the ones Python raises, which
    /// deliberately name neither the cursor nor the page payload.
    fn check_pagination(
        &self,
        next: Option<String>,
        previous: Option<String>,
        pages: usize,
        operation: &str,
    ) -> Result<Option<String>> {
        let Some(next) = next.filter(|c| !c.is_empty()) else {
            return Ok(None);
        };
        if previous.as_deref() == Some(next.as_str()) {
            return Err(AgentsError::user(format!(
                "MCP server '{}' returned a repeated cursor while listing {operation}.",
                self.log_name()
            )));
        }
        if self.config.max_list_pages.is_some_and(|max| pages >= max) {
            let subject = if operation == "tools" {
                "MCP tool listing"
            } else {
                "MCP prompt listing"
            };
            return Err(AgentsError::user(format!(
                "{subject} exceeded max_list_pages. Increase max_list_pages to allow more \
                 pages, or check the server pagination."
            )));
        }
        Ok(Some(next))
    }

    async fn list_tools(&self) -> Result<Vec<MCPTool>> {
        // Python checks for a session before it consults the cache, so a disconnected server
        // never answers from a stale list (and an expired one is renewed first).
        drop(self.peer().await?);
        if self.config.cache_tools_list
            && !self.cache_state.lock().unwrap().dirty
            && let Some(t) = self.tools_cache.lock().await.clone()
        {
            return Ok(t);
        }
        let refresh = self.start_refresh();
        // A failed page is retried alone, so a transient failure on page N never refetches the
        // pages already read; the retries of every page draw on one budget.
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        let mut pages = 0usize;
        let mut retries_taken: i32 = 0;
        loop {
            let page_cursor = cursor.clone();
            let page = self
                .retry(&mut retries_taken, || async {
                    let s = self.peer().await?;
                    s.list_tools(page_cursor.clone().map(|c| {
                        rmcp::model::PaginatedRequestParams::default().with_cursor(Some(c))
                    }))
                    .await
                    .map_err(|e| {
                        request_failure(
                            &format!("Failed to list tools from MCP server '{}'", self.log_name()),
                            e,
                        )
                    })
                })
                .await?;
            pages += 1;
            out.extend(
                page.tools
                    .iter()
                    .filter_map(|t| serde_json::to_value(t).ok())
                    .filter_map(|v| MCPTool::from_value(&v)),
            );
            let next = page.next_cursor.map(|c| c.to_string());
            match self.check_pagination(next, cursor, pages, "tools")? {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        self.publish_tools(refresh, &out).await;
        Ok(out)
    }

    /// Reserve a place for a new tool listing: `(cache generation, refresh sequence)`.
    fn start_refresh(&self) -> (u64, u64) {
        let mut state = self.cache_state.lock().unwrap();
        state.refresh_sequence += 1;
        (state.generation, state.refresh_sequence)
    }

    /// Publish a listing started with [`Self::start_refresh`], unless the tools were invalidated
    /// or a newer listing was published since.
    async fn publish_tools(&self, (generation, sequence): (u64, u64), tools: &[MCPTool]) {
        // Holding the cache lock across the check keeps two publishers from interleaving.
        let mut cache = self.tools_cache.lock().await;
        let mut state = self.cache_state.lock().unwrap();
        if generation == state.generation && sequence > state.last_published_sequence {
            if self.config.cache_tools_list {
                *cache = Some(tools.to_vec());
            }
            state.dirty = false;
            *self.listed.lock().unwrap() = Some(tools.to_vec());
            state.last_published_sequence = sequence;
        }
    }

    /// Every tool listed on `peer`, page by page, without retries or caching: the listing an
    /// isolated retry checks its tool against.
    async fn list_tools_on(&self, peer: &rmcp::service::Peer<RoleClient>) -> Result<Vec<MCPTool>> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        let mut pages = 0usize;
        loop {
            let params = cursor
                .clone()
                .map(|c| rmcp::model::PaginatedRequestParams::default().with_cursor(Some(c)));
            let page = self
                .with_timeout(async {
                    peer.list_tools(params)
                        .await
                        .map_err(|e| request_failure(&self.operation_prefix("list tools"), e))
                })
                .await?;
            pages += 1;
            out.extend(
                page.tools
                    .iter()
                    .filter_map(|t| serde_json::to_value(t).ok())
                    .filter_map(|v| MCPTool::from_value(&v)),
            );
            let next = page.next_cursor.map(|c| c.to_string());
            match self.check_pagination(next, cursor, pages, "tools")? {
                Some(next) => cursor = Some(next),
                None => return Ok(out),
            }
        }
    }

    /// Check a call against the tool list of a renewed (or isolated) session. Port of
    /// `_check_renewed_tool`: the tool must be listed exactly once, unchanged from the
    /// definition the agent discovered, and the arguments must satisfy its schema.
    fn check_renewed_tool(
        &self,
        tools: &[MCPTool],
        tool_name: &str,
        arguments: Option<&Map<String, Value>>,
        invocation: Option<&MCPInvocation>,
    ) -> Result<()> {
        let mut matching = tools.iter().filter(|t| t.name == tool_name);
        let Some(current) = matching.next() else {
            return Err(AgentsError::user(
                "Tool is not available in the renewed MCP session.",
            ));
        };
        if matching.next().is_some() {
            return Err(AgentsError::user(
                "Tool definition is ambiguous. Rediscover MCP tools.",
            ));
        }
        if let Some(invocation) = invocation {
            let expected = match &invocation.approval_digest {
                Some(digest) => digest.clone(),
                None => tool_definition_digest(&invocation.tool),
            };
            if expected != tool_definition_digest(current) {
                return Err(AgentsError::user(
                    "Tool definition changed. Rediscover MCP tools.",
                ));
            }
        }
        self.check_required_parameters(current, tool_name, arguments)
    }

    /// Reject a call that omits a parameter the cached tool schema requires, before any request
    /// is sent. Port of `_validate_required_parameters`: it only applies while the tool list is
    /// cached and the tool is in it.
    async fn validate_required_parameters(
        &self,
        tool_name: &str,
        arguments: Option<&Map<String, Value>>,
    ) -> Result<()> {
        let cache = self.tools_cache.lock().await;
        if self.cache_state.lock().unwrap().dirty {
            return Ok(());
        }
        let Some(tool) = cache
            .as_ref()
            .and_then(|tools| tools.iter().find(|t| t.name == tool_name))
        else {
            return Ok(());
        };
        self.check_required_parameters(tool, tool_name, arguments)
    }

    /// Reject `arguments` that omit a parameter `tool`'s schema requires.
    fn check_required_parameters(
        &self,
        tool: &MCPTool,
        tool_name: &str,
        arguments: Option<&Map<String, Value>>,
    ) -> Result<()> {
        let Some(required) = tool
            .input_schema
            .get("required")
            .and_then(Value::as_array)
            .filter(|r| !r.is_empty())
        else {
            return Ok(());
        };
        let mut missing: Vec<&str> = required
            .iter()
            .filter_map(Value::as_str)
            .filter(|name| arguments.is_none_or(|a| !a.contains_key(*name)))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        Err(AgentsError::user(format!(
            "Failed to call tool '{tool_name}' on MCP server '{}': missing required parameters: {}",
            self.log_name(),
            missing.join(", ")
        )))
    }

    async fn call_tool(
        &self,
        tool_name: &str,
        arguments: Option<Map<String, Value>>,
        meta: Option<Map<String, Value>>,
        invocation: Option<MCPInvocation>,
    ) -> Result<Value> {
        // Renew first, so a renewed session is checked below.
        drop(self.peer().await?);
        let approved = invocation.as_ref().and_then(|i| i.approval_digest.clone());
        match &self.renewal {
            // An approved call checks the session's listing itself, digest first.
            Some(renewal) if renewal.renewed.load(Ordering::SeqCst) && approved.is_some() => {}
            Some(renewal) if renewal.renewed.load(Ordering::SeqCst) => {
                let tools = match self.current_listing() {
                    Some(tools) => tools,
                    None => self.list_tools().await?,
                };
                self.check_renewed_tool(
                    &tools,
                    tool_name,
                    arguments.as_ref(),
                    invocation.as_ref(),
                )?;
            }
            _ => {
                self.validate_required_parameters(tool_name, arguments.as_ref())
                    .await?;
            }
        }
        let mut req = json!({"name": tool_name});
        if let Some(a) = arguments {
            req["arguments"] = Value::Object(a);
        }
        if let Some(m) = meta {
            req["_meta"] = Value::Object(m);
        }
        let params: rmcp::model::CallToolRequestParams = serde_json::from_value(req)?;
        if let (Some(digest), Some(invocation)) = (approved, invocation.as_ref()) {
            return self.call_approved_tool(&params, &digest, invocation).await;
        }

        // Port of `call_tool`'s retry loop: the budget counts retries, not backoffs, and a
        // failed isolated retry charges the budget on its own.
        let unlimited = self.unlimited_retries();
        let mut retries_used: i32 = 0;
        let mut backoffs_taken: u32 = 0;
        let mut first_attempt = true;
        loop {
            if !first_attempt && !unlimited {
                retries_used += 1;
            }
            let allow_isolated_retry = unlimited || retries_used < self.config.max_retry_attempts;
            match self
                .call_tool_once(&params, allow_isolated_retry, invocation.as_ref())
                .await
            {
                Ok(value) => return Ok(value),
                Err(failure) => {
                    if matches!(failure, CallFailure::Isolated(_)) {
                        retries_used += 1;
                    }
                    // A call answered with "session expired", or refused before it was sent,
                    // is never retried.
                    if self.session_expired()
                        || matches!(failure, CallFailure::Refused(_))
                        || (!unlimited && retries_used >= self.config.max_retry_attempts)
                    {
                        return Err(failure.into_error());
                    }
                    let error = failure.into_error();
                    self.log_retry(&error);
                    self.backoff(backoffs_taken).await;
                    backoffs_taken = backoffs_taken.saturating_add(1);
                }
            }
            first_attempt = false;
        }
    }

    /// The last tool list of the shared session, unless it was invalidated since.
    fn current_listing(&self) -> Option<Vec<MCPTool>> {
        if self.cache_state.lock().unwrap().dirty {
            return None;
        }
        self.listed.lock().unwrap().clone()
    }

    /// Call a tool bound to an agent's approval policy. Port of the approved-call path of
    /// `call_tool` and `_call_tool_with_session`.
    ///
    /// The call goes out once, on the shared session, and only when that session lists exactly
    /// one tool of this name with the approved definition (a missing or invalidated listing is
    /// fetched first). It is never retried or replayed on an isolated session: a failure can
    /// follow a call the server already carried out.
    async fn call_approved_tool(
        &self,
        params: &rmcp::model::CallToolRequestParams,
        digest: &str,
        invocation: &MCPInvocation,
    ) -> Result<Value> {
        let matches = |tools: &[MCPTool]| {
            let mut listed = tools.iter().filter(|t| t.name == params.name);
            matches!(
                (listed.next(), listed.next()),
                (Some(tool), None) if tool_definition_digest(tool) == digest
            )
        };
        let peer = self.peer().await?;
        if self.current_listing().is_none() {
            // Listed on this session, bypassing any cache. Nothing was sent yet, so a failed
            // listing is reported as it is.
            let refresh = self.start_refresh();
            let tools = self.with_timeout(self.list_tools_on(&peer)).await?;
            self.publish_tools(refresh, &tools).await;
        }
        // The session's current listing decides: one invalidated meanwhile, or an expired
        // session, refuses the call.
        let Some(listed) = self
            .current_listing()
            .filter(|tools| matches(tools) && !self.session_expired())
        else {
            return Err(AgentsError::user(DEFINITION_UNAVAILABLE));
        };
        if self
            .renewal
            .as_ref()
            .is_some_and(|r| r.renewed.load(Ordering::SeqCst))
        {
            let arguments = params.arguments.clone();
            self.check_renewed_tool(&listed, &params.name, arguments.as_ref(), Some(invocation))?;
        }
        let outcome = self
            .with_timeout(async {
                peer.call_tool(params.clone()).await.map_err(|e| match e {
                    rmcp::ServiceError::Cancelled { .. } => {
                        AgentsError::mcp_tool_cancelled(format!(
                            "{}: tool execution was cancelled.",
                            self.call_prefix(params)
                        ))
                    }
                    e => request_failure(&self.call_prefix(params), e),
                })
            })
            .await;
        match outcome {
            Ok(result) => Ok(serde_json::to_value(result)?),
            Err(error) => {
                log::warn!(target: crate::logger::LOG_TARGET, "{DELIVERY_UNCERTAIN}");
                Err(error)
            }
        }
    }

    /// One `call_tool` attempt on the shared session, with an optional retry on a fresh one.
    ///
    /// Port of `_call_tool_with_isolated_retry`: a transport failure can mean the shared
    /// session itself is unusable, so the call is replayed once against a connection opened
    /// only for it, which is then closed. The shared session is left untouched either way.
    async fn call_tool_once(
        &self,
        params: &rmcp::model::CallToolRequestParams,
        allow_isolated_retry: bool,
        invocation: Option<&MCPInvocation>,
    ) -> std::result::Result<Value, CallFailure> {
        /// What the shared session produced, before the isolated retry is decided.
        enum SharedOutcome {
            Done(rmcp::model::CallToolResult),
            NeedsIsolation,
            Failed(AgentsError),
        }

        let attempt = async {
            let s = match self.peer().await {
                Ok(peer) => peer,
                Err(e) => return SharedOutcome::Failed(e),
            };
            match s.call_tool(params.clone()).await {
                Ok(result) => SharedOutcome::Done(result),
                Err(e)
                    if allow_isolated_retry
                        && !self.session_expired()
                        && should_retry_in_isolated_session(&e) =>
                {
                    SharedOutcome::NeedsIsolation
                }
                Err(rmcp::ServiceError::Cancelled { .. }) => {
                    SharedOutcome::Failed(AgentsError::mcp_tool_cancelled(format!(
                        "{}: tool execution was cancelled.",
                        self.call_prefix(params)
                    )))
                }
                Err(e) => SharedOutcome::Failed(request_failure(&self.call_prefix(params), e)),
            }
        };
        let outcome = match self.config.client_session_timeout {
            Some(d) if !d.is_zero() => match tokio::time::timeout(d, attempt).await {
                Ok(outcome) => outcome,
                // A client-side timeout is one of Python's isolation triggers too.
                Err(_) if allow_isolated_retry => SharedOutcome::NeedsIsolation,
                Err(_) => SharedOutcome::Failed(self.timeout_error()),
            },
            _ => attempt.await,
        };
        match outcome {
            SharedOutcome::Done(result) => {
                return serde_json::to_value(result)
                    .map_err(|e| CallFailure::Shared(AgentsError::from(e)));
            }
            SharedOutcome::Failed(e) => return Err(CallFailure::Shared(e)),
            SharedOutcome::NeedsIsolation => {}
        }
        let connection = self
            .build_connection(true)
            .await
            .map_err(CallFailure::Isolated)?;
        // With renewal, the isolated session is a new session too: the tool must be there,
        // unchanged, before it is called. Port of `_call_tool_on_isolated_session`.
        if let Some(renewal) = &self.renewal
            && (renewal.renewed.load(Ordering::SeqCst) || invocation.is_some())
        {
            let peer = connection.service.peer().clone();
            let arguments = params.arguments.clone();
            let checked = match self.list_tools_on(&peer).await {
                Ok(tools) => self
                    .check_renewed_tool(&tools, &params.name, arguments.as_ref(), invocation)
                    .map_err(CallFailure::Refused),
                Err(e) => Err(CallFailure::Isolated(e)),
            };
            if let Err(failure) = checked {
                connection.close().await;
                return Err(failure);
            }
        }
        let outcome = self
            .with_timeout(async {
                connection
                    .service
                    .call_tool(params.clone())
                    .await
                    .map_err(|e| match e {
                        rmcp::ServiceError::Cancelled { .. } => {
                            AgentsError::mcp_tool_cancelled(format!(
                                "{}: tool execution was cancelled.",
                                self.call_prefix(params)
                            ))
                        }
                        e => request_failure(&self.call_prefix(params), e),
                    })
            })
            .await;
        connection.close().await;
        match outcome {
            Ok(result) => serde_json::to_value(result)
                .map_err(|e| CallFailure::Isolated(AgentsError::from(e))),
            Err(e) => Err(CallFailure::Isolated(e)),
        }
    }

    async fn list_prompts(&self) -> Result<Vec<Value>> {
        let mut out: Vec<Value> = Vec::new();
        let mut cursor: Option<String> = None;
        let mut pages = 0usize;
        loop {
            let s = self.peer().await?;
            let params = cursor
                .clone()
                .map(|c| rmcp::model::PaginatedRequestParams::default().with_cursor(Some(c)));
            let page = self
                .with_timeout(async {
                    s.list_prompts(params)
                        .await
                        .map_err(|e| request_failure(&self.operation_prefix("list prompts"), e))
                })
                .await?;
            pages += 1;
            out.extend(
                page.prompts
                    .iter()
                    .filter_map(|p| serde_json::to_value(p).ok()),
            );
            let next = page.next_cursor.map(|c| c.to_string());
            match self.check_pagination(next, cursor, pages, "prompts")? {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(out)
    }

    async fn list_resources(&self, cursor: Option<&str>) -> Result<Value> {
        let s = self.peer().await?;
        let params = cursor.map(|c| {
            rmcp::model::PaginatedRequestParams::default().with_cursor(Some(c.to_string()))
        });
        let result = self
            .with_timeout(async {
                s.list_resources(params)
                    .await
                    .map_err(|e| request_failure(&self.operation_prefix("list resources"), e))
            })
            .await?;
        Ok(serde_json::to_value(result)?)
    }

    async fn list_resource_templates(&self, cursor: Option<&str>) -> Result<Value> {
        let s = self.peer().await?;
        let params = cursor.map(|c| {
            rmcp::model::PaginatedRequestParams::default().with_cursor(Some(c.to_string()))
        });
        let result = self
            .with_timeout(async {
                s.list_resource_templates(params).await.map_err(|e| {
                    request_failure(&self.operation_prefix("list resource templates"), e)
                })
            })
            .await?;
        Ok(serde_json::to_value(result)?)
    }

    async fn read_resource(&self, uri: &str) -> Result<Value> {
        let params: rmcp::model::ReadResourceRequestParams =
            serde_json::from_value(json!({"uri": uri}))?;
        let s = self.peer().await?;
        let result = self
            .with_timeout(async {
                s.read_resource(params)
                    .await
                    .map_err(|e| request_failure(&self.operation_prefix("read resource"), e))
            })
            .await?;
        Ok(serde_json::to_value(result)?)
    }

    async fn server_initialize_result(&self) -> Option<Value> {
        let guard = self.connection.lock().await;
        let info = guard.as_ref()?.service.peer_info()?;
        serde_json::to_value(&*info).ok()
    }

    async fn get_prompt(
        &self,
        name: &str,
        arguments: Option<BTreeMap<String, String>>,
    ) -> Result<Value> {
        let mut req = json!({"name": name});
        if let Some(a) = arguments {
            req["arguments"] = json!(a);
        }
        let params: rmcp::model::GetPromptRequestParams = serde_json::from_value(req)?;
        let s = self.peer().await?;
        let r = self
            .with_timeout(async {
                s.get_prompt(params)
                    .await
                    .map_err(|e| request_failure(&self.operation_prefix("get prompt"), e))
            })
            .await?;
        Ok(serde_json::to_value(r)?)
    }
}

macro_rules! mcp_server_type {
    ($ty:ident, $params:ident, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        pub struct $ty {
            core: Core,
        }

        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($ty))
                    .field("name", &self.core.name)
                    .field("config", &self.core.config)
                    .finish_non_exhaustive()
            }
        }

        impl $ty {
            /// Create the server with default settings.
            pub fn new(name: impl Into<String>, params: $params) -> Self {
                $ty {
                    core: Core {
                        name: name.into(),
                        renewal: Renewal::for_transport(&TransportSpec::$variant(params.clone())),
                        listed: std::sync::Mutex::new(None),
                        transport: TransportSpec::$variant(params),
                        config: MCPServerConfig::default(),
                        connection: Mutex::new(None),
                        tools_cache: Mutex::new(None),
                        cache_state: std::sync::Mutex::new(ToolsCacheState::default()),
                        session_id: Arc::new(std::sync::Mutex::new(None)),
                    },
                }
            }

            /// The invocation of `tool_name` on this server in progress, if any.
            fn invocation(&self, tool_name: &str) -> Option<MCPInvocation> {
                current_invocation(self as *const Self as *const () as usize, tool_name)
            }

            /// Replace all settings.
            pub fn with_config(mut self, config: MCPServerConfig) -> Self {
                self.core.config = config;
                self
            }

            /// Cache the tool list.
            pub fn with_cache_tools_list(mut self, cache: bool) -> Self {
                self.core.config.cache_tools_list = cache;
                self
            }

            /// Expose a subset of tools.
            pub fn with_tool_filter(mut self, filter: ToolFilter) -> Self {
                self.core.config.tool_filter = filter;
                self
            }

            /// Approval policy.
            pub fn with_require_approval(mut self, policy: RequireApproval) -> Self {
                self.core.config.require_approval = policy;
                self
            }

            /// Timeout of each request (`None` disables it).
            pub fn with_client_session_timeout(mut self, timeout: Option<Duration>) -> Self {
                self.core.config.client_session_timeout = timeout;
                self
            }

            /// Retry `list_tools` and `call_tool`. A negative value retries forever.
            pub fn with_max_retry_attempts(mut self, attempts: i32) -> Self {
                self.core.config.max_retry_attempts = attempts;
                self
            }

            /// Receive every notification the server sends. Mirrors `message_handler`.
            pub fn with_message_handler<F>(mut self, handler: F) -> Self
            where
                F: Fn(&Value) + Send + Sync + 'static,
            {
                self.core.config.message_handler = Some(Arc::new(handler));
                self
            }

            /// Apply the per-server tool policy for runs whose context type is `C`.
            pub fn with_tool_policy<C: Send + Sync + 'static>(
                mut self,
                policy: MCPToolPolicy<C>,
            ) -> Self {
                self.core.config.tool_policy = Some(Arc::new(policy));
                self
            }

            /// Cap the exponential retry backoff (`None` leaves it uncapped).
            pub fn with_retry_backoff_seconds_max(mut self, seconds: Option<f64>) -> Self {
                self.core.config.retry_backoff_seconds_max = seconds;
                self
            }

            /// Bound the pages fetched by one automatic `list_tools`/`list_prompts` call.
            pub fn with_max_list_pages(mut self, pages: Option<usize>) -> Self {
                self.core.config.max_list_pages = pages;
                self
            }

            /// Prefer structured content in tool results.
            pub fn with_use_structured_content(mut self, use_structured: bool) -> Self {
                self.core.config.use_structured_content = use_structured;
                self
            }

            /// Produce protocol-level request metadata (`_meta`) for every tool call.
            pub fn with_tool_meta_resolver<F>(mut self, resolver: F) -> Self
            where
                F: Fn(&MCPToolMetaContext) -> Option<Map<String, Value>> + Send + Sync + 'static,
            {
                self.core.config.tool_meta_resolver = Some(Arc::new(resolver));
                self
            }
        }

        #[async_trait]
        impl MCPServer for $ty {
            fn name(&self) -> &str {
                &self.core.name
            }
            fn config(&self) -> &MCPServerConfig {
                &self.core.config
            }
            async fn connect(&self) -> Result<()> {
                self.core.connect().await
            }
            async fn cleanup(&self) -> Result<()> {
                self.core.cleanup().await
            }
            async fn list_tools(&self) -> Result<Vec<MCPTool>> {
                self.core.list_tools().await
            }
            async fn call_tool(
                &self,
                tool_name: &str,
                arguments: Option<Map<String, Value>>,
            ) -> Result<Value> {
                let invocation = self.invocation(tool_name);
                self.core
                    .call_tool(tool_name, arguments, None, invocation)
                    .await
            }
            async fn call_tool_with_meta(
                &self,
                tool_name: &str,
                arguments: Option<Map<String, Value>>,
                meta: Option<Map<String, Value>>,
            ) -> Result<Value> {
                let invocation = self.invocation(tool_name);
                self.core
                    .call_tool(tool_name, arguments, meta, invocation)
                    .await
            }
            async fn cached_tools(&self) -> Option<Vec<MCPTool>> {
                self.core.tools_cache.lock().await.clone()
            }
            async fn server_initialize_result(&self) -> Option<Value> {
                self.core.server_initialize_result().await
            }
            async fn session_id(&self) -> Option<String> {
                self.core.session_id.lock().ok()?.clone()
            }
            async fn list_resources(&self, cursor: Option<&str>) -> Result<Value> {
                self.core.list_resources(cursor).await
            }
            async fn list_resource_templates(&self, cursor: Option<&str>) -> Result<Value> {
                self.core.list_resource_templates(cursor).await
            }
            async fn read_resource(&self, uri: &str) -> Result<Value> {
                self.core.read_resource(uri).await
            }
            async fn list_prompts(&self) -> Result<Vec<Value>> {
                self.core.list_prompts().await
            }
            async fn get_prompt(
                &self,
                name: &str,
                arguments: Option<BTreeMap<String, String>>,
            ) -> Result<Value> {
                self.core.get_prompt(name, arguments).await
            }
            async fn invalidate_tools_cache(&self) {
                // The last list stays visible through `cached_tools`, but is never served or
                // trusted for validation again; a refresh already in flight cannot publish.
                let mut state = self.core.cache_state.lock().unwrap();
                state.generation += 1;
                state.dirty = true;
                *self.core.listed.lock().unwrap() = None;
            }
        }
    };
}

mcp_server_type!(
    MCPServerStdio,
    MCPServerStdioParams,
    Stdio,
    "An MCP server launched as a subprocess and spoken to over stdin/stdout."
);
mcp_server_type!(
    MCPServerStreamableHttp,
    MCPServerStreamableHttpParams,
    StreamableHttp,
    "An MCP server reached over the Streamable HTTP transport."
);
mcp_server_type!(
    MCPServerSse,
    MCPServerSseParams,
    Sse,
    "An MCP server reached over the deprecated HTTP+SSE transport."
);

/// Connects several servers and exposes the ones that connected.
///
/// Python runs every server on its own worker task because anyio requires a transport's
/// connect and cleanup to happen in the same task. tokio and `rmcp` have no such requirement,
/// so connect and cleanup run directly here; parallel connect is expressed with `join_all`
/// rather than a per-server command queue.
///
/// The lifecycle rules match `agents.mcp.manager.MCPServerManager`: a server that is already
/// connected is not connected again, a retry cleans the previous attempt up first and skips a
/// server whose cleanup failed, and a strict connect failure cleans up everything it opened
/// before returning.
#[derive(Debug)]
pub struct MCPServerManager {
    servers: Vec<Arc<dyn MCPServer>>,
    active: Vec<Arc<dyn MCPServer>>,
    failed: Vec<(Arc<dyn MCPServer>, String)>,
    cleanup_errors: Vec<(Arc<dyn MCPServer>, String)>,
    /// Identities (by `Arc` pointer) of the servers whose `connect` succeeded and whose
    /// `cleanup` has not run since. Mirrors Python's `_connected_servers`.
    connected: HashSet<usize>,
    strict: bool,
    drop_failed_servers: bool,
    connect_in_parallel: bool,
    connect_timeout: Option<Duration>,
    cleanup_timeout: Option<Duration>,
}

/// The identity of a server, as the manager tracks it: the `Arc`'s address.
fn server_id(server: &Arc<dyn MCPServer>) -> usize {
    Arc::as_ptr(server) as *const () as usize
}

impl MCPServerManager {
    /// Manage `servers` (duplicates by pointer are kept once).
    pub fn new(servers: Vec<Arc<dyn MCPServer>>) -> Self {
        let mut seen = HashSet::new();
        let servers: Vec<Arc<dyn MCPServer>> = servers
            .into_iter()
            .filter(|s| seen.insert(server_id(s)))
            .collect();
        MCPServerManager {
            // Python exposes every managed server until a connection attempt has been made.
            active: servers.clone(),
            servers,
            failed: Vec::new(),
            cleanup_errors: Vec::new(),
            connected: HashSet::new(),
            strict: false,
            drop_failed_servers: true,
            connect_in_parallel: false,
            connect_timeout: Some(Duration::from_secs(10)),
            cleanup_timeout: Some(Duration::from_secs(10)),
        }
    }

    /// Fail on the first connection error.
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Change the strict flag after construction, as Python's `manager.strict = ...` does.
    pub fn set_strict(&mut self, strict: bool) {
        self.strict = strict;
    }

    /// Whether the manager fails on the first connection error.
    pub fn is_strict(&self) -> bool {
        self.strict
    }

    /// Whether [`MCPServerManager::active_servers`] hides servers that failed to connect
    /// (the default). With `false`, every managed server stays active.
    ///
    /// Mirrors Python's `drop_failed_servers`.
    pub fn with_drop_failed_servers(mut self, drop_failed: bool) -> Self {
        self.drop_failed_servers = drop_failed;
        self
    }

    /// Whether failed servers are hidden from [`MCPServerManager::active_servers`].
    pub fn drops_failed_servers(&self) -> bool {
        self.drop_failed_servers
    }

    /// Connect every server concurrently instead of one after another.
    ///
    /// The active and failed lists keep the manager's server order either way, so a run is
    /// reproducible; in strict mode the first failure in that order is the one returned.
    pub fn with_connect_in_parallel(mut self, parallel: bool) -> Self {
        self.connect_in_parallel = parallel;
        self
    }

    /// Connection timeout per server.
    pub fn with_connect_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Cleanup timeout per server (`None` waits indefinitely).
    pub fn with_cleanup_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.cleanup_timeout = timeout;
        self
    }

    /// The connection timeout in force, as Python's `connect_timeout_seconds` property.
    pub fn connect_timeout(&self) -> Option<Duration> {
        self.connect_timeout
    }

    /// The cleanup timeout in force, as Python's `cleanup_timeout_seconds` property.
    pub fn cleanup_timeout(&self) -> Option<Duration> {
        self.cleanup_timeout
    }

    /// Change the connection timeout after construction.
    pub fn set_connect_timeout(&mut self, timeout: Option<Duration>) {
        self.connect_timeout = timeout;
    }

    /// Change the cleanup timeout after construction.
    pub fn set_cleanup_timeout(&mut self, timeout: Option<Duration>) {
        self.cleanup_timeout = timeout;
    }

    /// Reject a zero lifecycle timeout, as Python's constructor does with a `ValueError`.
    /// A [`Duration`] cannot be negative, NaN or infinite, so zero is the only unsupported value.
    /// Checked before any server is touched by [`MCPServerManager::connect_all`] and
    /// [`MCPServerManager::reconnect`].
    fn validate_lifecycle_timeouts(&self) -> Result<()> {
        for (name, timeout) in [
            ("connect_timeout_seconds", self.connect_timeout),
            ("cleanup_timeout_seconds", self.cleanup_timeout),
        ] {
            if timeout.is_some_and(|d| d.is_zero()) {
                return Err(AgentsError::user(format!(
                    "{name} must be a positive finite number of seconds or None."
                )));
            }
        }
        Ok(())
    }

    async fn connect_one(timeout: Option<Duration>, s: &Arc<dyn MCPServer>) -> Result<()> {
        match timeout {
            Some(d) => tokio::time::timeout(d, s.connect()).await.map_err(|_| {
                AgentsError::other(format!(
                    "Timed out connecting to MCP server '{}'",
                    get_mcp_server_log_name(s.name())
                ))
            })?,
            None => s.connect().await,
        }
    }

    async fn cleanup_one(timeout: Option<Duration>, s: &Arc<dyn MCPServer>) -> Result<()> {
        match timeout {
            Some(d) => tokio::time::timeout(d, s.cleanup())
                .await
                .unwrap_or_else(|_| {
                    Err(AgentsError::other(format!(
                        "Timed out cleaning up MCP server '{}'",
                        get_mcp_server_log_name(s.name())
                    )))
                }),
            None => s.cleanup().await,
        }
    }

    /// Forget a server's recorded failure, as Python does when a retry connects.
    fn clear_failure(&mut self, id: usize) {
        self.failed.retain(|(s, _)| server_id(s) != id);
        self.cleanup_errors.retain(|(s, _)| server_id(s) != id);
    }

    fn record_connect_failure(&mut self, s: &Arc<dyn MCPServer>, e: &AgentsError) {
        crate::logger::log_tool_action_error(
            &get_mcp_server_log_message("Failed to connect MCP server", s.name()),
            e,
        );
        let id = server_id(s);
        self.failed
            .retain(|(existing, _)| server_id(existing) != id);
        self.failed.push((s.clone(), e.to_string()));
    }

    fn record_cleanup_failure(&mut self, s: &Arc<dyn MCPServer>, e: &AgentsError) {
        crate::logger::log_tool_action_error(
            &get_mcp_server_log_message("Failed to cleanup MCP server", s.name()),
            e,
        );
        let id = server_id(s);
        self.cleanup_errors
            .retain(|(existing, _)| server_id(existing) != id);
        self.cleanup_errors.push((s.clone(), e.to_string()));
    }

    /// Recompute the active list from the connected set.
    fn refresh_active(&mut self) {
        self.active = if self.drop_failed_servers {
            self.servers
                .iter()
                .filter(|s| self.connected.contains(&server_id(s)))
                .cloned()
                .collect()
        } else {
            self.servers.clone()
        };
    }

    /// The servers that still need a connection attempt (Python's `_servers_to_connect`).
    fn servers_to_connect(&self, servers: &[Arc<dyn MCPServer>]) -> Vec<Arc<dyn MCPServer>> {
        if self.connected.is_empty() {
            return servers.to_vec();
        }
        servers
            .iter()
            .filter(|s| !self.connected.contains(&server_id(s)))
            .cloned()
            .collect()
    }

    /// Close `servers` in reverse order, returning the ones that closed cleanly and the first
    /// cleanup failure in `servers` order.
    ///
    /// A failure is recorded and the server is left out of the returned list, so a retry never
    /// opens a second connection over a transport that was never closed.
    async fn cleanup_servers(
        &mut self,
        servers: Vec<Arc<dyn MCPServer>>,
    ) -> (Vec<Arc<dyn MCPServer>>, Option<AgentsError>) {
        let timeout = self.cleanup_timeout;
        let mut cleaned: HashSet<usize> = HashSet::new();
        let mut first_error = None;
        for s in servers.iter().rev() {
            match Self::cleanup_one(timeout, s).await {
                Ok(()) => {
                    self.connected.remove(&server_id(s));
                    cleaned.insert(server_id(s));
                }
                Err(e) => {
                    self.connected.remove(&server_id(s));
                    self.record_cleanup_failure(s, &e);
                    // Walking in reverse, the last failure seen is the first in order.
                    first_error = Some(e);
                }
            }
        }
        let cleaned = servers
            .into_iter()
            .filter(|s| cleaned.contains(&server_id(s)))
            .collect();
        (cleaned, first_error)
    }

    async fn attempt_connect(&mut self, s: &Arc<dyn MCPServer>) -> Result<()> {
        match Self::connect_one(self.connect_timeout, s).await {
            Ok(()) => {
                self.connected.insert(server_id(s));
                self.clear_failure(server_id(s));
                Ok(())
            }
            Err(e) => {
                self.record_connect_failure(s, &e);
                Err(e)
            }
        }
    }

    /// Connect `servers`, returning the first failure in input order.
    async fn connect_servers(&mut self, servers: &[Arc<dyn MCPServer>]) -> Option<AgentsError> {
        let mut first_error: Option<AgentsError> = None;
        if self.connect_in_parallel {
            let timeout = self.connect_timeout;
            let results = futures::future::join_all(
                servers
                    .iter()
                    .map(|s| async move { (s.clone(), Self::connect_one(timeout, s).await) }),
            )
            .await;
            for (s, outcome) in results {
                match outcome {
                    Ok(()) => {
                        self.connected.insert(server_id(&s));
                        self.clear_failure(server_id(&s));
                    }
                    Err(e) => {
                        self.record_connect_failure(&s, &e);
                        if first_error.is_none() {
                            first_error = Some(e);
                        }
                    }
                }
            }
        } else {
            for s in servers {
                if let Err(e) = self.attempt_connect(s).await {
                    if first_error.is_none() {
                        first_error = Some(e);
                    }
                    // Strict mode stops at the first failure, as Python's `raise_on_error` does.
                    if self.strict {
                        break;
                    }
                }
            }
        }
        first_error
    }

    /// Connect all servers.
    ///
    /// Servers that are already connected are left alone. In strict mode the first failure is
    /// returned after every server this call opened has been closed again.
    pub async fn connect_all(&mut self) -> Result<()> {
        self.validate_lifecycle_timeouts()?;
        let previously_connected: HashSet<usize> = self.connected.clone();
        let previous_active = self.active.clone();
        self.failed.clear();
        self.cleanup_errors.clear();

        let to_connect = self.servers_to_connect(&self.servers.clone());
        let error = self.connect_servers(&to_connect).await;

        match error {
            Some(e) if self.strict => {
                // Everything this call opened — and the server that failed half-way through
                // its own connect — has to be closed before the error reaches the caller.
                let opened: Vec<Arc<dyn MCPServer>> = to_connect
                    .iter()
                    .filter(|s| {
                        self.connected.contains(&server_id(s))
                            && !previously_connected.contains(&server_id(s))
                    })
                    .cloned()
                    .collect();
                let failed: Vec<Arc<dyn MCPServer>> =
                    self.failed.iter().map(|(s, _)| s.clone()).collect();
                let mut to_clean = opened;
                for s in failed {
                    if !to_clean.iter().any(|existing| Arc::ptr_eq(existing, &s)) {
                        to_clean.push(s);
                    }
                }
                self.cleanup_servers(to_clean).await;
                if self.drop_failed_servers {
                    self.active = self
                        .servers
                        .iter()
                        .filter(|s| previously_connected.contains(&server_id(s)))
                        .cloned()
                        .collect();
                } else {
                    self.active = previous_active;
                }
                Err(e)
            }
            _ => {
                self.refresh_active();
                Ok(())
            }
        }
    }

    /// Retry failed servers (or reconnect all).
    ///
    /// The servers retried are closed first, and a server whose cleanup fails is not retried —
    /// reopening it could leave its old transport open. Its cleanup error stays in
    /// [`MCPServerManager::errors`] and it is listed in
    /// [`MCPServerManager::failed_servers`], so a later reconnect closes and retries it.
    ///
    /// With `failed_only`, only the previously failed servers are closed and retried; otherwise
    /// every server is, and the failures are listed in configured order. In strict mode the
    /// first connect failure is returned; with parallel connects, when every connect succeeded,
    /// so is a cleanup failure.
    pub async fn reconnect(&mut self, failed_only: bool) -> Result<()> {
        self.validate_lifecycle_timeouts()?;
        let (to_retry, cleanup_error) = if failed_only {
            let failed: Vec<Arc<dyn MCPServer>> =
                self.failed.iter().map(|(s, _)| s.clone()).collect();
            self.cleanup_servers(failed).await
        } else {
            self.cleanup_errors.clear();
            let (cleaned, cleanup_error) = self.cleanup_servers(self.servers.clone()).await;
            self.failed = self.cleanup_errors.clone();
            (cleaned, cleanup_error)
        };
        let to_retry = self.servers_to_connect(&to_retry);
        let error = self.connect_servers(&to_retry).await;
        if !failed_only {
            let position = |s: &Arc<dyn MCPServer>| {
                self.servers
                    .iter()
                    .position(|configured| server_id(configured) == server_id(s))
            };
            let mut failed = std::mem::take(&mut self.failed);
            failed.sort_by_key(|(s, _)| position(s));
            self.failed = failed;
        }
        self.refresh_active();
        let error = match (error, cleanup_error) {
            (Some(e), _) => Some(e),
            (None, Some(e)) if self.connect_in_parallel && !failed_only => Some(e),
            _ => None,
        };
        match error {
            Some(e) if self.strict => Err(e),
            _ => Ok(()),
        }
    }

    /// Successfully connected servers.
    pub fn active_servers(&self) -> Vec<Arc<dyn MCPServer>> {
        self.active.clone()
    }

    /// Every server this manager was built with, in order.
    pub fn all_servers(&self) -> Vec<Arc<dyn MCPServer>> {
        self.servers.clone()
    }

    /// Servers that failed to connect, with their errors.
    pub fn failed_servers(&self) -> &[(Arc<dyn MCPServer>, String)] {
        &self.failed
    }

    /// The recorded connect and cleanup failures, by server name.
    ///
    /// One entry per server, as Python's `errors` dict: a later cleanup failure replaces the
    /// connect failure recorded for the same server.
    pub fn errors(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for (server, error) in self.failed.iter().chain(&self.cleanup_errors) {
            let name = server.name().to_string();
            match out.iter_mut().find(|(existing, _)| *existing == name) {
                Some(slot) => slot.1 = error.clone(),
                None => out.push((name, error.clone())),
            }
        }
        out
    }

    /// Close all servers, in reverse order, bounded by the cleanup timeout.
    ///
    /// Cleanup failures are recorded in [`MCPServerManager::errors`] so a later reconnect does
    /// not open a second connection over a transport that was never closed.
    pub async fn cleanup_all(&mut self) {
        self.cleanup_errors.clear();
        let servers = self.servers.clone();
        self.cleanup_servers(servers).await;
        self.refresh_active();
    }
}

/// The wait before the retry that follows `taken` earlier backoffs: `base * 2^taken`, bounded by
/// `max` when one is configured.
fn backoff_delay(base: f64, max: Option<f64>, taken: u32) -> Duration {
    let mut delay = base * 2f64.powi(taken.min(i32::MAX as u32) as i32);
    if let Some(max) = max {
        delay = delay.min(max);
    }
    if !delay.is_finite() {
        return Duration::MAX;
    }
    Duration::from_secs_f64(delay.max(0.0))
}

#[cfg(test)]
mod backoff_tests {
    use super::backoff_delay;
    use std::time::Duration;

    fn schedule(base: f64, max: Option<f64>, count: u32) -> Vec<f64> {
        (0..count)
            .map(|taken| backoff_delay(base, max, taken).as_secs_f64())
            .collect()
    }

    /// Python: `test_generic_backoff_remains_uncapped_by_default`.
    #[test]
    fn the_backoff_doubles_and_is_uncapped_by_default() {
        assert_eq!(
            schedule(1.0, None, 8),
            [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
        );
    }

    /// Python: `test_generic_backoff_respects_configured_maximum` and
    /// `test_streamable_http_backoff_respects_configured_maximum`.
    #[test]
    fn the_backoff_stops_growing_at_the_configured_maximum() {
        assert_eq!(
            schedule(1.0, Some(64.0), 9),
            [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 64.0, 64.0]
        );
        assert_eq!(backoff_delay(1.0, Some(0.0), 5), Duration::ZERO);
    }

    /// Python: `test_streamable_http_backoff_grows_with_unlimited_retries`: three failures wait
    /// 1, 2 and 4 seconds, however many retries remain.
    #[test]
    fn the_first_three_backoffs_are_one_two_and_four_times_the_base() {
        assert_eq!(schedule(1.0, None, 3), [1.0, 2.0, 4.0]);
        assert_eq!(schedule(0.5, None, 3), [0.5, 1.0, 2.0]);
    }

    #[test]
    fn a_runaway_exponent_does_not_panic() {
        assert!(backoff_delay(1.0, None, u32::MAX) >= Duration::from_secs(1));
    }
}

#[cfg(test)]
mod definition_digest_tests {
    use super::{MCPTool, tool_definition_digest};
    use serde_json::json;

    /// The digest Python's `_tool_definition_digest` gives the same definition (`model_dump` of
    /// the fields the server set, `json.dumps(sort_keys=True, separators=(",", ":"))`, ASCII
    /// escapes for the non-ASCII description), so both SDKs bind an approval to the same value.
    #[test]
    fn a_definition_digests_as_python_digests_it() {
        let tool = MCPTool::from_value(&json!({
            "name": "lookup",
            "description": "Tìm kiếm ☃",
            "inputSchema": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
            "annotations": {"readOnlyHint": true},
            "_meta": {"z": 1, "a": [1, 2]},
        }))
        .unwrap();
        assert_eq!(
            tool_definition_digest(&tool),
            "2a88258d3987119d75413524ca15fb4fb6e20e4d90bfa5b3fb6822c1353eace9"
        );
    }
}
