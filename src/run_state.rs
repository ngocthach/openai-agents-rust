//! Serializable snapshot of a run, used to resume after approvals. Mirrors `agents.run_state`.
//!
//! Serialized state contains approval decisions, pending tool calls and arguments. Only
//! deserialize snapshots from trusted storage: `from_json` does not authenticate the snapshot.
//! The app context `C` is not serialized automatically; pass it again in `RunOptions` when
//! resuming, or store your own serialized copy in [`RunState::context`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{AgentsError, Result};
use crate::guardrail::{InputGuardrailResult, OutputGuardrailResult};
use crate::items::{InputItem, ModelResponse, RunItem, ToolApprovalItem};
use crate::run_context::ApprovalsState;
use crate::tool_guardrails::{ToolInputGuardrailResult, ToolOutputGuardrailResult};
use crate::tracing::TraceState;
use crate::usage::Usage;

mod nested_history;
mod sandbox_payload;
mod wire;

pub use wire::{SCHEMA_VERSION_SUMMARIES, SUPPORTED_SCHEMA_VERSIONS, ToolUseTrackerSnapshot};

/// Current serialization schema version. Matches the Python SDK's `agents.run_state`
/// schema, so snapshots are interoperable between the two SDKs.
pub const CURRENT_SCHEMA_VERSION: &str = "1.26";

/// The schema a snapshot is written with instead of [`CURRENT_SCHEMA_VERSION`] when an agent
/// of the run uses a local MCP approval policy (`MCPConfig::tool_needs_approval`). Mirrors
/// Python's `MCP_APPROVAL_SCHEMA_VERSION`.
pub const MCP_APPROVAL_SCHEMA_VERSION: &str = "1.27";

/// The flat schema this crate wrote before it adopted the Python envelope.
/// [`RunState::from_json`] still reads it.
pub const LEGACY_RUST_SCHEMA_VERSION: &str = "1.0";

/// The first schema version that binds every approval decision to the tool-invocation ledger.
///
/// From this version on, a per-call approval whose call id has no ledger entry no longer
/// authorizes anything: the call is put back to the user for a fresh decision. Mirrors the
/// `(schema_major, schema_minor) >= (1, 15)` gate in Python's `_deserialize_run_state`, which
/// is also where Python decides whether to rebuild `RunContextWrapper._tool_invocations` at
/// all. Snapshots below it, and the flat Rust `"1.0"` snapshots this crate used to write,
/// predate the ledger and keep the old tolerant behaviour.
pub const STRICT_APPROVAL_BINDING_MIN_SCHEMA_VERSION: (u32, u32) = (1, 15);

/// A resumable snapshot of a run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunState {
    #[serde(rename = "$schemaVersion")]
    pub schema_version: String,
    /// Number of model turns completed.
    pub current_turn: usize,
    /// Turn limit of the run.
    pub max_turns: Option<usize>,
    /// Name of the agent that was active when the run stopped.
    pub current_agent_name: String,
    /// Identity key of that agent (`name#2`, ...) when another agent in the graph shares its
    /// name; `None` when the name alone identifies it.
    #[serde(default)]
    pub current_agent_identity: Option<String>,
    /// The original input of the run.
    pub original_input: Vec<InputItem>,
    /// Items generated so far.
    pub generated_items: Vec<RunItem>,
    /// Items of the run's public history ([`session_items`]) that the run does not continue
    /// from, each with the index into `generated_items` it comes before: decided approvals, and
    /// items of earlier turns a handoff input filter left out. Python keeps them in
    /// `session_items` only.
    ///
    /// [`session_items`]: Self::session_items
    #[serde(default)]
    pub session_only_items: Vec<(usize, RunItem)>,
    /// Indexes of generated items that are not part of the public history: copies a handoff
    /// input filter made of earlier items.
    #[serde(default)]
    pub hidden_generated_items: BTreeSet<usize>,
    /// Raw model responses so far.
    pub model_responses: Vec<ModelResponse>,
    /// Usage accumulated so far.
    pub usage: Usage,
    /// Approval decisions.
    pub approvals: ApprovalsState,
    /// Paused nested `Agent::as_tool` runs keyed by tool call id.
    #[serde(default)]
    pub nested_agent_tool_states: BTreeMap<String, Value>,
    #[serde(default)]
    pub input_guardrail_results: Vec<InputGuardrailResult>,
    #[serde(default)]
    pub output_guardrail_results: Vec<OutputGuardrailResult>,
    #[serde(default)]
    pub tool_input_guardrail_results: Vec<ToolInputGuardrailResult>,
    #[serde(default)]
    pub tool_output_guardrail_results: Vec<ToolOutputGuardrailResult>,
    /// The last model response still has tool calls waiting for approval.
    #[serde(default)]
    pub pending_tool_processing: bool,
    /// Pending approvals.
    #[serde(default)]
    pub interruptions: Vec<ToolApprovalItem>,
    /// Input staged with [`RunState::add_input`] for the next model call.
    #[serde(default)]
    pub pending_input: Vec<InputItem>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub auto_previous_response_id: bool,
    /// Generated items already sent to a server-managed conversation.
    #[serde(default)]
    pub server_sent_items: usize,
    /// Whether the original input was sent to a server-managed conversation.
    #[serde(default)]
    pub server_input_sent: bool,
    /// Generated items already persisted to the session.
    #[serde(default)]
    pub session_saved_items: usize,
    /// Whether the input was persisted to the session.
    #[serde(default)]
    pub input_saved_to_session: bool,
    /// The final output, when the run finished.
    #[serde(default)]
    pub final_output: Option<Value>,
    /// Trace id of the run.
    #[serde(default)]
    pub trace_id: Option<String>,
    /// Full trace metadata of the run (workflow name, group id, metadata). A resumed run
    /// restores the settings the snapshot was traced with unless `RunConfig` overrides them.
    /// Mirrors `RunState._trace_state`.
    #[serde(default)]
    pub trace_state: Option<TraceState>,
    /// Optional application context, serialized by the application.
    #[serde(default)]
    pub context: Option<Value>,
    /// Index of the first item generated by the last model turn.
    #[serde(default)]
    pub turn_start_index: usize,
    /// Index into `generated_items` where the model's own history starts. Snapshots written
    /// now always hold `0`: after a nested handoff `generated_items` is already only what the
    /// next agent continues from, as in Python. Earlier Rust snapshots kept the summarized
    /// items in `generated_items` and recorded here where the continuation starts; such a
    /// snapshot still resumes.
    #[serde(default)]
    pub model_input_start: usize,
    /// Tools each agent used so far, so `reset_tool_choice` survives a resume.
    /// Mirrors `serialize_tool_use_tracker` / `hydrate_tool_use_tracker`.
    #[serde(default)]
    pub tool_use_tracker: ToolUseTrackerSnapshot,
    /// The snapshot parked on approvals, but its current-response boundary cannot be proven from
    /// the serialized ownership: the generated items the parked response owns are not an
    /// exactly recorded terminal suffix of the history, or a legacy writer recorded no
    /// ownership at all. Resuming such a state under output guardrails is refused, because the
    /// guardrail could not tell which items belong to the response it must withhold. Mirrors
    /// the `proven` flag of Python's `_current_response_boundary`. Derived on read.
    #[serde(skip)]
    pub current_response_boundary_unproven: bool,
    /// Structured input of the `Agent::as_tool` invocation the run belongs to. Mirrors
    /// `RunContextWrapper.tool_input`, which Python writes at `context.tool_input`: a resumed
    /// run whose context carries none inherits it.
    #[serde(default)]
    pub tool_input: Option<Value>,
    /// Indexes into [`session_items`](Self::session_items) of items a nested handoff already
    /// carried into `original_input` verbatim, so the full-history view does not replay them
    /// twice. Mirrors `RunState._nested_history_owned_session_item_refs`; the wire form records
    /// each as `{index, digest, input_index}`.
    #[serde(default)]
    pub nested_history_owned_items: Vec<usize>,
    /// The sandbox resume payload of a Python snapshot, kept as opaque JSON so re-saving a
    /// Python-written state loses nothing. Mount authority is removed on every read and write.
    /// Rust keeps its own sandbox state in `SandboxSessionState`, so nothing here is written by
    /// the Rust runner.
    #[serde(default)]
    pub sandbox: Option<Value>,
    /// Prompt cache key generated by the SDK for this run.
    #[serde(default)]
    pub generated_prompt_cache_key: Option<String>,
    /// How reasoning item ids were handled when the run built model input. Mirrors
    /// `RunState._reasoning_item_id_policy`: a resume whose `RunConfig` keeps the default
    /// policy continues with the one recorded here. Travels only in the envelope.
    #[serde(skip)]
    pub reasoning_item_id_policy: Option<crate::run_config::ReasoningItemIdPolicy>,
    /// Server-managed conversation bookkeeping, so a resume neither resends nor skips items.
    #[serde(default)]
    pub server_conversation: ServerConversationState,
    /// The run ended at a boundary a resume cannot reproduce (a terminal output whose
    /// persistence failed, or a handoff an input guardrail rejected). Mirrors
    /// `RunState._terminal_unrecoverable`: resuming such a snapshot is refused. Rust never
    /// produces one — a failed terminal save returns an error rather than a snapshot — but a
    /// Python-written snapshot can carry it.
    #[serde(default)]
    pub terminal_unrecoverable: bool,
    /// The run was started with [`RunConfig::run_handoff_input_guardrails`], so it must be
    /// resumed with that option too. Mirrors `RunState._requires_handoff_input_guardrails`.
    ///
    /// [`RunConfig::run_handoff_input_guardrails`]: crate::run_config::RunConfig::run_handoff_input_guardrails
    #[serde(default)]
    pub requires_handoff_input_guardrails: bool,
    /// Identity keys of the agents whose local MCP approval policy this run uses. A snapshot
    /// listing any is written as [`MCP_APPROVAL_SCHEMA_VERSION`], and resuming it requires
    /// each of them to have a policy still. Mirrors the `mcp_approval_agents` envelope key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_approval_agents: Vec<String>,
    /// The session write an interruption withheld while an output guardrail could still reject
    /// the turn. Mirrors `RunState._pending_session_write`: a record naming the owning session,
    /// the withheld items and the response boundary. The items it names are also the unsaved
    /// tail of `generated_items`, so a resume settles them together with the resolved turn.
    #[serde(default)]
    pub pending_session_write: Option<Value>,
    /// Call ids of tool outputs a failed turn committed but never announced to a stream
    /// consumer, because output guardrails could still have rejected them. The retry announces
    /// exactly these. Rust-only: it travels under the envelope's `rust` key.
    #[serde(default)]
    pub withheld_output_call_ids: Vec<String>,
    /// Canonical identity of every tool call the run has seen, keyed by call id. Mirrors
    /// `RunContextWrapper._tool_invocations`: it binds an approval decision to the exact call
    /// it was given for, so a replay with mutated arguments is rejected rather than reused.
    #[serde(default)]
    pub tool_invocations: BTreeMap<String, ToolInvocationRecord>,
    /// The live approvals of protected local MCP calls (see
    /// [`ProcessedResponseSnapshot::mcp_approval_digests`]), by call id. Held in memory only:
    /// never serialized, so a restored state asks for them again.
    #[serde(skip)]
    pub mcp_live_grants: BTreeSet<String>,
    /// The capability each pending function-tool approval was raised for, keyed by call id. A
    /// decision taken with [`approve`](Self::approve) or [`reject`](Self::reject) on such a call
    /// is bound to it, so it authorizes only that tool. Rust-only: it travels under the
    /// envelope's `rust` key.
    #[serde(default)]
    pub approval_capabilities: BTreeMap<String, crate::run_context::ApprovalCapability>,
    /// What the run loop made of the model response that produced the pending interruptions.
    /// Mirrors `RunState._last_processed_response`; `None` unless the run stopped at an
    /// interruption, which is also when Python writes it.
    #[serde(default)]
    pub last_processed_response: Option<ProcessedResponseSnapshot>,
    /// Call ids whose restored approval decision no longer authorizes the call, because the
    /// snapshot's [`tool_invocations`](Self::tool_invocations) ledger has no entry binding the
    /// decision to a concrete invocation. Resuming asks for those approvals again.
    ///
    /// Mirrors `RunContextWrapper._restored_unbound_approval_call_ids`. It is derived from the
    /// snapshot on read rather than stored in it, so it never travels on the wire;
    /// [`approve`](Self::approve) and [`reject`](Self::reject) clear an id as soon as a fresh
    /// decision replaces the unbound one, the way Python's `_apply_approval_decision` does.
    #[serde(skip)]
    pub restored_unbound_approval_call_ids: BTreeSet<String>,
    /// Call ids of parked approvals that belong to another agent sharing the current agent's
    /// name (schema 1.7+ persists duplicate-name owners by identity). A decision on them
    /// authorizes nothing for the current agent; unlike an unbound decision, a fresh decision
    /// on the stale item does not change that. Derived on read, never written.
    #[serde(skip)]
    pub foreign_owner_call_ids: BTreeSet<String>,
    /// The agent name behind each identity key of the graph this state was built from, so the
    /// owners of sticky approval decisions are written with a name and an identity. A key with no
    /// entry is written as its own name. Filled by the run that builds the state and by reading a
    /// snapshot; never written as such.
    #[serde(skip)]
    pub agent_owner_names: BTreeMap<String, String>,
    /// Identity keys whose agent cannot be told apart from a same-named sibling (identical
    /// configuration), so decisions they own are not carried into a snapshot. Port of
    /// `_get_ambiguous_agent_ids`. Derived from the graph by the run that builds the state.
    #[serde(skip)]
    pub ambiguous_agent_owners: BTreeSet<String>,
    /// Keys (`owner`, tool) of the agent-owned function decisions read from a snapshot and not
    /// replaced by a fresh decision since. The resumed run drops those whose owner cannot be told
    /// apart from a same-named sibling in the graph it is given, the way Python's
    /// `_deserialize_run_state` skips them against the restored graph. Read-derived.
    #[serde(skip)]
    pub restored_function_approval_keys: BTreeSet<String>,
    /// The snapshot's `context_meta` says its context cannot be rebuilt from the payload
    /// alone: it was written from a type the JSON does not describe, or omitted outright.
    /// Mirrors `_context_meta_requires_deserializer`. Read-only; derived on deserialization.
    #[serde(skip)]
    pub context_requires_restoration: bool,
    /// The snapshot was written before schema `1.21`, so its duplicate-named agents were named by
    /// ordinal and could not record hook instance state. Set on deserialization from the payload
    /// version; a resume refuses it when the graph has such duplicates. Mirrors the
    /// `(schema_major, schema_minor) < (1, 21)` gate in Python's `_deserialize_run_state`.
    #[serde(skip)]
    pub legacy_hook_identity_snapshot: bool,
    /// The snapshot was written before schema `1.7`, which named approval owners by agent name
    /// only: a decision recorded under a bare name applies to any same-named agent. Read-derived.
    #[serde(skip)]
    pub legacy_name_owner_snapshot: bool,
    /// The snapshot was written before schema `1.13`, which introduced the nested-history
    /// ownership ledger: which of its items an earlier nested handoff already forwarded is
    /// unknown. A nested handoff after the resume therefore replays the earlier items both in
    /// its summary and as history, as Python does for such a snapshot. Read-derived.
    #[serde(skip)]
    pub nested_history_lineage_unknown: bool,
    /// The graph this snapshot came from has same-named agents that differ only by hook instance
    /// state. Set when the run builds the snapshot; [`to_json`](Self::to_json) then refuses to
    /// write it, as Python does. Derived from the graph, so it never travels on the wire.
    #[serde(skip)]
    pub hook_identity_ambiguous: bool,
    /// The parked interruption may end the run once it resolves (its agent stops on the tool
    /// result), so staged input could never reach a model call. Set when the run builds the
    /// snapshot; [`add_input`](Self::add_input) refuses such a state, as Python does.
    #[serde(skip)]
    pub tool_result_may_end_run: bool,
    /// Shared by a run and the checkpoints it publishes: set while the run settles this state's
    /// pending Session write, so a second resume of the same checkpoint cannot append the batch
    /// concurrently. Mirrors `RunState._session_write_in_progress`; never written.
    #[serde(skip)]
    pub session_write_in_progress: SessionWriteInProgress,
    /// The starting agent of the run that built this snapshot, held in memory only. A resume
    /// whose agent graph no longer contains the snapshot's current agent runs this original
    /// graph instead, as Python resumes the state's own agents. Never serialized, so a state
    /// restored from JSON resolves its agents in the caller's graph only.
    #[serde(skip)]
    pub origin_agent: OriginAgent,
}

/// The run's original starting agent, carried by an in-memory [`RunState`] (see
/// [`RunState::origin_agent`]). Opaque; copies compare equal whatever they hold.
#[derive(Clone, Default)]
pub struct OriginAgent(Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>);

impl OriginAgent {
    pub(crate) fn new<C: Send + Sync + 'static>(
        agent: std::sync::Arc<crate::agent::Agent<C>>,
    ) -> Self {
        OriginAgent(Some(agent))
    }

    /// The original starting agent, when this state was built by a run with context `C`.
    pub(crate) fn get<C: Send + Sync + 'static>(
        &self,
    ) -> Option<std::sync::Arc<crate::agent::Agent<C>>> {
        self.0.clone()?.downcast::<crate::agent::Agent<C>>().ok()
    }
}

impl std::fmt::Debug for OriginAgent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "OriginAgent(Some)"
        } else {
            "OriginAgent(None)"
        })
    }
}

impl PartialEq for OriginAgent {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// A flag shared by every copy of a [`RunState`] taken from one run (see
/// [`RunState::session_write_in_progress`]). Copies compare equal whatever it holds.
#[derive(Debug, Clone, Default)]
pub struct SessionWriteInProgress(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl SessionWriteInProgress {
    /// Claim the flag, or `None` while another settle holds it. The claim is released when the
    /// returned guard drops, including when the settling future is dropped mid-write.
    pub(crate) fn claim(&self) -> Option<SessionWriteClaim> {
        use std::sync::atomic::Ordering;
        self.0
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| SessionWriteClaim(self.0.clone()))
    }
}

impl PartialEq for SessionWriteInProgress {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Releases a [`SessionWriteInProgress`] claim on drop.
pub(crate) struct SessionWriteClaim(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Drop for SessionWriteClaim {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How [`RunState::from_json_with`] treats a snapshot whose context cannot be restored from
/// the payload alone. Mirrors the `context_override` / `strict_context` arguments of Python's
/// `RunState.from_string`.
///
/// Rust never serializes the application context automatically — the application stores its own
/// JSON on [`RunState::context`] — so there is no `context_deserializer` equivalent: rebuilding
/// a value from the stored JSON is the application's own deserialization step. What does carry
/// over is the *decision*: a snapshot whose context is missing or was written from a type the
/// JSON does not describe must not resume as though its context were intact.
#[derive(Debug, Clone, Default)]
pub struct ContextRestoreOptions {
    /// Context to install instead of the serialized one. Supplying it satisfies
    /// [`strict_context`](Self::strict_context).
    pub context_override: Option<Value>,
    /// Fail instead of warning when the snapshot's context needs explicit restoration and no
    /// override was given.
    pub strict_context: bool,
}

impl ContextRestoreOptions {
    /// Require a restorable context, or an override.
    pub fn strict() -> Self {
        Self {
            context_override: None,
            strict_context: true,
        }
    }

    /// Use `context` instead of the serialized one.
    pub fn with_override(mut self, context: Value) -> Self {
        self.context_override = Some(context);
        self
    }
}

/// One entry of the tool-invocation ledger. Mirrors `_ToolInvocationRecord`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolInvocationRecord {
    /// The invocation item type (`function_call`, `shell_call`, ...).
    #[serde(rename = "type")]
    pub invocation_type: String,
    /// SHA-256 of what the call is authorized as (its tool routing).
    pub approval_scope: String,
    /// SHA-256 of the call's full semantic payload, arguments included.
    pub fingerprint: String,
    /// The tool started running.
    pub executed: bool,
    /// The tool's output was committed to history.
    pub completed: bool,
}

/// A pending approval raised inside a parked agent-tool run, with the run that owns its ledger
/// record and the call id of the outermost agent-tool call that encloses it.
struct NestedApprovalOwner {
    enclosing_call_id: String,
    state: std::rc::Rc<RunState>,
    item: ToolApprovalItem,
}

/// Whether two approval items name the same pending call: equal, or the same agent's call with
/// the same canonical invocation identity.
fn same_pending_approval(left: &ToolApprovalItem, right: &ToolApprovalItem) -> bool {
    left == right
        || (left.agent == right.agent
            && crate::run_context::approval_binding(left).is_some_and(|binding| {
                crate::run_context::approval_binding(right).as_ref() == Some(&binding)
            }))
}

/// The classified tool activity of the interrupted turn, in the shape Python's
/// `_serialize_processed_response` writes. The Python runner needs it to continue an
/// interrupted turn; Rust rebuilds execution from `model_responses.last()` and keeps this so
/// a snapshot written here stays resumable by the Python SDK.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProcessedResponseSnapshot {
    /// Items the turn generated before it paused, excluding the approval items themselves.
    pub new_items: Vec<RunItem>,
    /// Names of the tools the response asked for.
    pub tools_used: Vec<String>,
    /// Function-tool calls scheduled by the response.
    pub functions: Vec<ToolRunSnapshot>,
    /// Handoff calls scheduled by the response.
    pub handoffs: Vec<ToolRunSnapshot>,
    /// Computer-tool calls.
    pub computer_actions: Vec<ToolRunSnapshot>,
    /// Custom-tool calls.
    pub custom_tool_actions: Vec<ToolRunSnapshot>,
    /// Local shell calls.
    pub local_shell_actions: Vec<ToolRunSnapshot>,
    /// Shell-tool calls.
    pub shell_actions: Vec<ToolRunSnapshot>,
    /// Apply-patch calls.
    pub apply_patch_actions: Vec<ToolRunSnapshot>,
    /// Hosted-MCP approval requests, as `{request_item, mcp_tool}` payloads.
    pub mcp_approval_requests: Vec<Value>,
    /// The approvals the turn is waiting on.
    pub interruptions: Vec<ToolApprovalItem>,
    /// The MCP recipient each local MCP call was made to, keyed by call id, as `(server log
    /// name, raw tool name, index in the agent's server list)`. An approval is only honoured
    /// on the recipient it was granted for.
    pub mcp_tool_bindings: BTreeMap<String, (String, String, Option<usize>)>,
    /// For a call of a local MCP tool bound to an agent's `tool_needs_approval` policy, keyed
    /// by call id: the digest of the tool definition the policy saw. Written as the fourth
    /// element of the call's `mcp_tool_bindings` entry (schema 1.27). Such a call is approved
    /// only live, per call.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mcp_approval_digests: BTreeMap<String, String>,
    /// Index into `RunState::tool_output_guardrail_results` where the results of this
    /// response's still-pending tool calls start. Mirrors
    /// `ProcessedResponse.tool_output_guardrail_result_start` (schema 1.20); `None` when the
    /// snapshot does not distinguish them.
    #[serde(default)]
    pub tool_output_guardrail_result_start: Option<usize>,
}

/// One tool call a [`ProcessedResponseSnapshot`] scheduled, with the metadata the Python
/// deserializer matches against the resumed agent's tools.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolRunSnapshot {
    /// The tool's own name (not namespaced).
    pub tool_name: String,
    /// Namespace of the tool, when it has one.
    pub namespace: Option<String>,
    /// The raw tool-call item.
    pub tool_call: Value,
    /// The tool description, when the group carries one.
    pub description: Option<String>,
    /// The tool parameter schema, written for function tools only.
    pub params_json_schema: Option<Value>,
}

/// What a server-managed conversation has already seen. Mirrors the state
/// `OpenAIServerConversationTracker` hydrates from a `RunState`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerConversationState {
    /// Ids of items the server already holds.
    #[serde(default)]
    pub server_item_ids: BTreeSet<String>,
    /// Call ids of tool calls the server already holds.
    #[serde(default)]
    pub server_tool_call_ids: BTreeSet<String>,
    /// Fingerprints of server-produced output items.
    #[serde(default)]
    pub server_output_fingerprints: BTreeSet<String>,
    /// Fingerprints of input items already sent to the server.
    #[serde(default)]
    pub sent_item_fingerprints: BTreeSet<String>,
    /// Ids ([`RunItem::input_id`](crate::items::RunItem::input_id)) of the admitted input
    /// occurrences a model call delivered. An occurrence is matched by identity, not content,
    /// so a later input identical to one already delivered is still sent.
    #[serde(default)]
    pub accepted_input_ids: BTreeSet<String>,
}

impl RunState {
    /// Drop the generated items `keep` marks `false`, moving every recorded position (turn
    /// start, model-input start, saved and sent counts, owned items) onto the surviving list.
    /// `keep` is indexed like `generated_items`; positions past its end count as kept.
    pub(crate) fn remove_generated_items(&mut self, keep: &[bool]) {
        if keep.iter().all(|k| *k) {
            return;
        }
        self.remap_owned(keep, &[]);
        let kept_before = |n: usize| -> usize {
            (0..n.min(self.generated_items.len()))
                .filter(|i| keep.get(*i).copied().unwrap_or(true))
                .count()
                + n.saturating_sub(self.generated_items.len())
        };
        let turn_start_index = kept_before(self.turn_start_index);
        let model_input_start = kept_before(self.model_input_start);
        let session_saved_items = kept_before(self.session_saved_items);
        let server_sent_items = kept_before(self.server_sent_items);
        let resolved: Vec<usize> = self
            .session_only_items
            .iter()
            .map(|(before, _)| kept_before(*before))
            .collect();
        let hidden: BTreeSet<usize> = self
            .hidden_generated_items
            .iter()
            .filter(|i| keep.get(**i).copied().unwrap_or(true))
            .map(|i| kept_before(*i))
            .collect();
        let mut index = 0;
        self.generated_items.retain(|_| {
            let kept = keep.get(index).copied().unwrap_or(true);
            index += 1;
            kept
        });
        self.turn_start_index = turn_start_index;
        self.model_input_start = model_input_start;
        self.session_saved_items = session_saved_items;
        self.server_sent_items = server_sent_items;
        for ((before, _), moved) in self.session_only_items.iter_mut().zip(resolved) {
            *before = moved;
        }
        self.hidden_generated_items = hidden;
    }

    /// Move the owned [`session_items`](Self::session_items) indexes to where they will be once
    /// the generated items `keep` rejects and the session-only items `keep_only` rejects are
    /// gone. An owned item that goes is no longer owned. Call before removing anything.
    fn remap_owned(&mut self, keep: &[bool], keep_only: &[bool]) {
        if self.nested_history_owned_items.is_empty() {
            return;
        }
        // The new position of each public item, in `session_items` order.
        let mut moved: Vec<Option<usize>> = Vec::new();
        let mut next = 0;
        let mut place = |kept: bool| {
            moved.push(kept.then_some(next));
            next += usize::from(kept);
        };
        let mut only = self.session_only_items.iter().enumerate().peekable();
        for index in 0..self.generated_items.len() {
            while let Some((j, _)) = only.next_if(|(_, (before, _))| *before <= index) {
                place(keep_only.get(j).copied().unwrap_or(true));
            }
            if !self.hidden_generated_items.contains(&index) {
                place(keep.get(index).copied().unwrap_or(true));
            }
        }
        for (j, _) in only {
            place(keep_only.get(j).copied().unwrap_or(true));
        }
        self.nested_history_owned_items = self
            .nested_history_owned_items
            .iter()
            .filter_map(|i| moved.get(*i).copied().flatten())
            .collect();
    }

    /// Make `generated_items` what the next model call continues from, as Python's
    /// `generated_items` are: `head` (items only the model sees) followed by the generated items
    /// from `tail_start` on. The public history does not change: a head item that is one of its
    /// items (the same occurrence, unchanged) stays linked to it, any other head item is hidden,
    /// and a public item the continuation does not hold becomes session-only.
    pub(crate) fn rebase_on_continuation(&mut self, head: Vec<RunItem>, tail_start: usize) {
        let tail_start = tail_start.min(self.generated_items.len());
        // The public history, each item with its generated index.
        let mut public: Vec<(Option<usize>, RunItem)> = Vec::new();
        let mut only = self.session_only_items.iter().peekable();
        for (index, item) in self.generated_items.iter().enumerate() {
            while let Some((_, item)) = only.next_if(|(before, _)| *before <= index) {
                public.push((None, item.clone()));
            }
            if !self.hidden_generated_items.contains(&index) {
                public.push((Some(index), item.clone()));
            }
        }
        public.extend(only.map(|(_, item)| (None, item.clone())));

        let head_len = head.len();
        let mut continuation = head;
        continuation.extend_from_slice(&self.generated_items[tail_start..]);
        // The public position each continuation item stands for.
        let mut links: Vec<Option<usize>> = vec![None; continuation.len()];
        for (offset, index) in (tail_start..self.generated_items.len()).enumerate() {
            links[head_len + offset] = public.iter().position(|(source, _)| *source == Some(index));
        }
        let tail_first = links[head_len..]
            .iter()
            .flatten()
            .min()
            .copied()
            .unwrap_or(public.len());
        let mut next = 0;
        for (link, item) in links.iter_mut().zip(&continuation[..head_len]) {
            let Some(key) = item.occurrence.0 else {
                continue;
            };
            let found = public[next..tail_first]
                .iter()
                .position(|(source, public)| {
                    source.is_none_or(|index| index < tail_start)
                        && public.occurrence.0 == Some(key)
                        && public == item
                });
            if let Some(offset) = found {
                *link = Some(next + offset);
                next += offset + 1;
            }
        }

        let linked: BTreeSet<usize> = links.iter().flatten().copied().collect();
        let mut session_only = Vec::new();
        for (position, (_, item)) in public.into_iter().enumerate() {
            if linked.contains(&position) {
                continue;
            }
            let before = links
                .iter()
                .position(|link| link.is_some_and(|link| link > position))
                .unwrap_or(continuation.len());
            session_only.push((before, item));
        }
        let rebased = |index: usize| head_len + index.saturating_sub(tail_start);
        self.turn_start_index = rebased(self.turn_start_index);
        self.session_saved_items = rebased(self.session_saved_items);
        self.model_input_start = 0;
        self.hidden_generated_items = (0..continuation.len())
            .filter(|c| links[*c].is_none())
            .collect();
        self.session_only_items = session_only;
        self.generated_items = continuation;
    }

    /// The run's public history, Python's `session_items`: the generated items, without the
    /// hidden ones, and the session-only items in their places.
    pub fn session_items(&self) -> Vec<RunItem> {
        let mut items = Vec::new();
        let mut resolved = self.session_only_items.iter().peekable();
        for (index, item) in self.generated_items.iter().enumerate() {
            while let Some((_, only)) = resolved.next_if(|(before, _)| *before <= index) {
                items.push(only.clone());
            }
            if !self.hidden_generated_items.contains(&index) {
                items.push(item.clone());
            }
        }
        items.extend(resolved.map(|(_, only)| only.clone()));
        items
    }

    /// The position of `generated_items[index]` in [`session_items`](Self::session_items), or
    /// `None` when that item is hidden.
    pub(crate) fn session_index(&self, index: usize) -> Option<usize> {
        if self.hidden_generated_items.contains(&index) {
            return None;
        }
        let hidden = self.hidden_generated_items.range(..index).count();
        let only = self
            .session_only_items
            .iter()
            .take_while(|(before, _)| *before <= index)
            .count();
        Some(index - hidden + only)
    }

    /// Put a run's items in place from `placed`: each item with its index in the current
    /// `generated_items`, or `None` for a session-only item. While the run is paused, the
    /// approvals of its current turn stay in `generated_items`, as in Python. A generated item
    /// whose occurrence key is in `hidden` is kept out of the public history.
    ///
    /// Returns where each placed generated item now is.
    pub(crate) fn place_items(
        &mut self,
        placed: Vec<(Option<usize>, RunItem)>,
        hidden: &std::collections::HashSet<u64>,
    ) -> BTreeMap<usize, usize> {
        let paused = !self.interruptions.is_empty();
        let mut generated = Vec::with_capacity(placed.len());
        let mut resolved = Vec::new();
        let mut hidden_indexes = BTreeSet::new();
        let mut moved = BTreeMap::new();
        let mut in_turn = false;
        for (source, item) in placed {
            match source {
                Some(index) => {
                    in_turn |= index >= self.turn_start_index;
                    moved.insert(index, generated.len());
                    if item.occurrence.0.is_some_and(|key| hidden.contains(&key)) {
                        hidden_indexes.insert(generated.len());
                    }
                    generated.push(item);
                }
                None if paused
                    && in_turn
                    && matches!(item.kind, crate::items::RunItemKind::ToolApproval { .. }) =>
                {
                    generated.push(item)
                }
                None => resolved.push((generated.len(), item)),
            }
        }
        self.session_saved_items = moved
            .range(..self.session_saved_items)
            .map(|(_, index)| index + 1)
            .max()
            .unwrap_or(0);
        self.generated_items = generated;
        self.session_only_items = resolved;
        self.hidden_generated_items = hidden_indexes;
        moved
    }

    /// Skip the items of agents the graph rooted at `names` does not contain, as Python's
    /// `_deserialize_items` does when it cannot resolve an item's agent in the agent map: the item
    /// is dropped with a warning that names the agent only when the data policies allow it. A
    /// handoff output needs both its source and its target in the graph.
    pub(crate) fn drop_items_of_unknown_agents(&mut self, known: &BTreeSet<String>) {
        let unknown = |item: &RunItem| -> Option<String> {
            let named = |name: &str| !name.is_empty() && !known.contains(name);
            if let crate::items::RunItemKind::HandoffOutput {
                source_agent,
                target_agent,
                ..
            } = &item.kind
            {
                return (named(source_agent) || named(target_agent))
                    .then(|| format!("{source_agent}, {target_agent}"));
            }
            named(&item.agent).then(|| item.agent.clone())
        };
        let keep: Vec<bool> = self
            .generated_items
            .iter()
            .map(|item| match unknown(item) {
                Some(name) => {
                    crate::logger::log_model_and_tool_data_warning(
                        "Agent not found, skipping item",
                        || format!("Agent {name} not found, skipping item"),
                    );
                    false
                }
                None => true,
            })
            .collect();
        let keep_only: Vec<bool> = self
            .session_only_items
            .iter()
            .map(|(_, item)| unknown(item).is_none())
            .collect();
        self.remap_owned(&[], &keep_only);
        self.session_only_items
            .retain(|(_, item)| unknown(item).is_none());
        self.remove_generated_items(&keep);
        if let Some(processed) = &mut self.last_processed_response {
            processed.new_items.retain(|item| unknown(item).is_none());
        }
    }

    /// Pending approvals.
    pub fn get_interruptions(&self) -> Vec<ToolApprovalItem> {
        self.interruptions.clone()
    }

    /// Approve a pending tool call. `always_approve` also approves future calls to the same
    /// tool by the same agent.
    pub fn approve(&mut self, item: &ToolApprovalItem, always_approve: bool) {
        if let Some(decided) = self.decide_protected(item, always_approve, true) {
            if decided.is_ok() {
                self.restored_unbound_approval_call_ids
                    .remove(item.call_id());
            }
            return;
        }
        let _ = self.approvals.try_decide_registered(
            item,
            always_approve,
            true,
            None,
            &self.approval_capabilities,
        );
        self.bind_decision(item);
        self.restored_unbound_approval_call_ids
            .remove(item.call_id());
    }

    /// Reject a pending tool call, optionally with a custom model-visible message.
    pub fn reject(
        &mut self,
        item: &ToolApprovalItem,
        always_reject: bool,
        rejection_message: Option<String>,
    ) {
        if self.decide_protected(item, always_reject, false).is_some() {
            return;
        }
        let _ = self.approvals.try_decide_registered(
            item,
            always_reject,
            false,
            rejection_message,
            &self.approval_capabilities,
        );
        self.bind_decision(item);
        self.restored_unbound_approval_call_ids
            .remove(item.call_id());
    }

    /// The current run's call id when a pending approval cannot run again, or `None`.
    ///
    /// Mirrors Python's `RunState.get_blocked_tool_approval_call_id`. A blocked approval's
    /// invocation is marked as started in the [`tool_invocations`](Self::tool_invocations)
    /// ledger but its output was never committed, as a run interrupted mid-tool leaves it. The
    /// marker can precede hooks and input guardrails, so it does not prove that the tool body
    /// ran, that an external operation succeeded, or that nothing happened: check the external
    /// outcome before retrying or starting a new run.
    ///
    /// For an approval raised inside an `Agent::as_tool` run, at any depth, this returns the call
    /// id of the agent-tool call in *this* state that encloses it; for a local approval, its own
    /// call id. `None` does not promise that approving or rejecting will finish the run.
    ///
    /// This only reads the state. It fails with a user error when `item` is not a current
    /// pending approval (pass one from [`get_interruptions`](Self::get_interruptions)) or when
    /// its owner or ledger record cannot be identified uniquely.
    pub fn get_blocked_tool_approval_call_id(
        &self,
        item: &ToolApprovalItem,
    ) -> Result<Option<String>> {
        const AMBIGUOUS: &str = "Cannot apply approval because multiple current pending approvals contain the same tool invocation identity, or because it belongs to both the current run and a nested agent-tool run. Use unique call IDs.";
        let current: Vec<&ToolApprovalItem> = self
            .interruptions
            .iter()
            .filter(|candidate| same_pending_approval(candidate, item))
            .collect();
        let current = match current.as_slice() {
            [] => {
                return Err(AgentsError::user(
                    "Cannot inspect tool: the item is not a current pending approval",
                ));
            }
            [only] => *only,
            _ => return Err(AgentsError::user(AMBIGUOUS)),
        };
        let mut owners: Vec<NestedApprovalOwner> = self
            .nested_approval_owners()?
            .into_iter()
            .filter(|owner| same_pending_approval(&owner.item, current))
            .collect();
        if owners.len() > 1 {
            return Err(AgentsError::user(AMBIGUOUS));
        }
        let owner = owners.pop();
        let (state, leaf) = match &owner {
            Some(owner) => (owner.state.as_ref(), &owner.item),
            None => (self, current),
        };
        let (call_id, expected) = crate::run_context::approval_binding(leaf).ok_or_else(|| {
            AgentsError::user(
                "Cannot inspect tool: the pending approval has no invocation identity",
            )
        })?;
        let Some(record) = state.tool_invocations.get(&call_id) else {
            return Ok(None);
        };
        if (
            &record.invocation_type,
            &record.approval_scope,
            &record.fingerprint,
        ) != (
            &expected.invocation_type,
            &expected.approval_scope,
            &expected.fingerprint,
        ) {
            return Err(AgentsError::user(
                "Cannot inspect tool: the pending approval invocation is ambiguous",
            ));
        }
        if !record.executed || record.completed {
            return Ok(None);
        }
        Ok(Some(owner.map_or(call_id, |owner| owner.enclosing_call_id)))
    }

    /// Every pending approval of a parked agent-tool run in this state, resolved to the deepest
    /// run that raised it. Each nested state is parsed once, however deep the nesting.
    ///
    /// The run context keeps every level's parked state in one map, so a state carries its
    /// descendants' states too; only those parked under this run's own function calls are its
    /// children, as Python reads them from `_last_processed_response.functions`.
    fn nested_approval_owners(&self) -> Result<Vec<NestedApprovalOwner>> {
        let Some(processed) = &self.last_processed_response else {
            return Ok(Vec::new());
        };
        let own_calls: BTreeSet<&str> = processed
            .functions
            .iter()
            .filter_map(|run| run.tool_call.get("call_id").and_then(Value::as_str))
            .collect();
        let mut owners = Vec::new();
        for (enclosing_call_id, value) in &self.nested_agent_tool_states {
            if !own_calls.contains(enclosing_call_id.as_str()) {
                continue;
            }
            let nested = RunState::from_json(value.clone()).map_err(|_| {
                AgentsError::user("Cannot inspect tool: the nested pending state is unavailable")
            })?;
            if nested.interruptions.is_empty() {
                continue;
            }
            let nested = std::rc::Rc::new(nested);
            let deeper = nested.nested_approval_owners()?;
            for candidate in &nested.interruptions {
                let leaf = deeper
                    .iter()
                    .find(|owner| same_pending_approval(&owner.item, candidate));
                owners.push(NestedApprovalOwner {
                    enclosing_call_id: enclosing_call_id.clone(),
                    state: leaf.map_or_else(|| nested.clone(), |owner| owner.state.clone()),
                    item: leaf.map_or_else(|| candidate.clone(), |owner| owner.item.clone()),
                });
            }
        }
        Ok(owners)
    }

    /// Bind a decision to the exact function call it was made for, as Python's
    /// `_apply_approval_decision` registers the invocation: the resumed run then refuses the
    /// call id if the model reuses it for different arguments.
    ///
    /// A decision made for another payload under a pending call's id replaces that call's
    /// unstarted record, so the pending call no longer matches what was approved and the resumed
    /// run refuses it instead of running it. A record that belongs to some other call sharing
    /// the id (an outer agent-tool call whose nested run raised the approval) is kept.
    fn bind_decision(&mut self, item: &ToolApprovalItem) {
        let Some((call_id, record)) = crate::run_context::approval_binding(item) else {
            return;
        };
        let Some(existing) = self.tool_invocations.get(&call_id) else {
            self.tool_invocations.insert(call_id, record);
            return;
        };
        if existing.executed || existing.completed || existing.fingerprint == record.fingerprint {
            return;
        }
        let pending_holds_record = self.interruptions.iter().any(|pending| {
            pending.agent == item.agent
                && crate::run_context::approval_binding(pending).is_some_and(|(id, bound)| {
                    id == call_id && bound.fingerprint == existing.fingerprint
                })
        });
        if pending_holds_record {
            self.tool_invocations.insert(call_id, record);
        }
    }

    /// Approve a pending tool call, failing the way Python's `RunState.approve` raises.
    ///
    /// A decision is refused, and nothing is recorded, for an item without a canonical
    /// invocation identity: a recognized tool call without a call id, a hosted MCP request
    /// without its request id (or, for a sticky decision, its server label and tool name), and
    /// an item whose type or payload cannot be fingerprinted. The call then stays pending.
    ///
    /// [`approve`](Self::approve) keeps its infallible signature and applies the same rule
    /// without reporting it.
    pub fn try_approve(&mut self, item: &ToolApprovalItem, always_approve: bool) -> Result<()> {
        check_function_decision(item, always_approve)?;
        self.check_unambiguous_pending(item)?;
        if let Some(decided) = self.decide_protected(item, always_approve, true) {
            decided?;
            self.restored_unbound_approval_call_ids
                .remove(item.call_id());
            return Ok(());
        }
        self.approvals.try_decide_registered(
            item,
            always_approve,
            true,
            None,
            &self.approval_capabilities,
        )?;
        self.restored_unbound_approval_call_ids
            .remove(item.call_id());
        self.forget_restored_function_decision(item);
        Ok(())
    }

    /// Whether `item` is a pending call of a local MCP tool bound to an agent's approval policy,
    /// in this run or in an agent tool's run nested in it.
    fn is_protected_mcp_call(&self, item: &ToolApprovalItem) -> Result<bool> {
        let binds = |state: &Self| {
            state
                .last_processed_response
                .as_ref()
                .is_some_and(|p| p.mcp_approval_digests.contains_key(item.call_id()))
        };
        Ok(binds(self)
            || self
                .nested_approval_owners()?
                .iter()
                .any(|owner| same_pending_approval(&owner.item, item) && binds(&owner.state)))
    }

    /// Record a decision on a protected call, or `None` when `item` is not one (or the decision
    /// is a rejection, recorded as usual once any live approval is dropped). An approval is
    /// held in memory only, and a persistent decision is refused. Port of
    /// `_apply_approval_decision`'s local MCP rules.
    fn decide_protected(
        &mut self,
        item: &ToolApprovalItem,
        always: bool,
        approve: bool,
    ) -> Option<Result<()>> {
        match self.is_protected_mcp_call(item) {
            Ok(true) => {}
            Ok(false) => return None,
            Err(error) => return Some(Err(error)),
        }
        if always {
            return Some(Err(AgentsError::user(
                crate::run_context::MCP_PER_CALL_DECISION,
            )));
        }
        if approve {
            self.mcp_live_grants.insert(item.call_id().to_string());
            return Some(Ok(()));
        }
        self.mcp_live_grants.remove(item.call_id());
        None
    }

    /// A fresh decision on `item` replaces what the snapshot said about its owner and tool.
    fn forget_restored_function_decision(&mut self, item: &ToolApprovalItem) {
        let key = crate::run_context::approval_tool_key(&item.tool_name, &item.raw_item);
        let fingerprint = self
            .approval_capabilities
            .get(item.call_id())
            .map(|capability| capability.fingerprint.clone());
        let mut forget = |key: String| {
            if let Some(fp) = &fingerprint {
                self.restored_function_approval_keys
                    .remove(&crate::run_context::join_bound_approval_key(&key, fp));
            }
            self.restored_function_approval_keys.remove(&key);
        };
        forget(format!("{}\u{1}{key}", item.agent));
        if let Some(bare) = key.strip_prefix(crate::run_context::DEFERRED_TOP_LEVEL_PREFIX) {
            forget(format!("{}\u{1}{bare}", item.agent));
        }
    }

    /// Refuse a decision for an invocation identity that more than one pending approval of
    /// the same agent carries: the decision could not say which owner it was meant for.
    fn check_unambiguous_pending(&self, item: &ToolApprovalItem) -> Result<()> {
        let Some(binding) = crate::run_context::approval_binding(item) else {
            return Ok(());
        };
        let owners = self
            .interruptions
            .iter()
            .filter(|candidate| {
                candidate.agent == item.agent
                    && crate::run_context::approval_binding(candidate).as_ref() == Some(&binding)
            })
            .count();
        if owners > 1 {
            return Err(AgentsError::user(
                "Cannot apply approval because multiple current pending approvals contain the same tool invocation identity, or because it belongs to both the current run and a nested agent-tool run. Use unique call IDs.",
            ));
        }
        Ok(())
    }

    /// Reject a pending tool call, failing the way Python's `RunState.reject` raises. See
    /// [`try_approve`](Self::try_approve).
    pub fn try_reject(
        &mut self,
        item: &ToolApprovalItem,
        always_reject: bool,
        rejection_message: Option<String>,
    ) -> Result<()> {
        check_function_decision(item, always_reject)?;
        self.check_unambiguous_pending(item)?;
        if let Some(decided) = self.decide_protected(item, always_reject, false) {
            return decided;
        }
        self.approvals.try_decide_registered(
            item,
            always_reject,
            false,
            rejection_message,
            &self.approval_capabilities,
        )?;
        self.restored_unbound_approval_call_ids
            .remove(item.call_id());
        self.forget_restored_function_decision(item);
        Ok(())
    }

    /// Stage new user input for the next model call of the resumed run.
    pub fn add_input(&mut self, input: impl Into<StagedInput>) -> Result<()> {
        if self.final_output.is_some() {
            return Err(AgentsError::user("Cannot add input to a terminal RunState"));
        }
        if let Some(max) = self.max_turns
            && self.current_turn >= max
        {
            return Err(AgentsError::user(
                "Cannot add input to a RunState with no remaining model turns",
            ));
        }
        if self.tool_result_may_end_run {
            return Err(AgentsError::user(
                "Cannot add input to an interrupted RunState whose tool result may end the run",
            ));
        }
        match input.into() {
            StagedInput::Text(t) => self.pending_input.push(InputItem::user(t)),
            StagedInput::Items(items) => self.pending_input.extend(items),
        }
        Ok(())
    }

    /// Discard staged input.
    pub fn clear_pending_input(&mut self) {
        self.pending_input.clear();
    }

    /// Serialize to JSON, in the Python SDK's `agents.run_state` envelope.
    pub fn to_json(&self) -> Result<Value> {
        wire::to_wire(self, false)
    }

    /// Serialize to JSON, keeping the explicit tracing export API key in the trace payload.
    ///
    /// Mirrors `to_json(include_tracing_api_key=True)`. [`to_json`](Self::to_json) only keeps
    /// the key's hash, so a resumed run cannot export with a different key unnoticed; opt in
    /// only when the snapshot is stored somewhere the key may live.
    pub fn to_json_with_tracing_api_key(&self) -> Result<Value> {
        wire::to_wire(self, true)
    }

    /// Serialize, refusing a context that no SDK could restore.
    ///
    /// Mirrors `to_json(strict_context=True)`. Python's deserializer requires the serialized
    /// context to be a JSON object ("Serialized run state context must be a mapping"), so a
    /// snapshot carrying a string, number or array context is one the Python SDK — and this
    /// one's own strict read — will refuse. Catching it at write time reports the problem
    /// while the run that produced it is still at hand, instead of at the resume.
    pub fn to_json_strict(&self) -> Result<Value> {
        if let Some(context) = &self.context
            && !context.is_object()
        {
            return Err(AgentsError::user(
                "RunState serialization requires context to be a JSON object when                  strict_context is set. Serialize the application context to an object before                  storing it on the run state.",
            ));
        }
        self.to_json()
    }

    /// Serialize to a JSON string.
    pub fn to_json_string(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.to_json()?)?)
    }

    /// Deserialize from JSON (only from trusted storage).
    ///
    /// Reads the Python envelope as well as the flat `"1.0"` snapshots this crate used to
    /// write.
    pub fn from_json(mut value: Value) -> Result<Self> {
        wire::rename_python_async_alias(&mut value);
        let version = wire::validate_schema_version(&value)?;
        let version = version.as_str();
        let is_legacy_rust = wire::is_legacy_rust_envelope(&value);
        if !is_legacy_rust {
            wire::validate_envelope(&value, version)?;
        }
        let context_meta = value
            .get("context")
            .and_then(|c| c.get("context_meta"))
            .cloned();
        let (strict_major, strict_minor) = STRICT_APPROVAL_BINDING_MIN_SCHEMA_VERSION;
        // A flat Rust `"1.0"` snapshot predates the ledger entirely: it never recorded one, so
        // every decision in it would look unbound. Only the Python-compatible envelope is held
        // to the strict rule, and only from the version that introduced the binding.
        let strict_binding =
            !is_legacy_rust && wire::schema_version_at_least(version, strict_major, strict_minor);
        let mut state = if is_legacy_rust {
            wire::from_legacy_rust(value.clone())?
        } else {
            wire::from_wire(&value, version)?
        };
        if strict_binding {
            wire::validate_completed_tool_invocations(&state, &value)?;
            state.restored_unbound_approval_call_ids = state.unbound_approval_call_ids();
        } else if !is_legacy_rust {
            wire::reconstruct_legacy_pending_bindings(&mut state);
            // A per-call decision (or restored history call) the reconstruction could not bind
            // to an invocation is asked again. Port of the legacy branch of
            // `_mark_restored_unbound_approval_call_ids`.
            let unbound = state.unbound_approval_call_ids();
            state.restored_unbound_approval_call_ids.extend(unbound);
        }
        if !is_legacy_rust {
            let unbindable = wire::hosted_pending_without_arguments(&state, &value);
            state.restored_unbound_approval_call_ids.extend(unbindable);
        }
        if !is_legacy_rust && wire::schema_version_at_least(version, 1, 7) {
            state.foreign_owner_call_ids = wire::foreign_owner_call_ids(&state, &value);
        }
        if state.context_requires_restoration {
            // Python logs the same warning here and leaves the decision to the caller;
            // `from_json_with` turns it into an error under `strict_context`.
            log::warn!(
                target: crate::logger::LOG_TARGET,
                "{}",
                wire::context_meta_warning(context_meta.as_ref()),
            );
        }
        if !is_legacy_rust {
            state.restored_function_approval_keys = state
                .approvals
                .0
                .keys()
                .filter(|key| {
                    crate::run_context::parse_hosted_key(key).is_none()
                        && key
                            .split_once('\u{1}')
                            .is_some_and(|(owner, _)| !owner.is_empty())
                })
                .cloned()
                .collect();
        }
        state.legacy_hook_identity_snapshot = version_precedes(version, (1, 21));
        state.legacy_name_owner_snapshot = version_precedes(version, (1, 7));
        state.nested_history_lineage_unknown =
            !is_legacy_rust && version_precedes(version, (1, 13));
        // The in-memory state is always current; the version only describes the payload read.
        state.schema_version = CURRENT_SCHEMA_VERSION.to_string();
        Ok(state)
    }

    /// Call ids that no ledger entry binds to an invocation: those carrying a per-call
    /// approval decision, and every tool call restored from history. Port of
    /// `RunContextWrapper._mark_restored_unbound_approval_call_ids` plus the
    /// history-occurrence pass of `_reconcile_tool_invocations`, so not even a sticky decision
    /// can authorize a historical call id whose binding is missing.
    fn unbound_approval_call_ids(&self) -> BTreeSet<String> {
        self.approvals
            .0
            .values()
            .flat_map(|record| {
                record
                    .approved_call_ids
                    .iter()
                    .chain(record.rejected_call_ids.iter())
                    .cloned()
            })
            .chain(wire::history_tool_call_ids(self))
            .filter(|call_id| !self.tool_invocations.contains_key(call_id))
            .collect()
    }

    /// Deserialize from a JSON string (only from trusted storage).
    pub fn from_json_str(s: &str) -> Result<Self> {
        Self::from_json(wire::parse_json(s)?)
    }

    /// Deserialize, deciding what to do about a context the snapshot cannot restore.
    ///
    /// Mirrors the `context_override` / `strict_context` arguments of Python's
    /// `RunState.from_string`: a snapshot whose `context_meta` reports a custom or omitted
    /// context is an error under [`ContextRestoreOptions::strict_context`] and a warning
    /// otherwise, and an override silences both by supplying the context itself.
    ///
    /// Neither option authenticates the snapshot. [`from_json`](Self::from_json) is the
    /// non-strict form, and warns on the same condition.
    pub fn from_json_with(value: Value, options: ContextRestoreOptions) -> Result<Self> {
        let warning =
            wire::context_meta_warning(value.get("context").and_then(|c| c.get("context_meta")));
        let mut state = Self::from_json(value)?;
        if let Some(context) = options.context_override {
            state.context = Some(context);
            state.context_requires_restoration = false;
        } else if state.context_requires_restoration && options.strict_context {
            return Err(AgentsError::user(warning));
        }
        Ok(state)
    }

    /// Deserialize from a JSON string with [`ContextRestoreOptions`].
    pub fn from_json_str_with(s: &str, options: ContextRestoreOptions) -> Result<Self> {
        Self::from_json_with(wire::parse_json(s)?, options)
    }

    /// Attach a serialized application context.
    pub fn with_context(mut self, context: Value) -> Self {
        self.context = Some(context);
        self
    }
}

/// The identity checks of `RunContextWrapper._apply_approval_decision` for an item that is not a
/// hosted MCP request (the hosted branch is checked by the approvals themselves): a decision is
/// recorded only for a call that has an id and a canonical invocation identity, because a
/// decision is bound to that identity.
fn check_function_decision(item: &ToolApprovalItem, always: bool) -> Result<()> {
    use crate::run_internal::tool_invocation::tool_invocation_identity;

    let raw = item.raw_item.to_value();
    let raw_type = raw.get("type").and_then(Value::as_str).unwrap_or_default();
    let wraps_mcp = raw_type == "hosted_tool_call"
        && raw
            .get("provider_data")
            .and_then(|p| p.get("type"))
            .and_then(Value::as_str)
            == Some("mcp_approval_request");
    if raw_type == "mcp_approval_request" {
        return Ok(());
    }
    if wraps_mcp {
        // A wrapped request is bindable only when the request itself names its server and
        // tool; the wrapper's own fields never stand in for them.
        let field = |name: &str| {
            raw.get("provider_data")
                .and_then(|p| p.get(name))
                .and_then(Value::as_str)
                .is_some_and(|v| !v.is_empty())
        };
        return if field("name") && field("server_label") {
            Ok(())
        } else {
            Err(AgentsError::model_behavior(
                "Approval decisions require a canonical invocation identity.",
            ))
        };
    }
    let call_id = item.call_id();
    let recognized = matches!(
        raw_type,
        "function_call"
            | "apply_patch_call"
            | "computer_call"
            | "custom_tool_call"
            | "local_shell_call"
            | "shell_call"
    );
    if recognized && call_id.is_empty() {
        return Err(AgentsError::model_behavior(
            "Approval decisions require a non-empty call ID for recognized tool invocations.",
        ));
    }
    if call_id.is_empty() && !always {
        return Err(AgentsError::model_behavior(
            "Per-call approval decisions require a non-empty call ID.",
        ));
    }
    if !call_id.is_empty() && tool_invocation_identity(&raw, None).is_none() {
        return Err(AgentsError::model_behavior(
            "Approval decisions require a canonical invocation identity.",
        ));
    }
    Ok(())
}

/// Input that can be staged on a run state.
#[derive(Debug, Clone)]
pub enum StagedInput {
    Text(String),
    Items(Vec<InputItem>),
}

impl From<&str> for StagedInput {
    fn from(value: &str) -> Self {
        StagedInput::Text(value.to_string())
    }
}

impl From<String> for StagedInput {
    fn from(value: String) -> Self {
        StagedInput::Text(value)
    }
}

impl From<Vec<InputItem>> for StagedInput {
    fn from(value: Vec<InputItem>) -> Self {
        StagedInput::Items(value)
    }
}

/// Whether a `major.minor` schema version sorts before `minimum`. A version that does not parse
/// is not treated as legacy.
fn version_precedes(version: &str, minimum: (u32, u32)) -> bool {
    let Some((major, minor)) = version.split_once('.') else {
        return false;
    };
    match (major.parse::<u32>(), minor.parse::<u32>()) {
        (Ok(major), Ok(minor)) => (major, minor) < minimum,
        _ => false,
    }
}
