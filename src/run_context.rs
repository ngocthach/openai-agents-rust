//! Run context: the app-defined context object plus SDK runtime metadata. Mirrors
//! `agents.run_context.RunContextWrapper`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::items::{InputItem, ToolApprovalItem};
use crate::usage::Usage;

/// Approval decisions for one tool identity (`agent name` + `tool name`): exact call decisions
/// and an optional default for calls that have none.
///
/// A persistent (`always`) decision sets the default and also decides its own call exactly, so
/// changing the default later never changes a call that was already decided.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "ApprovalRecordRepr")]
pub struct ApprovalRecord {
    /// Calls approved one by one.
    #[serde(default)]
    pub approved_call_ids: BTreeSet<String>,
    /// Calls rejected one by one.
    #[serde(default)]
    pub rejected_call_ids: BTreeSet<String>,
    /// The decision for calls without an exact one: `Some(true)` always approve,
    /// `Some(false)` always reject.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_decision: Option<bool>,
    /// Custom rejection messages keyed by call id.
    #[serde(default)]
    pub rejection_messages: BTreeMap<String, String>,
    /// Rejection message of the default rejection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sticky_rejection_message: Option<String>,
}

/// The serialized form of [`ApprovalRecord`], which also reads the `approved_always` and
/// `rejected_always` flags of earlier releases (approval wins when both are set).
#[derive(Deserialize)]
struct ApprovalRecordRepr {
    #[serde(default)]
    approved_always: bool,
    #[serde(default)]
    approved_call_ids: BTreeSet<String>,
    #[serde(default)]
    rejected_always: bool,
    #[serde(default)]
    rejected_call_ids: BTreeSet<String>,
    #[serde(default)]
    default_decision: Option<bool>,
    #[serde(default)]
    rejection_messages: BTreeMap<String, String>,
    #[serde(default)]
    sticky_rejection_message: Option<String>,
}

impl From<ApprovalRecordRepr> for ApprovalRecord {
    fn from(repr: ApprovalRecordRepr) -> Self {
        let legacy = if repr.approved_always {
            Some(true)
        } else if repr.rejected_always {
            Some(false)
        } else {
            None
        };
        Self {
            approved_call_ids: repr.approved_call_ids,
            rejected_call_ids: repr.rejected_call_ids,
            default_decision: legacy.or(repr.default_decision),
            rejection_messages: repr.rejection_messages,
            sticky_rejection_message: repr.sticky_rejection_message,
        }
    }
}

/// The decision recorded for one tool call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApprovalStatus {
    /// `Some(true)` approved, `Some(false)` rejected, `None` undecided.
    pub approved: Option<bool>,
    /// The model-visible rejection message, when one was recorded.
    pub rejection_message: Option<String>,
}

/// Serializable approval decisions keyed by tool identity (`agent` + `tool`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ApprovalsState(pub BTreeMap<String, ApprovalRecord>);

fn approval_key(agent: &str, tool_name: &str) -> String {
    format!("{agent}\u{1}{tool_name}")
}

/// Separator between an approval key and the capability fingerprint a decision is bound to. No
/// agent or tool name contains it, so a bound key never collides with an unbound one.
const CAPABILITY_SEP: char = '\u{3}';

/// Key of a function-tool decision bound to one capability fingerprint.
fn bound_approval_key(agent: &str, tool_name: &str, fingerprint: &str) -> String {
    format!("{agent}\u{1}{tool_name}{CAPABILITY_SEP}{fingerprint}")
}

/// Split a bound key into its unbound key (`agent \u{1} tool`) and its capability fingerprint;
/// `None` for an unbound or hosted key.
pub(crate) fn split_bound_approval_key(key: &str) -> Option<(&str, &str)> {
    if parse_hosted_key(key).is_some() {
        return None;
    }
    key.rsplit_once(CAPABILITY_SEP)
}

/// Join an unbound key and a capability fingerprint into a bound key.
pub(crate) fn join_bound_approval_key(key: &str, fingerprint: &str) -> String {
    format!("{key}{CAPABILITY_SEP}{fingerprint}")
}

/// Separator between a capability fingerprint and the identity of the live agent that owns the
/// decision. Neither a hex fingerprint nor an agent identity contains it.
const OWNER_SEP: char = '\u{4}';

/// The capability a decision is bound to: the tool's fingerprint as `agent` exposes it, owned by
/// that very agent. Python binds a function-tool decision to the agent object; an identical
/// clone has the same fingerprint but another owner, so it is asked again.
pub(crate) fn owned_capability<C: Send + Sync + 'static>(
    agent: &crate::agent::Agent<C>,
    tool: &crate::tool::FunctionTool<C>,
) -> String {
    format!(
        "{}{OWNER_SEP}{}",
        function_tool_capability_fingerprint(&agent.name, tool),
        agent.approval_owner_id()
    )
}

/// The fingerprint part of a bound capability, without the live owner, as a snapshot stores it:
/// an owner identity means nothing in another process.
pub(crate) fn detached_capability(capability: &str) -> &str {
    capability
        .split_once(OWNER_SEP)
        .map_or(capability, |(fingerprint, _)| fingerprint)
}

/// A resumed snapshot's decisions and capability registry with their live owners removed, so
/// they decide for the agent of the resumed graph filed under their key.
pub(crate) fn detach_capabilities(
    approvals: ApprovalsState,
    capabilities: &BTreeMap<String, ApprovalCapability>,
) -> (ApprovalsState, BTreeMap<String, ApprovalCapability>) {
    // Owned records were decided in a live context after any detached record of the same key,
    // so they are merged over it, the later decision winning.
    let (owned, mut detached): (BTreeMap<_, _>, BTreeMap<_, _>) =
        approvals.0.into_iter().partition(|(key, _)| {
            split_bound_approval_key(key)
                .is_some_and(|(_, capability)| capability.contains(OWNER_SEP))
        });
    for (key, record) in owned {
        let (unbound, capability) =
            split_bound_approval_key(&key).expect("an owned record is bound");
        let key = join_bound_approval_key(unbound, detached_capability(capability));
        let mut later = ApprovalsState::default();
        later.0.insert(key, record);
        let mut merged = ApprovalsState(std::mem::take(&mut detached));
        merged.merge(&later);
        detached = merged.0;
    }
    let detached = ApprovalsState(detached);
    let capabilities = capabilities
        .iter()
        .map(|(call_id, capability)| {
            let mut capability = capability.clone();
            capability.fingerprint = detached_capability(&capability.fingerprint).to_string();
            (call_id.clone(), capability)
        })
        .collect();
    (detached, capabilities)
}

/// The capability a function-tool approval was raised for: the record owner, the tool key the
/// decision is filed under, and the fingerprint of the tool the owner exposed at the time.
///
/// The runner registers one per call id whenever it pauses a function tool call for approval, so
/// a decision taken on that interruption (through [`RunContext::approve_tool`],
/// [`RunState::approve`](crate::run_state::RunState::approve) and their siblings) is bound to
/// the exact tool that asked. A bound decision authorizes only a tool with the same fingerprint,
/// on the same agent: a same-named tool with another description, schema, namespace or origin,
/// the same tool on an agent with another name, or the same tool on a clone of the agent
/// ([`Agent`](crate::agent::Agent)'s `Clone` makes a different agent, as Python's `agent.clone()`
/// does) is asked again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalCapability {
    /// The owner the decision is recorded under (agent name, or identity key of a same-named
    /// agent).
    pub agent: String,
    /// The tool key the decision is recorded under (see [`approval_tool_key`]).
    pub tool_key: String,
    /// SHA-256 (hex) of the tool's capability (see [`function_tool_capability_fingerprint`]),
    /// followed in a live context by `\u{4}` and an identity of the agent that owns the
    /// decision. The identity is process-local: a resumed [`RunState`](crate::run_state::RunState)
    /// (and its JSON) keeps the fingerprint alone, which decides for the agent of the resumed
    /// graph filed under [`agent`](Self::agent) with that fingerprint. A context's decisions
    /// moved by
    /// [`RunContext::export_approvals`] / [`RunContext::import_approvals`] keep their owner, so
    /// they authorize only that same agent object in this process.
    pub fingerprint: String,
}

/// Stable SHA-256 (hex) fingerprint of a function tool as `agent_name` exposes it: the agent
/// name, tool name, namespace, description, parameter schema and tool origin, hashed as
/// canonical JSON (sorted keys), so it is the same in every process that builds the same tool.
///
/// Closures are not part of it: two tools that differ only in their body cannot be told apart.
pub fn function_tool_capability_fingerprint<C: Send + Sync + 'static>(
    agent_name: &str,
    tool: &crate::tool::FunctionTool<C>,
) -> String {
    crate::run_internal::tool_invocation::canonical_digest(&serde_json::json!({
        "kind": "function_tool_capability",
        "agent": agent_name,
        "name": tool.name,
        "namespace": tool.namespace,
        "description": tool.description,
        "parameters": tool.params_json_schema,
        "origin": tool.tool_origin(),
    }))
}

/// The fingerprint registered for `item`'s call, when it was registered for the same owner and
/// tool key. Hosted MCP requests are never bound.
fn capability_for<'a>(
    capabilities: &'a BTreeMap<String, ApprovalCapability>,
    item: &ToolApprovalItem,
) -> Option<&'a str> {
    if hosted_request(item).is_some() {
        return None;
    }
    let capability = capabilities.get(item.call_id())?;
    (capability.agent == item.agent
        && capability.tool_key == approval_tool_key(&item.tool_name, &item.raw_item))
    .then_some(capability.fingerprint.as_str())
}

/// Tool names whose sticky decisions are scoped by invocation type: the native `apply_patch_call`
/// tool and a custom tool can both be called `apply_patch`, and approving one must not approve the
/// other. Mirrors `RunContextWrapper._approval_keys_for_scope`.
const SCOPED_APPROVAL_TOOL: &str = "apply_patch";

/// The key a decision about `tool_name` is recorded under, given how the tool was invoked
/// (`apply_patch_call`, `custom_tool_call`, `function_call`, ...). Only `apply_patch` is scoped;
/// every other name keys as itself.
pub fn scoped_tool_key(tool_name: &str, invocation_type: Option<&str>) -> String {
    if tool_name == SCOPED_APPROVAL_TOOL {
        format!("{tool_name}:{}", invocation_type.unwrap_or("function_call"))
    } else {
        tool_name.to_string()
    }
}

/// Prefix of the key a deferred top-level function tool's decisions are recorded under. Mirrors
/// Python's `deferred_top_level:<name>` approval key.
pub(crate) const DEFERRED_TOP_LEVEL_PREFIX: &str = "deferred_top_level:";

/// [`scoped_tool_key`] for the tool call an approval item stands for.
///
/// A deferred top-level tool is called under a namespace equal to its own name. Its decisions
/// are recorded under their own key, so approving it permanently never authorizes a visible tool
/// that has the same bare name.
pub fn approval_tool_key(tool_name: &str, call: &crate::items::FunctionCall) -> String {
    let namespace = call
        .extra
        .get("namespace")
        .and_then(Value::as_str)
        .filter(|ns| !ns.is_empty());
    if namespace == Some(tool_name) {
        return format!("{DEFERRED_TOP_LEVEL_PREFIX}{tool_name}");
    }
    scoped_tool_key(tool_name, call.extra.get("type").and_then(Value::as_str))
}

/// The names a lookup consults, most specific first: a scoped `apply_patch:<type>` key falls back
/// to the bare name for decisions recorded before scoping existed.
fn lookup_names(tool_name: &str) -> impl Iterator<Item = &str> {
    let bare = tool_name
        .strip_prefix(SCOPED_APPROVAL_TOOL)
        .filter(|rest| rest.starts_with(':'))
        .map(|_| SCOPED_APPROVAL_TOOL);
    std::iter::once(tool_name).chain(bare)
}

/// Reserved marker that starts the tool half of a hosted MCP approval key. No tool name can
/// contain it, so hosted records never collide with function or native tool records.
const HOSTED_MARKER: char = '\u{2}';
/// Separator between the fields of a hosted MCP approval key.
const HOSTED_SEP: char = '\u{1f}';

/// Key of a sticky hosted MCP decision, scoped by server label and tool name. Hosted MCP
/// decisions belong to no agent. Mirrors Python's `("hosted_mcp", server_label, tool_name)`.
pub(crate) fn hosted_server_tool_key(server_label: &str, tool_name: &str) -> String {
    format!("\u{1}{HOSTED_MARKER}hosted_mcp{HOSTED_SEP}{server_label}{HOSTED_SEP}{tool_name}")
}

/// Key of an exact-call hosted MCP decision whose request carries no full identity. Mirrors
/// Python's `("hosted_mcp_call", request_id)`.
pub(crate) fn hosted_request_key(request_id: &str) -> String {
    format!("\u{1}{HOSTED_MARKER}hosted_mcp_call{HOSTED_SEP}{request_id}")
}

/// Key of the lookup-only mirror that lets a name-based query see one exact hosted MCP
/// decision. It never authorizes anything. Mirrors Python's `("hosted_mcp_query", tool, id)`.
pub(crate) fn hosted_query_key(tool_name: &str, request_id: &str) -> String {
    format!("\u{1}{HOSTED_MARKER}hosted_mcp_query{HOSTED_SEP}{tool_name}{HOSTED_SEP}{request_id}")
}

/// A typed hosted MCP approval identity, decoded from a reserved key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HostedApprovalIdentity {
    ServerTool {
        server_label: String,
        tool_name: String,
    },
    Request {
        request_id: String,
    },
    Query {
        tool_name: String,
        request_id: String,
    },
}

/// Decode a reserved hosted MCP key; `None` for function and native tool keys.
pub(crate) fn parse_hosted_key(key: &str) -> Option<HostedApprovalIdentity> {
    let rest = key.strip_prefix('\u{1}')?.strip_prefix(HOSTED_MARKER)?;
    let parts: Vec<&str> = rest.split(HOSTED_SEP).collect();
    match parts.as_slice() {
        ["hosted_mcp", label, tool] => Some(HostedApprovalIdentity::ServerTool {
            server_label: (*label).to_string(),
            tool_name: (*tool).to_string(),
        }),
        ["hosted_mcp_call", id] => Some(HostedApprovalIdentity::Request {
            request_id: (*id).to_string(),
        }),
        ["hosted_mcp_query", tool, id] => Some(HostedApprovalIdentity::Query {
            tool_name: (*tool).to_string(),
            request_id: (*id).to_string(),
        }),
        _ => None,
    }
}

/// The identity fields of a hosted MCP approval request. Port of
/// `HostedMCPApprovalRequestIdentity`: every field is `None` unless it is a non-empty string.
struct HostedRequest<'a> {
    request_id: Option<&'a str>,
    server_label: Option<&'a str>,
    tool_name: Option<&'a str>,
}

impl HostedRequest<'_> {
    fn identity(&self) -> Option<(&str, &str)> {
        self.server_label.zip(self.tool_name)
    }
}

fn non_empty(s: &str) -> Option<&str> {
    (!s.is_empty()).then_some(s)
}

/// The hosted MCP request an approval item stands for, if it is one. The tool name falls back
/// to the item's own `tool_name` the way Python reads persisted legacy items.
fn hosted_request(item: &ToolApprovalItem) -> Option<HostedRequest<'_>> {
    let raw = &item.raw_item;
    match raw.extra.get("type").and_then(Value::as_str) {
        Some("mcp_approval_request") => {}
        // A generic hosted call wrapping a request: the request's own payload is its identity,
        // and a malformed id there is never replaced by the wrapper's call id.
        Some("hosted_tool_call") => {
            let provider = raw.extra.get("provider_data").filter(|p| {
                p.get("type").and_then(Value::as_str) == Some("mcp_approval_request")
            })?;
            let field = |name: &str| {
                provider
                    .get(name)
                    .and_then(Value::as_str)
                    .and_then(non_empty)
            };
            return Some(HostedRequest {
                request_id: field("id"),
                server_label: field("server_label"),
                tool_name: field("name"),
            });
        }
        _ => return None,
    }
    Some(HostedRequest {
        request_id: non_empty(&raw.call_id),
        server_label: raw
            .extra
            .get("server_label")
            .and_then(Value::as_str)
            .and_then(non_empty),
        tool_name: non_empty(&raw.name),
    })
}

/// The bare tool name a legacy (pre-scoping) hosted MCP record was stored under.
fn hosted_legacy_name<'a>(item: &'a ToolApprovalItem, request: &HostedRequest<'a>) -> &'a str {
    request.tool_name.unwrap_or(&item.tool_name)
}

/// Record one decision on a record. Port of the per-record branch of
/// `RunContextWrapper._apply_approval_decision`: a persistent decision sets the record's default,
/// and every decision also decides its own call exactly, so a later default never changes it.
fn apply_decision(
    rec: &mut ApprovalRecord,
    call_id: &str,
    sticky: bool,
    approve: bool,
    message: Option<String>,
) {
    if sticky {
        rec.default_decision = Some(approve);
        rec.sticky_rejection_message = message.clone();
    }
    if approve {
        rec.rejected_call_ids.remove(call_id);
        rec.approved_call_ids.insert(call_id.to_string());
    } else {
        rec.approved_call_ids.remove(call_id);
        rec.rejected_call_ids.insert(call_id.to_string());
    }
    match message {
        Some(m) => {
            rec.rejection_messages.insert(call_id.to_string(), m);
        }
        None => {
            rec.rejection_messages.remove(call_id);
        }
    }
}

/// The record that decides `call_id` among `records`, in lookup order: the first with an exact
/// decision, else the first with a default. Port of the exact-first ordering of
/// `_approval_records_for_key`, so a default never overrides a call decided elsewhere.
fn deciding<'a>(
    records: impl IntoIterator<Item = &'a ApprovalRecord>,
    call_id: &str,
) -> Option<&'a ApprovalRecord> {
    let records: Vec<&ApprovalRecord> = records.into_iter().collect();
    records
        .iter()
        .find(|rec| per_call_status(rec, call_id).is_some())
        .or_else(|| records.iter().find(|rec| rec.default_decision.is_some()))
        .copied()
}

/// Only an exact-call decision. Port of `_get_per_call_approval_status_for_record`.
fn per_call_status(rec: &ApprovalRecord, call_id: &str) -> Option<bool> {
    if rec.approved_call_ids.contains(call_id) {
        Some(true)
    } else if rec.rejected_call_ids.contains(call_id) {
        Some(false)
    } else {
        None
    }
}

/// The model-visible message of a decided record. Port of `_get_rejection_message_for_key`.
fn record_rejection_message(rec: &ApprovalRecord, call_id: &str) -> Option<String> {
    if rec.approved_call_ids.contains(call_id) {
        return None;
    }
    if rec.rejected_call_ids.contains(call_id) {
        return rec.rejection_messages.get(call_id).cloned();
    }
    if rec.default_decision == Some(false) {
        return rec
            .rejection_messages
            .get(call_id)
            .or(rec.sticky_rejection_message.as_ref())
            .cloned();
    }
    None
}

impl ApprovalsState {
    /// Approve a call; `always` approves future calls to the same tool by the same agent.
    ///
    /// An item that cannot carry the decision (a hosted MCP request without a request id, or a
    /// sticky decision without a server label and tool name) records nothing; use
    /// [`try_approve`](Self::try_approve) to get the reason.
    pub fn approve(&mut self, item: &ToolApprovalItem, always: bool) {
        let _ = self.try_approve(item, always);
    }

    /// Reject a call; `always` rejects future calls to the same tool by the same agent.
    /// Records nothing for an item that cannot carry the decision; see
    /// [`try_reject`](Self::try_reject).
    pub fn reject(&mut self, item: &ToolApprovalItem, always: bool, message: Option<String>) {
        let _ = self.try_reject(item, always, message);
    }

    /// [`approve`](Self::approve), failing the way Python's `approve_tool` raises.
    pub fn try_approve(&mut self, item: &ToolApprovalItem, always: bool) -> crate::Result<()> {
        self.decide(item, always, true, None, None)
    }

    /// [`reject`](Self::reject), failing the way Python's `reject_tool` raises.
    pub fn try_reject(
        &mut self,
        item: &ToolApprovalItem,
        always: bool,
        message: Option<String>,
    ) -> crate::Result<()> {
        self.decide(item, always, false, message, None)
    }

    /// Record a decision, bound to the capability registered for the item's call in
    /// `capabilities` when there is one (see [`ApprovalCapability`]); unbound otherwise.
    pub(crate) fn try_decide_registered(
        &mut self,
        item: &ToolApprovalItem,
        always: bool,
        approve: bool,
        message: Option<String>,
        capabilities: &BTreeMap<String, ApprovalCapability>,
    ) -> crate::Result<()> {
        let fingerprint = capability_for(capabilities, item).map(str::to_string);
        self.decide(item, always, approve, message, fingerprint.as_deref())
    }

    /// The key a decision about `item` under `tool_key` is recorded under.
    fn decision_key(item: &ToolApprovalItem, tool_key: &str, fingerprint: Option<&str>) -> String {
        match fingerprint {
            Some(fp) => bound_approval_key(&item.agent, tool_key, fp),
            None => approval_key(&item.agent, tool_key),
        }
    }

    fn decide(
        &mut self,
        item: &ToolApprovalItem,
        always: bool,
        approve: bool,
        message: Option<String>,
        fingerprint: Option<&str>,
    ) -> crate::Result<()> {
        let Some(request) = hosted_request(item) else {
            let key = approval_tool_key(&item.tool_name, &item.raw_item);
            // A decision about a deferred top-level tool also decides its call for a query by the
            // bare name; only the deferred key takes a new default.
            if let Some(bare) = key.strip_prefix(DEFERRED_TOP_LEVEL_PREFIX) {
                let rec = self
                    .0
                    .entry(Self::decision_key(item, bare, fingerprint))
                    .or_default();
                apply_decision(rec, item.call_id(), false, approve, message.clone());
            }
            let rec = self
                .0
                .entry(Self::decision_key(item, &key, fingerprint))
                .or_default();
            apply_decision(rec, item.call_id(), always, approve, message);
            return Ok(());
        };
        // Validate everything before touching the ledger, so a refused decision leaves it as
        // it was. Port of the hosted branch of `_apply_approval_decision`.
        let request_id = request.request_id.ok_or_else(|| {
            crate::AgentsError::user(
                "Hosted MCP approval decisions require a non-empty request id.",
            )
        })?;
        let identity = request.identity();
        if always && identity.is_none() {
            return Err(crate::AgentsError::user(
                "Persistent hosted MCP approval decisions require a non-empty server_label \
                 and tool name.",
            ));
        }
        let Some((label, tool)) = identity else {
            return Err(crate::AgentsError::model_behavior(
                "Approval decisions require a canonical invocation identity.",
            ));
        };
        let rec = self
            .0
            .entry(hosted_server_tool_key(label, tool))
            .or_default();
        apply_decision(rec, request_id, always, approve, message.clone());
        // Exact name-based lookup without adding an authorization source.
        let query = self
            .0
            .entry(hosted_query_key(tool, request_id))
            .or_default();
        apply_decision(query, request_id, false, approve, message);
        Ok(())
    }

    /// Python's `_get_approval_status_for_record`: an exact call decision, else the default.
    fn record_status(rec: &ApprovalRecord, call_id: &str) -> Option<bool> {
        per_call_status(rec, call_id).or(rec.default_decision)
    }

    /// The first record, in lookup order, that decides `call_id`.
    fn deciding_record(
        &self,
        agent: &str,
        tool_name: &str,
        call_id: &str,
    ) -> Option<&ApprovalRecord> {
        let candidates = [agent, ""].into_iter().flat_map(|owner| {
            lookup_names(tool_name).flat_map(move |name| {
                [
                    self.0.get(&approval_key(owner, name)),
                    self.unique_bound_record(owner, name, call_id),
                ]
                .into_iter()
                .flatten()
            })
        });
        deciding(candidates, call_id)
    }

    /// The capability-bound record a name-only query may read for `owner` and `name`. Port of the
    /// name-only branch of `_approval_records_for_key`: with one bound record it answers; with
    /// several, only the one holding an exact decision for `call_id` does, so a query never picks
    /// between the sticky decisions of distinct capabilities.
    fn unique_bound_record(
        &self,
        owner: &str,
        name: &str,
        call_id: &str,
    ) -> Option<&ApprovalRecord> {
        let prefix = format!("{}{CAPABILITY_SEP}", approval_key(owner, name));
        let mut records: Vec<&ApprovalRecord> = self
            .0
            .range(prefix.clone()..)
            .take_while(|(key, _)| key.starts_with(&prefix))
            .map(|(_, rec)| rec)
            .collect();
        if records.len() > 1 {
            records.retain(|rec| per_call_status(rec, call_id).is_some());
        }
        match records.as_slice() {
            [rec] if Self::record_status(rec, call_id).is_some() => Some(rec),
            _ => None,
        }
    }

    /// The decision for a function tool call. Port of the function branch of
    /// `_approval_records_for_tool`: an ownerless (pre-1.18) record contributes only its exact
    /// call decisions, never a sticky grant, so an old permanent decision never picks an owner.
    ///
    /// A decision bound to `fingerprint` (the capability of the tool about to run) decides
    /// first, then one bound to its fingerprint without a live owner (read from a snapshot).
    /// Decisions bound to any other capability or owner are ignored, so the call is asked again;
    /// unbound decisions apply as they always did.
    pub(crate) fn function_tool_status(
        &self,
        agent: &str,
        tool_name: &str,
        call_id: &str,
        fingerprint: Option<&str>,
    ) -> ApprovalStatus {
        // A decision owned by the running agent decides first; one read from a snapshot has no
        // live owner and decides for any agent filed under this key with the same fingerprint.
        let bound = fingerprint.into_iter().flat_map(|fp| {
            [fp, detached_capability(fp)]
                .into_iter()
                .flat_map(move |fp| {
                    lookup_names(tool_name)
                        .filter_map(move |name| self.0.get(&bound_approval_key(agent, name, fp)))
                })
        });
        let owned =
            lookup_names(tool_name).filter_map(|name| self.0.get(&approval_key(agent, name)));
        let scoped: Vec<&ApprovalRecord> = bound.chain(owned).collect();
        // Any exact decision, also one read from an older snapshot, wins over a default.
        if let Some(rec) = scoped
            .iter()
            .find(|rec| per_call_status(rec, call_id).is_some())
        {
            return ApprovalStatus {
                approved: per_call_status(rec, call_id),
                rejection_message: record_rejection_message(rec, call_id),
            };
        }
        // A per-call decision recorded about a deferred top-level tool before it had its own key
        // sits under the bare name; it still answers for its own call, never as a default.
        let bare_per_call = tool_name
            .strip_prefix(DEFERRED_TOP_LEVEL_PREFIX)
            .and_then(|bare| self.0.get(&approval_key(agent, bare)))
            .filter(|rec| per_call_status(rec, call_id).is_some());
        let legacy = bare_per_call.or_else(|| {
            lookup_names(tool_name).find_map(|name| {
                self.0
                    .get(&approval_key("", name))
                    .filter(|rec| per_call_status(rec, call_id).is_some())
            })
        });
        if let Some(rec) = legacy {
            let approved = per_call_status(rec, call_id);
            return ApprovalStatus {
                approved,
                rejection_message: (approved == Some(false))
                    .then(|| rec.rejection_messages.get(call_id).cloned())
                    .flatten(),
            };
        }
        scoped
            .into_iter()
            .find(|rec| rec.default_decision.is_some())
            .map(|rec| ApprovalStatus {
                approved: rec.default_decision,
                rejection_message: record_rejection_message(rec, call_id),
            })
            .unwrap_or_default()
    }

    /// `Some(true)` approved, `Some(false)` rejected, `None` undecided.
    ///
    /// Decisions recorded without an owning agent (Python's agent-agnostic `approvals`
    /// bucket, and snapshots written before it bound function tools to their agent) apply to
    /// every agent and are consulted when the agent-specific record is undecided. The runner's
    /// function-tool path does not use this fallback for sticky grants; see
    /// `function_tool_status`.
    pub fn status(&self, agent: &str, tool_name: &str, call_id: &str) -> Option<bool> {
        self.deciding_record(agent, tool_name, call_id)
            .and_then(|rec| Self::record_status(rec, call_id))
    }

    /// Custom rejection message for a call: the message of the record that decides it.
    pub fn rejection_message(&self, agent: &str, tool_name: &str, call_id: &str) -> Option<String> {
        self.deciding_record(agent, tool_name, call_id)
            .and_then(|rec| record_rejection_message(rec, call_id))
    }

    /// The exact hosted MCP decision a name-only query sees for `call_id`, if one was made.
    /// The outer `Option` says whether the mirror decides the call at all.
    fn hosted_query(&self, tool_name: &str, call_id: &str) -> Option<(bool, Option<String>)> {
        let rec = self.0.get(&hosted_query_key(tool_name, call_id))?;
        let status = per_call_status(rec, call_id)?;
        Some((status, record_rejection_message(rec, call_id)))
    }

    /// The decision for a hosted MCP request with a full identity. Port of
    /// `_resolve_hosted_mcp_approval_decision`: the `(server_label, tool)` record decides first;
    /// otherwise only an exact-call decision under a legacy name counts, so a legacy sticky
    /// grant never authorizes a server it was not scoped to.
    pub(crate) fn hosted_decision(
        &self,
        agent: &str,
        server_label: &str,
        tool_name: &str,
        request_id: &str,
    ) -> ApprovalStatus {
        // Snapshots this crate wrote before hosted identities were typed keyed the decision
        // by the owning agent and `label:tool`.
        let scoped = format!("{server_label}:{tool_name}");
        let current: Vec<&ApprovalRecord> = self
            .0
            .get(&hosted_server_tool_key(server_label, tool_name))
            .into_iter()
            .chain(
                [agent, ""]
                    .iter()
                    .find_map(|owner| self.0.get(&approval_key(owner, &scoped))),
            )
            .collect();
        let status = |rec: &ApprovalRecord| ApprovalStatus {
            approved: Self::record_status(rec, request_id),
            rejection_message: record_rejection_message(rec, request_id),
        };
        if let Some(rec) = current
            .iter()
            .find(|rec| per_call_status(rec, request_id).is_some())
        {
            return status(rec);
        }
        // An exact legacy decision about this request outranks a default chosen later.
        let legacy = self.hosted_legacy_exact(agent, tool_name, request_id);
        if legacy.approved.is_some() {
            return legacy;
        }
        current
            .into_iter()
            .find(|rec| rec.default_decision.is_some())
            .map(status)
            .unwrap_or(legacy)
    }

    /// An exact-call decision recorded under the request id or the bare tool name.
    fn hosted_legacy_exact(
        &self,
        agent: &str,
        tool_name: &str,
        request_id: &str,
    ) -> ApprovalStatus {
        let exact = |rec: &ApprovalRecord| {
            per_call_status(rec, request_id).map(|approved| ApprovalStatus {
                approved: Some(approved),
                rejection_message: record_rejection_message(rec, request_id),
            })
        };
        self.0
            .get(&hosted_request_key(request_id))
            .and_then(exact)
            .or_else(|| {
                [agent, ""]
                    .iter()
                    .find_map(|owner| self.0.get(&approval_key(owner, tool_name)).and_then(exact))
            })
            .unwrap_or_default()
    }

    /// The decision that governs `call_id` when it runs as the call `item` stands for. Port of
    /// `RunContextWrapper.get_approval_status(..., existing_pending=item)` together with
    /// `get_rejection_message`.
    ///
    /// A hosted MCP request without a server label and tool name cannot be bound to a
    /// canonical invocation, so it is always undecided; only its legacy exact rejection
    /// message stays readable.
    pub fn status_for_item(&self, item: &ToolApprovalItem, call_id: &str) -> ApprovalStatus {
        self.status_for_item_bound(item, call_id, None)
    }

    /// [`status_for_item`](Self::status_for_item) for a function call whose capability
    /// fingerprint is known: a decision bound to it decides first, decisions bound to other
    /// capabilities never do.
    fn status_for_item_bound(
        &self,
        item: &ToolApprovalItem,
        call_id: &str,
        fingerprint: Option<&str>,
    ) -> ApprovalStatus {
        let Some(request) = hosted_request(item) else {
            let key = approval_tool_key(&item.tool_name, &item.raw_item);
            if let Some(fp) = fingerprint {
                let bound = self.function_tool_status(&item.agent, &key, call_id, Some(fp));
                if bound.approved.is_some() {
                    return bound;
                }
                // Only unbound records may answer now: an unbound sticky or exact decision of
                // the owner, then an ownerless one.
                let unbound = [item.agent.as_str(), ""].into_iter().flat_map(|owner| {
                    lookup_names(&key)
                        .filter_map(move |name| self.0.get(&approval_key(owner, name)))
                });
                return deciding(unbound, call_id)
                    .map(|rec| ApprovalStatus {
                        approved: Self::record_status(rec, call_id),
                        rejection_message: record_rejection_message(rec, call_id),
                    })
                    .unwrap_or_default();
            }
            return ApprovalStatus {
                approved: self.status(&item.agent, &key, call_id),
                rejection_message: self.rejection_message(&item.agent, &key, call_id),
            };
        };
        match request.identity() {
            Some((label, tool)) => self.hosted_decision(&item.agent, label, tool, call_id),
            None => ApprovalStatus {
                approved: None,
                rejection_message: self
                    .hosted_legacy_exact(&item.agent, hosted_legacy_name(item, &request), call_id)
                    .rejection_message,
            },
        }
    }

    /// Merge decisions from another state. `other` holds the later decisions: its exact
    /// decisions and its default replace ours for the same tool.
    pub fn merge(&mut self, other: &ApprovalsState) {
        for (k, v) in &other.0 {
            let rec = self.0.entry(k.clone()).or_default();
            // The merged-in decisions are the later ones, so their default replaces ours.
            if v.default_decision.is_some() {
                rec.default_decision = v.default_decision;
            }
            rec.approved_call_ids
                .extend(v.approved_call_ids.iter().cloned());
            rec.rejected_call_ids
                .extend(v.rejected_call_ids.iter().cloned());
            for id in &v.approved_call_ids {
                if !v.rejected_call_ids.contains(id) {
                    rec.rejected_call_ids.remove(id);
                }
            }
            for id in &v.rejected_call_ids {
                if !v.approved_call_ids.contains(id) {
                    rec.approved_call_ids.remove(id);
                }
            }
            rec.rejection_messages.extend(
                v.rejection_messages
                    .iter()
                    .map(|(a, b)| (a.clone(), b.clone())),
            );
            if v.sticky_rejection_message.is_some() {
                rec.sticky_rejection_message = v.sticky_rejection_message.clone();
            }
        }
    }
}

#[derive(Default)]
struct Inner {
    usage: Usage,
    /// The input list of the turn currently being executed.
    turn_input: Vec<InputItem>,
    approvals: ApprovalsState,
    /// Serialized nested `Agent::as_tool` run states awaiting approval, keyed by tool call id.
    nested_states: BTreeMap<String, Value>,
    /// Interruptions raised by nested agent tool runs, keyed by tool call id.
    nested_interruptions: BTreeMap<String, Vec<ToolApprovalItem>>,
    /// Nested `Agent::as_tool` runs resumed from a parked state and still in flight, keyed by
    /// tool call id: the state they were resumed from and the slot their progress lands in.
    nested_resumes: BTreeMap<String, (Value, crate::run::RunCheckpoint)>,
    /// The invocations decisions were recorded for, keyed by call id. Mirrors
    /// `RunContextWrapper._tool_invocations`: a decision binds the exact call it was made for.
    invocations: BTreeMap<String, crate::run_state::ToolInvocationRecord>,
    /// The capability each function-tool approval the runner raised was asked for, keyed by
    /// call id. A decision on that call is bound to it; see [`ApprovalCapability`].
    approval_capabilities: BTreeMap<String, ApprovalCapability>,
    /// Calls of local MCP tools bound to an agent's `tool_needs_approval` policy, by call id.
    /// Their approval must be given live, per call: see [`Inner::protected_status`].
    mcp_protected: BTreeSet<String>,
    /// The live approvals of protected calls. Never exported or serialized, so a restored run
    /// asks again. Mirrors `_ApprovalRecord.live_mcp_grants`.
    mcp_grants: BTreeSet<String>,
}

/// Refused for a persistent decision on a protected local MCP call.
pub(crate) const MCP_PER_CALL_DECISION: &str =
    "Local MCP tool policies require a per-call decision.";

impl Inner {
    /// `status` as it governs `call_id`: a protected call is approved only by a live grant,
    /// whatever approval was recorded for it, while a rejection still holds. Port of
    /// `_get_approval_status_for_record`'s live-grant rule.
    fn protected_status(&self, call_id: &str, status: Option<bool>) -> Option<bool> {
        if !self.mcp_protected.contains(call_id) {
            return status;
        }
        if self.mcp_grants.contains(call_id) {
            return Some(true);
        }
        status.filter(|approved| !approved)
    }

    /// Record a decision on a protected call, or `None` when the call is not protected. An
    /// approval is held as a live grant only; a rejection drops any grant and is recorded as
    /// usual.
    fn decide_protected(
        &mut self,
        call_id: &str,
        always: bool,
        approve: bool,
    ) -> Option<crate::Result<()>> {
        if !self.mcp_protected.contains(call_id) {
            return None;
        }
        if always {
            return Some(Err(crate::AgentsError::user(MCP_PER_CALL_DECISION)));
        }
        if approve {
            self.mcp_grants.insert(call_id.to_string());
            return Some(Ok(()));
        }
        self.mcp_grants.remove(call_id);
        None
    }
}

/// The tool call an approval is for, as the model wrote it. A native or custom call travels as
/// a `FunctionCall` whose `name`/`arguments` the SDK filled in; its own payload is the rest.
pub(crate) fn approval_call_value(call: &crate::items::FunctionCall) -> Value {
    let mut raw = call.to_value();
    if let Value::Object(map) = &mut raw {
        match map.get("type").and_then(Value::as_str) {
            Some("custom_tool_call") => {
                map.remove("arguments");
            }
            Some("shell_call" | "apply_patch_call" | "computer_call" | "local_shell_call") => {
                map.remove("arguments");
                map.remove("name");
            }
            _ => {}
        }
    }
    raw
}

/// The invocation a function-tool decision binds: the call id, the tool it routes to and its
/// arguments. Port of the `_tool_invocation_status` registration in `_apply_approval_decision`.
/// Other tool kinds are bound by the run that raises them.
pub(crate) fn approval_binding(
    item: &ToolApprovalItem,
) -> Option<(String, crate::run_state::ToolInvocationRecord)> {
    let raw = approval_call_value(&item.raw_item);
    // Native calls are scoped by their tool's name.
    let tool_name = match raw.get("type").and_then(Value::as_str)? {
        "function_call" | "custom_tool_call" => None,
        "shell_call" | "apply_patch_call" | "computer_call" | "local_shell_call" => {
            Some(item.tool_name.as_str())
        }
        _ => return None,
    };
    let id = crate::run_internal::tool_invocation::tool_invocation_identity_named(
        &raw, tool_name, None,
    )?;
    Some((
        id.call_id,
        crate::run_state::ToolInvocationRecord {
            invocation_type: id.invocation_type,
            approval_scope: id.approval_scope,
            fingerprint: id.fingerprint,
            executed: false,
            completed: false,
        },
    ))
}

/// Wrapper around the app context with shared usage and approval state.
///
/// Cloning is cheap: all clones share the same context, usage and approvals.
pub struct RunContext<C> {
    context: Arc<C>,
    inner: Arc<Mutex<Inner>>,
    tool_input: Option<Arc<Value>>,
    /// Call ids whose tool started running but whose output was never committed. Shared by
    /// clones (every run that reuses this context), fresh for a nested agent-tool context.
    /// Mirrors the `executed`/`completed` flags of `RunContextWrapper._tool_invocations`.
    uncommitted: Arc<Mutex<BTreeSet<String>>>,
    /// Function calls whose output was never committed, by call id, and whether each was made to
    /// a local MCP tool bound to an agent's approval policy. Shared and reset like `uncommitted`.
    open_function_calls: Arc<Mutex<BTreeMap<String, bool>>>,
    /// Computers lazily created by computer tools for this run, keyed by tool id. Shared by
    /// clones like `uncommitted`, fresh for a nested agent-tool context.
    computers: Arc<Mutex<BTreeMap<u64, crate::tool::ResolvedComputer>>>,
}

impl<C> Clone for RunContext<C> {
    fn clone(&self) -> Self {
        RunContext {
            context: self.context.clone(),
            inner: self.inner.clone(),
            tool_input: self.tool_input.clone(),
            uncommitted: self.uncommitted.clone(),
            open_function_calls: self.open_function_calls.clone(),
            computers: self.computers.clone(),
        }
    }
}

impl<C> fmt::Debug for RunContext<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunContext")
            .field("usage", &self.usage())
            .finish_non_exhaustive()
    }
}

impl<C> RunContext<C> {
    /// Wrap an app context.
    pub fn new(context: C) -> Self {
        RunContext {
            context: Arc::new(context),
            inner: Arc::new(Mutex::new(Inner::default())),
            tool_input: None,
            uncommitted: Arc::default(),
            open_function_calls: Arc::default(),
            computers: Arc::default(),
        }
    }

    /// Wrap an already shared app context.
    pub fn from_arc(context: Arc<C>) -> Self {
        RunContext {
            context,
            inner: Arc::new(Mutex::new(Inner::default())),
            tool_input: None,
            uncommitted: Arc::default(),
            open_function_calls: Arc::default(),
            computers: Arc::default(),
        }
    }

    /// The app-defined context object.
    pub fn context(&self) -> &C {
        &self.context
    }

    /// Shared handle to the app context.
    pub fn context_arc(&self) -> Arc<C> {
        self.context.clone()
    }

    /// Snapshot of the usage accumulated so far.
    pub fn usage(&self) -> Usage {
        self.inner
            .lock()
            .expect("run context poisoned")
            .usage
            .clone()
    }

    /// Add usage to the run total.
    pub fn add_usage(&self, usage: &Usage) {
        self.inner
            .lock()
            .expect("run context poisoned")
            .usage
            .add(usage);
        crate::usage::record_span_usage(self.usage_key(), usage);
    }

    /// Identifies this run's usage accumulator, shared by every clone and nested agent-tool run.
    pub(crate) fn usage_key(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Replace the usage total (used when resuming from a state).
    pub fn set_usage(&self, usage: Usage) {
        self.inner.lock().expect("run context poisoned").usage = usage;
    }

    /// The computer this run already created for the computer tool `tool_id`, if any.
    pub(crate) fn run_computer(&self, tool_id: u64) -> Option<Arc<dyn crate::computer::Computer>> {
        self.computers
            .lock()
            .expect("run context poisoned")
            .get(&tool_id)
            .map(|c| c.computer.clone())
    }

    /// Keep a computer created for this run. If another resolve stored one first, that one is
    /// returned and `created` is dropped.
    pub(crate) fn store_run_computer(
        &self,
        tool_id: u64,
        created: crate::tool::ResolvedComputer,
    ) -> Arc<dyn crate::computer::Computer> {
        self.computers
            .lock()
            .expect("run context poisoned")
            .entry(tool_id)
            .or_insert(created)
            .computer
            .clone()
    }

    /// Remove every computer this run created, so the caller can dispose of them.
    pub(crate) fn take_run_computers(&self) -> Vec<crate::tool::ResolvedComputer> {
        let mut computers = self.computers.lock().expect("run context poisoned");
        std::mem::take(&mut *computers).into_values().collect()
    }

    /// Structured input of the current `Agent::as_tool` invocation, if any.
    pub fn tool_input(&self) -> Option<&Value> {
        self.tool_input.as_deref()
    }

    /// Return a clone of this context that carries the given nested tool input.
    pub fn with_tool_input(&self, tool_input: Value) -> Self {
        RunContext {
            context: self.context.clone(),
            inner: self.inner.clone(),
            tool_input: Some(Arc::new(tool_input)),
            uncommitted: self.uncommitted.clone(),
            open_function_calls: self.open_function_calls.clone(),
            computers: self.computers.clone(),
        }
    }

    /// A clone that carries no nested tool input.
    pub(crate) fn without_tool_input(&self) -> Self {
        RunContext {
            tool_input: None,
            ..self.clone()
        }
    }

    /// A clone that shares everything but the invocation lifecycle, for a nested run.
    pub(crate) fn with_fresh_invocations(&self) -> Self {
        RunContext {
            uncommitted: Arc::default(),
            open_function_calls: Arc::default(),
            computers: Arc::default(),
            ..self.clone()
        }
    }

    /// Open a function call the model just made. Returns `false`, changing nothing, when the
    /// call id is still open on this context and either call is bound to a local MCP approval
    /// policy: such an approval belongs to one call. Port of the fresh-call check of
    /// `_tool_invocation_status`.
    pub(crate) fn open_function_call(&self, call_id: &str, mcp_policy: bool) -> bool {
        let mut open = self
            .open_function_calls
            .lock()
            .expect("run context poisoned");
        match open.get(call_id) {
            Some(protected) => !(mcp_policy || *protected),
            None => {
                open.insert(call_id.to_string(), mcp_policy);
                true
            }
        }
    }

    /// Record that the output of a function call was committed, so its call id is free again.
    pub(crate) fn close_function_call(&self, call_id: &str) {
        self.open_function_calls
            .lock()
            .expect("run context poisoned")
            .remove(call_id);
    }

    /// Whether `call_id` is marked as a call of a policy-bound local MCP tool.
    pub(crate) fn is_protected_mcp_call(&self, call_id: &str) -> bool {
        self.lock().mcp_protected.contains(call_id)
    }

    /// Record that the tool behind `call_id` is about to run its body.
    pub(crate) fn mark_invocation_executed(&self, call_id: &str) {
        self.uncommitted
            .lock()
            .expect("run context poisoned")
            .insert(call_id.to_string());
    }

    /// Record that the output of `call_id` was committed to the run.
    pub(crate) fn mark_invocation_completed(&self, call_id: &str) {
        self.uncommitted
            .lock()
            .expect("run context poisoned")
            .remove(call_id);
    }

    /// Record that the output of a decided call was committed, so a context reused for a later
    /// run does not run it again.
    pub(crate) fn mark_bound_invocation_completed(&self, call_id: &str) {
        if let Some(record) = self.lock().invocations.get_mut(call_id) {
            record.executed = true;
            record.completed = true;
        }
    }

    /// Whether `call_id` already ran in a run that failed before committing its output.
    pub(crate) fn invocation_executed_uncommitted(&self, call_id: &str) -> bool {
        self.uncommitted
            .lock()
            .expect("run context poisoned")
            .contains(call_id)
    }

    /// Approve a pending tool call. With `always_approve`, future calls to the same tool by the
    /// same agent are approved automatically.
    pub fn approve_tool(&self, item: &ToolApprovalItem, always_approve: bool) {
        let _ = self.try_approve_tool(item, always_approve);
    }

    /// Reject a pending tool call, optionally with a custom model-visible message.
    pub fn reject_tool(
        &self,
        item: &ToolApprovalItem,
        always_reject: bool,
        rejection_message: Option<String>,
    ) {
        let _ = self.try_reject_tool(item, always_reject, rejection_message);
    }

    /// [`approve_tool`](Self::approve_tool), returning why a decision could not be recorded:
    /// a hosted MCP request needs a request id, a sticky hosted decision needs a server label
    /// and tool name, and a per-call one needs a complete invocation identity. Nothing is
    /// recorded on error. Mirrors the exceptions `RunContextWrapper.approve_tool` raises.
    pub fn try_approve_tool(
        &self,
        item: &ToolApprovalItem,
        always_approve: bool,
    ) -> crate::Result<()> {
        self.decide_tool(item, always_approve, true, None)
    }

    fn decide_tool(
        &self,
        item: &ToolApprovalItem,
        always: bool,
        approve: bool,
        message: Option<String>,
    ) -> crate::Result<()> {
        let mut inner = self.lock();
        if let Some(decided) = inner.decide_protected(item.call_id(), always, approve) {
            return decided;
        }
        let Inner {
            approvals,
            approval_capabilities,
            ..
        } = &mut *inner;
        approvals.try_decide_registered(item, always, approve, message, approval_capabilities)?;
        Self::bind(&mut inner, item);
        Ok(())
    }

    /// Record the capability the runner asked approval for on `call_id`; a decision on that call
    /// is then bound to it. A later interruption of the same call id replaces it.
    pub(crate) fn register_approval_capability(
        &self,
        call_id: &str,
        capability: ApprovalCapability,
    ) {
        self.lock()
            .approval_capabilities
            .insert(call_id.to_string(), capability);
    }

    /// The fingerprint registered for the approval the runner raised on `call_id`, if any.
    pub(crate) fn registered_capability(&self, call_id: &str) -> Option<String> {
        self.lock()
            .approval_capabilities
            .get(call_id)
            .map(|capability| capability.fingerprint.clone())
    }

    /// The capabilities registered for the function-tool approvals this context raised, keyed by
    /// call id. [`RunState`](crate::run_state::RunState) carries them so a decision taken after
    /// a restore is still bound; carry them with
    /// [`export_approvals`](Self::export_approvals) when moving a context elsewhere.
    pub fn export_approval_capabilities(&self) -> BTreeMap<String, ApprovalCapability> {
        self.lock().approval_capabilities.clone()
    }

    /// Restore capabilities exported with
    /// [`export_approval_capabilities`](Self::export_approval_capabilities). An imported entry
    /// replaces what this context knew about the same call id.
    pub fn import_approval_capabilities(
        &self,
        capabilities: &BTreeMap<String, ApprovalCapability>,
    ) {
        self.lock().approval_capabilities.extend(
            capabilities
                .iter()
                .map(|(call_id, capability)| (call_id.clone(), capability.clone())),
        );
    }

    fn bind(inner: &mut Inner, item: &ToolApprovalItem) {
        if let Some((call_id, record)) = approval_binding(item) {
            inner.invocations.entry(call_id).or_insert(record);
        }
    }

    /// The invocations this context's decisions are bound to, keyed by call id. Carry them
    /// with [`export_approvals`](Self::export_approvals) when moving a context elsewhere, as
    /// Python's context converters carry `_tool_invocations`: a later run then refuses a call
    /// that reuses a decided call id for different arguments, and does not repeat a call that
    /// already completed.
    pub fn export_tool_invocations(
        &self,
    ) -> BTreeMap<String, crate::run_state::ToolInvocationRecord> {
        self.lock().invocations.clone()
    }

    /// The invocation a decision about `call_id` was bound to, if any.
    pub(crate) fn bound_invocation(
        &self,
        call_id: &str,
    ) -> Option<crate::run_state::ToolInvocationRecord> {
        self.lock().invocations.get(call_id).cloned()
    }

    /// Restore invocations exported with [`export_tool_invocations`](Self::export_tool_invocations).
    /// Entries already known keep their current state.
    pub fn import_tool_invocations(
        &self,
        invocations: &BTreeMap<String, crate::run_state::ToolInvocationRecord>,
    ) {
        let mut inner = self.lock();
        for (call_id, record) in invocations {
            inner
                .invocations
                .entry(call_id.clone())
                .or_insert_with(|| record.clone());
        }
    }

    /// [`reject_tool`](Self::reject_tool), returning why a decision could not be recorded.
    pub fn try_reject_tool(
        &self,
        item: &ToolApprovalItem,
        always_reject: bool,
        rejection_message: Option<String>,
    ) -> crate::Result<()> {
        self.decide_tool(item, always_reject, false, rejection_message)
    }

    /// Approval status for a tool call: `Some(true)` approved, `Some(false)` rejected, `None`
    /// undecided.
    ///
    /// An exact hosted MCP decision about a tool of this name and this call id answers first,
    /// as Python's name-only query does; it is lookup-only and never extends to other calls.
    pub fn is_tool_approved(&self, agent: &str, tool_name: &str, call_id: &str) -> Option<bool> {
        let inner = self.lock();
        if let Some((approved, _)) = inner.approvals.hosted_query(tool_name, call_id) {
            return Some(approved);
        }
        inner.protected_status(call_id, inner.approvals.status(agent, tool_name, call_id))
    }

    /// The decision for a function tool call, without an old snapshot's ownerless sticky
    /// grants; see `ApprovalsState::function_tool_status`.
    pub(crate) fn function_tool_status(
        &self,
        agent: &str,
        tool_name: &str,
        call_id: &str,
        fingerprint: Option<&str>,
    ) -> ApprovalStatus {
        let inner = self.lock();
        let mut status =
            inner
                .approvals
                .function_tool_status(agent, tool_name, call_id, fingerprint);
        status.approved = inner.protected_status(call_id, status.approved);
        status
    }

    /// Custom rejection message for a rejected call, if one was provided.
    pub fn rejection_message(&self, agent: &str, tool_name: &str, call_id: &str) -> Option<String> {
        let inner = self.lock();
        if let Some((_, message)) = inner.approvals.hosted_query(tool_name, call_id) {
            return message;
        }
        inner.approvals.rejection_message(agent, tool_name, call_id)
    }

    /// The decision governing `call_id` when it runs as the call `item` stands for: the same
    /// tool, agent and (for hosted MCP) server. Mirrors
    /// `RunContextWrapper.get_approval_status(tool_name, call_id, existing_pending=item)`
    /// plus `get_rejection_message` with the same arguments.
    pub fn approval_status_for_item(
        &self,
        item: &ToolApprovalItem,
        call_id: &str,
    ) -> ApprovalStatus {
        let inner = self.lock();
        let fingerprint = capability_for(&inner.approval_capabilities, item);
        let mut status = inner
            .approvals
            .status_for_item_bound(item, call_id, fingerprint);
        status.approved = inner.protected_status(call_id, status.approved);
        status
    }

    /// Mark `call_id` as a call of a local MCP tool bound to an agent's approval policy; see
    /// [`Inner::protected_status`]. Returns whether it was not marked yet.
    pub(crate) fn protect_mcp_call(&self, call_id: &str) -> bool {
        self.lock().mcp_protected.insert(call_id.to_string())
    }

    /// The live approvals of protected calls, to carry them to an in-memory [`RunState`].
    ///
    /// [`RunState`]: crate::run_state::RunState
    pub(crate) fn export_mcp_grants(&self) -> BTreeSet<String> {
        self.lock().mcp_grants.clone()
    }

    /// Take over the live approvals an in-memory [`RunState`] carries, and the calls they are
    /// for, which are protected.
    ///
    /// [`RunState`]: crate::run_state::RunState
    pub(crate) fn import_mcp_grants(&self, grants: &BTreeSet<String>) {
        let mut inner = self.lock();
        inner.mcp_protected.extend(grants.iter().cloned());
        inner.mcp_grants.extend(grants.iter().cloned());
    }

    /// The decision for a hosted MCP request, scoped by its server label and tool name.
    pub(crate) fn hosted_mcp_decision(
        &self,
        agent: &str,
        server_label: &str,
        tool_name: &str,
        request_id: &str,
    ) -> ApprovalStatus {
        self.lock()
            .approvals
            .hosted_decision(agent, server_label, tool_name, request_id)
    }

    /// The input list of the turn currently being executed, as the model sees it. Empty
    /// before the first model call. Mirrors `RunContextWrapper.turn_input`.
    pub fn turn_input(&self) -> Vec<InputItem> {
        self.lock().turn_input.clone()
    }

    /// Replace the current turn's input list.
    pub fn set_turn_input(&self, input: Vec<InputItem>) {
        self.lock().turn_input = input;
    }

    /// Approval status plus the rejection message for a tool call, in one lookup.
    /// Mirrors `RunContextWrapper.get_approval_status`.
    pub fn get_approval_status(
        &self,
        agent: &str,
        tool_name: &str,
        call_id: &str,
    ) -> ApprovalStatus {
        ApprovalStatus {
            approved: self.is_tool_approved(agent, tool_name, call_id),
            rejection_message: self.rejection_message(agent, tool_name, call_id),
        }
    }

    /// Export approval state (for `RunState`).
    pub fn export_approvals(&self) -> ApprovalsState {
        self.lock().approvals.clone()
    }

    /// Import approval state (for `RunState`), merging with existing decisions.
    pub fn import_approvals(&self, approvals: &ApprovalsState) {
        self.lock().approvals.merge(approvals);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().expect("run context poisoned")
    }

    pub(crate) fn nested_states(&self) -> BTreeMap<String, Value> {
        self.lock().nested_states.clone()
    }

    pub(crate) fn import_nested_states(&self, states: &BTreeMap<String, Value>) {
        self.lock()
            .nested_states
            .extend(states.iter().map(|(k, v)| (k.clone(), v.clone())));
    }

    /// The parked nested state of `call_id`, left in place.
    pub(crate) fn peek_nested_state(&self, call_id: &str) -> Option<Value> {
        self.lock().nested_states.get(call_id).cloned()
    }

    pub(crate) fn take_nested_state(&self, call_id: &str) -> Option<Value> {
        self.lock().nested_states.remove(call_id)
    }

    /// Track a nested run resumed from `state`: while it is in flight, a checkpoint of the outer
    /// run carries the nested run's own checkpoint (or `state` while it has none yet), so a
    /// cancelled resume does not rerun what the nested run already committed. Port of
    /// `record_agent_tool_resume_state`.
    pub(crate) fn begin_nested_resume(
        &self,
        call_id: &str,
        state: Value,
        slot: crate::run::RunCheckpoint,
    ) {
        self.lock()
            .nested_resumes
            .insert(call_id.to_string(), (state, slot));
    }

    /// Stop tracking the nested resume behind `call_id`.
    pub(crate) fn end_nested_resume(&self, call_id: &str) {
        self.lock().nested_resumes.remove(call_id);
    }

    /// The nested states a checkpoint of this run carries: the parked ones plus the latest state
    /// of every nested run resumed and not yet finished.
    pub(crate) fn nested_states_for_checkpoint(&self) -> BTreeMap<String, Value> {
        let inner = self.lock();
        let mut states = inner.nested_states.clone();
        for (call_id, (original, slot)) in &inner.nested_resumes {
            let latest = slot
                .peek()
                .and_then(|state| state.to_json().ok())
                .unwrap_or_else(|| original.clone());
            states.insert(call_id.clone(), latest);
        }
        states
    }

    pub(crate) fn set_nested_interruption(
        &self,
        call_id: &str,
        state: Value,
        interruptions: Vec<ToolApprovalItem>,
    ) {
        let mut inner = self.lock();
        inner.nested_states.insert(call_id.to_string(), state);
        inner
            .nested_interruptions
            .insert(call_id.to_string(), interruptions);
    }

    pub(crate) fn take_nested_interruptions(&self, call_id: &str) -> Option<Vec<ToolApprovalItem>> {
        self.lock().nested_interruptions.remove(call_id)
    }
}

impl<C: Send + Sync + 'static> RunContext<C> {
    /// Approve `item` as a call to the function tool `agent` exposes under `item.tool_name`, bound
    /// to that tool's capability fingerprint and to `agent` itself (see [`ApprovalCapability`]):
    /// a later call is authorized only while the running agent is `agent` (the agent the run
    /// was started with, a handoff target or an agent run as a tool, not a clone) and exposes a
    /// tool with the same name, namespace, description, parameter schema and origin. `always_approve` makes
    /// the decision sticky for that capability.
    ///
    /// Use it for approval items built by hand; a decision on an interruption the runner raised
    /// is bound automatically by [`approve_tool`](Self::approve_tool). Fails, recording nothing,
    /// when `agent` has no function tool named `item.tool_name` or the item is a hosted MCP
    /// request.
    pub fn approve_tool_for_agent(
        &self,
        agent: &crate::agent::Agent<C>,
        item: &ToolApprovalItem,
        always_approve: bool,
    ) -> crate::Result<()> {
        self.decide_for_agent(agent, item, always_approve, true, None)
    }

    /// Reject `item` bound to the capability of `agent`'s tool; see
    /// [`approve_tool_for_agent`](Self::approve_tool_for_agent).
    pub fn reject_tool_for_agent(
        &self,
        agent: &crate::agent::Agent<C>,
        item: &ToolApprovalItem,
        always_reject: bool,
        rejection_message: Option<String>,
    ) -> crate::Result<()> {
        self.decide_for_agent(agent, item, always_reject, false, rejection_message)
    }

    fn decide_for_agent(
        &self,
        agent: &crate::agent::Agent<C>,
        item: &ToolApprovalItem,
        always: bool,
        approve: bool,
        message: Option<String>,
    ) -> crate::Result<()> {
        if hosted_request(item).is_some() {
            return Err(crate::AgentsError::user(
                "Hosted MCP approvals are scoped by server label and tool name, not by an agent's \
                 function tool.",
            ));
        }
        let tool = agent
            .tools
            .iter()
            .find_map(|tool| match tool {
                crate::tool::Tool::Function(f) if f.qualified_name() == item.tool_name => Some(f),
                _ => None,
            })
            .ok_or_else(|| {
                crate::AgentsError::user(format!(
                    "Agent '{}' has no function tool named '{}' to bind the approval to.",
                    agent.name, item.tool_name
                ))
            })?;
        let fingerprint = owned_capability(agent, tool);
        let mut inner = self.lock();
        if let Some(decided) = inner.decide_protected(item.call_id(), always, approve) {
            return decided;
        }
        inner
            .approvals
            .decide(item, always, approve, message, Some(&fingerprint))?;
        Self::bind(&mut inner, item);
        Ok(())
    }
}

impl<C: Default> Default for RunContext<C> {
    fn default() -> Self {
        RunContext::new(C::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::FunctionCall;

    #[test]
    fn approvals_are_scoped_per_agent_and_tool() {
        let ctx = RunContext::new(());
        let item = ToolApprovalItem {
            agent: "a".into(),
            raw_item: FunctionCall::new("t", "{}"),
            tool_name: "t".into(),
            tool_origin: None,
        };
        assert_eq!(ctx.is_tool_approved("a", "t", item.call_id()), None);
        ctx.approve_tool(&item, false);
        assert_eq!(ctx.is_tool_approved("a", "t", item.call_id()), Some(true));
        assert_eq!(ctx.is_tool_approved("a", "t", "other"), None);
        assert_eq!(ctx.is_tool_approved("b", "t", item.call_id()), None);
        ctx.reject_tool(&item, true, Some("no".into()));
        assert_eq!(ctx.is_tool_approved("a", "t", "other"), Some(false));
        assert_eq!(
            ctx.rejection_message("a", "t", "other").as_deref(),
            Some("no")
        );
    }
}
