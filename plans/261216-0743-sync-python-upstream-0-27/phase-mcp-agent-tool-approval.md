# Phase: per-agent approval for local MCP tool calls

Upstream: fdbea7364 (#6660) + 87e519db9 (#6678, prefetched tools). Final state read from
`3a97a1294:src/agents/mcp/util.py`, `run_state.py`, `run_context.py`, `realtime/session.py`.

## Behaviour to port

- `MCPConfig.tool_needs_approval`: `false` (default, server policy alone), `true` (ask before
  every local MCP call), or a callback `(run context, server, copy of the discovered tool) ->
  bool` (sync or async). Composed with the server's `require_approval`: the server asking wins
  (`existing is True or existing(...)` → ask), otherwise the agent policy decides.
  Port site: `src/mcp/util.rs` `f.needs_approval = match &server.config().require_approval`.
- A policy-bound tool records the discovered definition digest as a 4th binding element
  (`(server, tool, index, digest)`); its invocation carries the digest (`MCP_INVOCATION`), and a
  renewed/isolated session compares digests (one notion of "same tool" with renewal).
  Digest = sha256 of `json.dumps(model_dump(by_alias, exclude_unset), sort_keys, (",",":"))`.
  Rust `MCPTool` keeps only name/title/description/inputSchema/annotations/_meta, so the digest
  matches Python only for tools with no other fields: document as fail-closed (like
  `sticky_scope`), verify one fixed tool hashed on both sides.
- Prefetched tools (87e519db9): an MCP-derived `FunctionTool` placed in another agent's `tools`
  gets the consuming agent's policy bound at tool collection (`_apply_agent_approval_policy`),
  without mutating the shared tool.
- Decisions for policy-bound calls are per call and live: `always` is refused ("Local MCP tool
  policies require a per-call decision."); an approval is a live grant that is not serialized
  (pending again after save/restore), a rejection is serialized. Request identity
  (`mcp_request_id`) binds an approval item to the run that issued it ("Use the local MCP
  approval request issued by this run.").
- RunState schema 1.27: written only when the agent graph (or a nested run) uses a policy, with
  `mcp_approval_agents: [identity keys]`; everything else stays 1.26. Read rules: 1.27 iff
  `mcp_approval_agents` present; 4-element bindings require it; restore requires the same
  policies on those agents ("Restore the original local MCP approval policy.").
- Realtime session: same composition for its local MCP tools.

## Layers (each lands tested)

1. Config field + composition at conversion (+ prefetched binding). Tests: true/false/callback,
   server-wins, callback gets unprefixed tool name.
2. Request id + live grants + per-call-only decisions. Tests: `always` refused, approval not
   reused by another run's item.
3. Wire 1.27 (conditional writer, validation, Python-written fixture), approval pending again
   after restore, rejection kept.
4. Realtime session composition.

## Risks

- Touches run_context/run_state/tool planning; user hunks in `src/run_internal/tools.rs` and
  `session_write.rs` must stay untouched (diffs saved in the scratchpad).
- Public API: `MCPConfig` gains a field (struct literals break), new `MCPToolApprovalPolicy`.
