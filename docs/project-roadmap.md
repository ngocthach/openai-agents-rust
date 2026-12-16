# Project roadmap

Last updated: 2026-12-17.

## 0.1.0 (released)

- Agents, function tools (typed args, approvals, guardrails, timeouts), hosted tools
- Handoffs (filters, nested history beta), agents as tools (structured input, nested approvals)
- Runner: run / run_sync / run_streamed, max turns, error handlers, hooks, RunState resume
- OpenAI Responses and Chat Completions models, providers, retries, timeouts
- Sessions: in-memory, SQLite, OpenAI Conversations
- Tracing with OpenAI exporter and custom processors
- MCP stdio and Streamable HTTP servers, tool filters, approvals, manager
- Extensions: handoff filters, recommended prompt, DOT visualization, REPL, FakeModel

## 0.2.0 (released)

- Local runtime tools: `ShellTool`, `LocalShellTool`, `ApplyPatchTool` (V4A `apply_diff`,
  `WorkspaceEditor`), `ComputerTool`, `CustomTool`, with approvals and `on_approval`
- `ToolSearchTool`, `tool_namespace`, deferred loading validation, `ProgrammaticToolCallingTool`
- Responses WebSocket transport and `ResponsesWebSocketSession` (feature `websocket`)
- Retry policies (`retry::retry_policies`) with provider advice and replay-safety vetoes
- Chat Completions `reasoning_content` parsing, streaming and DeepSeek replay
- Tool name collision policy, output guardrail blocked-output redaction, agent harness id
- Realtime agents (feature `realtime`), voice pipeline (feature `voice`), sandbox agents with
  unix-local and Docker clients (feature `sandbox`)
- Sessions: advanced SQLite, OpenAI Responses compaction, encrypted, Redis, MongoDB, sqlx, Dapr
- MCP legacy HTTP+SSE transport
- Extensions: tool output trimmer, Codex tool, hosted multi-agent (experimental)

## Next (unreleased): Python 0.27 sync

- All 187 upstream SDK commits from 0.24.0 to main `3a97a1294` accounted for: 105 ported, 32
  already present, 3 superseded, 47 n/a (plus one dependency bump that changed output, ported) with a reason (ledger in `plans/261216-0743-sync-python-upstream-0-27/plan.md`)
- MCP: per-agent approval policies for local MCP tools bound to the listed definition (RunState
  schema 1.27), expired Streamable HTTP session renewal
- A2A: typed A2A 1.0 JSON-RPC client (feature `a2a`)
- Runner: handoff input guardrails, persistent approval defaults (schema 1.26), GPT-5-or-newer
  model defaults
- Open: the gaps listed under "Known gaps" in the changelog's unreleased section

## 0.24.3 and 0.24.4 (released)

- 0.24.4: `RunResult::input` after a session run follows handoff filters, nested handoff history and sandbox
  input rewrites (review follow-up to the 0.24.3 session fix)
- Parity harness (`parity/`, `docs/parity-harness.md`): the same scenarios run through the Python SDK 0.24.0
  and this crate. Capture mode diffs the request payloads against a local server (18 scenarios, no API call);
  live mode compares behaviour shape on a real model (12 scenarios on `gpt-6-luna`). Three divergences found
  and fixed (agent-as-tool schema description, code interpreter `include`, `RunResult::input` after a session
  run); results in `plans/reports/parity-live-and-capture-261103-0651-python-vs-rust-report.md`
- Still open: `RunState::original_input` after a session run keeps the caller's input (Python stores the
  prepared input); object tool results are `str()` in Python and JSON here

## 0.11.0 (released)

- Full re-audit of the Python-only parity bucket: 441 more cases ported or covered (8,463 ported, 665 covered,
  3,513 Python-only); MCP errors, pinned unix-local file ops, context-aware sessions, retry-settings merge

## 0.10.0 (released)

- Audit of the Python-only parity bucket: race-safe sandbox local-dir copy, full realtime event validation,
  Vercel legacy ids, live-session concurrency limits, provider shutdown semantics; 47 more cases ported

## 0.9.1 (released)

- Last 7 Python compaction cases ported; parity ledger corrected: 0 not ported, 0 unaccounted

## 0.9.0 (released)

- Whole-suite parity measured and burned down: all 12,641 Python test cases classified (8,036 ported, 604
  covered, 4,001 Python-only, 0 not ported); sandbox, runner, MCP and resume divergences fixed

## 0.8.0 (released)

- Completeness pass over the top-level Python test files: scripted model, server conversation tracker,
  `as_tool`, computer actions, extension filters, MCP tool metadata, visualization; typed tool
  arguments are validated against their schema bounds

## 0.7.0 (released)

- Sandbox and runner-tracing parity completed: pause releases the sandbox like Python's, bounded reads
  sanitize failures, the E2B client has Python's timeouts

## 0.6.0 (released)

- Python test-suite parity: the Python SDK's tests were triaged and ported as Rust tests, and the
  divergences they exposed were fixed (runner, `RunState`, approvals, handoffs, guardrails, tracing,
  models, MCP and sessions, realtime, voice, Codex, sandbox and cloud providers)
- Per-case classification (ported, covered, Python-only) lives in `plans/reports/py-test-parity-*.md`

## 0.5.0 (released)

- Independent-audit fixes: handoff failure recovery, in-process archive validation and limits, `extract()`,
  strict `RunState` context, typed realtime reasoning, verbose stdout logging

## 0.4.0 (released)

- Closes the remaining 0.3.0 parity rows: provider adapters (Anthropic, Bedrock, Vertex, Azure, watsonx),
  Python-interoperable interrupted `RunState`, Docker/sandbox core rows, MCP transport options,
  trace state reattach, realtime and cloud provider rows

## 0.3.0 (released)

- Sandbox: mounts (bind, Docker volume, in-container, cloud buckets), PTY sessions, memory,
  skills, snapshots and resumable session state, handoff graph preparation (cycles included)
- Cloud sandbox providers: E2B, Modal, Daytona, Vercel, Cloudflare, Blaxel
- Realtime: SIP model, playback tracker, generation-scoped guardrail interrupts, scripted model
- `EncryptedSession` is Fernet-compatible with Python; compaction suffix replacement
- `LitellmModel` / `AnyLLMModel` over OpenAI-compatible endpoints; `#[function_tool]` macro
- Retry-after / `x-should-retry` headers on API errors; shared log redaction flags
- Runner: Python-compatible `RunState` (schema 1.21), identity-based server conversation
  tracking, programmatic tool calling, `allowed_callers`, prompt cache keys, MCP failure handlers
- Tracing: pluggable `TraceProvider`, disabled-trace masking, exporter `Retry-After`, error
  redaction (`logger` module)
- Sandbox mount entries: S3, S3 Files, GCS, R2, Azure Blob, Box (FUSE, mountpoint, rclone)

## Differences from Python

| Area | Difference |
| --- | --- |
| LiteLLM / any-llm | Registry of OpenAI-compatible endpoints instead of the Python libraries |
| Modal sandbox | Uses the `modal` Python package through a helper (no public REST API) |
| `sqlx` feature | Needs Rust 1.94 (everything else builds on 1.89) |
| `FunctionTool` | `output_type` is `with_output_type::<T>()` (schema derived with `schemars`) |
| Modal selectors | Live `modal.Image`/`modal.Sandbox` objects are replaced by id/tag selectors |
| Docker sandbox | Uses the Docker CLI; no raw-socket exec transport or PTY `preexec_fn` signal reset |
| A2A client | Hand-typed A2A 1.0 JSON over `reqwest` (no protobuf); takes `ClientBuilder`s and forces no redirects or retries |
| WebSocket logging | The dependency's DEBUG logs cannot be filtered by a library; wrap your logger in `WebSocketDebugFilter` |

Module-level divergences are listed in `plans/reports/*-report.md`.
