//! Optional helpers: handoff filters, recommended handoff prompts and agent graph
//! visualization. Mirrors `agents.extensions`.

#[cfg(feature = "a2a")]
pub mod a2a;
pub mod handoff_filters;
pub mod handoff_prompt;
pub mod models;
pub mod tool_output_trimmer;
pub mod visualization;

pub mod codex;
#[cfg(feature = "websocket")]
pub mod hosted_multi_agent;
#[cfg(feature = "sandbox")]
pub mod sandbox;
