//! A simple interactive loop for trying agents in a terminal. Mirrors `agents.repl`.

use std::io::Write;
use std::sync::Arc;

use futures::StreamExt;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};

use crate::agent::Agent;
use crate::error::Result;
use crate::items::{InputItem, RunInput};
use crate::run::{DEFAULT_MAX_TURNS, RunOptions, Runner};
use crate::run_context::RunContext;
use crate::stream_events::{RunItemStreamEventName, StreamEvent};

/// Run a read-eval-print loop: read a line from stdin, run the agent, print the answer.
/// Type `exit` or `quit` (or send EOF) at either prompt to stop. Conversation history is kept
/// between turns. When a tool needs approval, answer `y` or `yes` to approve that call.
pub async fn run_demo_loop<C: Default + Send + Sync + 'static>(
    agent: Arc<Agent<C>>,
    stream: bool,
) -> Result<()> {
    run_demo_loop_with(agent, stream, C::default(), Some(DEFAULT_MAX_TURNS)).await
}

/// [`run_demo_loop`] with an app context and a turn limit. `max_turns` of `None` disables the
/// limit. Mirrors `agents.repl.run_demo_loop(context=..., max_turns=...)`.
pub async fn run_demo_loop_with<C: Send + Sync + 'static>(
    agent: Arc<Agent<C>>,
    stream: bool,
    context: C,
    max_turns: Option<usize>,
) -> Result<()> {
    run_demo_loop_io(
        agent,
        stream,
        context,
        max_turns,
        BufReader::new(tokio::io::stdin()),
        std::io::stdout(),
    )
    .await
}

/// [`run_demo_loop_with`] reading lines from `input` and writing prompts and answers to
/// `output` instead of stdin and stdout.
pub async fn run_demo_loop_io<C, R, W>(
    agent: Arc<Agent<C>>,
    stream: bool,
    context: C,
    max_turns: Option<usize>,
    input: R,
    mut output: W,
) -> Result<()>
where
    C: Send + Sync + 'static,
    R: AsyncBufRead + Unpin,
    W: Write,
{
    // One run context for the whole loop, so usage and approvals accumulate across turns.
    let run_context = RunContext::new(context);
    let options = || RunOptions::with_run_context(run_context.clone()).max_turns(max_turns);
    let mut current = agent;
    let mut history: Vec<InputItem> = Vec::new();
    let mut lines = input.lines();
    loop {
        let Some(line) = read_input(&mut lines, &mut output, " > ").await? else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        history.push(InputItem::user(line.trim()));
        let mut run_input = RunInput::Items(history.clone());
        // A turn may pause on tool approvals; ask about each and resume until it finishes.
        let result = loop {
            let result = if stream {
                let mut streaming =
                    Runner::run_streamed_with_options(current.clone(), run_input, options());
                print_stream(&mut streaming, &mut output).await?;
                match streaming.into_result() {
                    Some(r) => r,
                    None => break None,
                }
            } else {
                let r = Runner::run_with_options(current.clone(), run_input, options()).await?;
                if let Some(text) = r.final_output_text() {
                    writeln!(output, "{}", display_text(&text)).ok();
                }
                r
            };
            if result.interruptions.is_empty() {
                break Some(result);
            }
            let mut state = result.to_state();
            for item in &result.interruptions {
                writeln!(
                    output,
                    "{}",
                    display_text(&format!(
                        "\n'{}' requested '{}': {}",
                        item.agent,
                        item.name(),
                        approval_details(item)
                    ))
                )
                .ok();
                let Some(answer) =
                    read_input(&mut lines, &mut output, "Approve this tool call? [y/N] ").await?
                else {
                    return Ok(());
                };
                if matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
                    state.approve(item, false);
                } else {
                    state.reject(item, false, None);
                }
            }
            run_input = RunInput::State(Box::new(state));
        };
        if let Some(r) = result {
            history = r.to_input_list();
            current = r.last_agent.clone();
        }
    }
    Ok(())
}

/// Prompt and read one line. `None` at end of input or when the user types `exit` or `quit`.
async fn read_input<R, W>(
    lines: &mut tokio::io::Lines<R>,
    output: &mut W,
    prompt: &str,
) -> Result<Option<String>>
where
    R: AsyncBufRead + Unpin,
    W: Write,
{
    write!(output, "{prompt}").ok();
    output.flush().ok();
    let Some(line) = lines.next_line().await? else {
        writeln!(output).ok();
        return Ok(None);
    };
    if matches!(line.trim().to_lowercase().as_str(), "exit" | "quit") {
        return Ok(None);
    }
    Ok(Some(line))
}

async fn print_stream<C, W>(
    result: &mut crate::result::RunResultStreaming<C>,
    output: &mut W,
) -> Result<()>
where
    C: Send + Sync + 'static,
    W: Write,
{
    let mut events = std::pin::pin!(result.stream_events());
    while let Some(ev) = events.next().await {
        match ev? {
            ev @ StreamEvent::RawResponse(_) => {
                if let Some(d) = ev.text_delta() {
                    write!(output, "{}", display_text(d)).ok();
                    output.flush().ok();
                }
            }
            StreamEvent::RunItem { name, item } => match name {
                RunItemStreamEventName::ToolCalled => {
                    writeln!(output, "\n[tool called]").ok();
                }
                RunItemStreamEventName::ToolOutput => {
                    // Python prints the output itself, not its JSON encoding.
                    let text = match item.tool_output() {
                        Some(serde_json::Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => String::new(),
                    };
                    writeln!(output, "\n[tool output: {}]", display_text(&text)).ok();
                }
                _ => {}
            },
            StreamEvent::AgentUpdated { new_agent } => {
                writeln!(
                    output,
                    "\n[Agent updated: {}]",
                    display_text(&new_agent.name)
                )
                .ok();
            }
        }
    }
    writeln!(output).ok();
    Ok(())
}

/// What the approval prompt shows about a pending call, as Python's dict repr.
fn approval_details(item: &crate::items::ToolApprovalItem) -> String {
    let repr = |v: &serde_json::Value| match v {
        serde_json::Value::String(s) => format!("'{s}'"),
        other => other.to_string(),
    };
    let mut details: Vec<String> = [
        "server_label",
        "action",
        "environment",
        "operation",
        "operations",
    ]
    .iter()
    .filter_map(|key| {
        let v = item.raw_item.extra.get(*key).filter(|v| !v.is_null())?;
        Some(format!("'{key}': {}", repr(v)))
    })
    .collect();
    if let Some(namespace) = item.tool_namespace() {
        details.push(format!("'namespace': '{namespace}'"));
    }
    details.push(format!("'arguments': '{}'", item.arguments()));
    format!("{{{}}}", details.join(", "))
}

/// Render terminal control characters visibly (`\x1b`), leaving tabs and newlines, so model or
/// tool text cannot drive the terminal.
pub(crate) fn display_text(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            let code = c as u32;
            if (code < 32 && c != '\t' && c != '\n') || (127..=159).contains(&code) {
                format!("\\x{code:02x}")
            } else {
                c.to_string()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::display_text;

    #[test]
    fn control_characters_are_shown_as_text() {
        assert_eq!(
            display_text("a\u{1b}[2Jb\tc\nd\u{7f}\u{9b}"),
            "a\\x1b[2Jb\tc\nd\\x7f\\x9b"
        );
    }
}
