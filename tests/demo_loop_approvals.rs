//! The demo REPL asks before running a tool that needs approval, resumes the run with the
//! answer, and keeps the resumed history for the next prompt.

use std::sync::{Arc, Mutex};

use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::{DEFAULT_APPROVAL_REJECTION_MESSAGE, FunctionTool};
use openai_agents_sdk::{Agent, DEFAULT_MAX_TURNS};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize, JsonSchema)]
struct RecordArgs {
    value: String,
}

/// A `Write` sink the test can read back.
#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn record_tool(recorded: &Arc<Mutex<Vec<String>>>) -> FunctionTool<()> {
    let recorded = recorded.clone();
    FunctionTool::new("record", "Record a value", move |_ctx, args: RecordArgs| {
        let recorded = recorded.clone();
        async move {
            recorded.lock().unwrap().push(args.value.clone());
            Ok(format!("recorded {}", args.value))
        }
    })
    .with_needs_approval(true)
}

async fn demo_loop(agent: Agent<()>, stream: bool, lines: &str) -> String {
    let output = Captured::default();
    openai_agents_sdk::repl::run_demo_loop_io(
        Arc::new(agent),
        stream,
        (),
        Some(DEFAULT_MAX_TURNS),
        tokio::io::BufReader::new(lines.as_bytes()),
        output.clone(),
    )
    .await
    .unwrap();
    String::from_utf8(output.0.lock().unwrap().clone()).unwrap()
}

fn tool_outputs(input: &[openai_agents_sdk::items::InputItem]) -> Vec<(String, String)> {
    let mut outputs: Vec<(String, String)> = input
        .iter()
        .filter(|item| item.0.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .map(|item| {
            (
                item.0["call_id"].as_str().unwrap().to_string(),
                item.0["output"].as_str().unwrap_or_default().to_string(),
            )
        })
        .collect();
    outputs.sort();
    outputs
}

#[tokio::test]
async fn approvals_are_asked_for_and_the_run_resumes_with_the_answers() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for stream in [false, true] {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let model = Arc::new(FakeModel::new());
        model.add_turns(vec![
            vec![
                function_call_with_id("record", r#"{"value":"alpha"}"#, "call_1"),
                function_call_with_id("record", r#"{"value":"beta"}"#, "call_2"),
            ],
            vec![assistant_message("All done")],
            vec![assistant_message("You're welcome")],
        ]);
        let agent = Agent::<()>::new("test")
            .with_model_instance(model.clone())
            .with_tool(record_tool(&recorded));

        // Approve the first call, decline the second with an empty answer.
        let out = demo_loop(agent, stream, "Record these\ny\n\nThanks\nquit\n").await;

        assert_eq!(*recorded.lock().unwrap(), ["alpha"], "stream={stream}");
        assert_eq!(
            out.matches("Approve this tool call? [y/N] ").count(),
            2,
            "stream={stream}: {out}"
        );
        assert!(
            out.contains("'test' requested 'record'"),
            "stream={stream}: {out}"
        );
        assert!(
            out.contains("alpha") && out.contains("beta"),
            "stream={stream}: {out}"
        );
        assert!(out.contains("All done"), "stream={stream}: {out}");

        let calls = model.calls();
        assert_eq!(calls.len(), 3, "stream={stream}");
        assert_eq!(
            tool_outputs(&calls[1].input),
            [
                ("call_1".to_string(), "recorded alpha".to_string()),
                (
                    "call_2".to_string(),
                    DEFAULT_APPROVAL_REJECTION_MESSAGE.to_string()
                ),
            ],
            "stream={stream}"
        );
        // The follow-up prompt extends the resumed history.
        assert_eq!(
            tool_outputs(&calls[2].input),
            tool_outputs(&calls[1].input),
            "stream={stream}"
        );
        assert_eq!(
            calls[2]
                .input
                .last()
                .and_then(|i| i.text_content())
                .as_deref(),
            Some("Thanks"),
            "stream={stream}"
        );
    }
}

#[tokio::test]
async fn end_of_input_during_an_approval_ends_the_loop() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for stream in [false, true] {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let model = Arc::new(FakeModel::new());
        model.add_turns(vec![vec![function_call_with_id(
            "record",
            r#"{"value":"alpha"}"#,
            "call_1",
        )]]);
        let agent = Agent::<()>::new("test")
            .with_model_instance(model.clone())
            .with_tool(record_tool(&recorded));

        let out = demo_loop(agent, stream, "Record\n").await;

        assert!(recorded.lock().unwrap().is_empty(), "stream={stream}");
        assert_eq!(model.calls().len(), 1, "stream={stream}");
        assert!(
            out.contains("Approve this tool call? [y/N] "),
            "stream={stream}: {out}"
        );
    }
}

/// Python's `test_run_demo_loop_displays_controls_without_changing_data`: terminal controls in
/// model output, tool output, agent names and approval prompts are shown as `\xNN` text, while
/// the data the run keeps (and sends back to the model) is unchanged.
#[tokio::test]
async fn control_characters_are_displayed_as_text_without_changing_the_data() {
    let controls: String = (0u32..9)
        .chain(11..32)
        .chain(127..160)
        .map(|c| char::from_u32(c).unwrap())
        .collect();
    let text = format!("Plain café\n\t{controls} end");
    let displayed = format!(
        "Plain café\n\t{}{}{}{} end",
        r"\x00\x01\x02\x03\x04\x05\x06\x07\x08",
        r"\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f\x7f",
        r"\x80\x81\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x8b\x8c\x8d\x8e\x8f",
        r"\x90\x91\x92\x93\x94\x95\x96\x97\x98\x99\x9a\x9b\x9c\x9d\x9e\x9f",
    );
    for stream in [false, true] {
        let model = Arc::new(FakeModel::new());
        let tool_text = text.clone();
        let read_context = FunctionTool::new("read_context", "Read", move |_ctx, _args: Value| {
            let text = tool_text.clone();
            async move { Ok(text) }
        })
        .with_needs_approval(true);
        let target = Agent::<()>::new(text.clone())
            .with_model_instance(model.clone())
            .with_tool(read_context);
        let source = Agent::<()>::new("source")
            .with_model_instance(model.clone())
            .with_handoff(openai_agents_sdk::handoffs::handoff(target).with_tool_name("transfer"));
        model.add_turn(vec![function_call_with_id("transfer", "{}", "handoff")]);
        model.add_turn(vec![function_call_with_id("read_context", "{}", "read")]);
        model.add_turn(vec![assistant_message(&text)]);
        model.add_turn(vec![assistant_message("Follow up")]);

        let output = demo_loop(source, stream, "Plain café\nyes\nThanks\nquit\n").await;

        assert!(output.contains(&displayed), "stream={stream}: {output:?}");
        assert!(
            !output.chars().any(|c| controls.contains(c)),
            "stream={stream}: a raw control reached the terminal"
        );
        if stream {
            assert!(output.contains(&format!("[Agent updated: {displayed}]")));
            assert!(output.contains(&format!("[tool output: {displayed}]")));
        }
        let follow_up = model.calls().last().unwrap().input.clone();
        assert!(
            tool_outputs(&follow_up).contains(&("read".to_string(), text.clone())),
            "stream={stream}: the tool output kept its controls"
        );
        assert!(
            follow_up.iter().any(|item| {
                item.0.pointer("/content/0/text").and_then(Value::as_str) == Some(text.as_str())
            }),
            "stream={stream}: the assistant message kept its controls"
        );
    }
}
