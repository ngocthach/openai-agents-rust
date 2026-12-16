//! Parity ports of `tests/utils/test_pretty_print_and_items.py`'s run-error summary: the
//! summary reports input and output guardrail results alongside the other counts.

use openai_agents_sdk::error::RunErrorDetails;
use openai_agents_sdk::guardrail::{
    GuardrailFunctionOutput, InputGuardrailResult, OutputGuardrailResult,
};
use serde_json::Value;

fn details(inputs: usize, outputs: usize) -> RunErrorDetails {
    RunErrorDetails {
        last_agent: "test".into(),
        input_guardrail_results: (0..inputs)
            .map(|_| InputGuardrailResult {
                guardrail_name: "input".into(),
                output: GuardrailFunctionOutput::pass(),
            })
            .collect(),
        output_guardrail_results: (0..outputs)
            .map(|_| OutputGuardrailResult {
                guardrail_name: "output".into(),
                agent_name: "test".into(),
                agent_output: Value::Null,
                output: GuardrailFunctionOutput::pass(),
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn pretty_print_run_error_details_includes_output_guardrail_count() {
    let text = details(1, 2).pretty_print();
    assert!(text.contains("1 input guardrail result(s)"), "{text}");
    assert!(text.contains("2 output guardrail result(s)"), "{text}");
}

#[test]
fn pretty_print_run_error_details_zero_output_guardrails() {
    let text = details(0, 0).pretty_print();
    assert!(text.contains("0 output guardrail result(s)"), "{text}");
}

/// `test_run_error_details_str_escapes_terminal_controls`: control characters in the agent name
/// are escaped in the summary, tabs and line breaks kept, and the stored name left as it was.
#[test]
fn run_error_details_escape_terminal_controls() {
    let name = "世界\t\n\x1b[2J\x7f\u{9b}31m";
    let details = RunErrorDetails {
        last_agent: name.into(),
        ..Default::default()
    };

    let rendered = details.to_string();

    assert!(
        rendered.contains("Agent(name=\"世界\t\n\\x1b[2J\\x7f\\x9b31m\", ...)"),
        "{rendered}"
    );
    assert!(!rendered.contains(['\x1b', '\x7f', '\u{9b}']), "{rendered}");
    assert_eq!(details.last_agent, name);
}
