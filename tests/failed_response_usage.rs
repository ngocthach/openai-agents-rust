//! A failed or incomplete model response still consumed tokens. The run counts them, with every
//! retried attempt, whether the turn then succeeds or fails.

mod py_models_retry_support;

use openai_agents_sdk::models::response_terminal::response_terminal_failure_error;
use openai_agents_sdk::retry::RetryPolicy;
use openai_agents_sdk::usage::Usage;
use py_models_retry_support::*;
use serde_json::{Value, json};

fn usage_json(input: u64, output: u64) -> Value {
    json!({
        "input_tokens": input,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": output,
        "output_tokens_details": {"reasoning_tokens": output},
        "total_tokens": input + output,
    })
}

fn terminal_response(status: &str, usage: Option<Value>) -> Value {
    let mut response = json!({"id": "resp_terminal", "object": "response", "status": status,
                              "output": []});
    if let Some(usage) = usage {
        response["usage"] = usage;
    }
    response
}

/// The error a Responses model raises for a non-streamed failed or incomplete response.
fn terminal_error(status: &str, usage: Option<Value>) -> openai_agents_sdk::AgentsError {
    response_terminal_failure_error(
        &format!("response.{status}"),
        Some(&terminal_response(status, usage)),
    )
}

fn terminal_event(status: &str, usage: Option<Value>) -> Item {
    Item::Event(json!({"type": format!("response.{status}"),
                       "response": terminal_response(status, usage)}))
}

fn always_retry(max_retries: u32) -> Opts {
    Opts {
        retry: Some(retry(max_retries, 0.0, Some(RetryPolicy::new(|_| true)))),
        ..Default::default()
    }
}

fn totals(usage: &Usage) -> (u64, u64, u64, u64) {
    (
        usage.requests,
        usage.input_tokens,
        usage.output_tokens,
        usage.total_tokens,
    )
}

fn entry_totals(usage: &Usage) -> Vec<u64> {
    usage
        .request_usage_entries
        .iter()
        .map(|e| e.total_tokens)
        .collect()
}

#[test]
fn a_failed_response_error_carries_the_reported_usage() {
    let error = terminal_error("incomplete", Some(usage_json(12, 16)));
    let usage = error.terminal_usage().expect("terminal usage");
    assert_eq!(totals(usage), (1, 12, 16, 28));
    assert_eq!(usage.output_tokens_details.reasoning_tokens, 16);
    assert!(terminal_error("failed", None).terminal_usage().is_none());
}

#[tokio::test(start_paused = true)]
async fn a_retried_incomplete_response_joins_the_successful_usage() {
    let model = Scripted::new(vec![
        Step::Err(terminal_error("incomplete", Some(usage_json(12, 16)))),
        Step::Ok(
            "resp_ok",
            Usage {
                requests: 1,
                input_tokens: 5,
                output_tokens: 2,
                total_tokens: 7,
                ..Default::default()
            },
        ),
    ]);
    let result = run(&model, always_retry(1)).await.unwrap();
    assert_eq!(result.raw_responses[0].usage.requests, 2);
    let usage = result.usage();
    assert_eq!(totals(&usage), (2, 17, 18, 35));
    assert_eq!(entry_totals(&usage), [28, 7]);
}

#[tokio::test(start_paused = true)]
async fn a_turn_that_ends_incomplete_still_counts_every_reported_attempt() {
    let model = Scripted::new(vec![
        Step::Err(terminal_error("incomplete", Some(usage_json(12, 16)))),
        Step::Err(terminal_error("incomplete", Some(usage_json(5, 2)))),
    ]);
    let error = run(&model, always_retry(1)).await.unwrap_err();
    assert!(error.to_string().contains("response.incomplete"));
    let usage = &error.run_data().expect("run data").usage;
    assert_eq!(totals(usage), (2, 17, 18, 35));
    assert_eq!(entry_totals(usage), [28, 7]);
}

#[tokio::test(start_paused = true)]
async fn a_failed_response_without_usage_adds_nothing() {
    let model = Scripted::new(vec![Step::Err(terminal_error("failed", None))]);
    let error = run(&model, Opts::default()).await.unwrap_err();
    assert_eq!(error.run_data().expect("run data").usage, Usage::default());
}

#[tokio::test(start_paused = true)]
async fn a_streamed_terminal_response_counts_the_retried_attempts() {
    for status in ["failed", "incomplete"] {
        for include_usage in [true, false] {
            for retry_first_attempt in [true, false] {
                let label = format!("{status} usage={include_usage} retry={retry_first_attempt}");
                let mut steps = Vec::new();
                if retry_first_attempt {
                    steps.push(Step::Err(connection_error().await));
                }
                steps.push(Step::Stream(vec![terminal_event(
                    status,
                    include_usage.then(|| usage_json(10, 5)),
                )]));
                let model = Scripted::new(steps);
                let outcome = run_streamed(
                    &model,
                    Opts {
                        retry: Some(retry(
                            1,
                            0.0,
                            Some(openai_agents_sdk::retry::retry_policies::network_error()),
                        )),
                        ..Default::default()
                    },
                )
                .await;
                let error = outcome.error.expect(&label);
                assert!(error.to_string().contains(status), "{label}");
                assert_eq!(
                    model.calls(),
                    1 + usize::from(retry_first_attempt),
                    "{label}"
                );
                let usage = &error.run_data().expect("run data").usage;
                let requests = if retry_first_attempt {
                    2
                } else {
                    u64::from(include_usage)
                };
                let tokens = if include_usage {
                    (10, 5, 15)
                } else {
                    (0, 0, 0)
                };
                assert_eq!(
                    totals(usage),
                    (requests, tokens.0, tokens.1, tokens.2),
                    "{label}"
                );
                assert_eq!(
                    usage.request_usage_entries.len() as u64,
                    requests,
                    "{label}"
                );
                if retry_first_attempt {
                    assert_eq!(entry_totals(usage), [0, tokens.2], "{label}");
                }
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn unreported_retries_add_no_usage_to_an_unrelated_failure() {
    for ending in ["transport", "error-event", "adapter-error"] {
        let mut steps = vec![
            Step::Err(connection_error().await),
            Step::Err(openai_agents_sdk::AgentsError::model_behavior(
                "No reported usage",
            )),
        ];
        steps.push(match ending {
            "transport" => Step::Err(connection_error().await),
            "error-event" => Step::Stream(vec![Item::Event(json!({
                "type": "error", "code": "invalid_request_error", "message": "bad request",
                "param": null, "sequence_number": 0,
            }))]),
            _ => Step::Err(openai_agents_sdk::AgentsError::model_behavior(
                "Unrelated adapter error",
            )),
        });
        let model = Scripted::new(steps);
        let outcome = run_streamed(&model, always_retry(2)).await;
        let error = outcome.error.expect(ending);
        assert_eq!(model.calls(), 3, "{ending}");
        let usage = error
            .run_data()
            .map(|data| data.usage.clone())
            .unwrap_or_default();
        assert_eq!(usage, Usage::default(), "{ending}");
    }
}
