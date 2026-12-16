//! A streamed run's checkpoint taken before its first input has passed the input guardrails
//! cannot be resumed: a resume skips the original input checks, so it would hand the model
//! input that was never admitted. Once every check admits the input, the checkpoint resumes
//! normally.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use openai_agents_sdk::guardrail::{GuardrailFunctionOutput, InputGuardrail};
use openai_agents_sdk::result::CancelMode;
use openai_agents_sdk::run::RunOptions;
use openai_agents_sdk::run_config::RunConfig;
use openai_agents_sdk::stream_events::{RunItemStreamEventName, StreamEvent};
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call_with_id};
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, AgentsError, RunState, Runner};
use serde_json::Value;
use tokio::sync::oneshot;

const UNRESUMABLE: &str = "cannot be resumed";

fn passes() -> GuardrailFunctionOutput {
    GuardrailFunctionOutput::new(Value::Null, false)
}

/// Python's `test_initial_input_checkpoint_at_tool_approval`: the model asks for an approval
/// while a parallel input check is still deciding. The checkpoint resumes only when that check
/// passed.
#[tokio::test]
async fn an_approval_checkpoint_resumes_only_after_the_input_checks_pass() {
    for outcome in ["cancel", "exception", "pass"] {
        let checks = Arc::new(Mutex::new(Vec::<&str>::new()));
        let effects = Arc::new(Mutex::new(Vec::<&str>::new()));
        let (release, verdict) = oneshot::channel::<Result<(), String>>();
        let verdict = Arc::new(tokio::sync::Mutex::new(Some(verdict)));

        let seen = checks.clone();
        let first_check = InputGuardrail::<()>::new("first_check", move |_c, _a, _i| {
            let seen = seen.clone();
            async move {
                seen.lock().unwrap().push("blocking");
                Ok(passes())
            }
        })
        .blocking();
        let seen = checks.clone();
        let last_check = InputGuardrail::<()>::new("last_check", move |_c, _a, _i| {
            let seen = seen.clone();
            let verdict = verdict.clone();
            async move {
                seen.lock().unwrap().push("parallel");
                let receiver = verdict.lock().await.take().expect("checked once");
                match receiver.await {
                    Ok(Ok(())) => Ok(passes()),
                    Ok(Err(message)) => Err(AgentsError::user(message)),
                    // Never released: the test cancels the run instead.
                    Err(_) => std::future::pending().await,
                }
            }
        });
        let done = effects.clone();
        let confirm = FunctionTool::new("confirm", "Confirm", move |_ctx, _args: Value| {
            let done = done.clone();
            async move {
                done.lock().unwrap().push("confirmed");
                Ok("ok".to_string())
            }
        })
        .with_needs_approval(true);
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_with_id("confirm", "{}", "confirm-1")]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = Arc::new(
            Agent::<()>::new("agent")
                .with_model_instance(model.clone())
                .with_tool(confirm)
                .with_input_guardrail(first_check),
        );
        let config = || RunConfig::<()> {
            input_guardrails: vec![last_check.clone()],
            ..Default::default()
        };

        let mut result = Runner::run_streamed_with_options(
            agent.clone(),
            "confirm",
            RunOptions::new(()).run_config(config()),
        );
        let cancel = result.cancel_handle();
        let mut release = Some(release);
        let mut failure = None;
        {
            let mut events = std::pin::pin!(result.stream_events());
            while let Some(event) = events.next().await {
                match event {
                    Ok(StreamEvent::RunItem {
                        name: RunItemStreamEventName::ToolCalled,
                        ..
                    }) => {
                        // The model asked for the approval; the parallel check is still open.
                        let release = release.take().expect("one tool call");
                        match outcome {
                            "cancel" => cancel.cancel(CancelMode::Immediate),
                            "exception" => release.send(Err("check failed".into())).unwrap(),
                            _ => release.send(Ok(())).unwrap(),
                        }
                    }
                    Ok(_) => {}
                    Err(error) => failure = Some(error.to_string()),
                }
            }
        }
        assert!(release.is_none(), "{outcome}: the model asked for the tool");
        if outcome == "exception" {
            assert!(
                failure
                    .as_deref()
                    .is_some_and(|f| f.contains("check failed")),
                "{outcome}: {failure:?}"
            );
        } else {
            assert_eq!(failure, None, "{outcome}");
        }
        assert_eq!(
            *checks.lock().unwrap(),
            ["blocking", "parallel"],
            "{outcome}"
        );

        let mut state = result.to_state().expect("a checkpoint");
        let pending = state.get_interruptions();
        if outcome == "pass" {
            assert_eq!(pending.len(), 1, "{outcome}");
            state.approve(&pending[0], false);
        }
        let restored = RunState::from_json(state.to_json().unwrap()).unwrap();
        let resumed = Runner::run_with_options(
            agent.clone(),
            restored,
            RunOptions::new(()).run_config(config()),
        )
        .await;
        if outcome == "pass" {
            let resumed = resumed.expect("an admitted checkpoint resumes");
            assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
            assert_eq!(*effects.lock().unwrap(), ["confirmed"]);
        } else {
            let error = resumed
                .expect_err("the input was never admitted")
                .to_string();
            assert!(error.contains(UNRESUMABLE), "{outcome}: {error}");
            assert!(effects.lock().unwrap().is_empty(), "{outcome}");
            assert_eq!(model.calls().len(), 1, "{outcome}");
        }
        assert_eq!(
            *checks.lock().unwrap(),
            ["blocking", "parallel"],
            "{outcome}"
        );
    }
}

/// Python's `test_initial_input_checkpoint_before_validation`: a run stopped before (or by)
/// its only input check leaves a checkpoint that cannot be resumed, and the model is never
/// called.
#[tokio::test]
async fn a_checkpoint_before_the_input_checks_cannot_be_resumed() {
    for stop in [
        Some(CancelMode::Immediate),
        Some(CancelMode::AfterTurn),
        None,
    ] {
        let check = InputGuardrail::<()>::new("check", |_c, _a, _i| async {
            Ok(GuardrailFunctionOutput::new(Value::Null, true))
        })
        .blocking();
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![assistant_message("unexpected")]);
        let agent = Arc::new(
            Agent::<()>::new("agent")
                .with_model_instance(model.clone())
                .with_input_guardrail(check),
        );
        let mut result = Runner::run_streamed(&agent, "original input");
        if let Some(mode) = stop {
            result.cancel(mode);
        }
        let mut failure = None;
        {
            let mut events = std::pin::pin!(result.stream_events());
            while let Some(event) = events.next().await {
                if let Err(error) = event {
                    failure = Some(error);
                }
            }
        }
        if stop.is_none() {
            assert!(
                matches!(
                    failure,
                    Some(AgentsError::InputGuardrailTripwireTriggered { .. })
                ),
                "{failure:?}"
            );
        }

        let state = result.to_state().expect("a checkpoint");
        let restored = RunState::from_json(state.to_json().unwrap()).unwrap();
        let error = Runner::run(&agent, restored)
            .await
            .expect_err("the input was never admitted")
            .to_string();
        assert!(error.contains(UNRESUMABLE), "{stop:?}: {error}");
        assert!(model.calls().is_empty(), "{stop:?}");
    }
}

/// A run without input guardrails has nothing to skip on resume, so its cancelled checkpoint
/// resumes as before.
#[tokio::test]
async fn a_checkpoint_without_input_checks_stays_resumable() {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![assistant_message("hello")]);
    let agent = Arc::new(Agent::<()>::new("agent").with_model_instance(model.clone()));
    let mut result = Runner::run_streamed(&agent, "original input");
    result.cancel(CancelMode::Immediate);
    {
        let mut events = std::pin::pin!(result.stream_events());
        while events.next().await.is_some() {}
    }
    let state = result.to_state().expect("a checkpoint");
    let resumed = Runner::run(
        &agent,
        RunState::from_json(state.to_json().unwrap()).unwrap(),
    )
    .await
    .expect("nothing to re-check");
    assert_eq!(resumed.final_output_text().as_deref(), Some("hello"));
}

/// Blocking input checks that pass admit the input before the model runs, so an approval
/// checkpoint taken afterwards resumes.
#[tokio::test]
async fn an_approval_checkpoint_after_passing_blocking_checks_resumes() {
    for streamed in [false, true] {
        let check =
            InputGuardrail::<()>::new("check", |_c, _a, _i| async { Ok(passes()) }).blocking();
        let confirm = FunctionTool::new("confirm", "Confirm", |_ctx, _args: Value| async {
            Ok("ok".to_string())
        })
        .with_needs_approval(true);
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![function_call_with_id("confirm", "{}", "confirm-1")]);
        model.add_turn(vec![assistant_message("done")]);
        let agent = Arc::new(
            Agent::<()>::new("agent")
                .with_model_instance(model.clone())
                .with_tool(confirm)
                .with_input_guardrail(check),
        );
        let mut state = if streamed {
            let mut result = Runner::run_streamed(&agent, "confirm");
            {
                let mut events = std::pin::pin!(result.stream_events());
                while let Some(event) = events.next().await {
                    event.unwrap();
                }
            }
            result.to_state().expect("a checkpoint")
        } else {
            Runner::run(&agent, "confirm").await.unwrap().to_state()
        };
        let pending = state.get_interruptions();
        assert_eq!(pending.len(), 1, "streamed={streamed}");
        state.approve(&pending[0], false);
        let resumed = Runner::run(
            &agent,
            RunState::from_json(state.to_json().unwrap()).unwrap(),
        )
        .await
        .expect("the input was admitted");
        assert_eq!(resumed.final_output_text().as_deref(), Some("done"));
    }
}

/// A non-streamed run whose model fails while a parallel input check is still deciding drops
/// that check: its failure checkpoint holds input that was never admitted, so it cannot be
/// resumed either.
#[tokio::test]
async fn a_failure_checkpoint_with_an_unsettled_parallel_check_cannot_be_resumed() {
    let check = InputGuardrail::<()>::new("check", |_c, _a, _i| async {
        std::future::pending::<()>().await;
        Ok(passes())
    });
    let model = Arc::new(FakeModel::new());
    model.add_error("model down");
    model.add_turn(vec![assistant_message("unexpected")]);
    let agent = Arc::new(
        Agent::<()>::new("agent")
            .with_model_instance(model.clone())
            .with_input_guardrail(check),
    );
    let checkpoint = openai_agents_sdk::run::RunCheckpoint::new();
    let error = Runner::run_with_options(
        agent.clone(),
        "original input",
        RunOptions::new(()).checkpoint(&checkpoint),
    )
    .await
    .expect_err("the model failed");
    assert!(error.to_string().contains("model down"), "{error}");

    let state = checkpoint.take().expect("a failure checkpoint");
    let error = Runner::run(
        &agent,
        RunState::from_json(state.to_json().unwrap()).unwrap(),
    )
    .await
    .expect_err("the input was never admitted")
    .to_string();
    assert!(error.contains(UNRESUMABLE), "{error}");
    assert_eq!(model.calls().len(), 1);
}
