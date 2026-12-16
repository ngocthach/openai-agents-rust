//! Which guardrail results a run reports when one guardrail trips while others are running.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::StreamExt;
use openai_agents_sdk::testing::{FakeModel, assistant_message};
use openai_agents_sdk::{
    Agent, AgentsError, GuardrailFunctionOutput, InputGuardrail, OutputGuardrail, Runner,
};
use serde_json::Value;

fn fixed_input(name: &str, trip: bool) -> InputGuardrail<()> {
    InputGuardrail::new(name, move |_c, _a, _i| async move {
        Ok(GuardrailFunctionOutput::new(Value::Null, trip))
    })
}

fn fixed_output(name: &str, trip: bool) -> OutputGuardrail<()> {
    OutputGuardrail::new(name, move |_c, _a, _o| async move {
        Ok(GuardrailFunctionOutput::new(Value::Null, trip))
    })
}

/// A guardrail that never finishes on its own and records that it was cancelled.
struct CancelFlag(Arc<AtomicBool>);
impl Drop for CancelFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

async fn run(agent: Agent<()>, streamed: bool) -> AgentsError {
    if !streamed {
        return Runner::run(agent, "Refund request without an order number")
            .await
            .unwrap_err();
    }
    let mut stream = Runner::run_streamed(agent, "Refund request without an order number");
    let mut events = std::pin::pin!(stream.stream_events());
    let mut error = None;
    while let Some(event) = events.next().await {
        if let Err(e) = event {
            error = Some(e);
        }
    }
    error.expect("the run fails")
}

/// Guardrails that finished together with the tripping one are reported with it; the one still
/// running is cancelled and not reported.
#[tokio::test]
async fn input_tripwire_reports_siblings_that_already_finished() {
    for streamed in [false, true] {
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![assistant_message("hello")]);
        let agent = Agent::<()>::new("billing")
            .with_model_instance(model)
            .with_input_guardrail(fixed_input("order_required", true))
            .with_input_guardrail(fixed_input("billing_in_scope", false))
            .with_input_guardrail(InputGuardrail::new("late", move |_c, _a, _i| {
                let guard = CancelFlag(flag.clone());
                async move {
                    std::future::pending::<()>().await;
                    drop(guard);
                    Ok(GuardrailFunctionOutput::new(Value::Null, false))
                }
            }));
        let error = run(agent, streamed).await;
        let AgentsError::InputGuardrailTripwireTriggered {
            guardrail_result,
            run_data,
        } = error
        else {
            panic!("unexpected error: {error:?}");
        };
        assert_eq!(guardrail_result.guardrail_name, "order_required");
        let mut names: Vec<String> = run_data
            .expect("run data")
            .input_guardrail_results
            .iter()
            .map(|r| r.guardrail_name.clone())
            .collect();
        names.sort();
        assert_eq!(
            names,
            ["billing_in_scope", "order_required"],
            "streamed={streamed}"
        );
        assert!(cancelled.load(Ordering::SeqCst), "streamed={streamed}");
    }
}

#[tokio::test]
async fn output_tripwire_reports_siblings_that_already_finished() {
    for streamed in [false, true] {
        let model = Arc::new(FakeModel::new());
        model.add_turn(vec![assistant_message("hello")]);
        let agent = Agent::<()>::new("billing")
            .with_model_instance(model)
            .with_output_guardrail(fixed_output("policy", true))
            .with_output_guardrail(fixed_output("tone", false));
        let error = run(agent, streamed).await;
        let AgentsError::OutputGuardrailTripwireTriggered {
            guardrail_result,
            run_data,
        } = error
        else {
            panic!("unexpected error: {error:?}");
        };
        assert_eq!(guardrail_result.guardrail_name, "policy");
        let mut names: Vec<String> = run_data
            .expect("run data")
            .output_guardrail_results
            .iter()
            .map(|r| r.guardrail_name.clone())
            .collect();
        names.sort();
        assert_eq!(names, ["policy", "tone"], "streamed={streamed}");
    }
}
