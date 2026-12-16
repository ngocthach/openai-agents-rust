//! `RunResultStreaming::failure_stage` names where the error a streamed run failed with came
//! from: the model call, an input guardrail or an output guardrail. Other failures, success and
//! cancellation report no stage, and the error itself is unchanged.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use openai_agents_sdk::items::InputItem;
use openai_agents_sdk::lifecycle::RunHooks;
use openai_agents_sdk::memory::{InMemorySession, Session};
use openai_agents_sdk::testing::{FakeModel, assistant_message};
use openai_agents_sdk::{
    Agent, AgentsError, CancelMode, GuardrailFunctionOutput, InputGuardrail, OutputGuardrail,
    Result, RunContext, RunOptions, Runner, StreamFailureStage,
};
use serde_json::Value;

/// Drain the stream; the error it yielded, if any, and the reported stage.
async fn consume(
    agent: Agent<()>,
    options: RunOptions<()>,
) -> (Option<AgentsError>, Option<StreamFailureStage>) {
    let mut stream = Runner::run_streamed_with_options(Arc::new(agent), "hello", options);
    let mut error = None;
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while let Some(event) = events.next().await {
            if let Err(e) = event {
                error = Some(e);
            }
        }
    }
    (error, stream.failure_stage())
}

fn answering_model() -> Arc<FakeModel> {
    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![assistant_message("done")]);
    model
}

fn input_guardrail(trip: bool, fail: bool) -> InputGuardrail<()> {
    InputGuardrail::new("check_input", move |_c, _a, _i| async move {
        if fail {
            return Err(AgentsError::other("input check failed"));
        }
        Ok(GuardrailFunctionOutput::new(Value::Null, trip))
    })
}

fn output_guardrail(trip: bool, fail: bool) -> OutputGuardrail<()> {
    OutputGuardrail::new("check_output", move |_c, _a, _o| async move {
        if fail {
            return Err(AgentsError::other("output check failed"));
        }
        Ok(GuardrailFunctionOutput::new(Value::Null, trip))
    })
}

/// Python's `test_stream_failure_stage_preserves_plain_error` and
/// `test_stream_failure_stage_keeps_existing_tripwire_types`.
#[tokio::test]
async fn each_stage_names_its_own_failures() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);

    let model = Arc::new(FakeModel::new());
    model.add_error("model unavailable");
    let (error, stage) = consume(
        Agent::new("test").with_model_instance(model),
        RunOptions::new(()),
    )
    .await;
    assert!(error.unwrap().to_string().contains("model unavailable"));
    assert_eq!(stage, Some(StreamFailureStage::Model));

    for parallel in [false, true] {
        for (trip, fail) in [(true, false), (false, true)] {
            let mut guardrail = input_guardrail(trip, fail);
            if !parallel {
                guardrail = guardrail.blocking();
            }
            let agent = Agent::new("test")
                .with_model_instance(answering_model())
                .with_input_guardrail(guardrail);
            let (error, stage) = consume(agent, RunOptions::new(())).await;
            let error = error.expect("the run fails");
            assert_eq!(
                matches!(error, AgentsError::InputGuardrailTripwireTriggered { .. }),
                trip,
                "{error}"
            );
            assert_eq!(stage, Some(StreamFailureStage::InputGuardrail), "{error}");
        }
    }

    for (trip, fail) in [(true, false), (false, true)] {
        let agent = Agent::new("test")
            .with_model_instance(answering_model())
            .with_output_guardrail(output_guardrail(trip, fail));
        let (error, stage) = consume(agent, RunOptions::new(())).await;
        let error = error.expect("the run fails");
        assert_eq!(
            matches!(error, AgentsError::OutputGuardrailTripwireTriggered { .. }),
            trip,
            "{error}"
        );
        assert_eq!(stage, Some(StreamFailureStage::OutputGuardrail), "{error}");
    }

    let (error, stage) = consume(
        Agent::new("test").with_model_instance(answering_model()),
        RunOptions::new(()),
    )
    .await;
    assert!(error.is_none());
    assert_eq!(stage, None, "a successful run has no failure stage");
}

/// Python's `test_nested_model_failure_belongs_to_outer_guardrail`: a guardrail whose own model
/// call fails is still the guardrail's failure.
#[tokio::test]
async fn a_guardrail_that_runs_a_failing_model_is_the_guardrails_failure() {
    let guardrail = InputGuardrail::new("validator", |_c, _a, _i| async move {
        let model = Arc::new(FakeModel::new());
        model.add_error("validator model failed");
        Runner::run(
            Agent::<()>::new("validator").with_model_instance(model),
            "check",
        )
        .await?;
        Ok(GuardrailFunctionOutput::new(Value::Null, false))
    })
    .blocking();
    let agent = Agent::new("test")
        .with_model_instance(answering_model())
        .with_input_guardrail(guardrail);
    let (error, stage) = consume(agent, RunOptions::new(())).await;
    assert!(
        error
            .unwrap()
            .to_string()
            .contains("validator model failed")
    );
    assert_eq!(stage, Some(StreamFailureStage::InputGuardrail));
}

struct FailingStartHook;

#[async_trait]
impl RunHooks<()> for FailingStartHook {
    async fn try_on_agent_start(
        &self,
        _context: &RunContext<()>,
        _agent: &Agent<()>,
    ) -> Result<()> {
        Err(AgentsError::other("hook failed"))
    }
}

/// Python's `test_stream_failure_stage_leaves_other_failures_unknown[hook]`.
#[tokio::test]
async fn a_hook_failure_has_no_stage() {
    let agent = Agent::new("test").with_model_instance(answering_model());
    let options = RunOptions::new(()).hooks(Arc::new(FailingStartHook));
    let (error, stage) = consume(agent, options).await;
    assert!(error.unwrap().to_string().contains("hook failed"));
    assert_eq!(stage, None);
}

/// A session that refuses to store the assistant's answer.
#[derive(Debug)]
struct RefusesAnswers(InMemorySession);

#[async_trait]
impl Session for RefusesAnswers {
    fn session_id(&self) -> &str {
        self.0.session_id()
    }
    async fn get_items(&self, limit: Option<usize>) -> Result<Vec<InputItem>> {
        self.0.get_items(limit).await
    }
    async fn add_items(&self, items: Vec<InputItem>) -> Result<()> {
        if items
            .iter()
            .any(|item| item.as_value()["role"] == "assistant")
        {
            return Err(AgentsError::other("session write failed"));
        }
        self.0.add_items(items).await
    }
    async fn pop_item(&self) -> Result<Option<InputItem>> {
        self.0.pop_item().await
    }
    async fn clear_session(&self) -> Result<()> {
        self.0.clear_session().await
    }
}

/// Python's `test_session_error_replacing_output_guardrail_error_stays_unknown`.
#[tokio::test]
async fn a_session_error_that_replaces_a_guardrail_error_has_no_stage() {
    let agent = Agent::new("test")
        .with_model_instance(answering_model())
        .with_output_guardrail(output_guardrail(false, true));
    let session: Arc<dyn Session> = Arc::new(RefusesAnswers(InMemorySession::new("s")));
    let (error, stage) = consume(agent, RunOptions::new(()).session(session)).await;
    let error = error.expect("the run fails");
    assert!(
        error.to_string().contains("session write failed"),
        "{error}"
    );
    assert_eq!(stage, None);
}

/// Python's `test_stream_failure_stage_is_none_after_immediate_cancel`.
#[tokio::test]
async fn an_immediately_cancelled_run_has_no_stage() {
    let model = Arc::new(FakeModel::new());
    model.add_error("model unavailable");
    let mut stream = Runner::run_streamed_with_options(
        Arc::new(Agent::new("test").with_model_instance(model)),
        "hello",
        RunOptions::new(()),
    );
    stream.cancel(CancelMode::Immediate);
    {
        let mut events = std::pin::pin!(stream.stream_events());
        while events.next().await.is_some() {}
    }
    assert_eq!(stream.failure_stage(), None);
}

/// A model error raced against a parallel input guardrail that passed is the model's failure.
#[tokio::test]
async fn a_model_error_beside_a_passing_parallel_guardrail_is_the_models() {
    let model = Arc::new(FakeModel::new());
    model.add_error("model unavailable");
    let agent = Agent::new("test")
        .with_model_instance(model)
        .with_input_guardrail(input_guardrail(false, false));
    let (error, stage) = consume(agent, RunOptions::new(())).await;
    assert!(error.unwrap().to_string().contains("model unavailable"));
    assert_eq!(stage, Some(StreamFailureStage::Model));
}

/// The output a max-turns error handler supplies is checked by the output guardrails; a
/// tripwire there is theirs.
#[tokio::test]
async fn a_tripwire_on_a_max_turns_handler_output_is_the_output_guardrails() {
    use openai_agents_sdk::run_error_handlers::{RunErrorHandlerResult, RunErrorHandlers};
    use openai_agents_sdk::testing::function_call;
    use openai_agents_sdk::tool::FunctionTool;

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct Nothing {}

    let model = Arc::new(FakeModel::new());
    model.add_turn(vec![function_call("noop", "{}")]);
    let agent = Agent::new("test")
        .with_model_instance(model)
        .with_tool(FunctionTool::new(
            "noop",
            "Do nothing",
            |_c, _a: Nothing| async move { Ok("done".to_string()) },
        ))
        .with_output_guardrail(output_guardrail(true, false));
    let handlers = RunErrorHandlers::new().on_max_turns(|_input| async move {
        Ok(Some(RunErrorHandlerResult::new(Value::String(
            "fallback".into(),
        ))))
    });
    let options = RunOptions::new(())
        .max_turns(Some(1))
        .error_handlers(handlers);
    let (error, stage) = consume(agent, options).await;
    let error = error.expect("the run fails");
    assert!(
        matches!(error, AgentsError::OutputGuardrailTripwireTriggered { .. }),
        "{error}"
    );
    assert_eq!(stage, Some(StreamFailureStage::OutputGuardrail));
}
