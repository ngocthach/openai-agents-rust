//! The verdict of a run's parallel input guardrails, as seen by an agent the run calls as a tool.
//!
//! A run whose parallel input guardrails are still deciding lets its tools race them, but an
//! agent run as one of those tools must not call its model on input the caller may yet reject:
//! it runs its own blocking input checks, then waits here for the caller's verdict. Port of
//! Python's `wait_for_parent_input_guardrails`.

use std::future::Future;

use tokio::sync::watch;

use crate::error::{AgentsError, Result};
use crate::guardrail::InputGuardrailResult;

/// Where a run's parallel input guardrails stand.
#[derive(Debug, Clone)]
pub(crate) enum Verdict {
    /// Still deciding.
    Pending,
    /// Every guardrail passed.
    Admitted,
    /// A guardrail tripped (with its result) or failed (without one).
    Rejected(Option<Box<InputGuardrailResult>>),
}

impl Verdict {
    /// The verdict a finished guardrail batch reached.
    pub(crate) fn of(results: &[InputGuardrailResult], outcome: &Result<()>) -> Self {
        match results.iter().find(|r| r.output.tripwire_triggered) {
            Some(tripped) => Verdict::Rejected(Some(Box::new(tripped.clone()))),
            None if outcome.is_err() => Verdict::Rejected(None),
            None => Verdict::Admitted,
        }
    }
}

/// The receiving end of a run's verdict.
pub(crate) type VerdictReceiver = watch::Receiver<Verdict>;

tokio::task_local! {
    /// The verdict of the run that is calling this code as a tool, if it had one pending.
    static CALLER_VERDICT: Option<VerdictReceiver>;
}

/// The calling run's verdict, when this code runs as one of its tools.
pub(crate) fn caller_verdict() -> Option<VerdictReceiver> {
    CALLER_VERDICT.try_with(Clone::clone).ok().flatten()
}

/// Run `fut` with `verdict` as the verdict its agent tools wait for. `None` hides any outer
/// verdict: a guardrail's own validator agents must not wait for that guardrail.
pub(crate) fn with_caller_verdict<F: Future>(
    verdict: Option<VerdictReceiver>,
    fut: F,
) -> impl Future<Output = F::Output> {
    CALLER_VERDICT.scope(verdict, fut)
}

/// Wait until the calling run's parallel input guardrails have admitted its input. A rejection
/// fails this run with the caller's tripwire; a caller that stopped before deciding fails it too.
pub(crate) async fn wait_for_caller_verdict() -> Result<()> {
    let Some(mut verdict) = caller_verdict() else {
        return Ok(());
    };
    loop {
        match &*verdict.borrow_and_update() {
            Verdict::Pending => {}
            Verdict::Admitted => return Ok(()),
            Verdict::Rejected(Some(result)) => {
                return Err(AgentsError::InputGuardrailTripwireTriggered {
                    guardrail_result: result.clone(),
                    run_data: None,
                });
            }
            Verdict::Rejected(None) => {
                return Err(AgentsError::user(
                    "The calling run's input guardrail failed before admitting its input.",
                ));
            }
        }
        if verdict.changed().await.is_err() {
            return Err(AgentsError::user(
                "The calling run stopped before its input guardrails decided.",
            ));
        }
    }
}
