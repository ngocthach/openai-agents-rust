//! What lifecycle hooks see when an agent runs as another agent's tool.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use openai_agents_sdk::agent::{AgentAsToolOptions, ToolUseBehavior};
use openai_agents_sdk::lifecycle::AgentHooks;
use openai_agents_sdk::testing::{FakeModel, assistant_message, function_call};
use openai_agents_sdk::{Agent, RunContext, Runner};
use schemars::JsonSchema;
use serde_json::{Value, json};

#[derive(JsonSchema)]
#[allow(dead_code)]
struct Purchase {
    quantity: i64,
    unit_price: i64,
}

type Seen = Arc<Mutex<Vec<(String, Option<Value>, Option<Value>)>>>;

struct PurchaseHooks {
    starts: Seen,
    ends: Seen,
}

#[async_trait]
impl AgentHooks<()> for PurchaseHooks {
    async fn on_start(&self, context: &RunContext<()>, agent: &Agent<()>) {
        let input = context.tool_input().cloned();
        self.starts
            .lock()
            .unwrap()
            .push((agent.name.clone(), input, None));
    }
    async fn on_end(&self, context: &RunContext<()>, agent: &Agent<()>, output: &Value) {
        let input = context.tool_input().cloned();
        self.ends
            .lock()
            .unwrap()
            .push((agent.name.clone(), input, Some(output.clone())));
    }
}

/// The nested agent's start and end hooks receive the structured tool input; the outer agent's
/// do not.
#[tokio::test]
async fn agent_tool_hooks_receive_the_structured_input() {
    openai_agents_sdk::tracing::set_tracing_disabled(true);
    for streamed in [false, true] {
        let starts: Seen = Arc::default();
        let ends: Seen = Arc::default();
        let hooks = Arc::new(PurchaseHooks {
            starts: starts.clone(),
            ends: ends.clone(),
        });
        let inner = Arc::new(FakeModel::new());
        inner.add_turn(vec![assistant_message("50")]);
        let outer = Arc::new(FakeModel::new());
        let purchase = json!({"quantity": 2, "unit_price": 25});
        outer.add_turn(vec![function_call("calculate", purchase.to_string())]);
        let calculator = Agent::<()>::new("Calculator")
            .with_model_instance(inner)
            .with_hooks(hooks.clone());
        let mut options = AgentAsToolOptions::new()
            .tool_name("calculate")
            .tool_description("Calculate the total")
            .parameters::<Purchase>();
        if streamed {
            options = options.on_stream(|_event| async {});
        }
        let buyer = Agent::<()>::new("Buyer")
            .with_model_instance(outer)
            .with_hooks(hooks)
            .with_tool(calculator.as_tool_with(options))
            .with_tool_use_behavior(ToolUseBehavior::StopOnFirstTool);

        Runner::run(buyer, "Calculate the purchase total.")
            .await
            .unwrap();

        let output = Some(json!("50"));
        assert_eq!(
            *starts.lock().unwrap(),
            vec![
                ("Buyer".to_string(), None, None),
                ("Calculator".to_string(), Some(purchase.clone()), None),
            ],
            "streamed={streamed}"
        );
        assert_eq!(
            *ends.lock().unwrap(),
            vec![
                (
                    "Calculator".to_string(),
                    Some(purchase.clone()),
                    output.clone()
                ),
                ("Buyer".to_string(), None, output),
            ],
            "streamed={streamed}"
        );
    }
}
