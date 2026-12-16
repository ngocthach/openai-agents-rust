//! GPT-5 and newer models get low verbosity and their known reasoning effort by default. Those
//! defaults never override what the caller chose, and a model drops a default that its request
//! would conflict with (non-reasoning tool calls, a prompt that owns the model, raw extra args).

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use openai_agents_sdk::items::ModelResponse;
use openai_agents_sdk::model_settings::{ModelSettings, Reasoning};
use openai_agents_sdk::models::default_models::get_default_model_settings;
use openai_agents_sdk::models::interface::{
    Model, ModelProvider, ModelRequest, ResponseEventStream,
};
use openai_agents_sdk::models::{
    OpenAIChatCompletionsModel, OpenAIClient, OpenAIResponsesModel, RequestSettingsContext,
};
use openai_agents_sdk::testing::assistant_message;
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::{Agent, Prompt, RunConfig, RunOptions, Runner};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};

/// Which request body a [`Capture`] builds.
#[derive(Debug)]
enum Api {
    Chat(OpenAIChatCompletionsModel),
    Responses(OpenAIResponsesModel),
}

/// A real OpenAI model whose request bodies are recorded instead of sent.
#[derive(Debug)]
struct Capture {
    api: Api,
    name: String,
    bodies: Mutex<Vec<Value>>,
}

impl Capture {
    fn inner(&self) -> &dyn Model {
        match &self.api {
            Api::Chat(m) => m,
            Api::Responses(m) => m,
        }
    }
}

#[async_trait]
impl Model for Capture {
    async fn get_response(
        &self,
        request: ModelRequest,
    ) -> openai_agents_sdk::Result<ModelResponse> {
        let body = match &self.api {
            Api::Chat(m) => m.build_request_body(&request, false)?,
            Api::Responses(m) => m.build_request_body(&request, false)?,
        };
        self.bodies.lock().unwrap().push(body);
        Ok(ModelResponse {
            output: vec![assistant_message("done")],
            usage: Default::default(),
            response_id: None,
            request_id: None,
            raw_usage: None,
        })
    }

    async fn stream_response(
        &self,
        _request: ModelRequest,
    ) -> openai_agents_sdk::Result<ResponseEventStream> {
        unimplemented!("the tests run without streaming")
    }

    fn model_name(&self) -> Option<String> {
        Some(self.name.clone())
    }

    fn request_settings(
        &self,
        settings: ModelSettings,
        context: &RequestSettingsContext<'_>,
    ) -> ModelSettings {
        self.inner().request_settings(settings, context)
    }
}

/// Hands every request to one [`Capture`] model, whatever name is asked for.
#[derive(Debug)]
struct Routed(Arc<Capture>);

impl ModelProvider for Routed {
    fn get_model(&self, _name: Option<&str>) -> openai_agents_sdk::Result<Arc<dyn Model>> {
        Ok(self.0.clone())
    }
}

fn client() -> OpenAIClient {
    OpenAIClient::new("sk-test").with_base_url("https://example.invalid/v1")
}

fn chat(name: &str) -> Arc<Capture> {
    Arc::new(Capture {
        api: Api::Chat(OpenAIChatCompletionsModel::new(name, client())),
        name: name.into(),
        bodies: Mutex::new(Vec::new()),
    })
}

fn responses(name: &str, explicit: bool) -> Arc<Capture> {
    Arc::new(Capture {
        api: Api::Responses(
            OpenAIResponsesModel::new(name, client()).with_explicit_model(explicit),
        ),
        name: name.into(),
        bodies: Mutex::new(Vec::new()),
    })
}

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

fn weather() -> FunctionTool<()> {
    FunctionTool::new("weather", "Get the weather", |_ctx, _args: NoArgs| async {
        Ok("sunny".to_string())
    })
}

async fn send(agent: Agent<()>, model: &Arc<Capture>, overrides: Option<ModelSettings>) -> Value {
    let config = RunConfig {
        model_provider: Arc::new(Routed(model.clone())),
        model_settings: overrides,
        tracing_disabled: true,
        ..Default::default()
    };
    Runner::run_with_options(&agent, "Weather?", RunOptions::new(()).run_config(config))
        .await
        .unwrap();
    let bodies = model.bodies.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    bodies[0].clone()
}

fn effort(e: &str) -> ModelSettings {
    ModelSettings {
        reasoning: Some(Reasoning::effort(e)),
        ..Default::default()
    }
}

fn pick(body: &Value, keys: &[&str]) -> Value {
    Value::Object(
        keys.iter()
            .filter_map(|k| body.get(*k).map(|v| (k.to_string(), v.clone())))
            .collect::<Map<_, _>>(),
    )
}

#[test]
fn newer_reasoning_models_get_the_family_defaults() {
    let astra = get_default_model_settings(Some("gpt-6-astra"));
    assert_eq!(astra.reasoning, Some(Reasoning::effort("low")));
    assert_eq!(astra.verbosity.as_deref(), Some("low"));
    let sol = get_default_model_settings(Some("gpt-6-sol"));
    assert_eq!(
        (sol.reasoning, sol.verbosity.as_deref()),
        (None, Some("low"))
    );
    assert_eq!(
        get_default_model_settings(Some("gpt-4.1")),
        ModelSettings::default()
    );
}

/// Python: `test_routed_chat_tool_defaults`: a model name routed to a Chat Completions model
/// that needs non-reasoning mode for tools drops the name's default effort, but never an
/// explicit one.
#[tokio::test]
async fn routed_chat_tool_defaults() {
    let extra: Map<String, Value> = [
        ("reasoning_effort".to_string(), json!("high")),
        ("verbosity".to_string(), json!("medium")),
    ]
    .into_iter()
    .collect();
    let cases = [
        ("tool-default", true, None, "none", "low"),
        ("no-tools", false, None, "low", "low"),
        ("explicit-low", true, Some(effort("low")), "low", "low"),
        (
            "extra-args",
            true,
            Some(ModelSettings {
                extra_args: Some(extra),
                ..Default::default()
            }),
            "high",
            "medium",
        ),
    ];
    for (id, with_tool, overrides, expected_effort, expected_verbosity) in cases {
        let model = chat("gpt-6-sol");
        let mut agent = Agent::<()>::new("Weather").with_model("gpt-6-astra");
        if with_tool {
            agent = agent.with_tool(weather());
        }
        let body = send(agent, &model, overrides).await;
        assert_eq!(body["model"], "gpt-6-sol", "{id}");
        assert_eq!(body["reasoning_effort"], expected_effort, "{id}");
        assert_eq!(body["verbosity"], expected_verbosity, "{id}");
    }
}

/// Python: `test_saved_prompt_preserves_model_ownership_and_explicit_settings`: a saved prompt
/// that owns the model also owns its reasoning and text settings, unless the caller set them.
#[tokio::test]
async fn saved_prompt_owns_the_model_defaults() {
    let prompt = || Prompt {
        id: "pmpt_agent".into(),
        version: None,
        variables: None,
    };
    let cases = [
        ("prompt-model", None, None, json!({})),
        (
            "explicit-run-effort",
            None,
            Some(effort("low")),
            json!({"reasoning": {"effort": "low"}}),
        ),
        (
            "explicit-agent-model",
            Some("gpt-6-astra"),
            None,
            json!({"model": "gpt-6-astra", "reasoning": {"effort": "low"},
                   "text": {"verbosity": "low"}}),
        ),
    ];
    for (id, agent_model, overrides, expected) in cases {
        let model = responses("gpt-6-astra", agent_model.is_some());
        let mut agent = Agent::<()>::new("prompt-agent").with_prompt(prompt());
        if let Some(name) = agent_model {
            agent = agent.with_model(name);
        }
        let body = send(agent, &model, overrides).await;
        assert_eq!(body["prompt"]["id"], "pmpt_agent", "{id}");
        assert_eq!(
            pick(&body, &["model", "reasoning", "text"]),
            expected,
            "{id}"
        );
    }
}

fn raw(pairs: &[(&str, Value)]) -> ModelSettings {
    ModelSettings {
        extra_args: Some(
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        ),
        ..Default::default()
    }
}

/// Python: `test_runner_preserves_explicit_responses_fields_over_model_defaults`: raw `text` /
/// `reasoning` extra args replace the model name's default verbosity / effort.
#[tokio::test]
async fn raw_responses_fields_replace_model_defaults() {
    let text = json!({"format": {"type": "json_object"}});
    let reasoning = json!({"effort": "high"});

    let model = responses("gpt-6-sol", true);
    let agent = Agent::<()>::new("test").with_model("gpt-6-sol");
    let body = send(agent, &model, Some(raw(&[("text", text.clone())]))).await;
    assert_eq!(body["text"], text);
    assert!(body.get("reasoning").is_none(), "{body}");

    let model = responses("gpt-6-astra", true);
    let agent = Agent::<()>::new("test").with_model("gpt-6-astra");
    let overrides = raw(&[("text", text.clone()), ("reasoning", reasoning.clone())]);
    let body = send(agent, &model, Some(overrides)).await;
    assert_eq!(body["text"], text);
    assert_eq!(body["reasoning"], reasoning);
}

/// Python: `test_runner_preserves_in_place_responses_fields`: raw fields edited in place on the
/// agent's settings replace the defaults they collide with, and leave the others.
#[tokio::test]
async fn in_place_raw_fields_replace_only_the_colliding_default() {
    let text = json!({"format": {"type": "json_object"}});
    let reasoning = json!({"effort": "high"});
    for (field, value) in [("reasoning", reasoning.clone()), ("text", text.clone())] {
        let model = responses("gpt-6-astra", true);
        let mut agent = Agent::<()>::new("test").with_model("gpt-6-astra");
        agent.model_settings_mut().extra_args =
            Some([(field.to_string(), value.clone())].into_iter().collect());
        let body = send(agent, &model, None).await;
        let expected_reasoning = if field == "reasoning" {
            reasoning.clone()
        } else {
            json!({"effort": "low"})
        };
        let expected_text = if field == "text" {
            text.clone()
        } else {
            json!({"verbosity": "low"})
        };
        assert_eq!(body["reasoning"], expected_reasoning, "{field}");
        assert_eq!(body["text"], expected_text, "{field}");
    }
}

/// An in-place edit to a different value is the caller's own setting, so a prompt that owns
/// the model does not take it over.
#[tokio::test]
async fn in_place_edits_are_explicit() {
    let model = responses("gpt-6-astra", false);
    let mut agent = Agent::<()>::new("prompt-agent").with_prompt(Prompt {
        id: "pmpt_agent".into(),
        version: None,
        variables: None,
    });
    agent.model_settings_mut().reasoning = Some(Reasoning::effort("medium"));
    let body = send(agent, &model, None).await;
    assert_eq!(body["reasoning"], json!({"effort": "medium"}));
    // Verbosity still holds the untouched default, which the prompt owns.
    assert!(body.get("text").is_none(), "{body}");
}

/// A known difference from Python: a write through `model_settings_mut` that leaves a field
/// equal to its default cannot be told apart from no write, so the field still counts as a
/// default the model may drop. Python records the assignment and then refuses the request,
/// because the typed field collides with the raw argument; here the raw argument is sent.
#[tokio::test]
async fn an_in_place_write_of_the_default_value_stays_implicit() {
    let model = responses("gpt-6-astra", true);
    let mut agent = Agent::<()>::new("test").with_model("gpt-6-astra");
    let settings = agent.model_settings_mut();
    settings.reasoning = Some(Reasoning::effort("low"));
    settings.extra_args = Some(
        [("reasoning".to_string(), json!({"effort": "high"}))]
            .into_iter()
            .collect(),
    );
    let body = send(agent, &model, None).await;
    assert_eq!(body["reasoning"], json!({"effort": "high"}));
}
