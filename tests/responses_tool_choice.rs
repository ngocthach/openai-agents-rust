//! How a Responses request resolves `tool_choice` against the tools it offers.

use openai_agents_sdk::model_settings::{ModelSettings, ToolChoice};
use openai_agents_sdk::models::OpenAIClient;
use openai_agents_sdk::models::interface::{FunctionToolSpec, ModelRequest, ToolSpec};
use openai_agents_sdk::models::openai_responses::OpenAIResponsesModel;
use serde_json::{Value, json};

fn func(name: &str) -> FunctionToolSpec {
    FunctionToolSpec {
        name: name.into(),
        description: "d".into(),
        parameters: json!({"type": "object", "properties": {}}),
        strict: true,
        ..Default::default()
    }
}

fn body(tools: Vec<ToolSpec>, handoffs: Vec<FunctionToolSpec>, choice: &str) -> Value {
    let request = ModelRequest {
        input: vec![openai_agents_sdk::InputItem::user("hi")],
        tools,
        handoffs,
        model_settings: ModelSettings {
            tool_choice: Some(ToolChoice::from(choice)),
            ..Default::default()
        },
        ..Default::default()
    };
    OpenAIResponsesModel::new("gpt-4.1", OpenAIClient::new("sk-test"))
        .build_request_body(&request, false)
        .unwrap()
}

fn web_search() -> ToolSpec {
    ToolSpec::Hosted {
        param: json!({"type": "web_search"}),
        includes: Vec::new(),
    }
}

/// A choice spelled like a hosted tool selects the function of that name when the hosted tool
/// is not offered, and the hosted tool when it is.
#[test]
fn hosted_tool_names_select_a_same_named_function_when_no_hosted_tool_is_offered() {
    let cases = [
        (
            "web_search",
            false,
            false,
            json!({"type": "function", "name": "web_search"}),
        ),
        ("web_search", true, false, json!({"type": "web_search"})),
        (
            "web_search_preview",
            true,
            false,
            json!({"type": "web_search_preview"}),
        ),
        (
            "mcp",
            false,
            true,
            json!({"type": "function", "name": "mcp"}),
        ),
    ];
    for (name, with_hosted, as_handoff, expected) in cases {
        let mut tools = vec![ToolSpec::Function(func("lookup"))];
        let handoffs = if as_handoff { vec![func(name)] } else { vec![] };
        if !as_handoff {
            tools.push(ToolSpec::Function(func(name)));
        }
        if with_hosted {
            tools.push(web_search());
        }
        let body = body(tools, handoffs, name);
        assert_eq!(body["tool_choice"], expected, "{name} hosted={with_hosted}");
    }
}

/// Functions the model cannot select directly do not take over a hosted choice.
#[test]
fn hosted_choice_ignores_functions_unavailable_for_direct_selection() {
    let deferred = FunctionToolSpec {
        defer_loading: true,
        ..func("web_search")
    };
    let namespaced = FunctionToolSpec {
        namespace: Some("internal".into()),
        namespace_description: Some("Internal tools".into()),
        ..func("web_search")
    };
    for tool in [deferred, namespaced] {
        let mut tools = vec![
            ToolSpec::Function(func("lookup")),
            ToolSpec::Function(tool.clone()),
        ];
        if tool.defer_loading {
            tools.push(ToolSpec::Hosted {
                param: json!({"type": "tool_search"}),
                includes: Vec::new(),
            });
        }
        let body = body(tools, vec![], "web_search");
        assert_eq!(
            body["tool_choice"],
            json!({"type": "web_search"}),
            "{tool:?}"
        );
    }
}
