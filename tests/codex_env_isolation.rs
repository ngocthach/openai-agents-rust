//! A Codex tool given an explicit environment runs with that environment only: the host's
//! `CODEX_API_KEY` / `OPENAI_API_KEY` and the SDK's default OpenAI key never reach the CLI.
//!
//! This binary holds a single test because it sets process-wide variables.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use openai_agents_sdk::extensions::codex::{CodexOptions, CodexToolOptions, codex_tool};
use openai_agents_sdk::run_context::RunContext;
use openai_agents_sdk::tool::FunctionTool;
use openai_agents_sdk::tool_context::ToolContext;
use serde_json::json;

fn fake_codex() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/py_codex_support/fake_codex.sh")
        .to_string_lossy()
        .into_owned()
}

/// Python's `test_explicit_env_excludes_implicit_credentials` and
/// `test_explicit_credentials_preserve_child_configuration`.
#[tokio::test]
async fn an_explicit_env_excludes_implicit_api_keys() {
    // SAFETY: this is the only test in the binary, and nothing else runs while it sets these.
    unsafe {
        std::env::set_var("CODEX_API_KEY", "placeholder-host-codex");
        std::env::set_var("OPENAI_API_KEY", "placeholder-host-openai");
    }
    openai_agents_sdk::set_default_openai_key("placeholder-sdk");

    // (extra child env, explicit key, expected CODEX_API_KEY in the child)
    type Case<'a> = (&'a [(&'a str, &'a str)], Option<&'a str>, Option<&'a str>);
    let cases: [Case; 5] = [
        (&[], None, None),
        (
            &[("OPENAI_BASE_URL", "https://gateway.invalid")],
            None,
            None,
        ),
        (
            &[("OPENAI_API_KEY", "child-openai")],
            None,
            Some("child-openai"),
        ),
        (
            &[
                ("CODEX_API_KEY", "child-codex"),
                ("OPENAI_API_KEY", "child-openai"),
            ],
            None,
            Some("child-codex"),
        ),
        (
            &[("CODEX_API_KEY", "child-codex")],
            Some("explicit"),
            Some("explicit"),
        ),
    ];
    for (extra, explicit_key, expected_key) in cases {
        let case = format!("extra={extra:?} explicit={explicit_key:?}");
        let dir = tempfile::TempDir::new().unwrap();
        let record = dir.path().join("record");
        std::fs::create_dir_all(&record).unwrap();
        let events = dir.path().join("events.jsonl");
        std::fs::write(
            &events,
            format!(
                "{}\n{}\n{}\n",
                json!({"type": "thread.started", "thread_id": "thread-1"}),
                json!({"type": "item.completed",
                       "item": {"id": "a", "type": "agent_message", "text": "done"}}),
                json!({"type": "turn.completed",
                       "usage": {"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1}}),
            ),
        )
        .unwrap();
        let mut env = BTreeMap::from([
            (
                "FAKE_CODEX_RECORD_DIR".to_string(),
                record.to_string_lossy().into_owned(),
            ),
            (
                "FAKE_CODEX_EVENTS".to_string(),
                events.to_string_lossy().into_owned(),
            ),
        ]);
        for (key, value) in extra {
            env.insert(key.to_string(), value.to_string());
        }
        let mut options = CodexOptions::new()
            .with_codex_path_override(fake_codex())
            .with_env(env);
        if let Some(key) = explicit_key {
            options = options.with_api_key(key);
        }
        let tool: FunctionTool<()> =
            codex_tool(CodexToolOptions::new().with_codex_options(options)).unwrap();
        let arguments = json!({"inputs": [{"type": "text", "text": "hi", "path": ""}]}).to_string();
        let ctx = ToolContext::direct(RunContext::new(()), "call", &tool.name, &arguments);
        tool.invoke(ctx, arguments.clone()).await.expect(&case);

        let child: BTreeMap<String, String> = std::fs::read_to_string(record.join("env-1.txt"))
            .unwrap()
            .lines()
            .filter_map(|line| line.split_once('='))
            // The fake records an unset variable as empty.
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let given = |name: &str| extra.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
        assert_eq!(
            child.get("CODEX_API_KEY").map(String::as_str),
            expected_key,
            "{case}"
        );
        assert_eq!(
            child.get("OPENAI_API_KEY").map(String::as_str),
            given("OPENAI_API_KEY"),
            "{case}"
        );
    }
}
