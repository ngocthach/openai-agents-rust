//! Default model selection. Mirrors `agents.models.default_models`.

use crate::model_settings::{ModelSettings, Reasoning};

/// Environment variable overriding the default model.
pub const OPENAI_DEFAULT_MODEL_ENV_VARIABLE_NAME: &str = "OPENAI_DEFAULT_MODEL";

/// The SDK default model.
pub const DEFAULT_MODEL: &str = "gpt-5.6-luna";

const CHAT_LATEST: &[&str] = &[
    "gpt-5-chat-latest",
    "gpt-5.1-chat-latest",
    "gpt-5.2-chat-latest",
    "gpt-5.3-chat-latest",
];

/// Strip an optional `-YYYY-MM-DD` snapshot suffix.
fn strip_snapshot(name: &str) -> &str {
    let bytes = name.as_bytes();
    if bytes.len() > 11 {
        let tail = &name[name.len() - 11..];
        let t = tail.as_bytes();
        let is_date = t[0] == b'-'
            && t[1..5].iter().all(u8::is_ascii_digit)
            && t[5] == b'-'
            && t[6..8].iter().all(u8::is_ascii_digit)
            && t[8] == b'-'
            && t[9..11].iter().all(u8::is_ascii_digit);
        if is_date {
            return &name[..name.len() - 11];
        }
    }
    name
}

fn default_reasoning_effort(model: &str) -> Option<&'static str> {
    match model {
        "gpt-6-astra" => return Some("low"),
        "gpt-5.2-codex" => return Some("low"),
        "gpt-5.3-codex" => return Some("none"),
        _ => {}
    }
    match strip_snapshot(model) {
        "gpt-5" => Some("low"),
        "gpt-5.1" | "gpt-5.2" | "gpt-5.4" | "gpt-5.4-mini" | "gpt-5.4-nano" | "gpt-5.5"
        | "gpt-5.6" | "gpt-5.6-sol" | "gpt-5.6-terra" | "gpt-5.6-luna" => Some("none"),
        "gpt-5.2-pro" | "gpt-5.4-pro" => Some("medium"),
        _ => None,
    }
}

/// True if the model is a GPT-5 model that requires reasoning settings.
pub fn gpt_5_reasoning_settings_required(model_name: &str) -> bool {
    if CHAT_LATEST.contains(&model_name) {
        return false;
    }
    model_name.starts_with("gpt-5")
}

/// The default model name (`OPENAI_DEFAULT_MODEL` or `gpt-5.6-luna`).
pub fn get_default_model() -> String {
    std::env::var(OPENAI_DEFAULT_MODEL_ENV_VARIABLE_NAME)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_lowercase())
        .unwrap_or_else(|| DEFAULT_MODEL.to_string())
}

/// True if the default model is a GPT-5 model.
pub fn is_gpt_5_default() -> bool {
    gpt_5_reasoning_settings_required(&get_default_model())
}

/// Whether `name` starts with a GPT model of major version five or newer: `gpt-`, a major
/// version of at least 5 (leading zeros allowed), an optional minor version, then `-` or the
/// end of the name. Port of `_GPT_5_OR_NEWER_MODEL_PATTERN`.
fn is_gpt_5_or_newer(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("gpt-") else {
        return false;
    };
    let rest = rest.trim_start_matches('0');
    let major_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    let major = &rest[..major_len];
    if major.is_empty() || (major.len() == 1 && major < "5") {
        return false;
    }
    let mut rest = &rest[major_len..];
    if let Some(minor) = rest.strip_prefix('.') {
        let minor_len = minor.bytes().take_while(u8::is_ascii_digit).count();
        if minor_len > 0 {
            rest = &minor[minor_len..];
        }
    }
    rest.is_empty() || rest.starts_with('-')
}

/// Default model settings for a model (or the default model when `None`): low verbosity and
/// any known reasoning effort for GPT-5 and newer reasoning models.
pub fn get_default_model_settings(model: Option<&str>) -> ModelSettings {
    let name = model.map(str::to_string).unwrap_or_else(get_default_model);
    if CHAT_LATEST.contains(&name.as_str()) || !is_gpt_5_or_newer(&name) {
        return ModelSettings::default();
    }
    ModelSettings {
        reasoning: default_reasoning_effort(&name).map(Reasoning::effort),
        verbosity: Some("low".into()),
        ..Default::default()
    }
}

/// Model-settings fields the runner may fill in from a model's defaults.
pub const IMPLICIT_SETTING_FIELDS: [&str; 2] = ["reasoning", "verbosity"];

/// Clear the default-filled `reasoning` / `verbosity` of `settings` when asked to and when
/// `implicit_fields` says the runner filled them in. Port of `_omit_model_defaults`.
pub(crate) fn omit_model_defaults(
    mut settings: ModelSettings,
    implicit_fields: &[&str],
    reasoning: bool,
    verbosity: bool,
) -> ModelSettings {
    if reasoning && implicit_fields.contains(&"reasoning") {
        settings.reasoning = None;
    }
    if verbosity && implicit_fields.contains(&"verbosity") {
        settings.verbosity = None;
    }
    settings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt5_defaults() {
        let s = get_default_model_settings(Some("gpt-5.6-luna"));
        assert_eq!(s.reasoning.unwrap().effort.as_deref(), Some("none"));
        assert_eq!(s.verbosity.as_deref(), Some("low"));
        let s = get_default_model_settings(Some("gpt-5-2025-08-07"));
        assert_eq!(s.reasoning.unwrap().effort.as_deref(), Some("low"));
        let s = get_default_model_settings(Some("gpt-5-chat-latest"));
        assert!(s.reasoning.is_none() && s.verbosity.is_none());
        let s = get_default_model_settings(Some("gpt-4.1"));
        assert_eq!(s, ModelSettings::default());
        let s = get_default_model_settings(Some("gpt-5.9-unknown"));
        assert!(s.reasoning.is_none());
        assert_eq!(s.verbosity.as_deref(), Some("low"));
    }

    #[test]
    fn newer_models_get_the_gpt5_defaults() {
        let s = get_default_model_settings(Some("gpt-6-astra"));
        assert_eq!(s.reasoning.unwrap().effort.as_deref(), Some("low"));
        assert_eq!(s.verbosity.as_deref(), Some("low"));
        for name in ["gpt-6-sol", "gpt-6", "gpt-10.2-mini", "gpt-05", "gpt-7.1"] {
            let s = get_default_model_settings(Some(name));
            assert_eq!(s.verbosity.as_deref(), Some("low"), "{name}");
            assert!(s.reasoning.is_none(), "{name}");
        }
        for name in [
            "gpt-4.1", "gpt-4o", "gpt-5x", "gpt-0", "gpt-5.", "o3", "gpt-6o",
        ] {
            assert_eq!(
                get_default_model_settings(Some(name)),
                ModelSettings::default(),
                "{name}"
            );
        }
    }
}
