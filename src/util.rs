//! Small internal helpers.

use std::future::Future;
use std::pin::Pin;

/// A boxed, sendable future.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Transform a string into a valid function-style name (`transfer_to_Billing Agent` ->
/// `transfer_to_billing_agent`). Port of `_transforms.transform_string_function_style`.
///
/// Non-alphanumeric characters become `_` and the result is lowercased, so the name matches
/// the Python SDK byte for byte on the wire.
pub fn transform_string_function_style(name: &str) -> String {
    transform_string_function_style_with(name, true)
}

/// [`transform_string_function_style`] with control over the whitespace warning.
///
/// With `warn_on_whitespace` set to `false`, a name that only differs by whitespace
/// substitution is transformed silently.
pub fn transform_string_function_style_with(name: &str, warn_on_whitespace: bool) -> String {
    let whitespace_normalized: String = name
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    let transformed: String = whitespace_normalized
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let final_name = transformed.to_lowercase();
    if transformed != name && (warn_on_whitespace || transformed != whitespace_normalized) {
        log::warn!(target: crate::logger::LOG_TARGET,
            "Tool name {name:?} contains invalid characters for function calling and has been \
             transformed to {final_name:?}. Please use only letters, digits, and underscores to \
             avoid potential naming conflicts."
        );
    }
    final_name
}

/// Install the aws-lc-rs rustls crypto provider as the process default, unless one is already
/// installed. rustls panics when both `ring` and `aws-lc-rs` are compiled in and no default is
/// set, which happens as soon as any other dependency enables `ring`.
pub fn ensure_crypto_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    });
}

/// A `reqwest` client built after [`ensure_crypto_provider`].
pub fn http_client() -> reqwest::Client {
    ensure_crypto_provider();
    reqwest::Client::new()
}

/// Current UTC time in RFC 3339 format with microseconds.
pub fn time_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true)
}

/// Generate a 32 hex character identifier.
pub fn gen_hex32() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

/// Generate a 24 hex character identifier.
pub fn gen_hex24() -> String {
    gen_hex32()[..24].to_string()
}

/// Escape, in rendered JSON, the characters that are invisible or reorder text: DEL and the C1
/// controls, the Arabic letter mark, the left-to-right and right-to-left marks, the line and
/// paragraph separators, and the bidirectional embedding, override and isolate controls. Other
/// Unicode stays readable. Port of Python's `json_dumps`, which escapes the same set.
///
/// Every such character in JSON text sits inside a string, where `\uXXXX` means the same
/// character, so the value parses back unchanged.
pub(crate) fn escape_invisible_json(rendered: String) -> String {
    fn escaped(c: char) -> bool {
        matches!(
            c,
            '\u{7f}'..='\u{9f}'
                | '\u{61c}'
                | '\u{200e}'..='\u{200f}'
                | '\u{2028}'..='\u{202e}'
                | '\u{2066}'..='\u{2069}'
        )
    }
    if !rendered.chars().any(escaped) {
        return rendered;
    }
    let mut out = String::with_capacity(rendered.len() + 8);
    for c in rendered.chars() {
        if escaped(c) {
            out.push_str(&format!("\\u{:04x}", c as u32));
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python's `test_json_dumps_preserves_selected_escapes` and
    /// `test_json_dumps_keeps_ordinary_unicode_and_literal_escapes`: the selected characters are
    /// escaped as `json.dumps` escapes them, everything else stays as written, and the result
    /// parses back to the same value.
    #[test]
    fn invisible_characters_are_escaped_and_other_unicode_is_kept() {
        let selected: String = ('\u{7f}'..='\u{9f}')
            .chain(['\u{61c}', '\u{200e}', '\u{200f}'])
            .chain('\u{2028}'..='\u{202e}')
            .chain('\u{2066}'..='\u{2069}')
            .collect();
        let value = serde_json::json!({ "text": selected });
        let rendered = escape_invisible_json(value.to_string());
        assert!(rendered.is_ascii(), "{rendered}");
        assert!(rendered.contains(r"\u007f\u0080"), "{rendered}");
        assert!(rendered.contains(r"\u061c\u200e\u200f\u2028"), "{rendered}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&rendered).unwrap(),
            value
        );

        let ordinary = "Москва 東京 😀 می\u{200c}روم 👩\u{200d}💻~\u{a0}\u{61b}\u{61d}\u{200b}\u{2010}\u{2027}\u{202f}\u{2065}\u{206a}\u{d7ff}\u{e000}";
        let value = serde_json::json!({ "text": ordinary });
        assert_eq!(escape_invisible_json(value.to_string()), value.to_string());
    }

    #[test]
    fn transforms_names() {
        assert_eq!(
            transform_string_function_style("transfer_to_Billing Agent"),
            "transfer_to_billing_agent"
        );
        assert_eq!(transform_string_function_style("a-b.c"), "a_b_c");
        assert_eq!(transform_string_function_style("A\tB"), "a_b");
    }
}
