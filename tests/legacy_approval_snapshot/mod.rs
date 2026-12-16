//! Rewrite a current snapshot's approval defaults into the form older schemas used.

use serde_json::Value;

/// Store every approval default in `snapshot` (also in nested runs) as the boolean `approved` or
/// `rejected` field that held it through schema 1.25, so the snapshot can be relabelled with an
/// older schema version. Mirrors the Python SDK's `encode_legacy_approval_default`.
pub fn encode_legacy_approval_defaults(snapshot: &mut Value) {
    match snapshot {
        Value::Object(fields) => {
            if let Some(Value::Bool(default)) = fields.get("default_decision").cloned() {
                fields.remove("default_decision");
                let field = if default { "approved" } else { "rejected" };
                fields.insert(field.into(), Value::Bool(true));
            }
            fields
                .values_mut()
                .for_each(encode_legacy_approval_defaults);
        }
        Value::Array(items) => items.iter_mut().for_each(encode_legacy_approval_defaults),
        _ => {}
    }
}
