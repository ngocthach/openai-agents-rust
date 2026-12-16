//! Strict conversion of recursive schemas whose self-reference carries annotations. A `$ref`
//! with sibling keywords is inlined, which would repeat forever for a reference back to an
//! enclosing schema; such a reference is kept as `{annotations, anyOf: [{$ref}]}` instead, which
//! accepts the same values. A kept reference must point at a schema the conversion normalizes
//! in place.

use openai_agents_sdk::strict_schema::{ensure_strict_json_schema, resolve_ref};
use serde_json::{Value, json};

fn strict(schema: Value) -> Value {
    ensure_strict_json_schema(&schema).unwrap()
}

fn strict_error(schema: Value) -> String {
    ensure_strict_json_schema(&schema).unwrap_err().to_string()
}

/// The schema of a recursive struct whose recursive field is documented, as schemars derives
/// it: the doc comment becomes a `description` next to the `$ref`.
#[test]
fn a_documented_recursive_field_keeps_its_reference() {
    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct Step {
        name: String,
        /// The step after this one.
        next: Box<Step>,
        /// An optional detour.
        detour: Option<Box<Step>>,
    }
    let schema = serde_json::to_value(schemars::schema_for!(Step)).unwrap();
    let result = strict(schema);
    assert_eq!(result["type"], "object");
    assert_eq!(
        result["properties"]["next"],
        json!({"description": "The step after this one.", "anyOf": [{"$ref": "#"}]})
    );
    assert_eq!(strict(result.clone()), result);
}

/// Python: `test_annotated_recursive_ref_survives_output_and_function_schemas`, on the schema
/// pydantic generates for it.
#[test]
fn an_annotated_recursive_reference_survives() {
    let schema = json!({
        "$defs": {"Step": {
            "properties": {
                "name": {"title": "Name", "type": "string"},
                "next": {"anyOf": [{"$ref": "#/$defs/Step", "description": "next step"},
                                   {"type": "null"}], "default": null},
            },
            "required": ["name"], "title": "Step", "type": "object",
        }},
        "$ref": "#/$defs/Step",
    });
    let result = strict(schema);
    assert_eq!(result["type"], "object");
    let step = &result["$defs"]["Step"];
    assert_eq!(step["additionalProperties"], false);
    assert_eq!(step["required"], json!(["name", "next"]));
    assert_eq!(
        step["properties"]["next"]["anyOf"],
        json!([
            {"description": "next step", "anyOf": [{"$ref": "#/$defs/Step"}]},
            {"type": "null"},
        ])
    );
    assert_eq!(strict(result.clone()), result);
}

/// Python: `test_mutually_recursive_annotated_refs_keep_independent_definitions`.
#[test]
fn mutually_recursive_references_keep_their_definitions_independent() {
    let result = strict(json!({
        "definitions": {
            "A/B": {"type": "array",
                    "items": {"$ref": "#/definitions/Child", "description": "child"}},
            "Child": {"type": "object",
                      "properties": {"parent": {"$ref": "#/definitions/A~1B", "title": "parent"}}},
        },
        "type": "object",
        "properties": {"root": {"$ref": "#/definitions/A~1B"}},
    }));
    let definitions = &result["definitions"];
    let child = &definitions["A/B"]["items"];
    assert_eq!(child["description"], "child");
    assert_eq!(
        child["properties"]["parent"],
        json!({"title": "parent", "anyOf": [{"$ref": "#/definitions/A~1B"}]})
    );
    // The use-site description stays off the shared definition.
    assert!(definitions["Child"].get("description").is_none());
    assert_eq!(
        definitions["Child"]["properties"]["parent"]["title"],
        "parent"
    );
}

/// Python: `test_recursive_ref_does_not_discard_nested_reference_targets`.
#[test]
fn a_recursive_reference_keeps_the_definitions_beside_it() {
    let result = strict(json!({
        "$defs": {"Node": {
            "type": "object",
            "properties": {
                "child": {"$ref": "#/$defs/Node", "$defs": {"Name": {"type": "string"}}},
                "name": {"$ref": "#/$defs/Node/properties/child/$defs/Name"},
            },
        }},
        "$ref": "#/$defs/Node",
    }));
    let child = &result["$defs"]["Node"]["properties"]["child"];
    assert_eq!(child["anyOf"], json!([{"$ref": "#/$defs/Node"}]));
    assert_eq!(
        resolve_ref(&result, "#/$defs/Node/properties/child/$defs/Name").unwrap(),
        json!({"type": "string"})
    );
}

/// Python: `test_annotated_recursive_ref_to_enclosing_union`.
#[test]
fn an_annotated_reference_to_an_enclosing_union_is_kept() {
    let result = strict(json!({
        "$defs": {"Tree": {"anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"$ref": "#/$defs/Tree", "description": "branch"}},
        ]}},
        "properties": {"tree": {"$ref": "#/$defs/Tree"}},
        "required": ["tree"], "title": "Forest", "type": "object",
    }));
    assert_eq!(
        result["$defs"]["Tree"]["anyOf"][1]["items"],
        json!({"description": "branch", "anyOf": [{"$ref": "#/$defs/Tree"}]})
    );
}

/// Python: `test_recursive_ref_rejects_target_outside_normalized_schema`.
#[test]
fn a_recursive_reference_outside_the_normalized_schema_is_refused() {
    for reference in ["#/components/Node", "#/components/Alias"] {
        let error = strict_error(json!({
            "components": {
                "Alias": {"$ref": "#/components/Node"},
                "Node": {"type": "object", "properties": {"next": {"anyOf": [
                    {"$ref": reference, "description": "next"}, {"type": "null"},
                ]}}},
            },
            "type": "object",
            "properties": {"head": {"$ref": reference, "title": "head"}},
        }));
        assert!(error.contains("cannot verify"), "{reference}: {error}");
    }
}

/// Python: `test_recursive_conversion_rejects_pointer_into_rewritten_union`. Flattening a
/// union can leave the same path naming a different schema.
#[test]
fn a_pointer_into_a_rewritten_union_is_refused() {
    for keyword in ["allOf", "oneOf"] {
        let reference = "#/$defs/Node";
        let error = strict_error(json!({
            "$defs": {"Node": {keyword: [{
                "type": "object",
                "properties": {"next": {"anyOf": [
                    {"$ref": reference, "description": "next"}, {"type": "null"},
                ]}},
                "allOf": [{"description": "first"}, {"description": "second"}],
            }]}},
            "type": "object",
            "properties": {
                "head": {"$ref": reference},
                "child": {"$ref": format!("{reference}/{keyword}/0")},
            },
        }));
        assert!(error.contains("cannot verify"), "{keyword}: {error}");
    }
}

/// Python: `test_annotated_alias_cycle_without_a_concrete_target_is_rejected`.
#[test]
fn an_alias_cycle_without_a_concrete_target_is_refused() {
    let error = strict_error(json!({
        "components": {"A": {"$ref": "#/components/B"}, "B": {"$ref": "#/components/A"}},
        "type": "object",
        "properties": {"item": {"$ref": "#/components/A", "description": "item"}},
    }));
    assert!(error.contains("too deeply nested"), "{error}");
}

/// Python: `test_reference_to_enclosing_path_outside_the_walk_still_inlines`.
#[test]
fn a_reference_into_an_unwalked_keyword_still_inlines() {
    let result = strict(json!({
        "components": {"Root": {
            "type": "string",
            "contentSchema": {"$ref": "#/components/Root"},
        }},
        "type": "object",
        "properties": {"item": {"$ref": "#/components/Root/contentSchema", "description": "item"}},
    }));
    assert_eq!(result["properties"]["item"]["type"], "string");
    assert_eq!(result["properties"]["item"]["description"], "item");
}

/// Python: `test_annotated_recursive_schema_fits_the_copy_depth`: converting the result again
/// gives the same result.
#[test]
fn the_converted_recursive_schema_converts_to_itself() {
    let reference = "#/$defs/Tree";
    let result = strict(json!({
        "$defs": {"Tree": {"type": "array",
                           "items": {"$ref": reference, "description": "branch"}}},
        "type": "object",
        "properties": {"tree": {"$ref": reference}},
    }));
    assert_eq!(strict(result.clone()), result);
}
