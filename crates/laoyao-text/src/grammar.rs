//! Model-aware XGrammar `StructuralTag` compiler for `response_format` and `tool_choice`.
//! Keeps model-specific channel/tool control markers inside `laoyao-text` so `laoyaoInfer`
//! stays model-agnostic, while preserving `<` in free text via `any_text.excludes` and
//! forwarding nested JSON Schemas natively to XGrammar.

use serde_json::{json, Map, Value};

use crate::parser::kimi_k3::{
    ARGUMENT_CLOSE, CALL_CLOSE, MESSAGE_CLOSE, RESPONSE_CLOSE, RESPONSE_OPEN, THINK_CLOSE,
    TOOLS_CLOSE, TOOLS_OPEN,
};
use crate::parser::ParserKind;
use crate::template::{TemplateResponseFormat, TemplateToolChoice};

const THINK_TAG_OPEN: &str = "<think>";
const THINK_TAG_CLOSE: &str = "</think>";
const INT_REGEX: &str = "-?(0|[1-9][0-9]*)";
const NUM_REGEX: &str = "-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?";

fn escape_xtml_attr(raw: &str) -> String {
    raw.replace('&', "&amp;").replace('"', "&quot;")
}

fn const_str(value: impl Into<String>) -> Value {
    json!({ "type": "const_string", "value": value.into() })
}

fn any_text(excludes: &[&str]) -> Value {
    json!({ "type": "any_text", "excludes": excludes })
}

/// Normalize a JSON Schema so XGrammar's `JSONSchemaFormat` (which defaults to `strict_mode=true`)
/// honors standard JSON Schema semantics: object schemas that omit `additionalProperties` /
/// `unevaluatedProperties` explicitly receive `"additionalProperties": true` (preventing
/// compile errors on valid schemas like `{"type": "object", "minProperties": 1}`), while
/// preserving explicit `"additionalProperties": false` untouched.
fn normalize_schema_for_xgrammar(schema: Value) -> Value {
    match schema {
        Value::Object(mut map) => {
            let is_object_schema = match map.get("type") {
                Some(Value::String(s)) => s == "object",
                Some(Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some("object")),
                _ => false,
            } || map.contains_key("properties")
                || map.contains_key("minProperties")
                || map.contains_key("maxProperties")
                || map.contains_key("required")
                || map.contains_key("patternProperties");

            if is_object_schema
                && !map.contains_key("additionalProperties")
                && !map.contains_key("unevaluatedProperties")
            {
                map.insert("additionalProperties".into(), Value::Bool(true));
            }

            if map.contains_key("prefixItems")
                && !map.contains_key("items")
                && !map.contains_key("additionalItems")
            {
                map.insert("items".into(), Value::Bool(true));
            }

            for sub_map_key in ["properties", "patternProperties", "$defs", "definitions"] {
                if let Some(Value::Object(sub)) = map.get_mut(sub_map_key) {
                    for (_, v) in sub.iter_mut() {
                        *v = normalize_schema_for_xgrammar(std::mem::take(v));
                    }
                }
            }
            for sub_schema_key in [
                "items",
                "additionalProperties",
                "additionalItems",
                "not",
                "if",
                "then",
                "else",
            ] {
                if let Some(v) = map.get_mut(sub_schema_key) {
                    if v.is_object() {
                        *v = normalize_schema_for_xgrammar(std::mem::take(v));
                    }
                }
            }
            for sub_arr_key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
                if let Some(Value::Array(arr)) = map.get_mut(sub_arr_key) {
                    for item in arr.iter_mut() {
                        *item = normalize_schema_for_xgrammar(std::mem::take(item));
                    }
                }
            }
            Value::Object(map)
        }
        other => other,
    }
}

fn json_schema_fmt(schema: Value, excludes: &[&str]) -> Value {
    let mut obj = Map::new();
    obj.insert("type".into(), json!("json_schema"));
    obj.insert("json_schema".into(), normalize_schema_for_xgrammar(schema));
    obj.insert("any_order".into(), Value::Bool(true));
    if !excludes.is_empty() {
        obj.insert("excludes".into(), json!(excludes));
    }
    Value::Object(obj)
}

fn regex_fmt(pattern: &str) -> Value {
    json!({ "type": "regex", "pattern": pattern })
}

fn sequence_fmt(elements: Vec<Value>) -> Value {
    json!({ "type": "sequence", "elements": elements })
}

fn or_fmt(mut elements: Vec<Value>) -> Value {
    if elements.len() == 1 {
        return elements.pop().unwrap();
    }
    json!({ "type": "or", "elements": elements })
}

fn optional_fmt(inner: Value) -> Value {
    or_fmt(vec![const_str(""), inner])
}

fn tag_fmt(begin: impl Into<String>, content: Value, end: impl Into<String>) -> Value {
    json!({
        "type": "tag",
        "begin": begin.into(),
        "content": content,
        "end": end.into(),
    })
}

fn tags_with_sep(tags: Vec<Value>, separator: &str, at_least_one: bool) -> Value {
    json!({
        "type": "tags_with_separator",
        "tags": tags,
        "separator": separator,
        "at_least_one": at_least_one,
        "stop_after_first": false,
    })
}

fn wrap_structural_tag(format: Value) -> String {
    serde_json::to_string(&json!({
        "type": "structural_tag",
        "format": format,
    }))
    .expect("structural_tag JSON serialization is infallible")
}

/// Attach top-level `$defs` / `definitions` from tool `parameters` onto nested `object`/`array`
/// schemas so XGrammar resolves internal `$ref` targets without crashing.
fn attach_root_defs(schema: &Value, root_params: Option<&Value>) -> Value {
    let Some(mut obj) = schema.as_object().cloned() else {
        return schema.clone();
    };
    if let Some(root) = root_params.and_then(Value::as_object) {
        for defs_key in ["$defs", "definitions"] {
            if let Some(Value::Object(root_defs)) = root.get(defs_key) {
                match obj.get_mut(defs_key) {
                    Some(Value::Object(existing)) => {
                        for (k, v) in root_defs {
                            existing.entry(k.clone()).or_insert_with(|| v.clone());
                        }
                    }
                    _ => {
                        obj.insert(defs_key.into(), Value::Object(root_defs.clone()));
                    }
                }
            }
        }
    }
    Value::Object(obj)
}

/// Resolve local JSON Pointer `$ref` (`#/$defs/...` or `#/definitions/...`) within `root_params`.
fn resolve_local_ref<'a>(schema: &'a Value, root_params: Option<&'a Value>) -> &'a Value {
    let mut cur = schema;
    for _ in 0..8 {
        let Some(ref_str) = cur.get("$ref").and_then(Value::as_str) else {
            break;
        };
        let Some(pointer) = ref_str.strip_prefix('#') else {
            break;
        };
        let Some(target) = root_params.and_then(|root| root.pointer(pointer)) else {
            break;
        };
        cur = target;
    }
    cur
}

fn xtml_arg_tag(escaped_key: &str, xtml_ty: &str, val_fmt: Value) -> Value {
    tag_fmt(
        format!("<|open|>argument key=\"{escaped_key}\" type=\"{xtml_ty}\"<|sep|>"),
        val_fmt,
        ARGUMENT_CLOSE,
    )
}

fn single_type_arg_format(
    ty: &str,
    prop_schema: &Value,
    root_params: Option<&Value>,
) -> (&'static str, Value) {
    match ty {
        "integer" => ("number", regex_fmt(INT_REGEX)),
        "number" => ("number", regex_fmt(NUM_REGEX)),
        "boolean" => ("boolean", or_fmt(vec![const_str("true"), const_str("false")])),
        "null" => ("null", const_str("null")),
        "object" => (
            "object",
            json_schema_fmt(attach_root_defs(prop_schema, root_params), &[ARGUMENT_CLOSE]),
        ),
        "array" => (
            "array",
            json_schema_fmt(attach_root_defs(prop_schema, root_params), &[ARGUMENT_CLOSE]),
        ),
        _ => {
            if let Some(variants) = prop_schema.get("enum").and_then(Value::as_array) {
                let choices: Vec<Value> = variants
                    .iter()
                    .filter_map(Value::as_str)
                    .map(const_str)
                    .collect();
                if !choices.is_empty() {
                    return ("string", or_fmt(choices));
                }
            }
            if let Some(c) = prop_schema.get("const").and_then(Value::as_str) {
                return ("string", const_str(c));
            }
            // Allow arbitrary `<` (HTML, generics, math) while forbidding XTML close markers.
            ("string", any_text(&["<|close|>"]))
        }
    }
}

fn value_literal_arg_tag(escaped_key: &str, v: &Value) -> Value {
    match v {
        Value::String(s) => xtml_arg_tag(escaped_key, "string", const_str(s.as_str())),
        Value::Number(n) => xtml_arg_tag(escaped_key, "number", const_str(n.to_string())),
        Value::Bool(b) => xtml_arg_tag(escaped_key, "boolean", const_str(b.to_string())),
        Value::Null => xtml_arg_tag(escaped_key, "null", const_str("null")),
        Value::Object(_) => xtml_arg_tag(escaped_key, "object", const_str(v.to_string())),
        Value::Array(_) => xtml_arg_tag(escaped_key, "array", const_str(v.to_string())),
    }
}

/// Compile one tool property schema into one or more XTML `<|open|>argument ...` tag
/// alternatives (handling `$ref`, `anyOf`/`oneOf`, multi-type arrays, typed literals, and
/// untyped schemas without silently coercing non-string values to `"string"`).
fn build_arg_tag_alternatives(
    escaped_key: &str,
    prop_schema: &Value,
    root_params: Option<&Value>,
    depth: usize,
) -> Vec<Value> {
    if depth > 6 {
        return vec![xtml_arg_tag(escaped_key, "string", any_text(&["<|close|>"]))];
    }
    let resolved = resolve_local_ref(prop_schema, root_params);

    // Combinators: `anyOf` / `oneOf` (e.g. Pydantic `Optional[T]` or union arguments).
    for union_key in ["anyOf", "oneOf"] {
        if let Some(branches) = resolved.get(union_key).and_then(Value::as_array) {
            let mut alts = Vec::new();
            for b in branches {
                alts.extend(build_arg_tag_alternatives(
                    escaped_key,
                    b,
                    root_params,
                    depth + 1,
                ));
            }
            if !alts.is_empty() {
                return alts;
            }
        }
    }

    // Multi-type array: e.g. `"type": ["integer", "null"]`.
    if let Some(types) = resolved.get("type").and_then(Value::as_array) {
        let mut alts = Vec::new();
        for t in types.iter().filter_map(Value::as_str) {
            let mut narrowed = resolved.clone();
            if let Some(obj) = narrowed.as_object_mut() {
                obj.insert("type".into(), Value::String(t.to_string()));
            }
            let (xtml_ty, val_fmt) = single_type_arg_format(t, &narrowed, root_params);
            alts.push(xtml_arg_tag(escaped_key, xtml_ty, val_fmt));
        }
        if !alts.is_empty() {
            return alts;
        }
    }

    // Explicit single type string.
    if let Some(ty) = resolved.get("type").and_then(Value::as_str) {
        let (xtml_ty, val_fmt) = single_type_arg_format(ty, resolved, root_params);
        return vec![xtml_arg_tag(escaped_key, xtml_ty, val_fmt)];
    }

    // Explicit `const` or `enum` without `type`.
    if let Some(c) = resolved.get("const") {
        return vec![value_literal_arg_tag(escaped_key, c)];
    }
    if let Some(variants) = resolved.get("enum").and_then(Value::as_array) {
        if !variants.is_empty() {
            return variants
                .iter()
                .map(|v| value_literal_arg_tag(escaped_key, v))
                .collect();
        }
    }

    // Implicit object/array schemas without explicit `"type"`.
    if resolved.get("properties").is_some()
        || resolved.get("additionalProperties").is_some()
        || resolved.get("patternProperties").is_some()
    {
        let (xtml_ty, val_fmt) = single_type_arg_format("object", resolved, root_params);
        return vec![xtml_arg_tag(escaped_key, xtml_ty, val_fmt)];
    }
    if resolved.get("items").is_some() || resolved.get("prefixItems").is_some() {
        let (xtml_ty, val_fmt) = single_type_arg_format("array", resolved, root_params);
        return vec![xtml_arg_tag(escaped_key, xtml_ty, val_fmt)];
    }

    // Truly untyped `{}` schema: permit any JSON/XTML argument type rather than forcing string.
    vec![
        xtml_arg_tag(escaped_key, "string", any_text(&["<|close|>"])),
        xtml_arg_tag(escaped_key, "number", regex_fmt(NUM_REGEX)),
        xtml_arg_tag(
            escaped_key,
            "boolean",
            or_fmt(vec![const_str("true"), const_str("false")]),
        ),
        xtml_arg_tag(escaped_key, "null", const_str("null")),
        xtml_arg_tag(
            escaped_key,
            "object",
            json_schema_fmt(json!({ "type": "object" }), &[ARGUMENT_CLOSE]),
        ),
        xtml_arg_tag(
            escaped_key,
            "array",
            json_schema_fmt(json!({ "type": "array" }), &[ARGUMENT_CLOSE]),
        ),
    ]
}

fn build_kimi_call_tag(name: &str, params: Option<&Value>) -> Value {
    let escaped_name = escape_xtml_attr(name);
    let props = params
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object);
    let required: Vec<&str> = params
        .and_then(|p| p.get("required"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let args_fmt = match props {
        Some(map) if !map.is_empty() => {
            let mut elems = Vec::with_capacity(map.len());
            for (key, prop_schema) in map {
                let escaped_key = escape_xtml_attr(key);
                let alts = build_arg_tag_alternatives(&escaped_key, prop_schema, params, 0);
                let arg_tag = or_fmt(alts);
                if required.contains(&key.as_str()) {
                    elems.push(arg_tag);
                } else {
                    elems.push(optional_fmt(arg_tag));
                }
            }
            sequence_fmt(elems)
        }
        _ => {
            let generic_arg = tag_fmt(
                "<|open|>argument key=\"",
                sequence_fmt(vec![
                    regex_fmt("[^\"<>]+"),
                    const_str("\" type=\""),
                    or_fmt(vec![
                        const_str("string"),
                        const_str("number"),
                        const_str("boolean"),
                        const_str("null"),
                        const_str("object"),
                        const_str("array"),
                    ]),
                    const_str("\"<|sep|>"),
                    any_text(&["<|close|>"]),
                ]),
                ARGUMENT_CLOSE,
            );
            tags_with_sep(vec![generic_arg], "", false)
        }
    };

    tag_fmt(
        format!("<|open|>call tool=\"{escaped_name}\" index=\""),
        sequence_fmt(vec![regex_fmt("[0-9]+"), const_str("\"<|sep|>"), args_fmt]),
        CALL_CLOSE,
    )
}

fn build_all_kimi_call_tags(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let n = f.get("name").and_then(Value::as_str)?;
            Some(build_kimi_call_tag(n, f.get("parameters")))
        })
        .collect()
}

fn compile_kimi_response_format(
    schema: Value,
    tools: &[Value],
    thinking: bool,
    forbid_tools: bool,
) -> String {
    let call_tags = if forbid_tools {
        Vec::new()
    } else {
        build_all_kimi_call_tags(tools)
    };
    let allow_auto_tools = !forbid_tools && !call_tags.is_empty();
    let json_body = json_schema_fmt(schema, &[RESPONSE_CLOSE]);

    let root = if allow_auto_tools {
        let tools_tag = tag_fmt(
            TOOLS_OPEN,
            tags_with_sep(call_tags, "", true),
            TOOLS_CLOSE,
        );
        if thinking {
            let json_branch = tag_fmt(RESPONSE_OPEN, json_body, RESPONSE_CLOSE);
            let opt_response = optional_fmt(tag_fmt(
                RESPONSE_OPEN,
                any_text(&[RESPONSE_CLOSE]),
                RESPONSE_CLOSE,
            ));
            let tool_branch = sequence_fmt(vec![opt_response, tools_tag]);
            sequence_fmt(vec![
                any_text(&[THINK_CLOSE]),
                const_str(THINK_CLOSE),
                or_fmt(vec![json_branch, tool_branch]),
                const_str(MESSAGE_CLOSE),
            ])
        } else {
            let json_branch = sequence_fmt(vec![json_body, const_str(RESPONSE_CLOSE)]);
            let tool_branch = sequence_fmt(vec![
                any_text(&[RESPONSE_CLOSE]),
                const_str(RESPONSE_CLOSE),
                tools_tag,
            ]);
            sequence_fmt(vec![
                or_fmt(vec![json_branch, tool_branch]),
                const_str(MESSAGE_CLOSE),
            ])
        }
    } else {
        let close_msg = format!("{RESPONSE_CLOSE}{MESSAGE_CLOSE}");
        if thinking {
            let think_excludes: &[&str] = if forbid_tools {
                &[THINK_CLOSE, TOOLS_OPEN]
            } else {
                &[THINK_CLOSE]
            };
            sequence_fmt(vec![
                any_text(think_excludes),
                const_str(format!("{THINK_CLOSE}{RESPONSE_OPEN}")),
                json_body,
                const_str(close_msg),
            ])
        } else {
            sequence_fmt(vec![json_body, const_str(close_msg)])
        }
    };
    wrap_structural_tag(root)
}

fn compile_kimi_tool_choice(
    tools: &[Value],
    choice: &TemplateToolChoice,
    thinking: bool,
) -> Option<String> {
    match choice {
        TemplateToolChoice::Auto => None,
        TemplateToolChoice::None => {
            let close_msg = format!("{RESPONSE_CLOSE}{MESSAGE_CLOSE}");
            let root = if thinking {
                sequence_fmt(vec![
                    any_text(&[THINK_CLOSE, TOOLS_OPEN]),
                    const_str(format!("{THINK_CLOSE}{RESPONSE_OPEN}")),
                    any_text(&[RESPONSE_CLOSE, TOOLS_OPEN]),
                    const_str(close_msg),
                ])
            } else {
                sequence_fmt(vec![
                    any_text(&[RESPONSE_CLOSE, TOOLS_OPEN]),
                    const_str(close_msg),
                ])
            };
            Some(wrap_structural_tag(root))
        }
        TemplateToolChoice::Function(target) => {
            let found = tools.iter().find_map(|t| {
                let f = t.get("function").unwrap_or(t);
                let n = f.get("name").and_then(Value::as_str)?;
                (n == target).then(|| (n.to_string(), f.get("parameters")))
            });
            let (name, params) = found.unwrap_or_else(|| (target.clone(), None));
            let call_tags = vec![build_kimi_call_tag(&name, params)];
            Some(wrap_kimi_mandatory_tools(call_tags, thinking))
        }
        TemplateToolChoice::Required => {
            let call_tags = build_all_kimi_call_tags(tools);
            if call_tags.is_empty() {
                return None;
            }
            Some(wrap_kimi_mandatory_tools(call_tags, thinking))
        }
    }
}

fn wrap_kimi_mandatory_tools(call_tags: Vec<Value>, thinking: bool) -> String {
    let tools_tag = tag_fmt(
        TOOLS_OPEN,
        tags_with_sep(call_tags, "", true),
        TOOLS_CLOSE,
    );
    let root = if thinking {
        let opt_response = optional_fmt(tag_fmt(
            RESPONSE_OPEN,
            any_text(&[RESPONSE_CLOSE]),
            RESPONSE_CLOSE,
        ));
        sequence_fmt(vec![
            any_text(&[THINK_CLOSE]),
            const_str(THINK_CLOSE),
            opt_response,
            tools_tag,
            const_str(MESSAGE_CLOSE),
        ])
    } else {
        sequence_fmt(vec![
            any_text(&[RESPONSE_CLOSE]),
            const_str(RESPONSE_CLOSE),
            tools_tag,
            const_str(MESSAGE_CLOSE),
        ])
    };
    wrap_structural_tag(root)
}

fn compile_think_tag_response_format(schema: Value) -> String {
    let root = sequence_fmt(vec![
        optional_fmt(const_str(THINK_TAG_OPEN)),
        any_text(&[THINK_TAG_CLOSE]),
        const_str(THINK_TAG_CLOSE),
        regex_fmt("\\s*"),
        json_schema_fmt(schema, &[]),
    ]);
    wrap_structural_tag(root)
}

/// Compile a model-aware XGrammar `StructuralTag` JSON string for structured outputs and/or
/// tool-choice constraints. Returns `None` when no model-specific wrapper is needed (e.g.
/// unconstrained generation or non-XTML models where bare `ResponseFormat` suffices).
pub fn compile_structural_tag(
    parser_kind: ParserKind,
    tools: &[Value],
    tool_choice: Option<&TemplateToolChoice>,
    response_format: Option<&TemplateResponseFormat>,
    thinking: bool,
) -> Option<String> {
    match parser_kind {
        ParserKind::KimiK3 => {
            let forbid_tools = matches!(tool_choice, Some(TemplateToolChoice::None));
            match response_format {
                Some(TemplateResponseFormat::JsonObject) => {
                    return Some(compile_kimi_response_format(
                        json!({ "type": "object" }),
                        tools,
                        thinking,
                        forbid_tools,
                    ));
                }
                Some(TemplateResponseFormat::JsonSchema(schema)) => {
                    return Some(compile_kimi_response_format(
                        schema.clone(),
                        tools,
                        thinking,
                        forbid_tools,
                    ));
                }
                Some(TemplateResponseFormat::Text) | None => {}
            }
            tool_choice.and_then(|tc| compile_kimi_tool_choice(tools, tc, thinking))
        }
        ParserKind::ThinkTag if thinking => match response_format {
            Some(TemplateResponseFormat::JsonObject) => {
                Some(compile_think_tag_response_format(json!({ "type": "object" })))
            }
            Some(TemplateResponseFormat::JsonSchema(schema)) => {
                Some(compile_think_tag_response_format(schema.clone()))
            }
            Some(TemplateResponseFormat::Text) | None => None,
        },
        _ => None,
    }
}
