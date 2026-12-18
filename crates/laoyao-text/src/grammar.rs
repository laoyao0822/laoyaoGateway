//! Model-aware XGrammar `StructuralTag` compiler for `response_format` and `tool_choice`.
//! Keeps model-specific channel/tool control markers inside `laoyao-text` so `laoyaoInfer`
//! stays model-agnostic, while preserving `<` in free text via `any_text.excludes` and
//! forwarding nested JSON Schemas natively to XGrammar.

use serde_json::{json, Value};

use crate::parser::kimi_k3::{
    ARGUMENT_CLOSE, CALL_CLOSE, MESSAGE_CLOSE, RESPONSE_CLOSE, RESPONSE_OPEN, THINK_CLOSE,
    TOOLS_CLOSE, TOOLS_OPEN,
};
use crate::parser::ParserKind;
use crate::template::{TemplateResponseFormat, TemplateToolChoice};

fn escape_xtml_attr(raw: &str) -> String {
    raw.replace('&', "&amp;").replace('"', "&quot;")
}

fn const_str(value: impl Into<String>) -> Value {
    json!({ "type": "const_string", "value": value.into() })
}

fn any_text(excludes: &[&str]) -> Value {
    json!({ "type": "any_text", "excludes": excludes })
}

fn json_schema_fmt(schema: Value) -> Value {
    json!({ "type": "json_schema", "json_schema": schema })
}

fn regex_fmt(pattern: &str) -> Value {
    json!({ "type": "regex", "pattern": pattern })
}

fn sequence_fmt(elements: Vec<Value>) -> Value {
    json!({ "type": "sequence", "elements": elements })
}

fn or_fmt(elements: Vec<Value>) -> Value {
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

fn arg_value_format(prop_schema: &Value) -> (&'static str, Value) {
    match prop_schema.get("type").and_then(Value::as_str) {
        Some("integer") => ("number", regex_fmt("-?(0|[1-9][0-9]*)")),
        Some("number") => (
            "number",
            regex_fmt("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?"),
        ),
        Some("boolean") => ("boolean", or_fmt(vec![const_str("true"), const_str("false")])),
        Some("null") => ("null", const_str("null")),
        Some("object") => ("object", json_schema_fmt(prop_schema.clone())),
        Some("array") => ("array", json_schema_fmt(prop_schema.clone())),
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
            // Allow arbitrary `<` (HTML, generics, math) while forbidding XTML close markers.
            ("string", any_text(&["<|close|>"]))
        }
    }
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
                let (xtml_ty, val_fmt) = arg_value_format(prop_schema);
                let escaped_key = escape_xtml_attr(key);
                let arg_tag = tag_fmt(
                    format!("<|open|>argument key=\"{escaped_key}\" type=\"{xtml_ty}\"<|sep|>"),
                    val_fmt,
                    ARGUMENT_CLOSE,
                );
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

fn compile_kimi_response_format(
    schema: Value,
    thinking: bool,
    forbid_tools: bool,
) -> String {
    let close_msg = format!("{RESPONSE_CLOSE}{MESSAGE_CLOSE}");
    let root = if thinking {
        let think_excludes: &[&str] = if forbid_tools {
            &[THINK_CLOSE, TOOLS_OPEN]
        } else {
            &[THINK_CLOSE]
        };
        sequence_fmt(vec![
            any_text(think_excludes),
            const_str(format!("{THINK_CLOSE}{RESPONSE_OPEN}")),
            json_schema_fmt(schema),
            const_str(close_msg),
        ])
    } else {
        sequence_fmt(vec![json_schema_fmt(schema), const_str(close_msg)])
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
            let call_tags: Vec<Value> = tools
                .iter()
                .filter_map(|t| {
                    let f = t.get("function").unwrap_or(t);
                    let n = f.get("name").and_then(Value::as_str)?;
                    Some(build_kimi_call_tag(n, f.get("parameters")))
                })
                .collect();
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
    if parser_kind != ParserKind::KimiK3 {
        return None;
    }

    let forbid_tools = matches!(tool_choice, Some(TemplateToolChoice::None));
    match response_format {
        Some(TemplateResponseFormat::JsonObject) => {
            return Some(compile_kimi_response_format(
                json!({ "type": "object" }),
                thinking,
                forbid_tools,
            ));
        }
        Some(TemplateResponseFormat::JsonSchema(schema)) => {
            return Some(compile_kimi_response_format(
                schema.clone(),
                thinking,
                forbid_tools,
            ));
        }
        Some(TemplateResponseFormat::Text) | None => {}
    }

    tool_choice.and_then(|tc| compile_kimi_tool_choice(tools, tc, thinking))
}
