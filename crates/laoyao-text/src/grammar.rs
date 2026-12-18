//! Model-aware EBNF/GBNF grammar compiler for hard engine-level `tool_choice` constraints.
//! Keeps model-specific tool-call control markers inside `laoyao-text` so `laoyaoInfer`
//! only needs a single model-agnostic constrained-decoding grammar engine.

use std::fmt::Write;

use serde_json::Value;

use crate::parser::ParserKind;
use crate::template::TemplateToolChoice;

fn escape_ebnf_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn escape_xtml_attr(raw: &str) -> String {
    raw.replace('&', "&amp;").replace('"', "&quot;")
}

fn schema_xtml_type(prop_schema: &Value) -> (&'static str, &'static str) {
    match prop_schema.get("type").and_then(Value::as_str) {
        Some("integer") => ("number", "json_int"),
        Some("number") => ("number", "json_number"),
        Some("boolean") => ("boolean", "json_bool"),
        Some("null") => ("null", "\"null\""),
        Some("object") => ("object", "json_object"),
        Some("array") => ("array", "json_array"),
        _ => ("string", "free_text"),
    }
}

fn build_tool_call_rule(idx: usize, name: &str, params: Option<&Value>, out: &mut String) {
    let escaped_name = escape_ebnf_str(&escape_xtml_attr(name));
    let props = params
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object);
    let required: Vec<&str> = params
        .and_then(|p| p.get("required"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let _ = write!(
        out,
        "call_{idx} ::= \"<|open|>call tool=\\\"{escaped_name}\\\" index=\\\"\" [0-9]+ \"\\\"<|sep|>\""
    );

    match props {
        Some(map) if !map.is_empty() => {
            for (key, prop_schema) in map {
                let (xtml_ty, val_rule) = schema_xtml_type(prop_schema);
                let escaped_key = escape_ebnf_str(&escape_xtml_attr(key));
                let arg_expr = format!(
                    "\"<|open|>argument key=\\\"{escaped_key}\\\" type=\\\"{xtml_ty}\\\"<|sep|>\" {val_rule} \"<|close|>argument<|sep|>\""
                );
                if required.contains(&key.as_str()) {
                    let _ = write!(out, " {arg_expr}");
                } else {
                    let _ = write!(out, " ({arg_expr})?");
                }
            }
        }
        _ => {
            let _ = write!(out, " generic_arg*");
        }
    }
    let _ = writeln!(out, " \"<|close|>call<|sep|>\"");
}

/// Compile a standard EBNF/GBNF grammar enforcing `tool_choice=required` or `tool_choice=function`
/// for the model's native tool-call syntax. Returns `None` when no hard grammar is required.
pub fn compile_tool_choice_grammar(
    parser_kind: ParserKind,
    tools: &[Value],
    tool_choice: Option<&TemplateToolChoice>,
    thinking: bool,
) -> Option<String> {
    if parser_kind != ParserKind::KimiK3 {
        return None;
    }
    let choice = tool_choice?;
    let selected: Vec<(String, Option<&Value>)> = match choice {
        TemplateToolChoice::Auto | TemplateToolChoice::None => return None,
        TemplateToolChoice::Function(target) => {
            let found = tools.iter().find_map(|t| {
                let f = t.get("function").unwrap_or(t);
                let n = f.get("name").and_then(Value::as_str)?;
                (n == target).then(|| (n.to_string(), f.get("parameters")))
            });
            vec![found.unwrap_or_else(|| (target.clone(), None))]
        }
        TemplateToolChoice::Required => {
            let list: Vec<(String, Option<&Value>)> = tools
                .iter()
                .filter_map(|t| {
                    let f = t.get("function").unwrap_or(t);
                    let n = f.get("name").and_then(Value::as_str)?;
                    Some((n.to_string(), f.get("parameters")))
                })
                .collect();
            if list.is_empty() {
                return None;
            }
            list
        }
    };

    let mut out = String::with_capacity(1024);
    if thinking {
        let _ = writeln!(
            out,
            "root ::= free_text \"<|close|>think<|sep|>\" (\"<|open|>response<|sep|>\" free_text \"<|close|>response<|sep|>\")? tools_block \"<|close|>message<|sep|>\""
        );
    } else {
        let _ = writeln!(
            out,
            "root ::= free_text \"<|close|>response<|sep|>\" tools_block \"<|close|>message<|sep|>\""
        );
    }
    let _ = writeln!(
        out,
        "tools_block ::= \"<|open|>tools<|sep|>\" tool_call+ \"<|close|>tools<|sep|>\""
    );
    let alts: Vec<String> = (0..selected.len()).map(|i| format!("call_{i}")).collect();
    let _ = writeln!(out, "tool_call ::= {}", alts.join(" | "));
    for (idx, (name, params)) in selected.iter().enumerate() {
        build_tool_call_rule(idx, name, *params, &mut out);
    }

    // Primitive value rules shared across all XTML tool arguments.
    out.push_str(
        "generic_arg ::= \"<|open|>argument key=\\\"\" attr_val \"\\\" type=\\\"\" arg_type \"\\\"<|sep|>\" free_text \"<|close|>argument<|sep|>\"\n\
         arg_type ::= \"string\" | \"number\" | \"boolean\" | \"null\" | \"object\" | \"array\"\n\
         attr_val ::= [^\"<>]+\n\
         free_text ::= [^<]*\n\
         ws ::= [ \\t\\n\\r]*\n\
         json_bool ::= \"true\" | \"false\"\n\
         json_int ::= \"-\"? (\"0\" | [1-9] [0-9]*)\n\
         json_number ::= json_int (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n\
         json_string ::= \"\\\"\" ([^\"\\\\] | \"\\\\\" .)* \"\\\"\"\n\
         json_value ::= json_string | json_number | json_bool | \"null\" | json_object | json_array\n\
         json_object ::= \"{\" ws (json_string ws \":\" ws json_value (ws \",\" ws json_string ws \":\" ws json_value)*)? ws \"}\"\n\
         json_array ::= \"[\" ws (json_value (ws \",\" ws json_value)*)? ws \"]\"\n",
    );
    Some(out)
}
