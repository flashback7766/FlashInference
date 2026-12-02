use crate::AppState;
use crate::engine::{EngineEvent, GenerateRequest, GenStats};
use anyhow::Result;
use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use flashmoe_core::forward::SampleParams;
use flashmoe_core::tokenizer::{ChatMessage as CoreMessage, ToolCall};
use serde::Deserialize;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ApiMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub seed: Option<u64>,
    #[serde(default)]
    pub tools: Vec<Value>,
    pub reasoning_effort: Option<String>,
    pub reasoning: Option<ReasoningParam>,
    pub chat_template_kwargs: Option<TemplateKwargs>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ReasoningParam {
    Bool(bool),
    Obj {
        enabled: Option<bool>,
        effort: Option<String>,
    },
}

fn effort_enables_thinking(effort: &str) -> bool {
    !matches!(
        effort.trim().to_ascii_lowercase().as_str(),
        "off" | "none" | "disabled" | "false" | "0"
    )
}

#[derive(Debug, Default, Deserialize)]
pub struct TemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct ApiMessage {
    pub role: String,
    pub content: Option<Value>,
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ApiToolCall>,
}

#[derive(Debug, Deserialize)]
pub struct ApiToolCall {
    pub function: ApiFunction,
}

#[derive(Debug, Deserialize)]
pub struct ApiFunction {
    pub name: String,
    pub arguments: Option<Value>,
}

/// Find either Qwen `</think>` or ACED `</|think|>` closing tag.
fn find_think_end(s: &str) -> Option<(usize, usize)> {
    let a = s.find("</|think|>").map(|p| (p, "</|think|>".len()));
    let b = s.find("</think>").map(|p| (p, "</think>".len()));
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn aced_effort_token(request: &ChatRequest, enable_thinking: bool) -> &'static str {
    if !enable_thinking {
        return "<|effort_min|>";
    }
    let effort_str = request
        .reasoning_effort
        .as_deref()
        .or_else(|| match request.reasoning.as_ref() {
            Some(ReasoningParam::Obj { effort, .. }) => effort.as_deref(),
            _ => None,
        });
    match effort_str.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("off" | "none" | "min" | "minimal" | "disabled") | None => "<|effort_min|>",
        Some("low") => "<|effort_low|>",
        Some("medium" | "med") => "<|effort_med|>",
        Some("high") => "<|effort_high|>",
        Some("max" | "xhigh") => "<|effort_max|>",
        Some(_) => "<|effort_med|>",
    }
}

fn encode_aced_chat(
    tokenizer: &flashmoe_core::tokenizer::Tokenizer,
    messages: &[CoreMessage],
    tools: &[Value],
    effort_tok: &str,
) -> Vec<u32> {
    let mut prompt = String::new();
    let tools_block = if tools.is_empty() {
        String::new()
    } else {
        let defs = serde_json::to_string(tools).unwrap_or_default();
        format!("\n\n# Tools\nYou may call one or more functions using <|tool_call|>{{\"name\": ..., \"arguments\": ...}}</|tool_call|>:\n{defs}")
    };

    let has_system = messages.iter().any(|m| m.role == "system");
    if !has_system && !tools_block.is_empty() {
        prompt.push_str("<|im_start|>system\nYou are a helpful assistant.");
        prompt.push_str(&tools_block);
        prompt.push_str("<|im_end|>\n");
    }
    for (idx, msg) in messages.iter().enumerate() {
        let role = msg.role.as_str();
        prompt.push_str("<|im_start|>");
        prompt.push_str(role);
        prompt.push('\n');
        if role == "tool" {
            prompt.push_str("<|tool_response|>");
            prompt.push_str(&msg.content);
            prompt.push_str("</|tool_response|>");
        } else {
            prompt.push_str(&msg.content);
            if idx == 0 && role == "system" && !tools_block.is_empty() {
                prompt.push_str(&tools_block);
            }
            for tc in &msg.tool_calls {
                let mut args_map = serde_json::Map::new();
                for (k, v) in &tc.arguments {
                    args_map.insert(k.clone(), Value::String(v.clone()));
                }
                let call_json = json!({ "name": tc.name, "arguments": Value::Object(args_map) });
                prompt.push_str("<|tool_call|>");
                prompt.push_str(&call_json.to_string());
                prompt.push_str("</|tool_call|>");
            }
        }
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt.push_str(effort_tok);
    prompt.push('\n');
    if effort_tok == "<|effort_min|>" {
        prompt.push_str("<|think|></|think|>\n");
    } else {
        prompt.push_str("<|think|>");
    }
    tokenizer.encode(&prompt)
}

/// Parse ACED `<|tool_call|>{json}</|tool_call|>` or Qwen XML `<tool_call>` blocks into OpenAI tool calls.
fn parse_tool_calls(text: &str) -> (String, Vec<Value>) {
    let mut clean = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<|tool_call|>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<|tool_call|>".len()..];
        let Some(end) = after.find("</|tool_call|>") else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let block = after[..end].trim();
        if let Ok(obj) = serde_json::from_str::<Value>(block) {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                let args = obj.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let args_str = match args {
                    Value::String(s) => s,
                    other => other.to_string(),
                };
                calls.push(json!({
                    "id": format!("call_{}", calls.len()),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args_str
                    }
                }));
            }
        }
        rest = &after[end + "</|tool_call|>".len()..];
    }
    clean.push_str(rest);
    if !calls.is_empty() {
        return (clean.trim().to_string(), calls);
    }

    clean.clear();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let block = &after[..end];
        if let Some(name_start) = block.find("<function=") {
            let name_part = &block[name_start + "<function=".len()..];
            if let Some(name_end) = name_part.find('>') {
                let name = &name_part[..name_end].trim_matches(&['"', '\''][..]);
                let mut args = serde_json::Map::new();
                let mut params = &name_part[name_end + 1..];
                while let Some(p_start) = params.find("<parameter=") {
                    let p = &params[p_start + "<parameter=".len()..];
                    let Some(p_name_end) = p.find('>') else { break; };
                    let key = &p[..p_name_end].trim_matches(&['"', '\''][..]);
                    let after_key = &p[p_name_end + 1..];
                    let Some(p_end) = after_key.find("</parameter>") else { break; };
                    args.insert(key.to_string(), Value::String(after_key[..p_end].trim().to_string()));
                    params = &after_key[p_end + "</parameter>".len()..];
                }
                calls.push(json!({
                    "id": format!("call_{}", calls.len()),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": Value::Object(args).to_string()
                    }
                }));
            }
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

pub async fn completions(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatRequest>,
) -> Response {
    let active_guard = crate::ActiveRequestGuard::acquire(&state);
    let (client, tokenizer) = match crate::ensure_model_loaded(&state, request.model.as_deref()).await {
        Ok(pair) => pair,
        Err((status, msg)) => return error_response(status, &msg),
    };

    let messages = match api_messages(&request.messages) {
        Ok(messages) => messages,
        Err(error) => {
            return error_response(axum::http::StatusCode::BAD_REQUEST, &format!("{error:#}"));
        }
    };
    let tools = request.tools.iter().map(python_json).collect::<Vec<_>>();
    let enable_thinking = request
        .chat_template_kwargs
        .as_ref()
        .and_then(|kwargs| kwargs.enable_thinking)
        .or_else(|| request.reasoning_effort.as_deref().map(effort_enables_thinking))
        .or_else(|| match request.reasoning.as_ref() {
            Some(ReasoningParam::Bool(b)) => Some(*b),
            Some(ReasoningParam::Obj { enabled, effort }) => {
                enabled.or_else(|| effort.as_deref().map(effort_enables_thinking))
            }
            None => None,
        })
        .unwrap_or(true);
    let preserve_thinking = request
        .chat_template_kwargs
        .as_ref()
        .and_then(|kwargs| kwargs.preserve_thinking)
        .unwrap_or(false);

    let aced_effort_tok = if client.is_aced {
        aced_effort_token(&request, enable_thinking)
    } else {
        ""
    };
    let aced_skip_think = client.is_aced && aced_effort_tok == "<|effort_min|>";
    let (prompt, checkpoint_hints) = if client.is_aced {
        (encode_aced_chat(&tokenizer, &messages, &request.tools, aced_effort_tok), Vec::new())
    } else {
        match tokenizer.encode_chat_with_hints(
            &messages,
            &tools,
            enable_thinking,
            preserve_thinking,
            true,
        ) {
            Ok(res) => res,
            Err(error) => {
                return error_response(axum::http::StatusCode::BAD_REQUEST, &format!("{error:#}"));
            }
        }
    };
    let prompt_tokens = prompt.len();
    let max_tokens = request.max_tokens.unwrap_or(512).clamp(1, 8192);
    let params = SampleParams {
        temperature: request.temperature.unwrap_or(0.7).max(0.0),
        top_k: request.top_k.unwrap_or(20),
        top_p: request.top_p.unwrap_or(0.95),
    };
    let seed = request
        .seed
        .unwrap_or_else(|| now_ms() as u64)
        .max(1);
    let model = client.model_id.clone();
    let id = format!("chatcmpl-{}-{}", now_ms(), seed);
    let created = now_s();

    let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
    let generate = GenerateRequest {
        prompt,
        checkpoint_hints,
        max_tokens,
        params,
        seed,
        events: events_tx,
    };
    if let Err(error) = client.generate(generate) {
        return error_response(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            &format!("{error:#}"),
        );
    }

    if request.stream {
        let stream = async_stream::stream! {
            let _active_guard = active_guard;
            let mut completion_tokens = 0usize;
            let mut stats: Option<GenStats> = None;
            let mut full = String::new();
            let mut reasoning_end: Option<(usize, usize)> = if aced_skip_think { Some((0, 0)) } else { None };
            let mut reasoning_sent = 0usize;
            let mut answer_sent = 0usize;
            while let Some(event) = events_rx.recv().await {
                match event {
                    EngineEvent::Token { text, .. } => {
                        if text.is_empty() {
                            continue;
                        }
                        completion_tokens += 1;
                        let prev_len = full.len();
                        full.push_str(&text);
                        if reasoning_end.is_none() {
                            let mut scan_from = prev_len.saturating_sub("</|think|>".len());
                            while scan_from > 0 && !full.is_char_boundary(scan_from) {
                                scan_from -= 1;
                            }
                            if let Some((rel, tag_len)) = find_think_end(&full[scan_from..]) {
                                reasoning_end = Some((scan_from + rel, tag_len));
                            }
                        }
                        let (split, tag_len) = reasoning_end.unwrap_or((full.len(), 0));
                        let reasoning = &full[..split];
                        let answer = if split + tag_len <= full.len() && tag_len > 0 {
                            &full[split + tag_len..]
                        } else { "" };
                        if reasoning.len() > reasoning_sent {
                            let delta = reasoning[reasoning_sent..].to_string();
                            reasoning_sent = reasoning.len();
                            let chunk = json!({
                                "id": &id, "object": "chat.completion.chunk",
                                "created": created, "model": &model,
                                "choices": [{ "index": 0, "delta": { "reasoning_content": delta }, "finish_reason": Value::Null }]
                            });
                            yield Ok::<_, Infallible>(Event::default().data(chunk.to_string()));
                        }
                        if answer.len() > answer_sent {
                            let delta = answer[answer_sent..].to_string();
                            answer_sent = answer.len();
                            let chunk = json!({
                                "id": &id, "object": "chat.completion.chunk",
                                "created": created, "model": &model,
                                "choices": [{ "index": 0, "delta": { "content": delta }, "finish_reason": Value::Null }]
                            });
                            yield Ok::<_, Infallible>(Event::default().data(chunk.to_string()));
                        }
                    }
                    EngineEvent::Done(done) => {
                        stats = Some(done);
                        break;
                    }
                    EngineEvent::Error(error) => {
                        let chunk = json!({ "error": { "message": error } });
                        yield Ok(Event::default().data(chunk.to_string()));
                        break;
                    }
                }
            }
            let done = stats.unwrap_or_else(|| GenStats {
                prompt_tokens,
                completion_tokens,
                finish_reason: "cancelled".into(),
                ..Default::default()
            });
            let (_, calls) = parse_tool_calls(&full);
            let delta = if calls.is_empty() { json!({}) } else { json!({ "tool_calls": calls }) };
            let final_chunk = json!({
                "id": &id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": &model,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": if calls.is_empty() { done.finish_reason.clone() } else { "tool_calls".into() }
                }],
                "usage": {
                    "prompt_tokens": done.prompt_tokens,
                    "completion_tokens": done.completion_tokens,
                    "total_tokens": done.prompt_tokens + done.completion_tokens
                },
                "timings": timings(&done, &params)
            });
            yield Ok(Event::default().data(final_chunk.to_string()));
            yield Ok(Event::default().data("[DONE]"));
        };
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut text = String::new();
        let mut done = None;
        while let Some(event) = events_rx.recv().await {
            match event {
                EngineEvent::Token { text: piece, .. } => text.push_str(&piece),
                EngineEvent::Done(stats) => {
                    done = Some(stats);
                    break;
                }
                EngineEvent::Error(error) => {
                    return error_response(
                        axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                        &error,
                    );
                }
            }
        }
        let done = done.unwrap_or_else(|| GenStats {
            prompt_tokens,
            completion_tokens: 0,
            finish_reason: "cancelled".into(),
            ..Default::default()
        });
        let (reasoning, answer) = match find_think_end(&text) {
            Some((p, tag_len)) => (text[..p].trim().to_string(), text[p + tag_len..].trim().to_string()),
            None => (String::new(), text.clone()),
        };
        let (clean, calls) = parse_tool_calls(&answer);
        let mut message = json!({ "role": "assistant", "content": clean });
        if !reasoning.is_empty() {
            message["reasoning_content"] = Value::String(reasoning);
        }
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(calls.clone());
        }
        let finish = if calls.is_empty() { done.finish_reason.clone() } else { "tool_calls".into() };
        Json(json!({
            "id": &id,
            "object": "chat.completion",
            "created": created,
            "model": &model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish
            }],
            "usage": {
                "prompt_tokens": done.prompt_tokens,
                "completion_tokens": done.completion_tokens,
                "total_tokens": done.prompt_tokens + done.completion_tokens
            },
            "timings": timings(&done, &params)
        }))
        .into_response()
    }
}

fn timings(stats: &GenStats, params: &SampleParams) -> Value {
    json!({
        "mock": false,
        "prompt_n": stats.prompt_tokens,
        "predicted_n": stats.completion_tokens,
        "prompt_ms": stats.prefill_ms,
        "predicted_ms": stats.decode_ms,
        "prompt_per_second": stats.prefill_tps(),
        "predicted_per_second": stats.decode_tps(),
        "draft_acceptance": 0.0,
        "temperature": params.temperature,
        "top_k": params.top_k,
        "top_p": params.top_p
    })
}

fn error_response(status: axum::http::StatusCode, message: &str) -> Response {
    (status, Json(json!({ "error": { "message": message } }))).into_response()
}

fn api_messages(messages: &[ApiMessage]) -> Result<Vec<CoreMessage>> {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let content = message
            .content
            .as_ref()
            .map(content_text)
            .unwrap_or_default();
        let mut tool_calls = Vec::new();
        for call in &message.tool_calls {
            let mut arguments = Vec::new();
            match &call.function.arguments {
                Some(Value::Object(map)) => {
                    for (name, value) in map {
                        arguments.push((name.clone(), argument_value(value)));
                    }
                }
                Some(Value::String(raw)) => {
                    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw) {
                        for (name, value) in map {
                            arguments.push((name.clone(), argument_value(&value)));
                        }
                    } else {
                        arguments.push(("arguments".into(), raw.clone()));
                    }
                }
                Some(Value::Null) | None => {}
                Some(other) => arguments.push(("arguments".into(), argument_value(other))),
            }
            tool_calls.push(ToolCall {
                name: call.function.name.clone(),
                arguments,
            });
        }
        out.push(CoreMessage {
            role: message.role.clone(),
            content,
            reasoning_content: message.reasoning_content.clone(),
            tool_calls,
        });
    }
    Ok(out)
}

fn content_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| {
                if let Value::String(text) = part {
                    Some(text.as_str())
                } else {
                    part.get("text").and_then(Value::as_str)
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        other => other.to_string(),
    }
}

fn argument_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => python_json(other),
    }
}

/// Serialize JSON the way Jinja's `tojson` does in the Qwen template:
/// compact objects with `", "` and `": "`, raw UTF-8, Python-style floats.
pub fn python_json(value: &Value) -> String {
    let mut out = String::new();
    write_python_json(value, &mut out);
    out
}

fn write_python_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => {
            out.push_str(&serde_json::to_string(text).unwrap_or_else(|_| "\"\"".into()));
        }
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".into()));
                out.push_str(": ");
                write_python_json(item, out);
            }
            out.push('}');
        }
    }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
