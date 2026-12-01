//! Google Interactions API SSE event parsing and stream processing.

use std::collections::{BTreeMap, HashMap};

use crate::diagnostic as eprintln;
use serde_json::{json, Value};

use crate::api::common::read_first_i64;
use crate::storage::services::chat_conversations::ChatTokenUsage;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct InteractionsProviderFailure {
    code: Option<String>,
    message: String,
}

impl InteractionsProviderFailure {
    fn from_error_event(event: &Value) -> Self {
        let error = event.get("error").unwrap_or(event);
        let code = error
            .get("code")
            .and_then(provider_error_code)
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        let message = error
            .get("message")
            .or_else(|| event.get("message"))
            .and_then(Value::as_str)
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| String::from("Interactions API request failed"));
        Self { code, message }
    }

    fn failed_status() -> Self {
        Self {
            code: None,
            message: String::from("Interactions API interaction failed"),
        }
    }

    fn from_terminal_event(event: &Value, interaction: &Value) -> Self {
        if event
            .get("error")
            .is_some_and(|provider_error| !provider_error.is_null())
            || event.get("message").and_then(Value::as_str).is_some()
        {
            return Self::from_error_event(event);
        }
        if interaction
            .get("error")
            .is_some_and(|provider_error| !provider_error.is_null())
            || interaction.get("message").and_then(Value::as_str).is_some()
        {
            return Self::from_error_event(interaction);
        }
        Self::failed_status()
    }

    fn invalid_tool_arguments() -> Self {
        Self {
            code: None,
            message: String::from(
                "Interactions API stream ended with incomplete or invalid tool arguments",
            ),
        }
    }

    pub(super) fn reason(&self) -> String {
        match self.code.as_deref() {
            Some(code) => format!("Interactions API error ({code}): {}", self.message),
            None => self.message.clone(),
        }
    }
}

fn provider_error_code(value: &Value) -> Option<String> {
    match value {
        Value::String(code) => Some(code.clone()),
        Value::Number(code) => Some(code.to_string()),
        _ => None,
    }
}

#[derive(Debug, Default)]
pub(super) struct InteractionsToolCallState {
    pending_by_index: BTreeMap<u64, PendingToolCall>,
    finalized_by_index: BTreeMap<u64, Value>,
    direct_calls: Vec<Value>,
}

#[derive(Debug, Default)]
struct PendingToolCall {
    metadata: Option<Value>,
    raw_arguments: String,
    arguments_object: Option<Value>,
    stop_arguments_object: Option<Value>,
    saw_empty_arguments_object: bool,
    invalid_arguments: bool,
    stopped: bool,
}

impl InteractionsToolCallState {
    pub(super) fn has_tool_state(&self) -> bool {
        !self.pending_by_index.is_empty()
            || !self.finalized_by_index.is_empty()
            || !self.direct_calls.is_empty()
    }

    pub(super) fn has_pending_tool_fragments(&self) -> bool {
        !self.pending_by_index.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.pending_by_index.clear();
        self.finalized_by_index.clear();
        self.direct_calls.clear();
    }

    pub(super) fn finalized_tool_calls(&self) -> Vec<Value> {
        let mut calls = self
            .finalized_by_index
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for direct in &self.direct_calls {
            if !calls
                .iter()
                .any(|call| same_tool_call_identity(call, direct))
            {
                calls.push(direct.clone());
            }
        }
        calls
    }

    fn register_step(&mut self, index: u64, step: &Value, stopped: bool) {
        if !is_function_call(step) && !self.pending_by_index.contains_key(&index) {
            return;
        }
        let pending = self.pending_by_index.entry(index).or_default();
        if is_function_call(step) {
            if let Some(metadata) = pending.metadata.as_mut() {
                merge_tool_call_values(metadata, step);
            } else {
                pending.metadata = Some(step.clone());
            }
            observe_arguments(pending, step, stopped);
        }
        pending.stopped |= stopped;
        self.try_finalize(index);
    }

    fn append_arguments(&mut self, index: u64, fragment: &str) {
        if !fragment.is_empty() {
            self.pending_by_index
                .entry(index)
                .or_default()
                .raw_arguments
                .push_str(fragment);
        }
    }

    fn stop_index(&mut self, index: u64) {
        let Some(pending) = self.pending_by_index.get_mut(&index) else {
            return;
        };
        pending.stopped = true;
        self.try_finalize(index);
    }

    fn add_complete_indexed_call(&mut self, index: u64, call: &Value) {
        if let Some(call) = materialize_complete_call(call) {
            self.pending_by_index.remove(&index);
            self.store_finalized_index(index, call);
        } else if is_function_call(call) {
            self.register_step(index, call, true);
        }
    }

    fn add_complete_direct_call(&mut self, call: &Value) {
        let Some(call) = materialize_complete_call(call) else {
            return;
        };
        if let Some(existing) = self
            .direct_calls
            .iter_mut()
            .find(|existing| same_tool_call_identity(existing, &call))
        {
            update_finalized_call(existing, call);
        } else {
            self.direct_calls.push(call);
        }
    }

    fn try_finalize(&mut self, index: u64) {
        let call = self
            .pending_by_index
            .get(&index)
            .and_then(materialize_pending_call);
        if let Some(call) = call {
            self.pending_by_index.remove(&index);
            self.store_finalized_index(index, call);
        }
    }

    fn store_finalized_index(&mut self, index: u64, call: Value) {
        if let Some(existing) = self.finalized_by_index.get_mut(&index) {
            update_finalized_call(existing, call);
        } else {
            self.finalized_by_index.insert(index, call);
        }
    }
}

/// Tracks the text length already counted per step, so that a terminal or
/// echo event re-sending a step's cumulative text is merged idempotently
/// instead of duplicating the whole answer.
#[derive(Default)]
pub(super) struct InteractionsStepTextState {
    content_len: HashMap<String, usize>,
    thought_len: HashMap<String, usize>,
}

impl InteractionsStepTextState {
    /// Record an incremental fragment (a delta) that was pushed as-is.
    fn record_delta(&mut self, step_id: &str, is_thought: bool, len: usize) {
        if len == 0 {
            return;
        }
        let map = if is_thought {
            &mut self.thought_len
        } else {
            &mut self.content_len
        };
        *map.entry(step_id.to_string()).or_insert(0) += len;
    }

    /// True when a payload equals what was already counted for this step,
    /// i.e. the terminal event is echoing the streamed text.
    fn is_echo(&self, step_id: &str, is_thought: bool, len: usize) -> bool {
        let map = if is_thought {
            &self.thought_len
        } else {
            &self.content_len
        };
        map.get(step_id) == Some(&len)
    }

    /// Record a full-text payload that was accepted.
    fn record_full(&mut self, step_id: &str, is_thought: bool, len: usize) {
        let map = if is_thought {
            &mut self.thought_len
        } else {
            &mut self.content_len
        };
        map.insert(step_id.to_string(), len);
    }
}

fn step_id_from(index: Option<u64>, step: &Value) -> String {
    match step.get("id").and_then(Value::as_str) {
        Some(id) if !id.is_empty() => id.to_string(),
        _ => match index {
            Some(index) => index.to_string(),
            None => "default".to_string(),
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_interactions_sse_event_block(
    event_block: &str,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
    tool_calls: &mut InteractionsToolCallState,
    response_id: &mut String,
    response_model: &mut String,
    response_status: &mut String,
    token_usage: &mut ChatTokenUsage,
    tool_args_delta: &mut String,
    step_text: &mut InteractionsStepTextState,
    stream_finished: &mut bool,
    provider_failure: &mut Option<InteractionsProviderFailure>,
) {
    let mut found_data = false;
    let mut sse_event_name: Option<String> = None;

    for line in event_block.lines() {
        let trimmed = line.trim_start();
        if let Some(name) = trimmed.strip_prefix("event:") {
            sse_event_name = Some(name.trim().to_string());
            continue;
        }
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        found_data = true;
        let data = data.trim_start();
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            if let Some(failure) = finish_interaction(
                tool_calls,
                response_status,
                stream_finished,
                "completed",
                None,
            ) {
                *provider_failure = Some(failure);
            }
            return;
        }

        let event = match serde_json::from_str::<Value>(data) {
            Ok(event) => event,
            Err(error) => {
                eprintln!("Interactions stream event parse error: {error}");
                continue;
            }
        };
        let result = process_interactions_event(
            &event,
            sse_event_name.as_deref(),
            content_chunks,
            thinking_chunks,
            tool_calls,
            response_id,
            response_model,
            response_status,
            token_usage,
            tool_args_delta,
            step_text,
            stream_finished,
        );
        if let Err(failure) = result {
            *response_status = String::from("failed");
            *stream_finished = true;
            tool_calls.clear();
            *provider_failure = Some(failure);
            return;
        }
        if *stream_finished {
            return;
        }
    }

    if found_data {
        return;
    }
    let data = event_block.trim();
    if data.is_empty() || data.starts_with(':') {
        return;
    }
    if let Ok(event) = serde_json::from_str::<Value>(data) {
        let result = process_interactions_event(
            &event,
            None,
            content_chunks,
            thinking_chunks,
            tool_calls,
            response_id,
            response_model,
            response_status,
            token_usage,
            tool_args_delta,
            step_text,
            stream_finished,
        );
        if let Err(failure) = result {
            *response_status = String::from("failed");
            *stream_finished = true;
            tool_calls.clear();
            *provider_failure = Some(failure);
            return;
        }
    }
}

/// Process a complete non-streaming Google Interactions JSON body.
/// Falls back to SSE block splitting if a gateway ignored `stream: false`.
#[allow(clippy::too_many_arguments)]
pub(super) fn process_interactions_non_streaming_body(
    body: &str,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
    tool_calls: &mut InteractionsToolCallState,
    response_id: &mut String,
    response_model: &mut String,
    response_status: &mut String,
    token_usage: &mut ChatTokenUsage,
    tool_args_delta: &mut String,
    step_text: &mut InteractionsStepTextState,
    stream_finished: &mut bool,
    provider_failure: &mut Option<InteractionsProviderFailure>,
) {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return;
    }

    if let Ok(event) = serde_json::from_str::<Value>(trimmed) {
        if event.is_object() {
            let result = process_interactions_event(
                &event,
                None,
                content_chunks,
                thinking_chunks,
                tool_calls,
                response_id,
                response_model,
                response_status,
                token_usage,
                tool_args_delta,
                step_text,
                stream_finished,
            );
            if let Err(failure) = result {
                *response_status = String::from("failed");
                *stream_finished = true;
                tool_calls.clear();
                *provider_failure = Some(failure);
                return;
            }
            let interaction = event.get("interaction").unwrap_or(&event);
            if !*stream_finished
                && (interaction.get("outputs").is_some()
                    || interaction.get("steps").is_some()
                    || event.get("candidates").is_some()
                    || event.get("text").is_some())
            {
                if let Some(failure) = finish_interaction(
                    tool_calls,
                    response_status,
                    stream_finished,
                    "completed",
                    None,
                ) {
                    *provider_failure = Some(failure);
                }
            }
            return;
        }
    }

    crate::api::sse::split_sse_blocks(body, |block| {
        process_interactions_sse_event_block(
            block,
            content_chunks,
            thinking_chunks,
            tool_calls,
            response_id,
            response_model,
            response_status,
            token_usage,
            tool_args_delta,
            step_text,
            stream_finished,
            provider_failure,
        );
        *stream_finished
    });
}

#[allow(clippy::too_many_arguments)]
fn process_interactions_event(
    event: &Value,
    sse_event_name: Option<&str>,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
    tool_calls: &mut InteractionsToolCallState,
    response_id: &mut String,
    response_model: &mut String,
    response_status: &mut String,
    token_usage: &mut ChatTokenUsage,
    tool_args_delta: &mut String,
    step_text: &mut InteractionsStepTextState,
    stream_finished: &mut bool,
) -> std::result::Result<(), InteractionsProviderFailure> {
    let interaction = event.get("interaction").unwrap_or(event);
    capture_metadata(event, interaction, response_id, response_model);
    if let Some(usage) = event
        .get("usage_metadata")
        .or_else(|| event.get("usage"))
        .or_else(|| interaction.get("usage_metadata"))
        .or_else(|| interaction.get("usage"))
    {
        extract_interactions_token_usage(usage, token_usage);
    }

    let event_type = event_type(event, sse_event_name);
    if event_type == Some("error")
        || event
            .get("error")
            .is_some_and(|provider_error| !provider_error.is_null())
    {
        return Err(InteractionsProviderFailure::from_error_event(event));
    }
    let index = event.get("index").and_then(Value::as_u64);
    match event_type {
        Some("step.start") => {
            if let Some(step) = event.get("step") {
                process_step_content(step, &step_id_from(index, step), step_text, content_chunks, thinking_chunks);
                if let Some(index) = index {
                    tool_calls.register_step(index, step, false);
                }
            }
        }
        Some("step.delta") => process_top_level_delta(
            event,
            index,
            step_text,
            content_chunks,
            thinking_chunks,
            tool_calls,
            tool_args_delta,
        ),
        Some("step.stop") | Some("step.completed") => {
            if let Some(step) = event.get("step") {
                process_step_content(step, &step_id_from(index, step), step_text, content_chunks, thinking_chunks);
                if let Some(index) = index {
                    tool_calls.register_step(index, step, true);
                } else {
                    process_complete_calls(step, tool_calls);
                }
            } else if let Some(index) = index {
                tool_calls.stop_index(index);
            }
        }
        _ => process_compatibility_event(
            event,
            interaction,
            index,
            step_text,
            content_chunks,
            thinking_chunks,
            tool_calls,
            tool_args_delta,
        ),
    }

    if let Some(status) = interaction_terminal(event, interaction, sse_event_name) {
        let terminal_failure = (status == "failed")
            .then(|| InteractionsProviderFailure::from_terminal_event(event, interaction));
        if let Some(failure) = finish_interaction(
            tool_calls,
            response_status,
            stream_finished,
            status,
            terminal_failure,
        ) {
            return Err(failure);
        }
    }
    Ok(())
}

fn event_type<'a>(event: &'a Value, sse_event_name: Option<&'a str>) -> Option<&'a str> {
    event
        .get("event_type")
        .and_then(Value::as_str)
        .or_else(|| {
            event.get("type").and_then(Value::as_str).filter(|value| {
                value.starts_with("step.") || value.starts_with("interaction.") || *value == "error"
            })
        })
        .or(sse_event_name)
}

fn terminal_status(status: Option<&str>) -> Option<&str> {
    match status {
        Some("completed") | Some("succeeded") | Some("finished") | Some("requires_action") => {
            Some("completed")
        }
        Some("incomplete") => Some("incomplete"),
        Some("failed") | Some("error") => Some("failed"),
        Some("cancelled") | Some("canceled") => Some("cancelled"),
        _ => None,
    }
}

fn interaction_terminal<'a>(
    event: &'a Value,
    interaction: &'a Value,
    sse_event_name: Option<&'a str>,
) -> Option<&'a str> {
    match event_type(event, sse_event_name) {
        Some("interaction.completed") | Some("completed") | Some("done") => {
            return Some("completed")
        }
        Some("interaction.failed") | Some("interaction.error") => return Some("failed"),
        Some("interaction.cancelled") | Some("interaction.canceled") => return Some("cancelled"),
        _ => {}
    }

    if event_type(event, sse_event_name) == Some("interaction.status_update") {
        if let Some(status) = terminal_status(event.get("status").and_then(Value::as_str)) {
            return Some(status);
        }
    }

    if event.get("interaction").is_none()
        && event.get("steps").is_none()
        && event.get("outputs").is_none()
    {
        return None;
    }
    terminal_status(interaction.get("status").and_then(Value::as_str))
}

fn finish_interaction(
    tool_calls: &mut InteractionsToolCallState,
    response_status: &mut String,
    stream_finished: &mut bool,
    status: &str,
    provider_failure: Option<InteractionsProviderFailure>,
) -> Option<InteractionsProviderFailure> {
    let failure = match status {
        "completed" if tool_calls.has_pending_tool_fragments() => {
            // A terminal with malformed or unfinished arguments is a provider
            // failure, never an executable empty-argument call.
            *response_status = String::from("failed");
            tool_calls.clear();
            Some(InteractionsProviderFailure::invalid_tool_arguments())
        }
        "completed" => {
            *response_status = String::from("completed");
            None
        }
        "incomplete" => {
            *response_status = String::from("incomplete");
            None
        }
        "cancelled" => {
            *response_status = String::from("cancelled");
            tool_calls.clear();
            None
        }
        _ => {
            *response_status = String::from("failed");
            tool_calls.clear();
            Some(provider_failure.unwrap_or_else(InteractionsProviderFailure::failed_status))
        }
    };
    *stream_finished = true;
    failure
}

fn capture_metadata(
    event: &Value,
    interaction: &Value,
    response_id: &mut String,
    response_model: &mut String,
) {
    if response_id.is_empty() {
        if let Some(id) = event
            .get("interaction_id")
            .or_else(|| interaction.get("id"))
            .or_else(|| event.get("id"))
            .and_then(Value::as_str)
        {
            *response_id = id.to_string();
        }
    }
    if response_model.is_empty() {
        if let Some(model) = event
            .get("model")
            .or_else(|| interaction.get("model"))
            .and_then(Value::as_str)
        {
            *response_model = model.to_string();
        }
    }
}

fn process_top_level_delta(
    event: &Value,
    index: Option<u64>,
    step_text: &mut InteractionsStepTextState,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
    tool_calls: &mut InteractionsToolCallState,
    tool_args_delta: &mut String,
) {
    // CLIProxyAPI has emitted both canonical top-level `delta` events and
    // compatibility envelopes with the same delta nested below `step`.
    // Treat both shapes identically; otherwise the step.start placeholder is
    // finalized with `{}` while the real arguments fragment is discarded.
    let step = event.get("step").filter(|step| step.is_object());
    let delta = event
        .get("delta")
        .or_else(|| event.get("step").and_then(|step| step.get("delta")));
    let Some(delta) = delta else {
        return;
    };
    let step_id = step
        .map(|step| step_id_from(index, step))
        .unwrap_or_else(|| "default".to_string());
    process_delta_content(delta, "", &step_id, step_text, content_chunks, thinking_chunks);

    let fragment = match delta.get("type").and_then(Value::as_str).unwrap_or("") {
        "arguments_delta" => delta.get("arguments").and_then(Value::as_str),
        "arguments" => delta
            .get("partial_arguments")
            .or_else(|| delta.get("arguments"))
            .and_then(Value::as_str),
        _ => None,
    };
    let index = index.or_else(|| {
        event
            .get("step")
            .and_then(|step| step.get("index"))
            .and_then(Value::as_u64)
    });
    if let (Some(index), Some(fragment)) = (index, fragment) {
        tool_args_delta.push_str(fragment);
        tool_calls.append_arguments(index, fragment);
    }
}

fn process_compatibility_event(
    event: &Value,
    interaction: &Value,
    index: Option<u64>,
    step_text: &mut InteractionsStepTextState,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
    tool_calls: &mut InteractionsToolCallState,
    tool_args_delta: &mut String,
) {
    if let Some(step) = event.get("step") {
        process_step_content(step, &step_id_from(index, step), step_text, content_chunks, thinking_chunks);
        if let Some(index) = event.get("index").and_then(Value::as_u64) {
            if let Some(fragment) = step
                .get("delta")
                .and_then(|delta| {
                    delta
                        .get("arguments")
                        .or_else(|| delta.get("partial_arguments"))
                        .or_else(|| delta.get("args"))
                })
                .and_then(Value::as_str)
            {
                tool_args_delta.push_str(fragment);
                tool_calls.append_arguments(index, fragment);
            }
            let stopped = step_is_complete(step);
            tool_calls.register_step(index, step, stopped);
        } else if step_is_complete(step) {
            process_complete_calls(step, tool_calls);
        }
    } else if let Some(delta) = event.get("delta") {
        process_delta_content(delta, "", "default", step_text, content_chunks, thinking_chunks);
    } else if let Some(text) = event.get("text").and_then(Value::as_str) {
        if !text.is_empty() {
            content_chunks.push(text.to_string());
        }
    }

    process_steps_array(
        event,
        step_text,
        content_chunks,
        thinking_chunks,
        tool_calls,
        tool_args_delta,
    );
    if event.get("interaction").is_some() {
        process_steps_array(
            interaction,
            step_text,
            content_chunks,
            thinking_chunks,
            tool_calls,
            tool_args_delta,
        );
    }
    process_complete_calls(event, tool_calls);
}

fn step_is_complete(step: &Value) -> bool {
    step.get("status")
        .and_then(Value::as_str)
        .is_some_and(|status| matches!(status, "completed" | "succeeded" | "finished"))
        || step
            .get("finish_reason")
            .or_else(|| step.get("finishReason"))
            .and_then(Value::as_str)
            .is_some_and(|reason| !reason.is_empty())
}

fn process_steps_array(
    value: &Value,
    step_text: &mut InteractionsStepTextState,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
    tool_calls: &mut InteractionsToolCallState,
    tool_args_delta: &mut String,
) {
    let (is_outputs, steps) = if let Some(steps) = value.get("steps").and_then(Value::as_array) {
        (false, steps)
    } else if let Some(outputs) = value.get("outputs").and_then(Value::as_array) {
        (true, outputs)
    } else {
        return;
    };
    for (position, step) in steps.iter().enumerate() {
        let index = step
            .get("index")
            .and_then(Value::as_u64)
            .or_else(|| is_outputs.then_some(position as u64));
        let step_id = step_id_from(index, step);
        process_step_content(step, &step_id, step_text, content_chunks, thinking_chunks);
        if is_function_call(step) {
            if let Some(args) = step.get("arguments").or_else(|| step.get("args")) {
                if let Some(raw) = args.as_str() {
                    tool_args_delta.push_str(raw);
                } else if let Ok(serialized) = serde_json::to_string(args) {
                    tool_args_delta.push_str(&serialized);
                }
            }
            let index = step
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(position as u64);
            tool_calls.add_complete_indexed_call(index, step);
        }
    }
}

fn process_step_content(
    step: &Value,
    step_id: &str,
    step_text: &mut InteractionsStepTextState,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
) {
    let step_type = step.get("type").and_then(Value::as_str).unwrap_or("");
    if let Some(delta) = step.get("delta") {
        process_delta_content(delta, step_type, step_id, step_text, content_chunks, thinking_chunks);
    }
    // `step.text` / `step.thought` carry the step's FULL cumulative text.
    // Skip them when they merely echo what the deltas already produced, so
    // a terminal event re-sending the steps does not duplicate the answer.
    if let Some(text) = step.get("text").and_then(Value::as_str) {
        push_text(text, step_type, step_text, step_id, content_chunks, thinking_chunks);
    }
    if let Some(thought) = step.get("thought").and_then(Value::as_str) {
        if !thought.is_empty() {
            if !step_text.is_echo(step_id, true, thought.len()) {
                step_text.record_full(step_id, true, thought.len());
                thinking_chunks.push(thought.to_string());
            }
        }
    }
    if matches!(step_type, "thought" | "thinking") {
        if let Some(summary) = step.get("summary").and_then(Value::as_array) {
            let mut combined = String::new();
            for item in summary {
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    combined.push_str(text);
                } else if let Some(text) = item.as_str() {
                    combined.push_str(text);
                }
            }
            if !combined.is_empty() && !step_text.is_echo(step_id, true, combined.len()) {
                step_text.record_full(step_id, true, combined.len());
                thinking_chunks.push(combined);
            }
        }
    }
}

fn process_delta_content(
    delta: &Value,
    step_type: &str,
    step_id: &str,
    step_text: &mut InteractionsStepTextState,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
) {
    let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
    let effective_step_type = if matches!(delta_type, "thought_summary" | "thought" | "thinking") {
        "thought"
    } else {
        step_type
    };
    if let Some(text) = delta.get("text").and_then(Value::as_str).or_else(|| {
        delta
            .get("content")
            .and_then(|content| content.get("text"))
            .and_then(Value::as_str)
    }) {
        push_text(text, effective_step_type, step_text, step_id, content_chunks, thinking_chunks);
    }
    if let Some(thought) = delta.get("thought").and_then(Value::as_str) {
        if !thought.is_empty() {
            if !step_text.is_echo(step_id, true, thought.len()) {
                step_text.record_delta(step_id, true, thought.len());
                thinking_chunks.push(thought.to_string());
            }
        }
    }
}

fn push_text(
    text: &str,
    step_type: &str,
    step_text: &mut InteractionsStepTextState,
    step_id: &str,
    content_chunks: &mut Vec<String>,
    thinking_chunks: &mut Vec<String>,
) {
    if text.is_empty() {
        return;
    }
    let is_thought = matches!(step_type, "thought" | "thinking");
    // Treat the payload as a step-level echo when it equals the accumulated
    // length (same length = same cumulative text; terminal events re-send it).
    if !step_text.is_echo(step_id, is_thought, text.len()) {
        let len = text.len();
        if is_thought {
            thinking_chunks.push(text.to_string());
            step_text.record_delta(step_id, true, len);
        } else {
            content_chunks.push(text.to_string());
            step_text.record_delta(step_id, false, len);
        }
    }
}

fn process_complete_calls(value: &Value, tool_calls: &mut InteractionsToolCallState) {
    if is_function_call(value) {
        tool_calls.add_complete_direct_call(value);
    }
    if let Some(call) = value
        .get("tool_call")
        .or_else(|| value.get("function_call"))
        .or_else(|| value.get("functionCall"))
    {
        tool_calls.add_complete_direct_call(call);
    }
    if let Some(calls) = value.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            tool_calls.add_complete_direct_call(call);
        }
    }
    if let Some(candidates) = value.get("candidates").and_then(Value::as_array) {
        for candidate in candidates {
            let Some(parts) = candidate
                .get("content")
                .and_then(|content| content.get("parts"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            for part in parts {
                if let Some(call) = part
                    .get("functionCall")
                    .or_else(|| part.get("function_call"))
                {
                    tool_calls.add_complete_direct_call(call);
                }
            }
        }
    }
}

fn is_function_call(value: &Value) -> bool {
    let value_type = value.get("type").and_then(Value::as_str).unwrap_or("");
    matches!(value_type, "function_call" | "tool_call")
        || (tool_call_name(value).is_some() && argument_value(value).is_some())
}

fn observe_arguments(pending: &mut PendingToolCall, call: &Value, stopped: bool) {
    let Some(arguments) = argument_value(call) else {
        return;
    };
    match arguments {
        Value::Object(arguments) => {
            if arguments.is_empty() {
                pending.saw_empty_arguments_object = true;
            } else {
                pending.arguments_object = Some(Value::Object(arguments.clone()));
            }
            if stopped {
                pending.stop_arguments_object = Some(Value::Object(arguments.clone()));
            }
        }
        Value::String(arguments) => {
            if !arguments.is_empty() {
                pending.raw_arguments.push_str(arguments);
            }
        }
        Value::Null => {}
        _ => pending.invalid_arguments = true,
    }
}

fn materialize_pending_call(pending: &PendingToolCall) -> Option<Value> {
    if !pending.stopped || pending.invalid_arguments {
        return None;
    }
    let metadata = pending.metadata.as_ref()?;
    let non_empty_stop_arguments = pending
        .stop_arguments_object
        .clone()
        .filter(|arguments| arguments.as_object().is_some_and(|value| !value.is_empty()));
    let arguments = if let Some(arguments) = non_empty_stop_arguments {
        arguments
    } else if !pending.raw_arguments.is_empty() {
        parse_arguments_object(&pending.raw_arguments)?
    } else if let Some(arguments) = pending.arguments_object.clone() {
        arguments
    } else if let Some(arguments) = pending.stop_arguments_object.clone() {
        arguments
    } else if pending.saw_empty_arguments_object {
        json!({})
    } else {
        return None;
    };
    materialize_call(metadata, arguments)
}

fn materialize_complete_call(call: &Value) -> Option<Value> {
    let arguments = match argument_value(call)? {
        Value::Object(arguments) => Value::Object(arguments.clone()),
        Value::String(arguments) => parse_arguments_object(arguments)?,
        _ => return None,
    };
    materialize_call(call, arguments)
}

fn materialize_call(call: &Value, arguments: Value) -> Option<Value> {
    if !arguments.is_object() {
        return None;
    }
    let mut call = call.as_object().cloned()?;
    let name = tool_call_name(&Value::Object(call.clone()))?.to_string();
    call.insert(
        "type".to_string(),
        Value::String("function_call".to_string()),
    );
    call.insert("name".to_string(), Value::String(name));
    call.insert("arguments".to_string(), arguments.clone());
    call.insert("args".to_string(), arguments);
    Some(Value::Object(call))
}

fn parse_arguments_object(raw: &str) -> Option<Value> {
    let value = serde_json::from_str::<Value>(raw).ok()?;
    value.is_object().then_some(value)
}

fn argument_value(value: &Value) -> Option<&Value> {
    value
        .get("arguments")
        .or_else(|| value.get("args"))
        .or_else(|| value.get("input"))
        .or_else(|| {
            value
                .get("function")
                .and_then(|function| function.get("arguments"))
        })
        .or_else(|| {
            value
                .get("function")
                .and_then(|function| function.get("args"))
        })
        .or_else(|| {
            value
                .get("functionCall")
                .and_then(|function| function.get("arguments"))
        })
        .or_else(|| {
            value
                .get("functionCall")
                .and_then(|function| function.get("args"))
        })
        .or_else(|| {
            value
                .get("function_call")
                .and_then(|function| function.get("arguments"))
        })
        .or_else(|| {
            value
                .get("function_call")
                .and_then(|function| function.get("args"))
        })
}

fn tool_call_id(value: &Value) -> Option<&str> {
    value
        .get("id")
        .or_else(|| value.get("call_id"))
        .or_else(|| value.get("callId"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
}

fn tool_call_name(value: &Value) -> Option<&str> {
    value
        .get("name")
        .or_else(|| {
            value
                .get("function")
                .and_then(|function| function.get("name"))
        })
        .or_else(|| {
            value
                .get("functionCall")
                .and_then(|function| function.get("name"))
        })
        .or_else(|| {
            value
                .get("function_call")
                .and_then(|function| function.get("name"))
        })
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
}

fn same_tool_call_identity(left: &Value, right: &Value) -> bool {
    match (tool_call_id(left), tool_call_id(right)) {
        (Some(left_id), Some(right_id)) => left_id == right_id,
        (Some(_), None) | (None, Some(_)) => false,
        (None, None) => {
            tool_call_name(left).is_some() && tool_call_name(left) == tool_call_name(right)
        }
    }
}

fn merge_tool_call_values(target: &mut Value, incoming: &Value) {
    let Some(target) = target.as_object_mut() else {
        *target = incoming.clone();
        return;
    };
    let Some(incoming) = incoming.as_object() else {
        return;
    };
    for (key, value) in incoming {
        if key != "arguments" && key != "args" && !value.is_null() {
            target.insert(key.clone(), value.clone());
        }
    }
}

fn update_finalized_call(existing: &mut Value, incoming: Value) {
    let existing_has_arguments = argument_value(existing)
        .and_then(Value::as_object)
        .is_some_and(|arguments| !arguments.is_empty());
    let incoming_has_empty_arguments = argument_value(&incoming)
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty);
    if existing_has_arguments && incoming_has_empty_arguments {
        merge_tool_call_values(existing, &incoming);
    } else {
        *existing = incoming;
    }
}

fn extract_interactions_token_usage(usage: &Value, token_usage: &mut ChatTokenUsage) {
    let prompt = read_first_i64(
        usage,
        &[
            &["total_input_tokens"],
            &["prompt_token_count"],
            &["prompt_tokens"],
            &["input_tokens"],
        ],
    );
    if prompt > 0 {
        token_usage.input_tokens = prompt;
    }
    let mut candidates = read_first_i64(
        usage,
        &[
            &["total_output_tokens"],
            &["candidates_token_count"],
            &["completion_tokens"],
            &["output_tokens"],
        ],
    );
    // CLIProxyAPI reports thought and tool-use tokens separately from
    // total_output_tokens. Snow has no dedicated reasoning-token field, so
    // fold them into output usage to preserve the provider's total usage.
    if usage.get("total_output_tokens").is_some() {
        candidates += read_first_i64(usage, &[&["total_thought_tokens"]]);
        candidates += read_first_i64(usage, &[&["total_tool_use_tokens"]]);
    }
    if candidates > 0 {
        token_usage.output_tokens = candidates;
    }
    let cached = read_first_i64(
        usage,
        &[
            &["total_cached_tokens"],
            &["cached_content_token_count"],
            &["cachedContentTokenCount"],
            &["cache_read_input_tokens"],
        ],
    );
    if cached > 0 {
        token_usage.cache_read_input_tokens = cached;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interactions::payload::resolve_interactions_endpoint;
    use crate::storage::ApiConfigRecord;

    fn test_interactions_config(config_json: &str) -> ApiConfigRecord {
        ApiConfigRecord {
            id: "1".into(),
            profile_name: "p".into(),
            display_name: "p".into(),
            is_active: true,
            base_url: "https://generativelanguage.googleapis.com".into(),
            base_url_mode: "auto".into(),
            api_key: "key1".into(),
            request_method: "interactions".into(),
            advanced_model: "gemini-2.5-flash".into(),
            basic_model: "gemini-2.5-flash".into(),
            supports_vision: true,
            vision_base_url: String::new(),
            vision_base_url_mode: "auto".into(),
            vision_api_key: String::new(),
            vision_request_method: "interactions".into(),
            vision_model: String::new(),
            max_context_tokens: None,
            max_tokens: None,
            stream_idle_timeout_sec: None,
            enable_auto_compress: true,
            auto_compress_threshold: None,
            max_retries: None,
            retry_base_delay_ms: None,
            partial_retry_max_chars: None,
            system_prompt_ids_json: String::new(),
            custom_header_scheme_id: String::new(),
            config_json: config_json.into(),
            source: "manual".into(),
            updated_at: String::new(),
            sort_order: 0,
        }
    }

    #[test]
    fn interactions_endpoint_omits_alt_sse_when_non_streaming() {
        let stream_cfg = test_interactions_config(r#"{"snowcfg":{"supportsStream":true}}"#);
        let non_stream_cfg = test_interactions_config(r#"{"snowcfg":{"supportsStream":false}}"#);
        assert_eq!(
            resolve_interactions_endpoint(&stream_cfg, "key1"),
            "https://generativelanguage.googleapis.com/v1beta/interactions?alt=sse&key=key1"
        );
        assert_eq!(
            resolve_interactions_endpoint(&non_stream_cfg, "key1"),
            "https://generativelanguage.googleapis.com/v1beta/interactions?key=key1"
        );
    }

    #[test]
    fn interactions_non_streaming_parses_outputs_thought_summary_and_tools() {
        let body = r#"{
            "id": "int_9",
            "model": "gemini-2.5-flash",
            "status": "completed",
            "outputs": [
                {"type": "thought", "summary": [{"type": "text", "text": "Step 1"}]},
                {"type": "text", "text": "Answer text"},
                {"type": "function_call", "id": "fc_1", "name": "open_file", "arguments": {"path": "x.ts"}}
            ],
            "usage": {"total_input_tokens": 30, "total_output_tokens": 12}
        }"#;

        let mut content = Vec::new();
        let mut thinking = Vec::new();
        let mut tool_calls = InteractionsToolCallState::default();
        let mut id = String::new();
        let mut model = String::new();
        let mut status = String::from("in_progress");
        let mut usage = ChatTokenUsage::default();
        let mut tool_args = String::new();
        let mut step_text = InteractionsStepTextState::default();
        let mut finished = false;
        let mut failure = None;

        process_interactions_non_streaming_body(
            body,
            &mut content,
            &mut thinking,
            &mut tool_calls,
            &mut id,
            &mut model,
            &mut status,
            &mut usage,
            &mut tool_args,
            &mut step_text,
            &mut finished,
            &mut failure,
        );

        assert!(finished);
        assert!(failure.is_none());
        assert_eq!(id, "int_9");
        assert_eq!(status, "completed");
        assert_eq!(thinking.join(""), "Step 1");
        assert_eq!(content.join(""), "Answer text");
        assert_eq!(tool_calls.finalized_tool_calls().len(), 1);
        assert!(tool_args.contains("\"path\":\"x.ts\""));
        assert_eq!(usage.input_tokens, 30);
        assert_eq!(usage.output_tokens, 12);
    }

    #[test]
    fn interactions_non_streaming_ignores_summary_on_non_thought_items() {
        let body = r#"{
            "id": "int_10",
            "model": "gemini-2.5-flash",
            "status": "completed",
            "outputs": [
                {"type": "text", "text": "Real answer", "summary": [{"text": "Not a thought"}]}
            ],
            "usage": {"total_input_tokens": 10, "total_output_tokens": 4, "total_cached_tokens": 8}
        }"#;

        let mut content = Vec::new();
        let mut thinking = Vec::new();
        let mut tool_calls = InteractionsToolCallState::default();
        let mut id = String::new();
        let mut model = String::new();
        let mut status = String::from("in_progress");
        let mut usage = ChatTokenUsage::default();
        let mut tool_args = String::new();
        let mut step_text = InteractionsStepTextState::default();
        let mut finished = false;
        let mut failure = None;

        process_interactions_non_streaming_body(
            body,
            &mut content,
            &mut thinking,
            &mut tool_calls,
            &mut id,
            &mut model,
            &mut status,
            &mut usage,
            &mut tool_args,
            &mut step_text,
            &mut finished,
            &mut failure,
        );

        assert!(finished);
        assert_eq!(content.join(""), "Real answer");
        assert!(thinking.is_empty());
        assert_eq!(usage.cache_read_input_tokens, 8);
    }

    #[test]
    fn interactions_non_streaming_preserves_incomplete_status() {
        let body = r#"{
            "id": "int_11",
            "model": "gemini-2.5-flash",
            "status": "incomplete",
            "outputs": [
                {"type": "text", "text": "Truncated answer"}
            ]
        }"#;

        let mut content = Vec::new();
        let mut thinking = Vec::new();
        let mut tool_calls = InteractionsToolCallState::default();
        let mut id = String::new();
        let mut model = String::new();
        let mut status = String::from("in_progress");
        let mut usage = ChatTokenUsage::default();
        let mut tool_args = String::new();
        let mut step_text = InteractionsStepTextState::default();
        let mut finished = false;
        let mut failure = None;

        process_interactions_non_streaming_body(
            body,
            &mut content,
            &mut thinking,
            &mut tool_calls,
            &mut id,
            &mut model,
            &mut status,
            &mut usage,
            &mut tool_args,
            &mut step_text,
            &mut finished,
            &mut failure,
        );

        assert!(finished);
        assert_eq!(status, "incomplete");
        assert_eq!(content.join(""), "Truncated answer");
        assert!(failure.is_none());
    }
}
