//! End-to-end mock HTTP tests for non-streaming requests and prompt caching
//! across all five LLM providers (Chat, Anthropic, Responses, Gemini, Interactions).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use crate::api::common::StreamSink;
use crate::api::plugin_tool_guard::{PluginToolGuard, Protocol};
use crate::api::responses::ResponsesApiRequest;
use crate::api::retry::RetryOptions;
use crate::storage::services::chat_conversations::ChatContextMessage;
use crate::storage::ApiConfigRecord;

#[derive(Debug, Clone)]
struct CapturedRequest {
    path: String,
    headers: HashMap<String, String>,
    body: Value,
}

async fn spawn_mock_server(
    content_type: &'static str,
    response_body: String,
) -> (String, Arc<Mutex<Vec<CapturedRequest>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_bg = Arc::clone(&captured);

    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_length: usize = 0;

            loop {
                let n = match stream.read(&mut tmp).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let header_text = String::from_utf8_lossy(&buf[..pos]);
                        for line in header_text.lines().skip(1) {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_length = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(end) = header_end {
                    if buf.len() >= end + content_length {
                        break;
                    }
                }
            }

            if let Some(end) = header_end {
                let header_text = String::from_utf8_lossy(&buf[..end - 4]);
                let mut lines = header_text.lines();
                let request_line = lines.next().unwrap_or_default();
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or_default()
                    .to_string();
                let mut headers = HashMap::new();
                for line in lines {
                    if let Some((k, v)) = line.split_once(':') {
                        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                    }
                }
                let body_bytes = &buf[end..buf.len().min(end + content_length)];
                let body = serde_json::from_slice::<Value>(body_bytes).unwrap_or(Value::Null);
                captured_bg
                    .lock()
                    .expect("lock captured")
                    .push(CapturedRequest {
                        path,
                        headers,
                        body,
                    });
            }

            let http_response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            let _ = stream.write_all(http_response.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });

    (format!("http://{}", addr), captured)
}

fn direct_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build direct reqwest client")
}

fn fast_retry_options() -> RetryOptions {
    RetryOptions {
        max_retries: 2,
        retry_delay_ms: Some(1),
        partial_retry_max_chars: 1000,
        retry_always: false,
        match_keywords: vec!["non-sse response".to_string()],
        retry_empty_response: true,
    }
}

fn non_streaming_api_config(request_method: &str, base_url: &str, extra_snowcfg: Value) -> ApiConfigRecord {
    let mut snowcfg = json!({
        "supportsStream": false,
        "anthropicCacheTtl": "1h",
    });
    if let (Some(target), Some(extra)) = (snowcfg.as_object_mut(), extra_snowcfg.as_object()) {
        for (k, v) in extra {
            target.insert(k.clone(), v.clone());
        }
    }
    ApiConfigRecord {
        id: "test-1".into(),
        profile_name: "test-profile".into(),
        display_name: "Test Profile".into(),
        is_active: true,
        base_url: base_url.into(),
        base_url_mode: "auto".into(),
        api_key: "sk-test".into(),
        request_method: request_method.into(),
        advanced_model: "test-model".into(),
        basic_model: "test-basic".into(),
        supports_vision: true,
        vision_base_url: String::new(),
        vision_base_url_mode: "auto".into(),
        vision_api_key: String::new(),
        vision_request_method: request_method.into(),
        vision_model: String::new(),
        max_context_tokens: None,
        max_tokens: Some(1024),
        stream_idle_timeout_sec: None,
        enable_auto_compress: true,
        auto_compress_threshold: None,
        max_retries: Some(2),
        retry_base_delay_ms: Some(1),
        partial_retry_max_chars: Some(1000),
        system_prompt_ids_json: String::new(),
        custom_header_scheme_id: String::new(),
        config_json: json!({ "snowcfg": snowcfg }).to_string(),
        source: "manual".into(),
        updated_at: String::new(),
        sort_order: 0,
    }
}

fn minimal_request(previous_response_id: Option<&str>) -> ResponsesApiRequest {
    ResponsesApiRequest {
        messages: Vec::new(),
        model: Some("test-model".into()),
        api_profile: None,
        conversation_id: Some("conv-cache-42".into()),
        previous_response_id: previous_response_id.map(str::to_string),
        directory_id: None,
        analysis_workspace_root: None,
        checkpoint_id: None,
        context_compaction: None,
        context_fold: None,
        resume_after_compaction: None,
        compaction_tail_messages: None,
        retry_failed_response: None,
        sub_agent_tools_json: None,
        sub_agent_system_prompt: None,
        sub_agent_config_profile: None,
        skip_context: Some(true),
        parse_inline_images: None,
        disable_tools: None,
        internal_recovery_prompt: None,
        goal_mode: None,
        worktree_mode: None,
        workflow_mode: None,
        thinking_strength: None,
        responses_fast_mode: None,
        remote_role_content: None,
        remote_include_global_rules: None,
        remote_override_builtin_prompt: None,
        execution_workspace_root: None,
        worktree_id: None,
        allowed_tools_json: None,
        plugin_tool_ids_json: None,
    }
}

fn sample_messages() -> Vec<ChatContextMessage> {
    vec![
        ChatContextMessage {
            role: "system".into(),
            origin: String::new(),
            content: "You are a helpful coding assistant.".into(),
            tool_results_json: None,
            thinking: None,
            thinking_blocks_json: None,
            content_blocks_json: None,
            tool_calls_json: None,
        },
        ChatContextMessage {
            role: "user".into(),
            origin: String::new(),
            content: "Hello!".into(),
            tool_results_json: None,
            thinking: None,
            thinking_blocks_json: None,
            content_blocks_json: None,
            tool_calls_json: None,
        },
    ]
}

#[tokio::test]
async fn chat_non_streaming_e2e_omits_stream_options_and_reads_cache_usage() {
    let response_json = json!({
        "id": "chatcmpl-e2e",
        "model": "test-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Chat answer",
                "reasoning_content": "Chat thought",
                "tool_calls": [{
                    "id": "call_chat_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": 150,
            "completion_tokens": 25,
            "prompt_tokens_details": {"cached_tokens": 80}
        }
    })
    .to_string();

    let (base_url, captured) = spawn_mock_server("application/json", response_json).await;
    let api_config = non_streaming_api_config("chat", &base_url, json!({}));
    let req = minimal_request(None);
    let payload = crate::chat::payload::build_chat_completions_payload(
        &sample_messages(),
        &PathBuf::from("."),
        &req,
        &api_config,
        None,
        &[],
        &[],
    )
    .expect("build chat payload");

    assert_eq!(payload["stream"], json!(false));
    assert!(payload.get("stream_options").is_none());

    let result = crate::chat::stream::collect_chat_completions_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{base_url}/v1/chat/completions"),
        "sk-test",
        &HashMap::new(),
        payload,
        &PluginToolGuard::empty(Protocol::Chat),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
    )
    .await
    .expect("collect chat non-streaming");

    let reqs = captured.lock().expect("lock").clone();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].body["stream"], json!(false));
    assert!(reqs[0].body.get("stream_options").is_none());
    assert_eq!(result.content, "Chat answer");
    assert_eq!(result.thinking, "Chat thought");
    assert_eq!(result.status, "tool_calls");
    assert_eq!(result.token_usage.input_tokens, 150);
    assert_eq!(result.token_usage.output_tokens, 25);
    assert_eq!(result.token_usage.cache_read_input_tokens, 80);
}

#[tokio::test]
async fn chat_non_streaming_e2e_handles_gateway_ignoring_stream_false() {
    let sse_body = concat!(
        "data: {\"id\":\"c2\",\"choices\":[{\"delta\":{\"content\":\"Fallback \"}}]}\n\n",
        "data: {\"id\":\"c2\",\"choices\":[{\"delta\":{\"content\":\"SSE\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();

    let (base_url, captured) = spawn_mock_server("text/event-stream", sse_body).await;
    let payload = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": false
    });

    let result = crate::chat::stream::collect_chat_completions_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{base_url}/v1/chat/completions"),
        "sk-test",
        &HashMap::new(),
        payload,
        &PluginToolGuard::empty(Protocol::Chat),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
    )
    .await
    .expect("collect chat sse fallback");

    assert_eq!(captured.lock().expect("lock").len(), 1);
    assert_eq!(result.content, "Fallback SSE");
    assert_eq!(result.status, "completed");
}

#[tokio::test]
async fn anthropic_non_streaming_e2e_preserves_prompt_cache_and_blocks() {
    let response_json = json!({
        "id": "msg_cache_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4",
        "content": [
            {"type": "thinking", "thinking": "Check cache", "signature": "sig-preserve-1"},
            {"type": "text", "text": "Anthropic answer"},
            {"type": "tool_use", "id": "toolu_1", "name": "grep", "input": {"pattern": "cache"}}
        ],
        "stop_reason": "tool_use",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 40,
            "cache_creation_input_tokens": 250,
            "cache_read_input_tokens": 500
        }
    })
    .to_string();

    let (base_url, captured) = spawn_mock_server("application/json", response_json).await;
    let api_config = non_streaming_api_config("anthropic", &base_url, json!({}));
    let req = minimal_request(None);
    let payload = crate::anthropic::payload::build_anthropic_payload(
        &sample_messages(),
        &PathBuf::from("."),
        &req,
        &api_config,
        None,
        &[],
        &[],
    )
    .expect("build anthropic payload");

    // Verify prompt-caching structure is fully preserved in non-streaming mode.
    assert_eq!(payload["stream"], json!(false));
    assert_eq!(
        payload["system"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert_eq!(
        payload["messages"][0]["content"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert!(payload["metadata"]["user_id"]
        .as_str()
        .is_some_and(|s| s.starts_with("user_")));

    let result = crate::anthropic::stream::collect_anthropic_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{base_url}/v1/messages"),
        "sk-test",
        &HashMap::new(),
        payload,
        &PluginToolGuard::empty(Protocol::Anthropic),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
        false,
    )
    .await
    .expect("collect anthropic non-streaming");

    assert_eq!(captured.lock().expect("lock").len(), 1);
    assert_eq!(result.content, "Anthropic answer");
    assert_eq!(result.thinking, "Check cache");
    assert_eq!(result.status, "tool_use");
    // Anthropic normalizes input_tokens = input + cache_creation + cache_read (100 + 250 + 500 = 850)
    assert_eq!(result.token_usage.input_tokens, 850);
    assert_eq!(result.token_usage.output_tokens, 40);
    assert_eq!(result.token_usage.cache_creation_input_tokens, 250);
    assert_eq!(result.token_usage.cache_read_input_tokens, 500);
    // Exact content blocks preserved for next-turn cache hit replay.
    let blocks: Value = serde_json::from_str(&result.content_blocks_json).expect("blocks json");
    assert_eq!(blocks.as_array().map(Vec::len), Some(3));
    assert_eq!(blocks[0]["signature"], json!("sig-preserve-1"));
}

#[tokio::test]
async fn anthropic_non_streaming_200_error_does_not_trigger_empty_response_retries() {
    let error_json = json!({
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad request"}
    })
    .to_string();

    let (base_url, captured) = spawn_mock_server("application/json", error_json).await;
    let payload = json!({
        "model": "claude-sonnet-4",
        "stream": false,
        "messages": [{"role": "user", "content": "Hi"}]
    });

    let result = crate::anthropic::stream::collect_anthropic_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{base_url}/v1/messages"),
        "sk-test",
        &HashMap::new(),
        payload,
        &PluginToolGuard::empty(Protocol::Anthropic),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
        false,
    )
    .await
    .expect("anthropic failed result");

    assert_eq!(captured.lock().expect("lock").len(), 1);
    assert_eq!(result.status, "failed");
    assert_eq!(
        result.failure.as_ref().and_then(|f| f.reason()).as_deref(),
        Some("bad request / invalid_request_error")
    );
}

#[tokio::test]
async fn responses_non_streaming_e2e_preserves_prompt_cache_key_and_isolates_reasoning() {
    let response_json = json!({
        "id": "resp_e2e_1",
        "object": "response",
        "status": "completed",
        "model": "gpt-5",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_e2e",
                "content": [{"type": "reasoning_text", "text": "Internal reasoning"}],
                "summary": [{"type": "summary_text", "text": "Brief summary"}],
                "encrypted_content": "enc_blob_123"
            },
            {
                "type": "message",
                "id": "msg_e2e",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Final answer only"}]
            },
            {
                "type": "function_call",
                "id": "fc_e2e",
                "call_id": "call_e2e",
                "name": "list_dir",
                "arguments": "{\"path\":\".\"}"
            }
        ],
        "usage": {
            "input_tokens": 300,
            "output_tokens": 55,
            "input_tokens_details": {"cached_tokens": 220}
        }
    })
    .to_string();

    let (base_url, captured) = spawn_mock_server("application/json", response_json).await;
    let api_config = non_streaming_api_config("responses", &base_url, json!({}));
    let req = minimal_request(None);
    let payload = crate::responses::payload::build_responses_payload(
        &sample_messages(),
        &PathBuf::from("."),
        &req,
        &api_config,
        None,
        &[],
        &[],
        "conv-cache-42",
    )
    .expect("build responses payload");

    assert_eq!(payload["stream"], json!(false));
    assert_eq!(payload["prompt_cache_key"], json!("conv-cache-42"));
    assert_eq!(payload["store"], json!(false));
    assert_eq!(payload["include"], json!(["reasoning.encrypted_content"]));

    let mut headers = HashMap::new();
    headers.insert("conversation_id".into(), "conv-cache-42".into());
    headers.insert("session_id".into(), "conv-cache-42".into());

    let result = crate::responses::stream::collect_streaming_response(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{base_url}/v1/responses"),
        "sk-test",
        &headers,
        payload,
        &PluginToolGuard::empty(Protocol::Responses),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
    )
    .await
    .expect("collect responses non-streaming");

    let reqs = captured.lock().expect("lock").clone();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].headers.get("conversation_id").map(String::as_str), Some("conv-cache-42"));
    assert_eq!(reqs[0].headers.get("session_id").map(String::as_str), Some("conv-cache-42"));
    assert_eq!(result.content, "Final answer only");
    assert_eq!(result.thinking, "Internal reasoning");
    assert_eq!(result.token_usage.cache_read_input_tokens, 220);
    let reasoning_items: Value =
        serde_json::from_str(&result.reasoning_items_json).expect("reasoning json");
    assert_eq!(reasoning_items[0]["encrypted_content"], json!("enc_blob_123"));
}

#[tokio::test]
async fn gemini_non_streaming_e2e_uses_generate_content_and_stops_on_200_error() {
    let ok_json = json!({
        "responseId": "gem_1",
        "modelVersion": "gemini-2.5-pro",
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [
                    {"text": "Gem thought", "thought": true, "thoughtSignature": "sig-gem"},
                    {"text": "Gem answer"}
                ]
            },
            "finishReason": "STOP"
        }],
        "usageMetadata": {
            "promptTokenCount": 90,
            "candidatesTokenCount": 20,
            "cachedContentTokenCount": 45
        }
    })
    .to_string();

    let (base_url, captured) = spawn_mock_server("application/json", ok_json).await;
    let api_config = non_streaming_api_config("gemini", &format!("{base_url}/v1beta"), json!({}));
    let endpoint = crate::gemini::payload::resolve_gemini_endpoint(
        &api_config,
        "gemini-2.5-pro",
        "gem-key",
    );
    assert!(endpoint.ends_with("/v1beta/models/gemini-2.5-pro:generateContent?key=gem-key"));

    let result = crate::gemini::stream::collect_gemini_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &endpoint,
        &HashMap::new(),
        json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}),
        &PluginToolGuard::empty(Protocol::Gemini),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
        false,
    )
    .await
    .expect("collect gemini non-streaming");

    let reqs = captured.lock().expect("lock").clone();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].path, "/v1beta/models/gemini-2.5-pro:generateContent?key=gem-key");
    assert_eq!(result.content, "Gem answer");
    assert_eq!(result.thinking, "Gem thought");
    assert_eq!(result.token_usage.cache_read_input_tokens, 45);
    assert!(result.thinking_blocks_json.contains("sig-gem"));

    // Verify HTTP 200 JSON error does NOT trigger empty-response retries.
    let err_json = json!({"error": {"code": 400, "message": "safety blocked"}}).to_string();
    let (err_base, err_captured) = spawn_mock_server("application/json", err_json).await;
    let err_result = crate::gemini::stream::collect_gemini_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{err_base}/v1beta/models/gemini-2.5-pro:generateContent"),
        &HashMap::new(),
        json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}),
        &PluginToolGuard::empty(Protocol::Gemini),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
        false,
    )
    .await
    .expect("gemini failed result");

    assert_eq!(err_captured.lock().expect("lock").len(), 1);
    assert_eq!(err_result.status, "failed");
    assert_eq!(
        err_result
            .failure
            .as_ref()
            .and_then(|f| f.reason())
            .as_deref(),
        Some("safety blocked / 400")
    );

    // Verify promptFeedback.blockReason = SAFETY does NOT trigger empty-response retries.
    let block_json = json!({
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 12, "totalTokenCount": 12}
    })
    .to_string();
    let (block_base, block_captured) = spawn_mock_server("application/json", block_json).await;
    let block_result = crate::gemini::stream::collect_gemini_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{block_base}/v1beta/models/gemini-2.5-pro:generateContent"),
        &HashMap::new(),
        json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}),
        &PluginToolGuard::empty(Protocol::Gemini),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
        false,
    )
    .await
    .expect("gemini blocked result");

    assert_eq!(block_captured.lock().expect("lock").len(), 1);
    assert_eq!(block_result.status, "safety");

    // Verify Gemini JSON array response with outer Antigravity envelope error also stops cleanly.
    let arr_err_json = json!([{"error": {"code": 403, "message": "permission denied"}, "response": {}}]).to_string();
    let (arr_base, arr_captured) = spawn_mock_server("application/json", arr_err_json).await;
    let arr_result = crate::gemini::stream::collect_gemini_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &format!("{arr_base}/v1internal:generateContent"),
        &HashMap::new(),
        json!({"request": {"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}}),
        &PluginToolGuard::empty(Protocol::Gemini),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
        false,
    )
    .await
    .expect("gemini array error result");

    assert_eq!(arr_captured.lock().expect("lock").len(), 1);
    assert_eq!(arr_result.status, "failed");
    assert!(arr_result
        .failure
        .as_ref()
        .and_then(|f| f.reason())
        .is_some_and(|r| r.contains("permission denied")));
}

#[tokio::test]
async fn interactions_non_streaming_e2e_preserves_previous_id_and_cached_usage() {
    let response_json = json!({
        "id": "int_e2e_2",
        "model": "gemini-2.5-flash",
        "status": "completed",
        "outputs": [
            {"type": "thought", "summary": [{"type": "text", "text": "Plan step"}]},
            {"type": "text", "text": "Interactions answer"}
        ],
        "usage": {
            "total_input_tokens": 120,
            "total_output_tokens": 18,
            "total_cached_tokens": 75
        }
    })
    .to_string();

    let (base_url, captured) = spawn_mock_server("application/json", response_json).await;
    let api_config = non_streaming_api_config("interactions", &base_url, json!({}));
    let endpoint = crate::interactions::payload::resolve_interactions_endpoint(&api_config, "k1");
    assert!(endpoint.ends_with("/v1beta/interactions?key=k1"));
    assert!(!endpoint.contains("alt=sse"));

    let req = minimal_request(Some("int_e2e_1"));
    let payload = crate::interactions::payload::build_interactions_payload(
        &sample_messages(),
        &PathBuf::from("."),
        &req,
        &api_config,
        None,
        &[],
        &[],
    )
    .expect("build interactions payload");
    assert_eq!(payload["stream"], json!(false));
    assert_eq!(payload["previous_interaction_id"], json!("int_e2e_1"));

    let result = crate::interactions::stream::collect_interactions_stream(
        &direct_http_client(),
        PathBuf::from("nonexistent.db"),
        &endpoint,
        &HashMap::new(),
        payload,
        &PluginToolGuard::empty(Protocol::Interactions),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
    )
    .await
    .expect("collect interactions non-streaming");

    let reqs = captured.lock().expect("lock").clone();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].path, "/v1beta/interactions?key=k1");
    assert_eq!(result.id, "int_e2e_2");
    assert_eq!(result.content, "Interactions answer");
    assert_eq!(result.thinking, "Plan step");
    assert_eq!(result.token_usage.cache_read_input_tokens, 75);
}

#[tokio::test]
async fn chat_non_streaming_waits_past_stream_idle_timeout_without_cutoff() {
    use std::time::Duration;

    let response_json = json!({
        "id": "chatcmpl-slow",
        "model": "test-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Delayed non-stream answer"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
    })
    .to_string();

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let request_count = Arc::new(Mutex::new(0usize));
    let count_bg = Arc::clone(&request_count);

    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf).await;
            *count_bg.lock().expect("lock count") += 1;
            // Exceed the 1s stream_idle_timeout_sec before replying: non-streaming
            // must wait without client-side truncation.
            tokio::time::sleep(Duration::from_millis(1250)).await;
            let http_response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_json.len(),
                response_json
            );
            let _ = stream.write_all(http_response.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });

    let client = crate::api::http_client::apply_non_streaming_keep_alive(
        reqwest::Client::builder().no_proxy(),
        Some(crate::api::http_client::DEFAULT_NON_STREAM_KEEP_ALIVE_SEC),
    )
    .build()
    .expect("build keep-alive client");

    let payload = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Think slowly"}],
        "stream": false
    });

    let result = crate::chat::stream::collect_chat_completions_stream(
        &client,
        PathBuf::from("nonexistent.db"),
        &format!("http://{addr}/v1/chat/completions"),
        "sk-test",
        &HashMap::new(),
        payload,
        &PluginToolGuard::empty(Protocol::Chat),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        1,
    )
    .await
    .expect("slow non-streaming response should not time out");

    assert_eq!(*request_count.lock().expect("lock count"), 1);
    assert_eq!(result.content, "Delayed non-stream answer");
    assert_eq!(result.status, "completed");
}

#[tokio::test]
async fn chat_non_streaming_cancels_promptly_while_waiting_for_response() {
    use std::time::{Duration, Instant};

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let server_handle = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf).await;
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    });

    let client = crate::api::http_client::apply_non_streaming_keep_alive(
        reqwest::Client::builder().no_proxy(),
        Some(crate::api::http_client::DEFAULT_NON_STREAM_KEEP_ALIVE_SEC),
    )
    .build()
    .expect("build keep-alive client");

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(60)).await;
        cancel_trigger.cancel();
    });

    let started = Instant::now();
    let result = crate::chat::stream::collect_chat_completions_stream(
        &client,
        PathBuf::from("nonexistent.db"),
        &format!("http://{addr}/v1/chat/completions"),
        "sk-test",
        &HashMap::new(),
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hold open"}],
            "stream": false
        }),
        &PluginToolGuard::empty(Protocol::Chat),
        StreamSink::new(None),
        &cancel,
        &fast_retry_options(),
        1,
    )
    .await
    .expect("cancelled non-streaming request should resolve cleanly");

    server_handle.abort();
    assert_eq!(result.status, "cancelled");
    assert!(!result.is_streaming);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "cancellation should return promptly, took {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn chat_non_streaming_surfaces_unexpected_200_html_body_after_retries() {
    let html_body = "<html><body>502 Bad Gateway from relay</body></html>".to_string();
    let (base_url, captured) = spawn_mock_server("text/html", html_body).await;
    let payload = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": false
    });

    let err = crate::chat::stream::collect_chat_completions_stream(
        &direct_http_client(),
        std::env::temp_dir()
            .join("snow-non-streaming-test-missing-dir")
            .join("nonexistent.db"),
        &format!("{base_url}/v1/chat/completions"),
        "sk-test",
        &HashMap::new(),
        payload,
        &PluginToolGuard::empty(Protocol::Chat),
        StreamSink::new(None),
        &CancellationToken::new(),
        &fast_retry_options(),
        30,
    )
    .await
    .err()
    .expect("200 HTML body should fail after retries");

    assert_eq!(captured.lock().expect("lock").len(), 3);
    assert!(
        err.reason.contains("502 Bad Gateway from relay"),
        "error should include raw body preview, got: {}",
        err.reason
    );
}

