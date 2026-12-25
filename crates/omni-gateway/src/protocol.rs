use super::*;
use axum::Extension;
use axum::response::sse::{Event, Sse};
use futures_util::StreamExt;
use omni_core::{UnifiedChatRequest, UnifiedChatResponse};
use omni_storage::AppUsageDelta;
use std::convert::Infallible;

pub async fn models(State(app): State<App>, Extension(user): Extension<auth::Principal>) -> Api {
    let list = app
        .db
        .list("models")?
        .into_iter()
        .filter(|m| !app.is_model_disabled(m))
        .filter(|m| {
            m["id"]
                .as_str()
                .is_some_and(|mid| user.enforce_allowlist("allowed_models", mid).is_ok())
        })
        .map(|m| {
            json!({"id":m["id"],"object":"model","created":m["created"].as_u64().unwrap_or_default(),"owned_by":"omni"})
        })
        .collect::<Vec<_>>();
    Ok(Json(json!({"object":"list","data":list})))
}
pub async fn embed(
    State(app): State<App>,
    Extension(user): Extension<auth::Principal>,
    Json(v): Json<Value>,
) -> Api {
    let model = field(&v, "model")?;
    user.enforce_allowlist("allowed_models", model)?;
    let texts: Vec<String> = if let Some(s) = v["input"].as_str() {
        vec![s.to_owned()]
    } else {
        serde_json::from_value(v["input"].clone()).context("expected text array")?
    };
    if texts.is_empty() {
        return Err(anyhow::anyhow!("empty input").into());
    }
    let vectors = app.vectors(Some(model), &texts).await?;
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| json!({"index":index,"object":"embedding","embedding":embedding}))
        .collect::<Vec<_>>();
    Ok(Json(
        json!({"model":model,"object":"list","data":data,"usage":{"prompt_tokens":0,"total_tokens":0}}),
    ))
}
fn event(data: Value) -> Event {
    Event::default()
        .event(data["type"].as_str().unwrap_or("error"))
        .data(data.to_string())
}
fn chunk(model: &str, mid: &str, delta: Value, stop: Value) -> Event {
    Event::default().data(json!({"id":mid,"object":"chat.completion.chunk","model":model,"created":now(),"choices":[{"index":0,"delta":delta,"finish_reason":stop}]}).to_string())
}
pub async fn chat(
    State(app): State<App>,
    Extension(user): Extension<auth::Principal>,
    uri: axum::extract::OriginalUri,
    Json(v): Json<Value>,
) -> Result<Response, Error> {
    let anth = uri.path().ends_with("/messages");
    let req = UnifiedChatRequest::parse(&v)?;
    user.enforce_allowlist("allowed_models", &req.model)?;
    let response = app.chat(json!(req)).await?;
    let mid = format!("{}{}", if anth { "msg_" } else { "chatcmpl-" }, id());
    let model = req.model;
    if !req.stream {
        let output = response
            .json::<UnifiedChatResponse>()
            .await
            .context("invalid worker response")
            .map_err(Error::upstream)?;
        if !user.is_admin() {
            app.record_usage(
                &user.id,
                "chat",
                AppUsageDelta {
                    input_tokens: output.input_tokens,
                    output_tokens: output.output_tokens,
                    ..Default::default()
                },
            );
        }
        return Ok(Json(output.render(&model, &mid, anth)).into_response());
    }
    let stream = async_stream::stream! {
    if anth{
    yield Ok::<_,Infallible>(event(json!({"type":"message_start","message":{"type":"message","id":mid,"model":model,"role":"assistant","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}})));
    yield Ok(event(json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})));
    }else{yield Ok(chunk(&model,&mid,json!({"role":"assistant","content":""}),Value::Null));}
    // Worker framing is NDJSON. A UTF-8 scalar or a line may span network chunks.
    let mut upstream=response.bytes_stream();
    let mut buf=vec![];
    let mut failed=false;
    let mut err_msg=String::from("upstream stream interrupted");
    let mut output_tokens=0;
    'read: while let Some(bytes)=upstream.next().await{
    let Ok(bytes)=bytes else{
        tracing::warn!(model = %model, mid = %mid, "streaming chat upstream byte stream error");
        failed=true;
        break;
    };
    buf.extend_from_slice(&bytes);
    while let Some(end)=buf.iter().position(|&b|b==b'\n'){
    let line=buf.drain(..=end).collect::<Vec<_>>();
    if line.iter().all(|b|b.is_ascii_whitespace()){continue;}
    let Ok(v)=serde_json::from_slice::<Value>(&line)else{
        tracing::warn!(model = %model, mid = %mid, "streaming chat received malformed NDJSON chunk");
        failed=true;
        break 'read;
    };
    if let Some(err)=v.get("error"){
        err_msg=err
            .as_str()
            .or_else(||err["message"].as_str())
            .map(str::to_owned)
            .unwrap_or_else(||err.to_string());
        tracing::warn!(model = %model, mid = %mid, error = %err_msg, "streaming chat worker reported error");
        failed=true;
        break 'read;
    }
    if let Some(count)=v["output_tokens"].as_u64(){output_tokens=count}
    if let Some(text)=v["text"].as_str(){
    if anth{yield Ok(event(json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}})));}
    else{yield Ok(chunk(&model,&mid,json!({"content":text}),Value::Null));}
    }
    }
    if buf.len()>8_388_608{
        tracing::warn!(model = %model, mid = %mid, buf_bytes = buf.len(), "streaming chat exceeded chunk buffer limit");
        failed=true;
        break;
    }
    }
    if failed||!buf.iter().all(|b|b.is_ascii_whitespace()){
        if anth {
            yield Ok(event(json!({"type":"error","error":{"type":"api_error","message":err_msg}})));
        } else {
            yield Ok(Event::default().data(json!({"error":{"type":"server_error","message":err_msg}}).to_string()));
            yield Ok(Event::default().data("[DONE]"));
        }
    }else if anth{
    yield Ok(event(json!({"type":"content_block_stop","index":0})));
    yield Ok(event(json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":output_tokens}})));
    yield Ok(event(json!({"type":"message_stop"})));
    }else{
    yield Ok(chunk(&model,&mid,json!({}),json!("stop")));
    yield Ok(Event::default().data("[DONE]"));
    }
    };
    Ok(Sse::new(stream)
        .keep_alive(Default::default())
        .into_response())
}
