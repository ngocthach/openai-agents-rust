//! `gpt-realtime-2.1-mini`, the default text-to-speech model, speaks each segment over its own
//! Realtime WebSocket; other model names keep using the Speech API.
#![cfg(feature = "voice")]
// The handshake callback's error type is tungstenite's own HTTP response.
#![allow(clippy::result_large_err)]

use std::time::Duration;

use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use openai_agents_sdk::models::OpenAIClient;
use openai_agents_sdk::voice::models::REALTIME_TTS_MODEL;
use openai_agents_sdk::voice::{
    DEFAULT_TTS_MODEL, OpenAITTSModel, OpenAIVoiceModelProvider, TTSModel, TTSModelSettings,
    TTSVoice, VoiceModelProvider,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};

/// How the scripted server answers.
#[derive(Clone, Copy, PartialEq)]
enum Script {
    Speak,
    RejectConfiguration,
    FinishWithoutAudio,
    IncompleteAfterAudio,
}

/// One connection: records the handshake path and every frame the client sent.
async fn server(script: Script) -> (String, mpsc::UnboundedReceiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (seen, received) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let path_seen = seen.clone();
        let mut ws =
            tokio_tungstenite::accept_hdr_async(socket, move |req: &Request, resp: Response| {
                let _ = path_seen.send(req.uri().to_string());
                Ok(resp)
            })
            .await
            .unwrap();
        let update = loop {
            match ws.next().await {
                Some(Ok(Message::Text(text))) => break text.to_string(),
                Some(Ok(_)) => continue,
                _ => return,
            }
        };
        let _ = seen.send(update);
        if script == Script::RejectConfiguration {
            let _ = ws
                .send(Message::text(json!({"type": "error"}).to_string()))
                .await;
            return;
        }
        // Nothing may be sent before the configuration is accepted: hold the acceptance and
        // drop the connection (failing the speech) if the client sends anything meanwhile.
        if tokio::time::timeout(Duration::from_millis(200), ws.next())
            .await
            .is_ok()
        {
            return;
        }
        ws.send(Message::text(
            json!({"type": "session.updated"}).to_string(),
        ))
        .await
        .unwrap();
        let create = loop {
            match ws.next().await {
                Some(Ok(Message::Text(text))) => break text.to_string(),
                Some(Ok(_)) => continue,
                _ => return,
            }
        };
        let _ = seen.send(create);
        if matches!(script, Script::Speak | Script::IncompleteAfterAudio) {
            for chunk in [&[1u8, 0, 2, 0][..], &[3, 0][..]] {
                let delta = base64::engine::general_purpose::STANDARD.encode(chunk);
                ws.send(Message::text(
                    json!({"type": "response.output_audio.delta", "delta": delta}).to_string(),
                ))
                .await
                .unwrap();
            }
        }
        let status = if script == Script::IncompleteAfterAudio {
            "incomplete"
        } else {
            "completed"
        };
        ws.send(Message::text(
            json!({"type": "response.done", "response": {"status": status}}).to_string(),
        ))
        .await
        .unwrap();
        // Hold the connection until the client goes away.
        while ws.next().await.is_some() {}
    });
    (format!("ws://{addr}/v1"), received)
}

fn model(url: &str) -> OpenAITTSModel {
    OpenAITTSModel::new(
        REALTIME_TTS_MODEL,
        OpenAIClient::new("sk-test").with_websocket_base_url(url),
    )
}

async fn speak(model: &OpenAITTSModel, settings: &TTSModelSettings) -> Result<Vec<u8>, String> {
    let mut stream = model
        .run("Hello there.", settings)
        .await
        .map_err(|e| e.to_string())?;
    let mut audio = Vec::new();
    let collect = async {
        while let Some(chunk) = stream.next().await {
            audio.extend_from_slice(&chunk.map_err(|e| e.to_string())?);
        }
        Ok::<_, String>(())
    };
    tokio::time::timeout(Duration::from_secs(10), collect)
        .await
        .expect("the speech stream ends")?;
    Ok(audio)
}

/// Python's `test_realtime_speech_streams_pcm_and_keeps_settings` and
/// `test_realtime_speech_waits_for_session_acceptance`: the response is requested only after
/// the server accepted the session configuration.
#[tokio::test]
async fn the_realtime_model_speaks_one_segment_per_connection() {
    let (url, mut seen) = server(Script::Speak).await;
    let settings = TTSModelSettings::default()
        .with_voice(TTSVoice::Marin)
        .with_speed(1.25);
    let audio = speak(&model(&url), &settings).await.expect("spoken");
    assert_eq!(audio, [1, 0, 2, 0, 3, 0]);

    let path = seen.recv().await.unwrap();
    assert!(path.starts_with("/v1/realtime?"), "{path}");
    assert!(
        path.contains(&format!("model={REALTIME_TTS_MODEL}")),
        "{path}"
    );

    let update: Value = serde_json::from_str(&seen.recv().await.unwrap()).unwrap();
    assert_eq!(update["type"], "session.update");
    assert_eq!(update["session"]["type"], "realtime");
    let output = &update["session"]["audio"]["output"];
    assert_eq!(
        output["format"],
        json!({"type": "audio/pcm", "rate": 24000})
    );
    assert_eq!(output["voice"], "marin");
    assert_eq!(output["speed"], 1.25);

    let create: Value = serde_json::from_str(&seen.recv().await.unwrap()).unwrap();
    assert_eq!(create["type"], "response.create");
    assert_eq!(create["response"]["output_modalities"], json!(["audio"]));
    let instructions = create["response"]["instructions"].as_str().unwrap();
    assert!(
        instructions.starts_with("Read the user text aloud verbatim."),
        "{instructions}"
    );
    assert!(
        instructions.ends_with(&settings.instructions),
        "{instructions}"
    );
    assert_eq!(
        create["response"]["input"],
        json!([{"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": "Hello there."}]}])
    );
}

/// Python's `test_realtime_speech_rejects_incomplete_audio`.
#[tokio::test]
async fn a_rejected_configuration_or_a_response_without_audio_fails() {
    let (url, _seen) = server(Script::RejectConfiguration).await;
    let error = speak(&model(&url), &TTSModelSettings::default())
        .await
        .unwrap_err();
    assert!(
        error.contains("rejected the speech configuration"),
        "{error}"
    );

    for script in [Script::FinishWithoutAudio, Script::IncompleteAfterAudio] {
        let (url, _seen) = server(script).await;
        let error = speak(&model(&url), &TTSModelSettings::default())
            .await
            .unwrap_err();
        assert!(error.contains("did not complete"), "{error}");
    }
}

/// Python's `test_realtime_speech_rejects_unsupported_settings`: voices and speeds Realtime does
/// not support are refused before connecting.
#[tokio::test]
async fn unsupported_voices_and_speeds_are_refused_before_connecting() {
    // Nothing listens here: a connection attempt would fail with a different error.
    let unreachable = model("ws://127.0.0.1:9/v1");
    for voice in [TTSVoice::Fable, TTSVoice::Onyx, TTSVoice::Nova] {
        let settings = TTSModelSettings::default().with_voice(voice);
        let error = speak(&unreachable, &settings).await.unwrap_err();
        assert!(error.contains("Choose a Realtime voice"), "{error}");
    }
    for speed in [0.2, 1.6] {
        let settings = TTSModelSettings::default().with_speed(speed);
        let error = speak(&unreachable, &settings).await.unwrap_err();
        assert!(error.contains("between 0.25 and 1.5"), "{error}");
    }
}

#[test]
fn the_default_speech_model_is_the_realtime_one() {
    assert_eq!(DEFAULT_TTS_MODEL, REALTIME_TTS_MODEL);
    let provider = OpenAIVoiceModelProvider::new();
    assert_eq!(
        provider.get_tts_model(None).model_name(),
        REALTIME_TTS_MODEL
    );
    assert_eq!(
        provider.get_tts_model(Some("my-deployment")).model_name(),
        "my-deployment"
    );
}
