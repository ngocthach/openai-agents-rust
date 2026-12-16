//! Optional limits on how far a voice pipeline's speech synthesis runs ahead: how many
//! text-to-speech calls run at once, and how much unread audio may wait before new calls pause.
#![cfg(feature = "voice")]

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use openai_agents_sdk::voice::testing::{FakeSTTModel, FakeVoiceWorkflow, pcm16_bytes};
use openai_agents_sdk::voice::{
    AudioByteStream, AudioData, AudioInput, StreamedAudioInput, TTSModel, TTSModelSettings,
    VoicePipeline, VoicePipelineConfig, VoiceStreamEvent,
};
use openai_agents_sdk::{AgentsError, Result};

/// Speaks each segment as one sample per character after a short delay, recording how many
/// calls started and how many ran at once. A segment named `fail` fails, after a longer delay.
#[derive(Debug, Default)]
struct CountingTts {
    started: AtomicUsize,
    running: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

#[async_trait]
impl TTSModel for CountingTts {
    fn model_name(&self) -> &str {
        "counting-tts"
    }

    async fn run(&self, text: &str, _settings: &TTSModelSettings) -> Result<AudioByteStream> {
        self.started.fetch_add(1, Ordering::SeqCst);
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        let delay = if text == "fail" { 120 } else { 40 };
        tokio::time::sleep(Duration::from_millis(delay)).await;
        self.running.fetch_sub(1, Ordering::SeqCst);
        if text == "fail" {
            return Err(AgentsError::other("tts-failure"));
        }
        let samples = vec![1i16; text.len()];
        Ok(futures::stream::iter(vec![Ok(pcm16_bytes(&samples))]).boxed())
    }
}

fn strings(segments: &[&str]) -> Vec<String> {
    segments.iter().map(|s| s.to_string()).collect()
}

fn pipeline(tts: Arc<CountingTts>, segments: &[&str]) -> VoicePipeline {
    pipeline_with(
        tts,
        FakeVoiceWorkflow::new().with_turn(strings(segments)),
        TTSModelSettings::default(),
    )
}

/// Every segment is spoken as its own call: the splitter hands back the whole text.
fn pipeline_with(
    tts: Arc<CountingTts>,
    workflow: FakeVoiceWorkflow,
    settings: TTSModelSettings,
) -> VoicePipeline {
    let settings =
        settings.with_text_splitter(Arc::new(|text: &str| (text.to_string(), String::new())));
    let config = VoicePipelineConfig::default()
        .with_tracing_disabled(true)
        .with_tts_settings(settings);
    VoicePipeline::new(Arc::new(workflow))
        .with_stt_model(Arc::new(
            FakeSTTModel::new().with_transcription("user input"),
        ))
        .with_tts_model(tts)
        .with_config(config)
}

/// Every audio sample count, in order, and the error the stream ended with.
async fn drain(
    result: &mut openai_agents_sdk::voice::StreamedAudioResult,
) -> (Vec<usize>, Option<String>) {
    let mut audio = Vec::new();
    let mut error = None;
    let mut stream = std::pin::pin!(result.stream());
    let collect = async {
        while let Some(event) = stream.next().await {
            match event {
                VoiceStreamEvent::Audio(AudioData::Int16(samples)) => audio.push(samples.len()),
                VoiceStreamEvent::Error(e) => error = Some(e.to_string()),
                _ => {}
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(10), collect)
        .await
        .expect("the stream ends");
    (audio, error)
}

fn limit(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// Python's `test_limits_preserve_audio_order` and
/// `test_omitted_limits_allow_producer_to_finish_before_reading`.
#[tokio::test]
async fn concurrent_calls_are_capped_and_audio_stays_in_order() {
    let segments = ["a", "bb", "ccc", "dddd"];

    let unlimited = Arc::new(CountingTts::default());
    let mut result = pipeline(unlimited.clone(), &segments)
        .run(AudioInput::new(vec![0i16; 2]))
        .await
        .unwrap();
    // Without limits, synthesis runs to the end before anyone reads.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(unlimited.started.load(Ordering::SeqCst), 4);
    let (audio, error) = drain(&mut result).await;
    assert_eq!(error, None);
    assert_eq!(audio, [1, 2, 3, 4]);
    assert!(
        unlimited.peak.load(Ordering::SeqCst) > 1,
        "unlimited calls overlap"
    );

    for cap in [1, 2] {
        let tts = Arc::new(CountingTts::default());
        let mut result = pipeline(tts.clone(), &segments)
            .with_max_concurrent_tts_calls(limit(cap))
            .run(AudioInput::new(vec![0i16; 2]))
            .await
            .unwrap();
        let (audio, error) = drain(&mut result).await;
        assert_eq!(error, None);
        assert_eq!(audio, [1, 2, 3, 4], "cap {cap}");
        assert_eq!(tts.peak.load(Ordering::SeqCst), cap, "cap {cap}");
    }
}

/// Unread audio pauses new calls until the consumer reads it.
#[tokio::test]
async fn unread_audio_pauses_new_calls_until_it_is_read() {
    let tts = Arc::new(CountingTts::default());
    let mut result = pipeline(tts.clone(), &["a", "bb", "ccc"])
        .with_max_buffered_audio_bytes(limit(1))
        .run(AudioInput::new(vec![0i16; 2]))
        .await
        .unwrap();

    // Nobody reads: the first segment's audio is buffered and no second call starts.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(tts.started.load(Ordering::SeqCst), 1);

    let (audio, error) = drain(&mut result).await;
    assert_eq!(error, None);
    assert_eq!(audio, [1, 2, 3]);
    assert_eq!(tts.started.load(Ordering::SeqCst), 3);
    assert_eq!(
        tts.peak.load(Ordering::SeqCst),
        1,
        "a byte threshold alone runs one call at a time"
    );
}

/// The threshold counts audio as the consumer receives it, after the transform.
#[tokio::test]
async fn the_buffer_threshold_counts_transformed_audio() {
    // One raw sample (2 bytes) is under the 3-byte threshold; transformed to 4 samples it is not.
    let quadruple = Arc::new(|audio: AudioData| match audio {
        AudioData::Int16(samples) => AudioData::Int16(samples.repeat(4)),
        other => other,
    });
    let tts = Arc::new(CountingTts::default());
    let mut result = pipeline_with(
        tts.clone(),
        FakeVoiceWorkflow::new().with_turn(strings(&["a", "bb"])),
        TTSModelSettings::default().with_transform_data(quadruple),
    )
    .with_max_buffered_audio_bytes(limit(3))
    .run(AudioInput::new(vec![0i16; 2]))
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(tts.started.load(Ordering::SeqCst), 1);
    let (audio, error) = drain(&mut result).await;
    assert_eq!(error, None);
    assert_eq!(audio, [4, 8]);
}

/// Python's `test_tts_failure_stops_admission` with an intro: a failure while speaking the
/// workflow's intro stops synthesis too.
#[tokio::test]
async fn a_failed_intro_segment_stops_synthesis() {
    let tts = Arc::new(CountingTts::default());
    let workflow = FakeVoiceWorkflow::new()
        .with_start(strings(&["fail", "never"]))
        .with_turn(strings(&["spoken"]));
    // The intro is spoken by streamed sessions, before the first turn.
    let mut result = pipeline_with(tts.clone(), workflow, TTSModelSettings::default())
        .with_stt_model(Arc::new(
            FakeSTTModel::new().with_session(strings(&["hello"])),
        ))
        .with_max_concurrent_tts_calls(limit(1))
        .run(StreamedAudioInput::new())
        .await
        .unwrap();
    let (audio, error) = drain(&mut result).await;
    assert!(audio.is_empty());
    assert!(
        error
            .expect("the failure is reported")
            .contains("tts-failure")
    );
    assert_eq!(tts.started.load(Ordering::SeqCst), 1);
}

/// A failed segment releases a producer waiting for room, and no further call starts, even
/// before anyone reads the stream (reading it ends the producer as the error is delivered).
#[tokio::test]
async fn a_failed_segment_stops_a_waiting_producer() {
    let tts = Arc::new(CountingTts::default());
    let mut result = pipeline(tts.clone(), &["fail", "never", "spoken"])
        .with_max_concurrent_tts_calls(limit(1))
        .run(AudioInput::new(vec![0i16; 2]))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(tts.started.load(Ordering::SeqCst), 1);
    let (audio, error) = drain(&mut result).await;
    assert!(audio.is_empty());
    assert!(
        error
            .expect("the failure is reported")
            .contains("tts-failure")
    );
    assert_eq!(tts.started.load(Ordering::SeqCst), 1);
}
