//! Thin wrapper around whisper-rs (whisper.cpp).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use whisper_rs::{
    get_lang_str, FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters,
};

use crate::output::Segment;

#[derive(Clone, Debug)]
pub struct Options {
    pub model_path: PathBuf,
    /// Whisper language code ("it", "en", ...) or "auto"
    pub language: String,
    pub translate_to_english: bool,
    pub initial_prompt: String,
    /// 1 = greedy, >1 = beam search
    pub beam_size: i32,
    pub temperature: f32,
    pub no_speech_threshold: f32,
    pub condition_on_previous_text: bool,
    pub threads: i32,
    pub use_gpu: bool,
    /// 0 = off. Otherwise split segments to at most this many characters (good for subtitles).
    pub max_segment_chars: i32,
}

pub struct TranscribeResult {
    pub segments: Vec<Segment>,
    pub language: String,
}

/// Which GPU backend this binary was compiled with.
pub fn backend_name() -> &'static str {
    if cfg!(feature = "cuda") {
        "CUDA (NVIDIA GPU)"
    } else if cfg!(feature = "vulkan") {
        "Vulkan (GPU)"
    } else {
        "CPU only"
    }
}

pub fn gpu_compiled_in() -> bool {
    cfg!(feature = "cuda") || cfg!(feature = "vulkan")
}

pub fn load_context(
    path: &PathBuf,
    want_gpu: bool,
    on_status: &dyn Fn(String),
) -> Result<WhisperContext, String> {
    let path_str = path.to_string_lossy().to_string();
    if want_gpu && gpu_compiled_in() {
        let mut p = WhisperContextParameters::default();
        p.use_gpu(true);
        match WhisperContext::new_with_params(&path_str, p) {
            Ok(c) => return Ok(c),
            Err(e) => on_status(format!("GPU initialisation failed ({e}); falling back to CPU...")),
        }
    }
    let mut p = WhisperContextParameters::default();
    p.use_gpu(false);
    WhisperContext::new_with_params(&path_str, p)
        .map_err(|e| format!("Cannot load model '{}': {e}", path.display()))
}

pub fn transcribe(
    ctx: &WhisperContext,
    audio: &[f32],
    opts: &Options,
    cancel: Arc<AtomicBool>,
    progress_tx: impl Fn(f32) + 'static,
    segment_tx: impl Fn(String) + 'static,
) -> Result<TranscribeResult, String> {
    let mut state = ctx.create_state().map_err(|e| format!("Cannot create Whisper state: {e}"))?;

    let mut params = if opts.beam_size > 1 {
        FullParams::new(SamplingStrategy::BeamSearch { beam_size: opts.beam_size, patience: -1.0 })
    } else {
        FullParams::new(SamplingStrategy::Greedy { best_of: 1 })
    };

    let lang = opts.language.clone();
    params.set_language(Some(lang.as_str()));
    params.set_translate(opts.translate_to_english);
    params.set_n_threads(opts.threads.max(1));
    params.set_temperature(opts.temperature);
    params.set_no_speech_thold(opts.no_speech_threshold);
    params.set_no_context(!opts.condition_on_previous_text);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_special(false);
    params.set_print_timestamps(false);
    if !opts.initial_prompt.trim().is_empty() {
        params.set_initial_prompt(opts.initial_prompt.trim());
    }
    if opts.max_segment_chars > 0 {
        params.set_token_timestamps(true);
        params.set_max_len(opts.max_segment_chars);
        params.set_split_on_word(true);
    }

    params.set_progress_callback_safe(move |p: i32| progress_tx(p as f32 / 100.0));
    params.set_segment_callback_safe(move |d: whisper_rs::SegmentCallbackData| {
        segment_tx(d.text.trim().to_string())
    });
    let c2 = cancel.clone();
    params.set_abort_callback_safe(move || c2.load(Ordering::Relaxed));

    state.full(params, audio).map_err(|e| {
        if cancel.load(Ordering::Relaxed) {
            "Cancelled".to_string()
        } else {
            format!("Transcription failed: {e}")
        }
    })?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }

    let detected = get_lang_str(state.full_lang_id_from_state())
        .unwrap_or("unknown")
        .to_string();
    let language = if opts.language == "auto" { detected } else { opts.language.clone() };

    let mut segments = Vec::new();
    for seg in state.as_iter() {
        let text = seg.to_str_lossy().map_err(|e| format!("Cannot read segment: {e}"))?;
        // whisper.cpp timestamps are in units of 10 ms
        segments.push(Segment {
            start_ms: seg.start_timestamp() * 10,
            end_ms: seg.end_timestamp() * 10,
            text: text.to_string(),
        });
    }
    Ok(TranscribeResult { segments, language })
}
