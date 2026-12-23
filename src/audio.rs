//! Audio loading: decode any supported file with symphonia, mix down to mono,
//! resample to 16 kHz (what Whisper expects). Resampling is streamed so a long
//! recording never needs a second full-size copy in memory.

use std::fs::File;
use std::path::Path;

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub const TARGET_RATE: u32 = 16_000;

/// Windowed-sinc streaming resampler (mono, f32).
struct StreamResampler {
    step: f64,       // input samples per output sample
    half_width: f64, // filter half width, in input samples
    table: Vec<f32>, // filter response sampled at 1/OS input-sample spacing
    buf: Vec<f32>,
    next_out: u64, // index of the next output sample to produce
    consumed: u64, // input samples already dropped from the front of `buf`
}

const OS: usize = 256; // table oversampling
const ZEROS: f64 = 10.0; // sinc zero crossings on each side

impl StreamResampler {
    fn new(rate_in: u32, rate_out: u32) -> Self {
        let step = rate_in as f64 / rate_out as f64;
        let scale = step.max(1.0);
        let half_width = ZEROS * scale;
        // cutoff in cycles per input sample (slightly below Nyquist of the lower rate)
        let fc = 0.5 * (1.0 / scale) * 0.96;
        let n = (half_width * OS as f64).ceil() as usize + 2;
        let mut table = Vec::with_capacity(n);
        for i in 0..n {
            let x = i as f64 / OS as f64;
            let t = x / half_width;
            let v = if t >= 1.0 {
                0.0
            } else {
                let arg = 2.0 * std::f64::consts::PI * fc * x;
                let sinc = if arg.abs() < 1e-12 { 1.0 } else { arg.sin() / arg };
                // Blackman window
                let w = 0.42
                    + 0.5 * (std::f64::consts::PI * t).cos()
                    + 0.08 * (2.0 * std::f64::consts::PI * t).cos();
                2.0 * fc * sinc * w
            };
            table.push(v as f32);
        }
        Self { step, half_width, table, buf: Vec::new(), next_out: 0, consumed: 0 }
    }

    #[inline]
    fn sample_at(&self, p: f64) -> f32 {
        let lo = (p - self.half_width).floor() as i64 + 1;
        let hi = (p + self.half_width).floor() as i64;
        let mut acc = 0.0f32;
        let len = self.buf.len() as i64;
        for j in lo.max(0)..=hi.min(len - 1) {
            let d = (j as f64 - p).abs() * OS as f64;
            let i = d as usize;
            let frac = (d - i as f64) as f32;
            let h = self.table[i] * (1.0 - frac) + self.table[i + 1] * frac;
            acc += self.buf[j as usize] * h;
        }
        acc
    }

    /// Position of the next output sample, relative to buf[0].
    #[inline]
    fn rel_pos(&self) -> f64 {
        self.next_out as f64 * self.step - self.consumed as f64
    }

    fn run(&mut self, out: &mut Vec<f32>) {
        let limit = self.buf.len() as f64;
        while self.rel_pos() + self.half_width < limit {
            let p = self.rel_pos();
            out.push(self.sample_at(p));
            self.next_out += 1;
        }
        let drop = ((self.rel_pos() - self.half_width).floor().max(0.0)) as usize;
        let drop = drop.min(self.buf.len());
        if drop > 0 {
            self.buf.drain(..drop);
            self.consumed += drop as u64;
        }
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.buf.extend_from_slice(input);
        self.run(out);
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        let total_real = (self.buf.len() as u64 + self.consumed) as f64;
        let pad = self.half_width.ceil() as usize + 2;
        self.buf.extend(std::iter::repeat(0.0).take(pad));
        let limit = self.buf.len() as f64;
        loop {
            let p = self.rel_pos();
            if self.next_out as f64 * self.step >= total_real || p + self.half_width >= limit {
                break;
            }
            out.push(self.sample_at(p));
            self.next_out += 1;
        }
    }
}

/// Decode `path` to 16 kHz mono f32 samples. `progress` gets a 0..1 estimate (if the duration is known).
pub fn load_audio_16k_mono(
    path: &Path,
    cancel: &dyn Fn() -> bool,
    progress: &dyn Fn(f32),
) -> Result<Vec<f32>, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open file: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| {
            format!(
                "Unsupported or unreadable audio format ({e}). \
                 Try converting the file to mp3/wav/flac first."
            )
        })?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or("No audio track found in this file")?;
    let track_id = track.id;
    let total_frames = track.num_frames;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|c| c.audio())
        .ok_or("The audio track has no usable codec parameters")?;

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())
        .map_err(|e| format!("Unsupported audio codec: {e}"))?;

    let mut resampler: Option<StreamResampler> = None;
    let mut rate_in: u32 = 0;
    let mut out: Vec<f32> = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let mut decoded_frames: u64 = 0;
    let mut last_report = 0.0f32;

    loop {
        if cancel() {
            return Err("Cancelled".into());
        }
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::ResetRequired) => break,
            Err(e) => return Err(format!("Error reading audio: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        let buf = match decoder.decode(&packet) {
            Ok(b) => b,
            Err(SymError::DecodeError(_)) => continue, // skip corrupt packet
            Err(e) => return Err(format!("Error decoding audio: {e}")),
        };

        let spec = buf.spec();
        let channels = spec.channels().count().max(1);
        let rate = spec.rate();
        if resampler.is_none() {
            rate_in = rate;
            resampler = Some(StreamResampler::new(rate, TARGET_RATE));
        } else if rate != rate_in {
            return Err("The sample rate changes in the middle of the file (not supported)".into());
        }

        interleaved.resize(buf.samples_interleaved(), 0.0);
        buf.copy_to_slice_interleaved(&mut interleaved);
        let frames = interleaved.len() / channels;
        decoded_frames += frames as u64;

        mono.clear();
        mono.reserve(frames);
        if channels == 1 {
            mono.extend_from_slice(&interleaved);
        } else {
            let inv = 1.0 / channels as f32;
            for f in interleaved.chunks_exact(channels) {
                mono.push(f.iter().sum::<f32>() * inv);
            }
        }

        let r = resampler.as_mut().unwrap();
        if rate_in == TARGET_RATE {
            out.extend_from_slice(&mono);
        } else {
            r.push(&mono, &mut out);
        }

        if let Some(total) = total_frames {
            if total > 0 {
                let p = (decoded_frames as f32 / total as f32).min(1.0);
                if p - last_report > 0.01 {
                    last_report = p;
                    progress(p);
                }
            }
        }
    }

    if let Some(r) = resampler.as_mut() {
        if rate_in != TARGET_RATE {
            r.finish(&mut out);
        }
    }
    if out.is_empty() {
        return Err("No audio could be decoded from this file".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, secs: f32, freq: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin() * 0.5)
            .collect()
    }

    fn rms(v: &[f32]) -> f32 {
        (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
    }

    #[test]
    fn downsample_48k_keeps_length_and_level() {
        let input = sine(48_000, 2.0, 440.0);
        let mut r = StreamResampler::new(48_000, TARGET_RATE);
        let mut out = Vec::new();
        for chunk in input.chunks(1000) {
            r.push(chunk, &mut out);
        }
        r.finish(&mut out);
        assert!((out.len() as i64 - 32_000).abs() <= 2, "len = {}", out.len());
        let mid = &out[4000..28000];
        assert!((rms(mid) - 0.5 / 2f32.sqrt()).abs() < 0.01, "rms = {}", rms(mid));
    }

    #[test]
    fn downsample_44k1_non_integer_ratio() {
        let input = sine(44_100, 2.0, 1000.0);
        let mut r = StreamResampler::new(44_100, TARGET_RATE);
        let mut out = Vec::new();
        for chunk in input.chunks(777) {
            r.push(chunk, &mut out);
        }
        r.finish(&mut out);
        assert!((out.len() as i64 - 32_000).abs() <= 2, "len = {}", out.len());
        let mid = &out[4000..28000];
        assert!((rms(mid) - 0.5 / 2f32.sqrt()).abs() < 0.01);
    }

    #[test]
    fn aliasing_is_suppressed() {
        // 20 kHz tone at 48 kHz must be removed when going to 16 kHz (Nyquist 8 kHz)
        let input = sine(48_000, 1.0, 20_000.0);
        let mut r = StreamResampler::new(48_000, TARGET_RATE);
        let mut out = Vec::new();
        r.push(&input, &mut out);
        r.finish(&mut out);
        assert!(rms(&out[2000..14000]) < 0.01);
    }

    #[test]
    fn chunking_does_not_change_result() {
        let input = sine(44_100, 1.0, 300.0);
        let mut a = StreamResampler::new(44_100, TARGET_RATE);
        let mut oa = Vec::new();
        a.push(&input, &mut oa);
        a.finish(&mut oa);
        let mut b = StreamResampler::new(44_100, TARGET_RATE);
        let mut ob = Vec::new();
        for c in input.chunks(333) {
            b.push(c, &mut ob);
        }
        b.finish(&mut ob);
        assert_eq!(oa.len(), ob.len());
        for (x, y) in oa.iter().zip(ob.iter()) {
            assert!((x - y).abs() < 1e-4);
        }
    }

    /// Manual check: AUDIO_TEST_FILE=path cargo test decode_file_from_env -- --ignored --nocapture
    #[test]
    #[ignore]
    fn decode_file_from_env() {
        let p = std::env::var("AUDIO_TEST_FILE").expect("set AUDIO_TEST_FILE");
        let a = load_audio_16k_mono(Path::new(&p), &|| false, &|_| {}).unwrap();
        println!("RESULT secs={:.3} rms={:.4}", a.len() as f32 / 16000.0, rms(&a));
    }
}
