//! Transcribes a saved recording (MP3 or WAV) again with a chosen Whisper model and engine, to compare the
//! quality with the live transcript. Each channel of a recording (left = Me, right = Them) is transcribed on its
//! own; only stretches with speech go to Whisper, so long silences can't make it invent text.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as DecodeError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::engine::Engine;
use crate::segmenter::RATE;
use crate::writer::clean_name;
use crate::whisper::Prompt;

/// Decodes an MP3 or WAV file into one 16 kHz f32 Vec per channel.
pub fn decode(path: &Path) -> Result<Vec<Vec<f32>>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .context("not an audio file symphonia can read")?;
    let track = format.default_track(TrackType::Audio).context("no audio track")?;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("no audio codec parameters")?;
    let mut decoder = symphonia::default::get_codecs().make_audio_decoder(params, &AudioDecoderOptions::default())?;
    let track_id = track.id;

    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut rate = 0u32;
    let mut interleaved: Vec<f32> = Vec::new();
    while let Some(packet) = format.next_packet()? {
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let n = buf.spec().channels().count().max(1);
                rate = buf.spec().rate();
                if channels.is_empty() {
                    channels = vec![Vec::new(); n];
                }
                interleaved.resize(buf.samples_interleaved(), 0.0);
                buf.copy_to_slice_interleaved(&mut interleaved);
                for frame in interleaved.chunks_exact(n) {
                    for (c, v) in frame.iter().enumerate().take(channels.len()) {
                        channels[c].push(*v);
                    }
                }
            }
            Err(DecodeError::DecodeError(_)) => {} // a damaged frame: skip it
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::ensure!(!channels.is_empty() && rate > 0, "no audio in {}", path.display());
    if rate as usize != RATE {
        for c in &mut channels {
            let resampler = sherpa_onnx::LinearResampler::create(rate as i32, RATE as i32)
                .with_context(|| format!("no resampler for {rate} Hz"))?;
            *c = resampler.resample(c, true);
        }
    }
    Ok(channels)
}

/// Energy rule of the live segmenter, applied to a whole recording.
#[derive(Clone, Copy)]
pub struct SpeechParams {
    pub silence_seconds: f64,
    pub min_speech_seconds: f64,
    pub min_rms: f32,
    pub noise_ratio: f32,
}

const FRAME: usize = 480; // 30 ms, as in the segmenter
const PAD: usize = RATE * 3 / 10; // kept before and after speech
const MAX_WINDOW: usize = RATE * 28; // speech stretches are joined into windows up to Whisper's 30 s
const MAX_JOIN_GAP: usize = RATE * 2;

/// Sample ranges worth transcribing: speech stretches, padded, joined into windows of at most ~28 s.
pub fn speech_windows(audio: &[f32], p: SpeechParams) -> Vec<(usize, usize)> {
    let silence_frames = ((p.silence_seconds * RATE as f64) as usize / FRAME).max(1);
    let min_speech_frames = (p.min_speech_seconds * RATE as f64) as usize / FRAME;
    let mut noise = p.min_rms;
    let mut regions: Vec<(usize, usize)> = Vec::new();
    let mut current: Option<(usize, usize, usize)> = None; // (start frame, last speech frame, speech frames)
    let frames = audio.len() / FRAME;
    for f in 0..frames {
        let frame = &audio[f * FRAME..(f + 1) * FRAME];
        let rms = (frame.iter().map(|v| v * v).sum::<f32>() / FRAME as f32).sqrt();
        noise = if rms < noise { rms } else { noise * 0.999 + rms * 0.001 };
        let speech = rms > p.min_rms.max(noise * p.noise_ratio);
        current = match (current, speech) {
            (None, true) => Some((f, f, 1)),
            (Some((s, _, n)), true) => Some((s, f, n + 1)),
            (Some((s, last, n)), false) if f - last >= silence_frames => {
                if n >= min_speech_frames {
                    regions.push((s, last + 1));
                }
                None
            }
            (c, _) => c,
        };
    }
    if let Some((s, last, n)) = current {
        if n >= min_speech_frames {
            regions.push((s, last + 1));
        }
    }
    let mut windows: Vec<(usize, usize)> = Vec::new();
    for (s, e) in regions {
        let (a, b) = ((s * FRAME).saturating_sub(PAD), (e * FRAME + PAD).min(audio.len()));
        match windows.last_mut() {
            Some(w) if a <= w.1 + MAX_JOIN_GAP && b - w.0 <= MAX_WINDOW => w.1 = b,
            _ => windows.push((a, b)),
        }
    }
    windows
}

pub struct Job {
    pub file: PathBuf,
    pub model: String,
    pub backend: String,
    /// "" = detect
    pub language: String,
    /// Comma-separated names and terms, as in the live app.
    pub vocabulary: String,
    /// GPU: prefer OpenVINO's int8 model (`[experimental] int8_models`).
    pub int8: bool,
    /// Give Whisper the end of the channel's previous text as context (`[whisper] use_previous_text`).
    pub use_previous: bool,
}

pub fn timestamp(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// One transcribed sentence: start and end in seconds from the start of the recording, channel, text.
pub type Segment = (f64, f64, usize, String);

/// What `transcribe_channels` found, besides the segments.
pub struct Transcribed {
    pub segments: Vec<Segment>,
    pub info: crate::engine::EngineInfo,
    pub seconds_taken: f64,
    pub speech_seconds: f64,
}

/// Transcribes the speech windows of each channel with the job's model, carrying the previous text of a
/// channel as context like the live app. `progress` is called before each window (text, share done) and may
/// block, e.g. to give way to a live call.
pub fn transcribe_channels(
    channels: &[Vec<f32>],
    labels: &[&str],
    job: &Job,
    speech: SpeechParams,
    threads: i32,
    beam: i32,
    progress: &mut dyn FnMut(&str, f32),
) -> Result<Transcribed> {
    let windows: Vec<Vec<(usize, usize)>> = channels.iter().take(labels.len()).map(|c| speech_windows(c, speech)).collect();
    let speech_total: usize = windows.iter().flatten().map(|(a, b)| b - a).sum();
    progress(&format!("loading Whisper '{}'", job.model), 0.0);
    let (mut engine, info) = Engine::load(&job.model, &job.backend, threads, beam, job.int8)?;
    let language = (!job.language.is_empty()).then_some(job.language.as_str());
    let started = Instant::now();
    let mut segments: Vec<Segment> = Vec::new();
    let mut done = 0usize;
    for (c, ranges) in windows.iter().enumerate() {
        let mut previous = String::new();
        let mut previous_end = 0usize;
        for &(a, b) in ranges {
            progress(&format!("transcribing ({})", labels[c]), done as f32 / speech_total.max(1) as f32);
            if !job.use_previous || a.saturating_sub(previous_end) > 30 * RATE {
                previous.clear();
            }
            let prompt = Prompt { vocabulary: job.vocabulary.clone(), previous: previous.clone() };
            let (parts, _, shortened) = engine.transcribe(&channels[c][a..b], language, &prompt)?;
            let text = parts.iter().map(|p| p.2.as_str()).collect::<Vec<_>>().join(" ");
            previous = if shortened { String::new() } else { text.chars().rev().take(200).collect::<Vec<_>>().into_iter().rev().collect() };
            previous_end = b;
            let (wa, wb) = (a as f64 / RATE as f64, b as f64 / RATE as f64);
            for (start, end, text) in parts {
                let s = wa + if start.is_finite() { start as f64 } else { 0.0 };
                let e = if end.is_finite() && end < f32::MAX { (wa + end as f64).min(wb) } else { wb };
                segments.push((s, e.max(s), c, text));
            }
            done += b - a;
        }
    }
    segments.sort_by(|x, y| x.0.total_cmp(&y.0));
    Ok(Transcribed {
        segments,
        info,
        seconds_taken: started.elapsed().as_secs_f64(),
        speech_seconds: speech_total as f64 / RATE as f64,
    })
}

/// Runs the job and writes `<recording>_<model>-<gpu|cpu>.txt` next to the recording; returns its path.
/// `progress` gets a status text and the share done (0..1).
pub fn run(job: &Job, speech: SpeechParams, threads: i32, beam: i32, progress: &mut dyn FnMut(&str, f32)) -> Result<PathBuf> {
    progress("reading the recording", 0.0);
    let channels = decode(&job.file)?;
    let labels: &[&str] = if channels.len() >= 2 { &["Me", "Them"] } else { &["Audio"] };
    let duration = channels[0].len() as f64 / RATE as f64;
    let t = transcribe_channels(&channels, labels, job, speech, threads, beam, progress)?;
    let (info, took) = (&t.info, t.seconds_taken);

    let engine_tag = if info.gpu { "gpu" } else { "cpu" };
    let stem = job.file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let out = job.file.with_file_name(format!("{stem}_{}-{engine_tag}.txt", clean_name(&job.model)));
    let mut text = format!(
        "# Re-transcription of {}\n# {}{}; language: {}{}\n# {} of audio ({} with speech) transcribed in {:.0} s ({:.2}x real time)\n",
        crate::file_name(&job.file),
        info.detail,
        info.fallback.as_ref().map_or(String::new(), |f| format!(" (GPU failed: {f})")),
        if job.language.is_empty() { "auto-detect" } else { job.language.as_str() },
        if job.vocabulary.trim().is_empty() { String::new() } else { format!("; vocabulary: {}", job.vocabulary.trim()) },
        timestamp(duration),
        timestamp(t.speech_seconds),
        took,
        took / t.speech_seconds.max(0.001),
    );
    for (at, _, c, line) in &t.segments {
        text.push_str(&format!("[{}] [{}] {line}\n", timestamp(*at), labels[*c]));
    }
    std::fs::write(&out, text).with_context(|| format!("writing {}", out.display()))?;
    log::info!("Re-transcribed {} with '{}' on {engine_tag} in {took:.0} s: {}", job.file.display(), job.model, out.display());
    progress("done", 1.0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: SpeechParams = SpeechParams { silence_seconds: 0.8, min_speech_seconds: 0.4, min_rms: 0.005, noise_ratio: 3.0 };

    fn tone(secs: f64) -> Vec<f32> {
        (0..(secs * RATE as f64) as usize).map(|i| (i as f32 * 0.07).sin() * 0.2).collect()
    }

    #[test]
    fn silence_is_skipped_and_close_speech_is_joined() {
        let mut audio = vec![0.0; RATE * 5];
        audio.extend(tone(3.0)); // 5–8 s
        audio.extend(vec![0.0; RATE]); // 1 s pause: joined
        audio.extend(tone(2.0)); // 9–11 s
        audio.extend(vec![0.0; RATE * 20]); // long silence: a new window
        audio.extend(tone(1.0)); // 31–32 s
        let w = speech_windows(&audio, P);
        assert_eq!(w.len(), 2, "{w:?}");
        let secs = |s: usize| s as f64 / RATE as f64;
        assert!((secs(w[0].0) - 4.7).abs() < 0.1 && (secs(w[0].1) - 11.3).abs() < 0.1, "{w:?}");
        assert!((secs(w[1].0) - 30.7).abs() < 0.1, "{w:?}");
    }

    #[test]
    fn windows_stay_below_whispers_limit() {
        let mut audio = Vec::new();
        for _ in 0..20 {
            audio.extend(tone(3.0));
            audio.extend(vec![0.0; RATE]);
        }
        let w = speech_windows(&audio, P);
        assert!(w.len() >= 3);
        assert!(w.iter().all(|(a, b)| b - a <= MAX_WINDOW), "{w:?}");
    }

    #[test]
    fn short_blips_are_ignored() {
        let mut audio = vec![0.0; RATE * 2];
        audio.extend(tone(0.1));
        audio.extend(vec![0.0; RATE * 2]);
        assert!(speech_windows(&audio, P).is_empty());
    }
}
