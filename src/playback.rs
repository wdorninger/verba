//! Plays a moment of the saved recording (click a line's time in the window), to check a word before
//! correcting it. The recording's `.timeline` maps the time of day to a position in the MP3. While it plays,
//! the speaker capture ignores its own output (`Core::playback_until`), so the playback isn't transcribed.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::NaiveTime;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as DecodeError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, SeekMode, SeekTo, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::Time;

use crate::app::{Core, UiEvent};
use crate::finalpass::Timeline;

/// Seconds played before the line starts and after it ends.
const LEAD: f64 = 0.5;
const TAIL: f64 = 1.0;
const MAX_SECONDS: f64 = 30.0;

/// The playback running now (its stop flag and the moment played); clicking it again stops it.
static CURRENT: Mutex<Option<(Arc<AtomicBool>, NaiveTime)>> = Mutex::new(None);

/// The moment being played, if any (the window shows ⏹ on that paragraph).
pub fn playing_at() -> Option<NaiveTime> {
    CURRENT.lock().unwrap().as_ref().map(|c| c.1)
}

/// Plays `seconds` of the recording from the time of day `at` (with a little before and after). The same
/// moment again stops it; another moment stops the running playback and plays that one.
pub fn toggle(core: Arc<Core>, audio: PathBuf, at: NaiveTime, seconds: f64) {
    if let Some((stop, was)) = CURRENT.lock().unwrap().take() {
        stop.store(true, Ordering::Relaxed);
        if was == at {
            core.ui.repaint();
            return;
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    *CURRENT.lock().unwrap() = Some((stop.clone(), at));
    core.ui.repaint();
    std::thread::Builder::new()
        .name("playback".into())
        .spawn(move || {
            if let Err(e) = play(&core, &audio, at, seconds, &stop) {
                log::warn!("Playback: {e:#}");
                core.ui.send(UiEvent::Note(format!("Could not play this moment: {e}")));
            }
            let mut current = CURRENT.lock().unwrap();
            if current.as_ref().is_some_and(|s| Arc::ptr_eq(&s.0, &stop)) {
                *current = None;
            }
            drop(current);
            core.ui.repaint();
        })
        .expect("spawn playback thread");
}

/// Position of a time of day in the recording, in seconds.
fn offset_of(timeline: &Timeline, at: NaiveTime) -> Option<f64> {
    let date = timeline.wall(0.0)?.date();
    timeline.offset(date.and_time(at), f64::MAX)
}

fn play(core: &Core, audio: &Path, at: NaiveTime, seconds: f64, stop: &AtomicBool) -> Result<()> {
    let timeline = Timeline::parse(&std::fs::read_to_string(audio.with_extension("timeline")).unwrap_or_default());
    let offset = offset_of(&timeline, at).context("this moment is not in the recording")?;
    let from = (offset - LEAD).max(0.0);
    let length = (seconds.max(1.0) + LEAD + TAIL).min(MAX_SECONDS);
    let (mono, rate) = decode_range(audio, from, length)?;
    anyhow::ensure!(!mono.is_empty(), "this moment is not in the recording yet");

    let device = cpal::default_host().default_output_device().context("no speaker device")?;
    let config = device.default_output_config()?;
    anyhow::ensure!(config.sample_format() == cpal::SampleFormat::F32, "unsupported speaker format {:?}", config.sample_format());
    let out_rate = config.sample_rate();
    let channels = config.channels().max(1) as usize;
    let samples = if out_rate == rate {
        mono
    } else {
        sherpa_onnx::LinearResampler::create(rate as i32, out_rate as i32)
            .with_context(|| format!("no resampler for {rate} Hz"))?
            .resample(&mono, true)
    };
    let total = samples.len();
    let played = Arc::new(Mutex::new(0usize));
    let position = played.clone();
    let stream = device.build_output_stream::<f32, _, _>(
        config.into(),
        move |data, _| {
            let mut pos = position.lock().unwrap();
            for frame in data.chunks_mut(channels) {
                let v = samples.get(*pos).copied().unwrap_or(0.0);
                frame.fill(v);
                *pos += 1;
            }
        },
        |e| log::warn!("Playback stream error: {e}"),
        None,
    )?;
    // The speaker capture would record this: it skips what it hears until the end (+ a margin).
    let duration = Duration::from_secs_f64(total as f64 / out_rate as f64);
    core.ignore_speakers_for(duration + Duration::from_millis(500));
    stream.play()?;
    log::info!("Playing {:.1} s of {} from {from:.1} s", duration.as_secs_f64(), crate::file_name(audio));
    while *played.lock().unwrap() < total && !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(50));
    }
    drop(stream);
    core.ignore_speakers_for(Duration::from_millis(500));
    Ok(())
}

/// Decodes `length` seconds from `from` seconds into the recording, channels mixed; returns the samples and
/// their rate. Seeks when the file allows it, else decodes from the start.
fn decode_range(path: &Path, from: f64, length: f64) -> Result<(Vec<f32>, u32)> {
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

    // Frames still to skip before `from` (after a seek: the difference between where it landed and `from`).
    let mut skip: Option<u64> = None;
    let mut seeked_rate_skip: Option<i64> = None;
    if let Some(time) = Time::try_from_secs_f64(from) {
        if let Ok(s) = format.seek(SeekMode::Accurate, SeekTo::Time { time, track_id: Some(track_id) }) {
            seeked_rate_skip = Some((s.required_ts.get() - s.actual_ts.get()).max(0));
            decoder.reset();
        }
    }
    let mut out = Vec::new();
    let mut rate = 0u32;
    let mut interleaved: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(DecodeError::IoError(_)) => break, // the end of a file that is still being written
            Err(e) => return Err(e.into()),
        };
        if packet.track_id != track_id {
            continue;
        }
        let buf = match decoder.decode(&packet) {
            Ok(b) => b,
            Err(DecodeError::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let n = buf.spec().channels().count().max(1);
        rate = buf.spec().rate();
        let remaining = skip.get_or_insert_with(|| match seeked_rate_skip {
            Some(frames) => frames as u64,
            None => (from * rate as f64) as u64,
        });
        interleaved.resize(buf.samples_interleaved(), 0.0);
        buf.copy_to_slice_interleaved(&mut interleaved);
        for frame in interleaved.chunks_exact(n) {
            if *remaining > 0 {
                *remaining -= 1;
                continue;
            }
            out.push(frame.iter().sum::<f32>() / n as f32);
        }
        if out.len() as f64 >= length * rate as f64 {
            out.truncate((length * rate as f64) as usize);
            break;
        }
    }
    Ok((out, rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_of_day_maps_into_the_recording() {
        let t = Timeline::parse("# channels: them\n0.000\t2026-11-17T10:00:00.000\n60.000\t2026-11-17T10:05:00.000\n");
        let at = |s: &str| NaiveTime::parse_from_str(s, "%H:%M:%S").unwrap();
        assert_eq!(offset_of(&t, at("10:00:20")), Some(20.0));
        assert_eq!(offset_of(&t, at("10:05:30")), Some(90.0), "after a pause in the recording");
        assert_eq!(offset_of(&t, at("10:03:00")), None, "not recorded");
    }

    #[test]
    fn a_range_is_decoded_from_an_mp3() {
        let dir = std::env::temp_dir().join(format!("verba-playback-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mp3");
        // 6 s: 3 s silence, then 3 s tone (mono, 16 kHz).
        let rate = crate::segmenter::RATE;
        let mut tone: Vec<f32> = vec![0.0; 3 * rate];
        tone.extend((0..3 * rate).map(|i| (i as f32 * 0.2).sin() * 0.3));
        let mut mp3 = crate::recorder::Mp3::new(1, 48).unwrap();
        let mut bytes = mp3.encode(&[tone]).unwrap();
        bytes.extend(mp3.finish());
        std::fs::write(&path, bytes).unwrap();
        let (samples, r) = decode_range(&path, 3.5, 1.0).unwrap();
        assert_eq!(r as usize, rate);
        assert_eq!(samples.len(), rate);
        let rms = (samples.iter().map(|v| v * v).sum::<f32>() / samples.len() as f32).sqrt();
        assert!(rms > 0.1, "the tone part, not the silence (rms {rms})");
        let (quiet, _) = decode_range(&path, 0.5, 1.0).unwrap();
        let rms = (quiet.iter().map(|v| v * v).sum::<f32>() / quiet.len() as f32).sqrt();
        assert!(rms < 0.02, "the silent part (rms {rms})");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
