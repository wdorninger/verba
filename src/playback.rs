//! Plays the saved recording from a paragraph on (click its time or ▶ in the window) until stopped, e.g. to
//! check a word before correcting it. The recording's `.timeline` maps the time of day to a position in the MP3. While it plays,
//! the speaker capture ignores its own output (`Core::playback_until`), so the playback isn't transcribed.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::collections::VecDeque;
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

/// Seconds played before the paragraph starts.
const LEAD: f64 = 0.5;
/// Decoded audio kept ready ahead of the speakers.
const AHEAD: f64 = 2.0;
/// Level playback is brought to (RMS of speech), and the most it is amplified: recordings of calls are often
/// quiet, and the two channels (mic, speakers) are rarely loud at the same time.
const TARGET_RMS: f32 = 0.12;
const MAX_GAIN: f32 = 8.0;

/// The playback running now (its stop flag and the moment it started from); clicking it again stops it.
static CURRENT: Mutex<Option<(Arc<AtomicBool>, NaiveTime)>> = Mutex::new(None);

/// The moment the playback started from, if one runs (the window shows ⏹ on that paragraph).
pub fn playing_at() -> Option<NaiveTime> {
    CURRENT.lock().unwrap().as_ref().map(|c| c.1)
}

/// Stops the playback, if one runs.
pub fn stop() {
    if let Some((stop, _)) = CURRENT.lock().unwrap().take() {
        stop.store(true, Ordering::Relaxed);
    }
}

/// The recording of a transcript (`x.txt` and `x_final.txt` → `x.mp3`), if there is one.
pub fn audio_for(transcript: &Path) -> Option<PathBuf> {
    let stem = transcript.file_stem()?.to_string_lossy().into_owned();
    let stem = stem.strip_suffix("_final").unwrap_or(&stem);
    Some(transcript.with_file_name(format!("{stem}.mp3"))).filter(|a| a.exists())
}

/// Plays the recording from the time of day `at` (a moment before) on, until stopped or the recording ends.
/// The same moment again stops it; another moment stops the running playback and starts from there.
pub fn toggle(core: Arc<Core>, audio: PathBuf, at: NaiveTime) {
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
            if let Err(e) = play(&core, &audio, at, &stop) {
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

/// Brings quiet recordings up to a comfortable level, following the level smoothly (silence is not boosted).
struct Leveler {
    rms: Option<f32>,
}

impl Leveler {
    fn apply(&mut self, block: &mut [f32]) {
        if block.is_empty() {
            return;
        }
        let rms = (block.iter().map(|v| v * v).sum::<f32>() / block.len() as f32).sqrt();
        if rms > 0.003 {
            self.rms = Some(match self.rms {
                Some(r) => r * 0.8 + rms * 0.2,
                None => rms,
            });
        }
        let gain = self.rms.map_or(1.0, |r| (TARGET_RMS / r).clamp(1.0, MAX_GAIN));
        for v in block.iter_mut() {
            *v = (*v * gain).clamp(-1.0, 1.0);
        }
    }
}

fn play(core: &Core, audio: &Path, at: NaiveTime, stop: &AtomicBool) -> Result<()> {
    let timeline = Timeline::parse(&std::fs::read_to_string(audio.with_extension("timeline")).unwrap_or_default());
    let offset = offset_of(&timeline, at).context("this moment is not in the recording")?;
    let from = (offset - LEAD).max(0.0);
    let mut reader = Reader::open(audio, from)?;

    let device = cpal::default_host().default_output_device().context("no speaker device")?;
    let config = device.default_output_config()?;
    anyhow::ensure!(config.sample_format() == cpal::SampleFormat::F32, "unsupported speaker format {:?}", config.sample_format());
    let out_rate = config.sample_rate();
    let channels = config.channels().max(1) as usize;
    let queue: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::new()));
    let feed = queue.clone();
    let stream = device.build_output_stream::<f32, _, _>(
        config.into(),
        move |data, _| {
            let mut q = feed.lock().unwrap();
            for frame in data.chunks_mut(channels) {
                frame.fill(q.pop_front().unwrap_or(0.0));
            }
        },
        |e| log::warn!("Playback stream error: {e}"),
        None,
    )?;
    let mut resampler: Option<(u32, sherpa_onnx::LinearResampler)> = None;
    let mut leveler = Leveler { rms: None };
    let mut ended = false;
    let mut started = false;
    let queued = |q: &Mutex<VecDeque<f32>>| q.lock().unwrap().len() as f64 / out_rate as f64;
    log::info!("Playing {} from {from:.1} s", crate::file_name(audio));
    while !stop.load(Ordering::Relaxed) {
        let ahead = queued(&queue);
        if !ended && ahead < AHEAD {
            match reader.next_block()? {
                Some((mut block, rate)) => {
                    if rate != out_rate {
                        if resampler.as_ref().is_none_or(|(r, _)| *r != rate) {
                            let r = sherpa_onnx::LinearResampler::create(rate as i32, out_rate as i32)
                                .with_context(|| format!("no resampler for {rate} Hz"))?;
                            resampler = Some((rate, r));
                        }
                        block = resampler.as_ref().unwrap().1.resample(&block, false);
                    }
                    leveler.apply(&mut block);
                    queue.lock().unwrap().extend(block);
                }
                None => ended = true,
            }
            continue;
        }
        if !started {
            stream.play()?;
            started = true;
        }
        // The speaker capture would record this: it skips what it hears while playing (+ a margin).
        core.ignore_speakers_for(Duration::from_secs_f64(ahead + 0.5));
        if ended && ahead <= 0.0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    if !started && !stop.load(Ordering::Relaxed) {
        anyhow::bail!("this moment is not in the recording yet");
    }
    drop(stream);
    core.ignore_speakers_for(Duration::from_millis(500));
    Ok(())
}

/// Reads a recording from a position on, in blocks of mono samples (channels added up: left = mic, right =
/// speakers, rarely loud at the same time). Seeks when the file allows it, else decodes from the start.
struct Reader {
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::audio::AudioDecoder>,
    track_id: u32,
    from: f64,
    /// Frames still to skip before `from` (after a seek: where it landed vs. `from`), once the rate is known.
    skip: Option<u64>,
    seek_skip: Option<i64>,
    interleaved: Vec<f32>,
}

impl Reader {
    fn open(path: &Path, from: f64) -> Result<Reader> {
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
        let mut seek_skip = None;
        if let Some(time) = Time::try_from_secs_f64(from) {
            if let Ok(s) = format.seek(SeekMode::Accurate, SeekTo::Time { time, track_id: Some(track_id) }) {
                seek_skip = Some((s.required_ts.get() - s.actual_ts.get()).max(0));
                decoder.reset();
            }
        }
        Ok(Reader { format, decoder, track_id, from, skip: None, seek_skip, interleaved: Vec::new() })
    }

    /// The next decoded block and its rate; None at the end (of a file still being written: so far).
    fn next_block(&mut self) -> Result<Option<(Vec<f32>, u32)>> {
        loop {
            let packet = match self.format.next_packet() {
                Ok(Some(p)) => p,
                Ok(None) => return Ok(None),
                Err(DecodeError::IoError(_)) => return Ok(None),
                Err(e) => return Err(e.into()),
            };
            if packet.track_id != self.track_id {
                continue;
            }
            let buf = match self.decoder.decode(&packet) {
                Ok(b) => b,
                Err(DecodeError::DecodeError(_)) => continue,
                Err(e) => return Err(e.into()),
            };
            let n = buf.spec().channels().count().max(1);
            let rate = buf.spec().rate();
            let (from, seek_skip) = (self.from, self.seek_skip);
            let remaining = self.skip.get_or_insert_with(|| match seek_skip {
                Some(frames) => frames as u64,
                None => (from * rate as f64) as u64,
            });
            self.interleaved.resize(buf.samples_interleaved(), 0.0);
            buf.copy_to_slice_interleaved(&mut self.interleaved);
            let mut out = Vec::with_capacity(self.interleaved.len() / n);
            for frame in self.interleaved.chunks_exact(n) {
                if *remaining > 0 {
                    *remaining -= 1;
                    continue;
                }
                out.push(frame.iter().sum::<f32>().clamp(-1.0, 1.0));
            }
            if !out.is_empty() {
                return Ok(Some((out, rate)));
            }
        }
    }
}

/// Decodes `length` seconds from `from` seconds into the recording (channels added up); returns the samples
/// and their rate.
#[cfg(test)]
fn decode_range(path: &Path, from: f64, length: f64) -> Result<(Vec<f32>, u32)> {
    let mut reader = Reader::open(path, from)?;
    let (mut out, mut rate) = (Vec::new(), 0);
    while let Some((block, r)) = reader.next_block()? {
        rate = r;
        out.extend(block);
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

