//! Saves the captured audio as `<transcript>.mp3` next to the transcript (Settings → Audio), so a call can be
//! transcribed again later. Stereo at 16 kHz: left = mic ([Me]), right = speakers ([Them]); mono with one source.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError};
use mp3lame_encoder::{Bitrate, Builder, DualPcm, Encoder, FlushNoGap, Mode, MonoPcm, Quality};

use crate::app::Core;
use crate::segmenter::{RATE, Source};

/// 16 kHz audio of one source and when it arrived.
pub type Block = (Source, Instant, Vec<f32>);

/// A block arriving this much later than the timeline expects means audio was missing: silence fills the gap.
const LATE: f64 = 0.3;
/// A source without audio for this long (speaker loopback sends nothing while nothing plays) is filled with
/// silence up to `QUIET_FILL` behind now, so the other channel isn't held back.
const QUIET: f64 = 1.0;
const QUIET_FILL: f64 = 0.5;

/// Lines the sources up on one wall-clock timeline (seconds since `t0`) and hands out equally long pieces.
pub struct Mixer {
    sources: Vec<Source>,
    buffers: Vec<Vec<f32>>,
    /// Samples placed on the timeline so far per source (audio and filled silence).
    placed: Vec<u64>,
    t0: f64,
    /// Samples per channel handed out by `take` so far.
    emitted: u64,
}

impl Mixer {
    pub fn new(sources: Vec<Source>) -> Mixer {
        let n = sources.len();
        Mixer { sources, buffers: vec![Vec::new(); n], placed: vec![0; n], t0: 0.0, emitted: 0 }
    }

    pub fn channels(&self) -> usize {
        self.sources.len()
    }

    pub fn sources(&self) -> &[Source] {
        &self.sources
    }

    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Seconds since the recorder's epoch at which timeline sample `index` was heard.
    pub fn time_of(&self, index: u64) -> f64 {
        self.t0 + index as f64 / RATE as f64
    }

    fn samples_at(&self, now: f64) -> u64 {
        ((now - self.t0).max(0.0) * RATE as f64) as u64
    }

    fn fill(&mut self, i: usize, until: u64) {
        if until > self.placed[i] {
            let n = (until - self.placed[i]) as usize;
            self.buffers[i].extend(std::iter::repeat_n(0.0, n));
            self.placed[i] = until;
        }
    }

    /// (Re)starts the timeline at `now`, continuing where the audio so far ends: a pause is cut out.
    pub fn anchor(&mut self, now: f64) {
        let end = self.placed.iter().copied().max().unwrap_or(0);
        for i in 0..self.placed.len() {
            self.fill(i, end);
        }
        self.t0 = now - end as f64 / RATE as f64;
    }

    pub fn push(&mut self, source: Source, samples: &[f32], now: f64) {
        let Some(i) = self.sources.iter().position(|s| *s == source) else { return };
        let start = self.samples_at(now).saturating_sub(samples.len() as u64);
        if start > self.placed[i] + (LATE * RATE as f64) as u64 {
            self.fill(i, start);
        }
        self.buffers[i].extend_from_slice(samples);
        self.placed[i] += samples.len() as u64;
    }

    /// Fills sources that have been quiet for a while with silence.
    pub fn tick(&mut self, now: f64) {
        let now_samples = self.samples_at(now);
        for i in 0..self.placed.len() {
            if self.placed[i] + ((QUIET * RATE as f64) as u64) < now_samples {
                self.fill(i, now_samples - (QUIET_FILL * RATE as f64) as u64);
            }
        }
    }

    /// Audio that every channel has reached, one Vec per channel (all the same length).
    pub fn take(&mut self) -> Vec<Vec<f32>> {
        let n = self.buffers.iter().map(Vec::len).min().unwrap_or(0);
        self.emitted += n as u64;
        self.buffers.iter_mut().map(|b| b.drain(..n).collect()).collect()
    }

    /// Everything still buffered, the shorter channels padded with silence (at a pause or the end).
    pub fn drain(&mut self) -> Vec<Vec<f32>> {
        let end = self.placed.iter().copied().max().unwrap_or(0);
        for i in 0..self.placed.len() {
            self.fill(i, end);
        }
        self.take()
    }
}

fn bitrate(kbps: i64) -> Bitrate {
    match kbps {
        ..=16 => Bitrate::Kbps16,
        17..=24 => Bitrate::Kbps24,
        25..=32 => Bitrate::Kbps32,
        33..=40 => Bitrate::Kbps40,
        41..=48 => Bitrate::Kbps48,
        49..=64 => Bitrate::Kbps64,
        65..=80 => Bitrate::Kbps80,
        81..=96 => Bitrate::Kbps96,
        97..=112 => Bitrate::Kbps112,
        113..=128 => Bitrate::Kbps128,
        _ => Bitrate::Kbps160, // the highest MPEG-2 bitrate (16 kHz)
    }
}

pub struct Mp3 {
    encoder: Encoder,
    channels: usize,
}

impl Mp3 {
    pub fn new(channels: usize, kbps: i64) -> anyhow::Result<Mp3> {
        let err = |e: mp3lame_encoder::BuildError| anyhow::anyhow!("MP3 encoder: {e:?}");
        let mut b = Builder::new().ok_or_else(|| anyhow::anyhow!("MP3 encoder could not start"))?;
        b.set_num_channels(channels as u8).map_err(err)?;
        b.set_sample_rate(RATE as u32).map_err(err)?;
        b.set_output_sample_rate(std::num::NonZeroU32::new(RATE as u32)).map_err(err)?;
        b.set_mode(if channels == 1 { Mode::Mono } else { Mode::Stereo }).map_err(err)?;
        b.set_brate(bitrate(kbps)).map_err(err)?;
        b.set_quality(Quality::Good).map_err(err)?;
        b.set_to_write_vbr_tag(false).map_err(err)?; // plain CBR frames, so files can simply be appended to
        Ok(Mp3 { encoder: b.build().map_err(err)?, channels })
    }

    /// Encodes one Vec per channel (same length), samples in -1..1.
    pub fn encode(&mut self, audio: &[Vec<f32>]) -> anyhow::Result<Vec<u8>> {
        let n = audio.first().map_or(0, Vec::len);
        let mut out = Vec::with_capacity(mp3lame_encoder::max_required_buffer_size(n));
        if n == 0 {
            return Ok(out);
        }
        let result = if self.channels == 1 {
            self.encoder.encode_to_vec(MonoPcm(&audio[0][..]), &mut out)
        } else {
            self.encoder.encode_to_vec(DualPcm { left: &audio[0][..], right: &audio[1][..] }, &mut out)
        };
        result.map_err(|e| anyhow::anyhow!("MP3 encoding: {e:?}"))?;
        Ok(out)
    }

    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8192);
        if let Err(e) = self.encoder.flush_to_vec::<FlushNoGap>(&mut out) {
            log::error!("MP3 flush: {e:?}");
        }
        out
    }
}

struct Recording {
    generation: u64,
    mp3: Mp3,
    /// Samples written to this file so far.
    written: u64,
    /// The next write starts a new stretch (file start or after a pause): note its time in the timeline.
    mark: bool,
    /// Encoded audio and timeline lines not yet on disk: the file is only created once the transcript has its
    /// first line, so a recording without speech leaves nothing behind.
    pending_audio: Vec<u8>,
    pending_timeline: String,
}

/// At most this much encoded audio waits for the first transcript line (~45 min at 48 kbps); older audio is
/// dropped beyond it.
const MAX_PENDING: usize = 16 << 20;

impl Recording {
    /// Hands pending audio (and then the timeline) to the transcript writer, if its file may be created yet.
    fn flush(&mut self, core: &Core) {
        match core.writer.write_audio(self.generation, &self.pending_audio) {
            Ok(true) => {
                self.pending_audio.clear();
                if !self.pending_timeline.is_empty() {
                    if let Err(e) = core.writer.write_timeline(&self.pending_timeline) {
                        log::error!("Could not write the audio timeline: {e}");
                    }
                    self.pending_timeline.clear();
                }
            }
            Ok(false) => {
                if self.pending_audio.len() > MAX_PENDING {
                    let cut = self.pending_audio.len() - MAX_PENDING;
                    self.pending_audio.drain(..cut);
                }
            }
            Err(e) => log::error!("Could not save audio: {e}"),
        }
    }
}

struct Recorder {
    core: Arc<Core>,
    mixer: Mixer,
    epoch: Instant,
    /// Wall-clock time of `epoch`, for the timeline file.
    epoch_wall: chrono::DateTime<chrono::Local>,
    current: Option<Recording>,
    /// Recording (setting on and not paused) at the last check.
    active: bool,
}

impl Recorder {
    fn secs(&self, at: Instant) -> f64 {
        at.saturating_duration_since(self.epoch).as_secs_f64()
    }

    fn write(&mut self, audio: Vec<Vec<f32>>) {
        if audio.first().is_none_or(Vec::is_empty) {
            return;
        }
        let generation = self.core.writer.generation();
        if self.current.as_ref().is_some_and(|r| r.generation != generation) {
            self.finish(); // a new transcript started: its audio goes to a new file
        }
        if self.current.is_none() {
            let kbps = self.core.cfg.lock().unwrap().i64("recording", "bitrate_kbps");
            match Mp3::new(self.mixer.channels(), kbps) {
                Ok(mp3) => {
                    self.current = Some(Recording {
                        generation,
                        mp3,
                        written: 0,
                        mark: true,
                        pending_audio: Vec::new(),
                        pending_timeline: String::new(),
                    })
                }
                Err(e) => {
                    log::error!("{e:#}");
                    return;
                }
            }
        }
        let n = audio[0].len() as u64;
        let first_index = self.mixer.emitted().saturating_sub(n);
        let heard = self.epoch_wall
            + chrono::TimeDelta::microseconds((self.mixer.time_of(first_index) * 1e6) as i64);
        let channels = self.mixer.sources().iter().map(|s| s.id()).collect::<Vec<_>>().join(" ");
        let r = self.current.as_mut().unwrap();
        match r.mp3.encode(&audio) {
            Ok(bytes) => r.pending_audio.extend(bytes),
            Err(e) => {
                log::error!("Could not save audio: {e:#}");
                return;
            }
        }
        if r.mark {
            // `<offset in file>\t<wall-clock time>`: lets a later pass give its lines the live clock times.
            let header = if r.written == 0 { format!("# channels: {channels}\n") } else { String::new() };
            let line = format!("{header}{:.3}\t{}\n", r.written as f64 / RATE as f64, heard.format("%Y-%m-%dT%H:%M:%S%.3f"));
            r.pending_timeline.push_str(&line);
            r.mark = false;
        }
        r.written += n;
        r.flush(&self.core);
    }

    fn finish(&mut self) {
        if let Some(mut r) = self.current.take() {
            let tail = r.mp3.finish();
            r.pending_audio.extend(tail);
            r.flush(&self.core); // nothing is written if the transcript never got a line
            if let Some(path) = self.core.writer.close_audio(&[]) {
                self.core.on_recording_finished(path, r.written as f64 / RATE as f64);
            }
        }
    }

    /// Follows the setting and the pause state; at a pause the buffered audio is written out.
    fn check(&mut self, now: Instant) {
        let active = self.core.save_audio.load(Ordering::Relaxed) && !self.core.paused.load(Ordering::Relaxed);
        if active && !self.active {
            let t = self.secs(now);
            self.mixer.anchor(t);
            if let Some(r) = self.current.as_mut() {
                r.mark = true; // after a pause the clock jumps
            }
        } else if !active && self.active {
            let rest = self.mixer.drain();
            self.write(rest);
            if !self.core.save_audio.load(Ordering::Relaxed) {
                self.finish();
            }
        }
        self.active = active;
        if active {
            let t = self.secs(now);
            self.mixer.tick(t);
            let audio = self.mixer.take();
            self.write(audio);
        }
        if self.current.as_ref().is_some_and(|r| r.generation != self.core.writer.generation()) {
            self.finish();
        }
    }
}

pub fn run(core: Arc<Core>, sources: Vec<Source>, input: Receiver<Block>) {
    let (epoch, epoch_wall) = (Instant::now(), chrono::Local::now());
    let mut r = Recorder { core, mixer: Mixer::new(sources), epoch, epoch_wall, current: None, active: false };
    let mut last_check = Instant::now();
    loop {
        match input.recv_timeout(Duration::from_millis(100)) {
            Ok((source, at, samples)) => {
                if r.active {
                    let t = r.secs(at);
                    r.mixer.push(source, &samples, t);
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if last_check.elapsed() >= Duration::from_millis(100) {
            last_check = Instant::now();
            r.check(last_check);
        }
    }
    let rest = r.mixer.drain();
    if r.active {
        r.write(rest);
    }
    r.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: f64 = RATE as f64;

    #[test]
    fn quiet_loopback_is_filled_so_the_mic_is_not_held_back() {
        let mut m = Mixer::new(vec![Source::Me, Source::Them]);
        m.anchor(0.0);
        // The mic delivers 2 s, the speakers nothing (nothing playing).
        for k in 1..=20 {
            m.push(Source::Me, &vec![0.5; RATE / 10], k as f64 / 10.0);
            m.tick(k as f64 / 10.0);
        }
        let out = m.take();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), out[1].len());
        assert!(out[0].len() as f64 >= (2.0 - QUIET) * S, "{}", out[0].len()); // at most QUIET behind
        assert!(out[1].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn late_speaker_audio_lands_at_its_time() {
        let mut m = Mixer::new(vec![Source::Me, Source::Them]);
        m.anchor(0.0);
        for k in 1..=30 {
            m.push(Source::Me, &vec![0.1; RATE / 10], k as f64 / 10.0);
        }
        // Speaker audio from 2.0–3.0 s arrives at 3.0 s, after 2 s of nothing.
        m.push(Source::Them, &vec![0.9; RATE], 3.0);
        let out = m.drain();
        let first_sound = out[1].iter().position(|v| *v > 0.0).unwrap();
        assert!((first_sound as f64 - 2.0 * S).abs() < 0.05 * S, "{first_sound}");
        assert_eq!(out[0].len(), out[1].len());
    }

    #[test]
    fn a_pause_is_cut_out() {
        let mut m = Mixer::new(vec![Source::Them]);
        m.anchor(0.0);
        m.push(Source::Them, &vec![0.3; RATE], 1.0);
        let before = m.drain();
        assert_eq!(before[0].len(), RATE);
        // Paused for a minute, then audio again.
        m.anchor(61.0);
        m.push(Source::Them, &vec![0.3; RATE], 62.0);
        m.tick(62.0);
        let after = m.drain();
        assert_eq!(after[0].len(), RATE, "no minute of silence for the pause");
    }

    #[test]
    fn mp3_round_trip_keeps_length_and_channels() {
        let tone: Vec<f32> = (0..RATE * 2).map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / RATE as f32).sin() * 0.3).collect();
        let mut mp3 = Mp3::new(2, 48).unwrap();
        let mut bytes = mp3.encode(&[tone.clone(), vec![0.0; tone.len()]]).unwrap();
        bytes.extend(mp3.finish());
        let path = std::env::temp_dir().join(format!("verba-rec-test-{}.mp3", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let channels = crate::retranscribe::decode(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(channels.len(), 2);
        let secs = channels[0].len() as f64 / S;
        assert!((secs - 2.0).abs() < 0.15, "{secs} s");
        let energy = |c: &[f32]| c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32;
        assert!(energy(&channels[0]) > 0.01 && energy(&channels[1]) < 0.001);
    }
}
