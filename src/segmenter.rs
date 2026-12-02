//! Splits a continuous audio stream into speech chunks using an adaptive energy VAD.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Local, TimeDelta};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};

use crate::app::Core;

pub const RATE: usize = 16000;
const FRAME: usize = 480; // 30 ms
const PREROLL_FRAMES: usize = 10; // 300 ms kept before speech onset
/// Pause that ends a chunk with less than `min_chunk_seconds` of speech.
const LONG_SILENCE_S: f64 = 1.5;
const PARTIAL_EVERY: usize = RATE; // snapshot an unfinished chunk for live preview every 1 s of new audio

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Source {
    Me,
    Them,
}

impl Source {
    pub fn id(self) -> &'static str {
        match self {
            Source::Me => "me",
            Source::Them => "them",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Source::Me => "Me",
            Source::Them => "Them",
        }
    }
    pub fn from_id(s: &str) -> Option<Source> {
        match s {
            "me" => Some(Source::Me),
            "them" => Some(Source::Them),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct Chunk {
    pub source: Source,
    pub start: DateTime<Local>,
    pub audio: Vec<f32>,
    pub chunk_id: u64,
}

impl Chunk {
    pub fn end(&self) -> DateTime<Local> {
        self.start + TimeDelta::microseconds((self.audio.len() as f64 / RATE as f64 * 1e6) as i64)
    }
}

/// Holds only the newest unfinished chunk per source; older snapshots are simply overwritten.
#[derive(Default)]
pub struct LatestPartials {
    items: Mutex<HashMap<Source, Chunk>>,
}

impl LatestPartials {
    pub fn put(&self, chunk: Chunk) {
        self.items.lock().unwrap().insert(chunk.source, chunk);
    }
    pub fn discard(&self, source: Source) {
        self.items.lock().unwrap().remove(&source);
    }
    pub fn pop(&self) -> Option<Chunk> {
        let mut items = self.items.lock().unwrap();
        let key = *items.keys().next()?;
        items.remove(&key)
    }
}

pub type AudioBlock = (u32, Vec<f32>);

/// When speech was heard on a source in the last minute (time spans), to tell whether the call was talking
/// while a mic chunk was recorded.
#[derive(Default)]
pub struct Activity {
    spans: Mutex<VecDeque<(DateTime<Local>, DateTime<Local>)>>,
}

impl Activity {
    pub fn mark(&self, start: DateTime<Local>, end: DateTime<Local>) {
        let mut spans = self.spans.lock().unwrap();
        match spans.back_mut() {
            Some(last) if start <= last.1 + TimeDelta::milliseconds(300) => last.1 = last.1.max(end),
            _ => spans.push_back((start, end)),
        }
        while spans.front().is_some_and(|s| (end - s.1).num_seconds() > 60) {
            spans.pop_front();
        }
    }

    /// Seconds of speech within `start..end`.
    pub fn overlap(&self, start: DateTime<Local>, end: DateTime<Local>) -> f64 {
        self.spans
            .lock()
            .unwrap()
            .iter()
            .map(|(a, b)| ((*b).min(end) - (*a).max(start)).as_seconds_f64().max(0.0))
            .sum()
    }
}

struct Segmenter {
    source: Source,
    /// Speech on the speaker source is noted here (for the mic leakage check).
    activity: Option<Arc<Activity>>,
    out: Sender<Chunk>,
    partials: Option<Arc<LatestPartials>>,
    chunk_id: u64,
    last_partial_len: usize,
    silence_samples: usize,
    /// Until a chunk has `min_chunk_samples` of speech, it is only cut at a longer pause (`long_silence_samples`),
    /// so quick replies stay whole sentences instead of fragments like "management.".
    min_chunk_samples: usize,
    long_silence_samples: usize,
    max_samples: usize,
    min_speech_samples: usize,
    silence_timeout: Duration,
    min_rms: f32,
    noise_ratio: f32,

    noise: f32,
    pending: Vec<f32>,
    /// The last `PREROLL_FRAMES` frames of silence before speech, as samples.
    preroll: VecDeque<f32>,
    chunk: Option<Vec<f32>>,
    chunk_start: DateTime<Local>,
    speech_samples: usize,
    silence: usize,
    last_frame_at: Instant,
}

/// `recorder` gets a copy of the 16 kHz audio while saving audio is switched on.
pub fn run(core: Arc<Core>, source: Source, input: Receiver<AudioBlock>, out: Sender<Chunk>, recorder: Sender<crate::recorder::Block>) {
    let (silence_s, max_s, min_speech_s, min_rms, noise_ratio, min_chunk_s) = {
        let c = core.cfg.lock().unwrap();
        (
            c.f64("segmenter", "silence_seconds"),
            c.f64("segmenter", "max_chunk_seconds"),
            c.f64("segmenter", "min_speech_seconds"),
            c.f64("segmenter", "min_rms") as f32,
            c.f64("segmenter", "noise_ratio") as f32,
            c.f64("segmenter", "min_chunk_seconds"),
        )
    };
    let mut s = Segmenter {
        source,
        activity: (source == Source::Them).then(|| core.them_activity.clone()),
        out,
        partials: core.partials.clone(),
        chunk_id: 0,
        last_partial_len: 0,
        silence_samples: (silence_s * RATE as f64) as usize,
        min_chunk_samples: (min_chunk_s * RATE as f64) as usize,
        long_silence_samples: (silence_s.max(LONG_SILENCE_S) * RATE as f64) as usize,
        max_samples: (max_s * RATE as f64) as usize,
        min_speech_samples: (min_speech_s * RATE as f64) as usize,
        silence_timeout: Duration::from_secs_f64(silence_s),
        min_rms,
        noise_ratio,
        noise: min_rms,
        pending: Vec::new(),
        preroll: VecDeque::with_capacity(PREROLL_FRAMES * FRAME),
        chunk: None,
        chunk_start: Local::now(),
        speech_samples: 0,
        silence: 0,
        last_frame_at: Instant::now(),
    };
    let mut resampler: Option<(u32, sherpa_onnx::LinearResampler)> = None;
    while !core.stop.load(Ordering::Relaxed) {
        let (rate, block) = match input.recv_timeout(Duration::from_millis(100)) {
            Ok(b) => b,
            Err(RecvTimeoutError::Timeout) => {
                // Loopback delivers nothing while no audio plays, so silence must be detected by wall clock too.
                if s.chunk.is_some() && s.last_frame_at.elapsed() >= s.timeout() {
                    s.flush();
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let block = if rate as usize == RATE {
            block
        } else {
            if resampler.as_ref().map(|r| r.0) != Some(rate) {
                match sherpa_onnx::LinearResampler::create(rate as i32, RATE as i32) {
                    Some(r) => resampler = Some((rate, r)),
                    None => {
                        log::error!("No resampler for {rate} Hz");
                        continue;
                    }
                }
            }
            resampler.as_ref().unwrap().1.resample(&block, false)
        };
        if core.save_audio.load(Ordering::Relaxed) {
            let _ = recorder.send((source, Instant::now(), block.clone()));
        }
        s.pending.extend_from_slice(&block);
        let n = s.pending.len() / FRAME;
        let pending = std::mem::take(&mut s.pending);
        for frame in pending.chunks_exact(FRAME) {
            s.process(frame);
        }
        s.pending = pending;
        s.pending.drain(..n * FRAME); // keeps the buffer: no allocation per block
    }
    s.flush();
}

impl Segmenter {
    /// Pause that ends the current chunk: longer while it holds little speech.
    fn pause_needed(&self) -> usize {
        if self.speech_samples < self.min_chunk_samples { self.long_silence_samples } else { self.silence_samples }
    }

    fn timeout(&self) -> Duration {
        self.silence_timeout.mul_f64(self.pause_needed() as f64 / self.silence_samples.max(1) as f64)
    }

    fn process(&mut self, frame: &[f32]) {
        self.last_frame_at = Instant::now();
        let rms = (frame.iter().map(|v| v * v).sum::<f32>() / frame.len() as f32).sqrt();
        // Noise floor drops instantly and rises slowly (~30 s), so steady background noise is learned.
        self.noise = if rms < self.noise { rms } else { self.noise * 0.999 + rms * 0.001 };
        let speech = rms > self.min_rms.max(self.noise * self.noise_ratio);
        if let (true, Some(a)) = (speech, &self.activity) {
            let now = Local::now();
            a.mark(now - TimeDelta::milliseconds(30), now);
        }

        let Some(chunk) = self.chunk.as_mut() else {
            if speech {
                let mut chunk: Vec<f32> = self.preroll.drain(..).collect();
                chunk.extend_from_slice(frame);
                let secs = chunk.len() as f64 / RATE as f64;
                self.chunk_start = Local::now() - TimeDelta::microseconds((secs * 1e6) as i64);
                self.chunk = Some(chunk);
                self.speech_samples = FRAME;
                self.silence = 0;
                self.chunk_id += 1;
                self.last_partial_len = 0;
            } else {
                if self.preroll.len() >= PREROLL_FRAMES * FRAME {
                    self.preroll.drain(..FRAME);
                }
                self.preroll.extend(frame);
            }
            return;
        };

        chunk.extend_from_slice(frame);
        let chunk_len = chunk.len();
        if speech {
            self.speech_samples += FRAME;
            self.silence = 0;
        } else {
            self.silence += FRAME;
        }
        let pause_needed =
            if self.speech_samples < self.min_chunk_samples { self.long_silence_samples } else { self.silence_samples };
        if self.silence >= pause_needed || chunk_len >= self.max_samples {
            self.flush();
        } else if let Some(partials) = &self.partials {
            if speech && chunk_len - self.last_partial_len >= PARTIAL_EVERY {
                self.last_partial_len = chunk_len;
                partials.put(Chunk {
                    source: self.source,
                    start: self.chunk_start,
                    audio: chunk.clone(),
                    chunk_id: self.chunk_id,
                });
            }
        }
    }

    fn flush(&mut self) {
        if let Some(p) = &self.partials {
            p.discard(self.source);
        }
        if let Some(audio) = self.chunk.take() {
            let make = |audio| Chunk { source: self.source, start: self.chunk_start, audio, chunk_id: self.chunk_id };
            if self.speech_samples >= self.min_speech_samples {
                let _ = self.out.send(make(audio));
            } else if self.last_partial_len > 0 {
                // Too short to keep, but a preview was shown: an empty chunk tells the transcriber to clear it.
                let _ = self.out.send(make(Vec::new()));
            }
        }
        self.speech_samples = 0;
        self.silence = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segmenter(out: Sender<Chunk>) -> Segmenter {
        Segmenter {
            source: Source::Them,
            activity: None,
            out,
            partials: None,
            chunk_id: 0,
            last_partial_len: 0,
            silence_samples: (0.8 * RATE as f64) as usize,
            min_chunk_samples: 4 * RATE,
            long_silence_samples: (LONG_SILENCE_S * RATE as f64) as usize,
            max_samples: 15 * RATE,
            min_speech_samples: RATE * 4 / 10,
            silence_timeout: Duration::from_secs_f64(0.8),
            min_rms: 0.005,
            noise_ratio: 3.0,
            noise: 0.005,
            pending: Vec::new(),
            preroll: VecDeque::new(),
            chunk: None,
            chunk_start: Local::now(),
            speech_samples: 0,
            silence: 0,
            last_frame_at: Instant::now(),
        }
    }

    fn feed(s: &mut Segmenter, seconds: f64, loud: bool) {
        let frame: Vec<f32> = (0..FRAME).map(|i| if loud { (i as f32 * 0.3).sin() * 0.2 } else { 0.0 }).collect();
        for _ in 0..(seconds * RATE as f64) as usize / FRAME {
            s.process(&frame);
        }
    }

    #[test]
    fn chunk_starts_with_300_ms_before_speech() {
        let (tx, rx) = crossbeam_channel::unbounded();
        let mut s = segmenter(tx);
        feed(&mut s, 2.0, false);
        feed(&mut s, 4.5, true);
        feed(&mut s, 1.0, false);
        let chunk = rx.try_recv().expect("a chunk");
        let lead = chunk.audio.iter().take_while(|v| **v == 0.0).count();
        // The loud test frame starts with sin(0) = 0, so allow that one sample.
        assert!((PREROLL_FRAMES * FRAME..=PREROLL_FRAMES * FRAME + 1).contains(&lead), "{lead} silent samples before speech");
    }

    #[test]
    fn short_speech_waits_for_a_longer_pause() {
        let (tx, rx) = crossbeam_channel::unbounded();
        let mut s = segmenter(tx);
        feed(&mut s, 1.0, true); // a short reply ...
        feed(&mut s, 1.0, false); // ... and 1 s of pause: not cut yet (would be at 0.8 s before)
        assert!(rx.try_recv().is_err());
        feed(&mut s, 1.0, true); // the sentence goes on
        feed(&mut s, 1.6, false);
        let chunk = rx.try_recv().expect("cut after 1.5 s of pause");
        assert!(chunk.audio.len() as f64 / RATE as f64 > 3.5, "both parts in one chunk");
        // With 4 s of speech, the normal 0.8 s pause cuts.
        feed(&mut s, 4.5, true);
        feed(&mut s, 0.9, false);
        assert!(rx.try_recv().is_ok());
    }
}
