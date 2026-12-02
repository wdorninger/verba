//! Runs Whisper over speech chunks, tells speakers apart and appends the text to the transcript file.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Local, TimeDelta};
use crossbeam_channel::{Receiver, RecvTimeoutError};

use crate::app::{Core, UiEvent};
use crate::segmenter::{Chunk, RATE, Source};
use crate::engine::Engine;
use crate::textfilter::{MicLevel, clean_parts, speech_level, tail};
use crate::whisper::{Part, Prompt, Whisper};

struct Transcriber {
    core: Arc<Core>,
    /// The voices thread (`[experimental] background_voices`); None = recognised here, inline.
    voices: Option<crossbeam_channel::Sender<VoiceJob>>,
    model: Engine,
    fast_model: Option<Whisper>,
    catching_up: bool,
    /// Recent speaker lines (start, end, lowercased text), to recognise their echo on the mic.
    recent_them: VecDeque<(DateTime<Local>, DateTime<Local>, String)>,
    finalized: HashMap<Source, u64>,
    language: HashMap<Source, String>,
    since_detect: HashMap<Source, i64>,
    /// The end of what was just said per source, passed to Whisper as context.
    previous: HashMap<Source, (String, DateTime<Local>)>,
    mic_level: MicLevel,
}

/// The settings one chunk is transcribed with, read once (one consistent view of the config per chunk).
struct ChunkSettings {
    /// Configured language; `None` = detect.
    language: Option<String>,
    redetect_every: i64,
    vocabulary: String,
    use_previous: bool,
    catchup_seconds: f64,
    model: String,
    mic_leak_ratio: f64,
    echo_dedupe: bool,
    min_seconds: f32,
    /// Live preview: only the last this many seconds (0 = all).
    preview_tail_seconds: f64,
}

impl ChunkSettings {
    fn read(core: &Core) -> ChunkSettings {
        let c = core.cfg.lock().unwrap();
        let language = c.str("whisper", "language");
        ChunkSettings {
            language: (!language.is_empty()).then_some(language),
            redetect_every: c.i64("whisper", "redetect_every").max(1),
            vocabulary: c.str("whisper", "vocabulary"),
            use_previous: c.bool("whisper", "use_previous_text"),
            catchup_seconds: c.f64("whisper", "catchup_seconds"),
            model: c.str("whisper", "model"),
            mic_leak_ratio: c.f64("output", "mic_leak_ratio"),
            echo_dedupe: c.bool("output", "echo_dedupe"),
            min_seconds: c.f64("speakers", "min_seconds") as f32,
            preview_tail_seconds: c.f64("experimental", "preview_tail_seconds").max(0.0),
        }
    }
}

/// Previous text older than this is not used as context.
const PREVIOUS_MAX_AGE_S: i64 = 30;
const PREVIOUS_CHARS: usize = 200;

pub fn run(core: Arc<Core>, input: Receiver<Chunk>) {
    let (model_name, threads, beam) = core.whisper_settings();
    let (backend, int8, background_voices, voice_threads) = {
        let c = core.cfg.lock().unwrap();
        (
            c.str("whisper", "backend"),
            c.bool("experimental", "int8_models"),
            c.bool("experimental", "background_voices"),
            c.i64("speakers", "threads") as i32,
        )
    };
    log::info!("Loading Whisper model '{model_name}' (first run downloads it)...");
    crate::models::set_progress(format!("Loading speech model '{model_name}'…"), None);
    let model = match Engine::load(&model_name, &backend, threads, beam, int8) {
        Ok((m, info)) => {
            let fallback = info.fallback.clone();
            core.set_engine(info);
            if let Some(e) = fallback {
                core.ui.send(UiEvent::Note(format!(
                    "GPU speech recognition unavailable, using the CPU (slower). Reason: {e}"
                )));
            }
            m
        }
        Err(e) => {
            log::error!("Could not load the Whisper model: {e:#}");
            core.set_error(format!("Whisper model failed to load: {e}"));
            return;
        }
    };
    log::info!("Model loaded");
    if let Some(speakers) = &core.speakers {
        crate::models::set_progress("Loading voice recognition…", None);
        if let Err(e) = speakers.load_model(voice_threads) {
            log::error!("Speaker recognition unavailable: {e:#}");
        }
    }
    crate::models::clear_progress();
    core.on_ready();

    // Optionally, voices are recognised and lines written on their own thread, so Whisper can go on with the
    // next chunk meanwhile. One thread, fed in order, keeps the lines in order.
    let (voices, voices_thread) = if background_voices && core.speakers.is_some() {
        let (tx, rx) = crossbeam_channel::unbounded::<VoiceJob>();
        let core = core.clone();
        let handle = std::thread::Builder::new()
            .name("voices".into())
            .spawn(move || {
                for job in rx {
                    write_lines(&core, job);
                }
            })
            .expect("spawn voices thread");
        log::info!("Voices are recognised on their own thread");
        (Some(tx), Some(handle))
    } else {
        (None, None)
    };

    let mut t = Transcriber {
        core: core.clone(),
        voices,
        model,
        fast_model: None,
        catching_up: false,
        recent_them: VecDeque::with_capacity(20),
        finalized: HashMap::new(),
        language: HashMap::new(),
        since_detect: HashMap::new(),
        previous: HashMap::new(),
        mic_level: MicLevel::default(),
    };
    while !(core.stop.load(Ordering::Relaxed) && input.is_empty()) {
        let first = match input.recv_timeout(Duration::from_millis(100)) {
            Ok(c) => c,
            Err(RecvTimeoutError::Timeout) => {
                core.set_delay(0.0);
                // Idle: spend the time on a live preview of speech that is still going on.
                let partial = if t.catching_up { None } else { core.partials.as_ref().and_then(|p| p.pop()) };
                if let Some(p) = partial {
                    if p.chunk_id > t.finalized.get(&p.source).copied().unwrap_or(0) {
                        t.preview(&p);
                    }
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let mut batch = vec![first];
        batch.extend(input.try_iter());
        // Speaker chunks first, so an echoed copy picked up by the mic can be recognised and dropped.
        batch.sort_by_key(|c| (c.source != Source::Them, c.start));
        for chunk in batch {
            t.handle(chunk);
        }
    }
    // Lines still queued for the voices thread are written before the transcriber ends.
    drop(t);
    if let Some(h) = voices_thread {
        let _ = h.join();
    }
}

/// A transcribed chunk on its way to voice recognition and the transcript.
struct VoiceJob {
    chunk: Chunk,
    parts: Vec<Part>,
    text: String,
    min_seconds: f32,
}

/// Tells the voices in a transcribed chunk apart (if voice recognition covers its source) and writes its lines.
fn write_lines(core: &Arc<Core>, job: VoiceJob) {
    let VoiceJob { chunk, parts, text, min_seconds } = job;
    let speakers = match &core.speakers {
        Some(s) if core.speaker_sources.contains(&chunk.source) => s,
        _ => {
            let seconds = (chunk.end() - chunk.start).as_seconds_f64() as f32;
            core.write_line(chunk.start, seconds, chunk.source.id(), chunk.source.label(), &text, chunk.source);
            return;
        }
    };

    // A chunk can hold several voices when people talk without a pause, so each sentence is labelled on its
    // own and a new line starts whenever the voice changes.
    let started = std::time::Instant::now();
    let at = chunk.start.timestamp_millis() as f64 / 1000.0;
    let whos = speakers.label_parts(&chunk.audio, &parts, chunk.source, at, min_seconds, &mut |a| speakers.embed(a));
    log::debug!("voices: {} part(s) in {:.0} ms", parts.len(), started.elapsed().as_secs_f64() * 1e3);
    core.apply_merges(speakers.take_merges());
    // Consecutive sentences of one voice make one line.
    struct Turn<'a> {
        start: f32,
        end: f32,
        id: String,
        label: String,
        texts: Vec<&'a str>,
    }
    let mut turns: Vec<Turn> = Vec::new();
    for ((start, end, text), (id, label)) in parts.iter().zip(whos) {
        match turns.last_mut() {
            Some(t) if t.id == id => {
                t.end = *end;
                t.texts.push(text);
            }
            _ => turns.push(Turn { start: *start, end: *end, id, label, texts: vec![text] }),
        }
    }
    for t in turns {
        let at = chunk.start + TimeDelta::milliseconds((t.start * 1000.0) as i64);
        core.write_line(at, (t.end - t.start).max(0.0), &t.id, &t.label, &t.texts.join(" "), chunk.source);
    }
}

impl Transcriber {
    /// Returns the cleaned parts, the detected language and whether a repetition loop was cut.
    fn transcribe(&mut self, audio: &[f32], language: Option<&str>, fast: bool, prompt: &Prompt) -> (Vec<Part>, Option<String>, bool) {
        let result = match self.fast_model.as_mut().filter(|_| fast) {
            Some(m) => m.transcribe(audio, language, prompt).map(|(parts, detected)| {
                let (parts, shortened) = clean_parts(parts);
                (parts, detected, shortened)
            }),
            None => self.model.transcribe(audio, language, prompt), // already cleaned
        };
        match result {
            Ok(r) => r,
            Err(e) => {
                log::error!("Transcription failed: {e:#}");
                (Vec::new(), None, false)
            }
        }
    }

    /// Vocabulary from the settings and, if switched on, the recent text of the same source.
    fn prompt(&self, source: Source, at: DateTime<Local>, s: &ChunkSettings) -> Prompt {
        let previous = match self.previous.get(&source) {
            Some((text, when)) if s.use_previous && (at - *when).num_seconds() < PREVIOUS_MAX_AGE_S => text.clone(),
            _ => String::new(),
        };
        Prompt { vocabulary: s.vocabulary.clone(), previous }
    }

    fn remember(&mut self, source: Source, text: &str, end: DateTime<Local>, shortened: bool) {
        if shortened {
            self.previous.remove(&source); // don't feed a loop back in
            return;
        }
        let joined = match self.previous.get(&source) {
            Some((old, when)) if (end - *when).num_seconds() < PREVIOUS_MAX_AGE_S => format!("{old} {text}"),
            _ => text.to_string(),
        };
        self.previous.insert(source, (tail(&joined, PREVIOUS_CHARS), end));
    }

    /// Falls back to the fast 'base' model while transcription lags far behind the speech.
    fn pick_fast(&mut self, chunk: &Chunk, s: &ChunkSettings) -> bool {
        let delay = (Local::now() - chunk.end()).as_seconds_f64();
        self.core.set_delay(delay);
        if self.model.is_gpu() {
            return false; // the GPU is already faster than CPU 'base', so falling back wouldn't help
        }
        let (catchup, model) = (s.catchup_seconds, s.model.as_str());
        if !self.catching_up && catchup > 0.0 && delay > catchup && model != "base" && model != "tiny" {
            log::info!("{delay:.0} s behind: switching to fast model until caught up");
            if self.fast_model.is_none() {
                let (_, threads, beam) = self.core.whisper_settings();
                match Whisper::load("base-q8_0", threads, beam) {
                    Ok(m) => self.fast_model = Some(m),
                    Err(e) => log::error!("Could not load the fast model: {e:#}"),
                }
            }
            self.catching_up = self.fast_model.is_some();
        } else if self.catching_up && delay < 5.0 {
            log::info!("Caught up: back to '{model}'");
            self.catching_up = false;
        }
        self.core.set_catching_up(self.catching_up);
        self.catching_up
    }

    fn preview(&mut self, chunk: &Chunk) {
        let s = ChunkSettings::read(&self.core);
        let language = s.language.clone().or_else(|| self.language.get(&chunk.source).cloned());
        let prompt = self.prompt(chunk.source, chunk.start, &s);
        // Each preview transcribes the unfinished chunk from its start, so long speech gets ever more
        // expensive; optionally only its end is previewed.
        let tail = (s.preview_tail_seconds * RATE as f64) as usize;
        let cut = tail > 0 && chunk.audio.len() > tail;
        let audio = if cut { &chunk.audio[chunk.audio.len() - tail..] } else { &chunk.audio[..] };
        let (parts, _, _) = self.transcribe(audio, language.as_deref(), false, &prompt);
        let mut text = parts.iter().map(|p| p.2.as_str()).collect::<Vec<_>>().join(" ");
        if cut && !text.is_empty() {
            text = format!("… {text}");
        }
        // The final version may have arrived while this preview was being computed.
        if !text.is_empty() && chunk.chunk_id > self.finalized.get(&chunk.source).copied().unwrap_or(0) {
            self.core.ui.send(UiEvent::Partial { label: chunk.source.label().into(), text });
        }
    }

    fn handle(&mut self, chunk: Chunk) {
        self.finalized.insert(chunk.source, chunk.chunk_id);
        if self.core.partials.is_some() {
            self.core.ui.send(UiEvent::Partial { label: chunk.source.label().into(), text: String::new() });
        }
        if chunk.audio.is_empty() {
            return;
        }
        let s = ChunkSettings::read(&self.core);
        let configured = s.language.clone();
        let redetect_every = s.redetect_every;
        let mut language = configured.clone();
        if language.is_none() && self.since_detect.get(&chunk.source).copied().unwrap_or(redetect_every) < redetect_every
        {
            // Language detection costs extra, so only re-check now and then.
            language = self.language.get(&chunk.source).cloned();
            *self.since_detect.get_mut(&chunk.source).unwrap() += 1;
        }
        let fast = self.pick_fast(&chunk, &s);
        // A quiet mic chunk while the call is talking is headset leakage or room noise, which Whisper turns
        // into invented sentences: skip it (also saves the GPU time).
        let mut mic_level = None;
        if chunk.source == Source::Me {
            let level = speech_level(&chunk.audio);
            let secs = (chunk.end() - chunk.start).as_seconds_f64().max(0.01);
            let overlap = self.core.them_activity.overlap(chunk.start, chunk.end()) / secs;
            if self.mic_level.is_leak(level, overlap, s.mic_leak_ratio) {
                log::debug!(
                    "Skipped quiet mic chunk during call audio ({secs:.1} s, level {level:.4}, usual {:.4})",
                    self.mic_level.median().unwrap_or(0.0)
                );
                return;
            }
            if overlap < 0.2 {
                mic_level = Some(level); // counted as the user's level only if it turns out to be speech
            }
        }
        let prompt = self.prompt(chunk.source, chunk.start, &s);
        let (parts, detected, shortened) = self.transcribe(&chunk.audio, language.as_deref(), fast, &prompt);
        if language.is_none() && configured.is_none() {
            if let Some(d) = detected {
                self.language.insert(chunk.source, d);
                self.since_detect.insert(chunk.source, 1); // counts the detecting chunk itself
            }
        }
        if parts.is_empty() {
            return;
        }
        if let Some(level) = mic_level {
            self.mic_level.add(level);
        }
        let text = parts.iter().map(|p| p.2.as_str()).collect::<Vec<_>>().join(" ");
        self.remember(chunk.source, &text, chunk.end(), shortened);
        if chunk.source == Source::Them {
            if self.recent_them.len() == 20 {
                self.recent_them.pop_front();
            }
            self.recent_them.push_back((chunk.start, chunk.end(), text.to_lowercase()));
        } else if s.echo_dedupe && self.is_echo(&chunk, &text) {
            log::debug!("Dropped echo: {text}");
            return;
        }
        let job = VoiceJob { chunk, parts, text, min_seconds: s.min_seconds };
        match &self.voices {
            Some(tx) => {
                let _ = tx.send(job);
            }
            None => write_lines(&self.core, job),
        }
    }

    fn is_echo(&self, chunk: &Chunk, text: &str) -> bool {
        let slack = TimeDelta::seconds(2);
        let text = text.to_lowercase();
        self.recent_them.iter().any(|(start, end, them)| {
            chunk.start <= *end + slack
                && *start - slack <= chunk.end()
                && similar::TextDiff::from_chars(text.as_str(), them.as_str()).ratio() > 0.6
        })
    }
}
