//! Shared application state and actions (the non-UI part of the tray app).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use chrono::{DateTime, Local};
use crossbeam_channel::{Receiver, Sender};
use toml::Value;

use crate::answers::Answerer;
use crate::capture::CaptureHandle;
use crate::config::{Config, resolve, root, save_setting};
use crate::segmenter::{Chunk, LatestPartials, Source};
use crate::speakers::SpeakerRegistry;
use crate::writer::TranscriptWriter;

/// Everything the window shows comes through these events.
pub enum UiEvent {
    /// `seconds`: how long the line was spoken (0 for notes), to find it in the recording.
    /// `start`: the exact start time (`time` is to the second).
    Line { time: String, start: chrono::NaiveTime, seconds: f32, speaker_id: String, label: String, text: String },
    Partial { label: String, text: String },
    Note(String),
    /// `thumb`: a small RGBA copy ([width, height], pixels) shown in the transcript.
    Screenshot { time: String, path: PathBuf, thumb: Option<([usize; 2], Vec<u8>)> },
    Summary { title: String, text: String, path: Option<PathBuf> },
    Summarizing(bool),
    AnswerPending { qid: u64, time: String, label: String, question: String },
    AnswerDone { qid: u64, text: String },
    AnswerSkipped(u64),
    AnswerError { qid: u64, message: String },
    /// Two voices were found to be one person: earlier lines of `from_id` now show `name`.
    SpeakersMerged { from_id: String, into_id: String, name: String },
    /// A final transcript was written; the window offers to open it.
    FinalReady(PathBuf),
}

/// Sends events to the window and wakes it up (once the window exists).
pub struct UiSink {
    tx: Sender<UiEvent>,
    pub ctx: OnceLock<eframe::egui::Context>,
}

impl UiSink {
    pub fn send(&self, e: UiEvent) {
        let _ = self.tx.send(e);
        self.repaint();
    }
    pub fn repaint(&self) {
        if let Some(c) = self.ctx.get() {
            c.request_repaint();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Loading,
    Recording,
    Waiting,
    Paused,
    Error,
}

/// Speaker label of notes written by the user (transcript file and window).
pub const NOTE_LABEL: &str = "Note";

pub const SETTING_KEYS: &[&str] = &[
    "summary.enabled",
    "summary.model",
    "summary.auto_after_call",
    "summary.language",
    "summary.instructions",
    "summary.markdown",
    "summary.word",
    "claude.exe",
    "claude.settings",
    "claude.mcp_config",
    "answers.enabled",
    "answers.model",
    "answers.web_search",
    "answers.sources",
    "answers.context_lines",
    "whisper.language",
    "whisper.vocabulary",
    "whisper.model",
    "whisper.backend",
    "whisper.beam_size",
    "whisper.cpu_threads",
    "whisper.use_previous_text",
    "segmenter.max_chunk_seconds",
    "segmenter.silence_seconds",
    "ui.live_preview",
    "speakers.enabled",
    "speakers.sources",
    "speakers.threads",
    "speakers.model",
    "experimental.int8_models",
    "experimental.parallel_diarization",
    "experimental.background_voices",
    "experimental.preview_tail_seconds",
    "recording.save_audio",
    "final.auto",
    "final.model",
    "output.obsidian_folder",
    "capture.calls_only",
    "capture.auto_stop_minutes",
    "speakers.threshold",
    "screenshots.monitor",
    "screenshots.auto",
    "screenshots.change_percent",
    "screenshots.hide_window",
    "ui.theme",
    "hotkeys.bookmark",
    "hotkeys.note",
    "hotkeys.screenshot",
    "hotkeys.pause",
];

pub struct Core {
    pub cfg: Mutex<Config>,
    pub stop: AtomicBool,
    /// What capture obeys: manual pause, or no call in calls-only mode.
    pub paused: Arc<AtomicBool>,
    /// Until this time (ms since the Unix epoch) the speaker capture ignores what it hears: our own playback.
    pub playback_until: Arc<AtomicU64>,
    pub manual_pause: AtomicBool,
    /// Pressed Start at least once: the app starts paused, so a session name can be entered first.
    started: AtomicBool,
    /// Settings → Audio: also save the audio as MP3 (read by the recorder and the segmenters).
    pub save_audio: AtomicBool,
    /// A recording being transcribed again: status text and share done.
    retranscribing: Mutex<Option<(String, f32)>>,
    /// The final transcript being made (status text and share done).
    finalizing: Mutex<Option<(String, f32)>>,
    /// Recordings waiting for their final transcript (oldest first), and whether the worker runs.
    final_queue: Mutex<(std::collections::VecDeque<PathBuf>, bool)>,
    /// The final transcript waits: a call is being recorded or someone spoke recently.
    final_paused: AtomicBool,
    /// Copies of the transcripts in the Obsidian vault (`[output] obsidian_folder`).
    pub obsidian: crate::obsidian::Mirror,
    pub calls_only: AtomicBool,
    pub call_app: Mutex<Option<String>>,
    /// Last transcribed line, or when recording (re)started: drives the auto stop after silence.
    last_speech: Mutex<Instant>,
    /// The current pause came from silence, not the user: a new call lifts it.
    silence_paused: AtomicBool,
    loaded: AtomicBool,
    error: Mutex<Option<String>>,
    delay: AtomicU32,
    catching_up: AtomicBool,
    engine: Mutex<Option<crate::engine::EngineInfo>>,
    pub partials: Option<Arc<LatestPartials>>,
    /// When the speaker side (the call) had speech, for the mic leakage check.
    pub them_activity: Arc<crate::segmenter::Activity>,
    pub speakers: Option<SpeakerRegistry>,
    pub speaker_sources: Vec<Source>,
    pub writer: TranscriptWriter,
    pub answerer: Answerer,
    pub ui: UiSink,
    pub capture: CaptureHandle,
    chunks: Receiver<Chunk>,
    threads: Mutex<Vec<(JoinHandle<()>, Duration)>>,
    shutdown_once: Once,
}

impl Core {
    pub fn new(mut cfg: Config, capture: CaptureHandle, chunks: Receiver<Chunk>) -> (Core, Receiver<UiEvent>) {
        // Claude (summaries and answers) always starts switched off; nothing is sent until the user turns it on.
        cfg.set("summary", "enabled", Value::Boolean(false));
        // Recording always starts in "All audio" mode; "Only calls" can be chosen per session.
        cfg.set("capture", "calls_only", Value::Boolean(false));
        let sources = Core::capture_sources(&cfg);
        let speaker_sources: Vec<Source> = if cfg.bool("speakers", "enabled") {
            cfg.str_list("speakers", "sources")
                .iter()
                .filter_map(|s| Source::from_id(s))
                .filter(|s| sources.contains(s))
                .collect()
        } else {
            Vec::new()
        };
        let speakers = (!speaker_sources.is_empty()).then(|| {
            SpeakerRegistry::new(
                root().join("speakers.json"),
                &cfg.str("speakers", "model"),
                cfg.f64("speakers", "threshold"),
                cfg.f64("speakers", "min_seconds"),
            )
        });
        let (tx, rx) = crossbeam_channel::unbounded();
        let core = Core {
            stop: AtomicBool::new(false),
            paused: Arc::new(AtomicBool::new(true)),
            playback_until: Arc::new(AtomicU64::new(0)),
            // Nothing is recorded until the user presses Start (after naming the session, if they like).
            manual_pause: AtomicBool::new(true),
            started: AtomicBool::new(false),
            save_audio: AtomicBool::new(cfg.bool("recording", "save_audio")),
            retranscribing: Mutex::new(None),
            finalizing: Mutex::new(None),
            final_queue: Mutex::new((std::collections::VecDeque::new(), false)),
            final_paused: AtomicBool::new(false),
            obsidian: crate::obsidian::Mirror::default(),
            calls_only: AtomicBool::new(cfg.bool("capture", "calls_only")),
            call_app: Mutex::new(None),
            last_speech: Mutex::new(Instant::now()),
            silence_paused: AtomicBool::new(false),
            loaded: AtomicBool::new(false),
            error: Mutex::new(None),
            delay: AtomicU32::new(0),
            catching_up: AtomicBool::new(false),
            engine: Mutex::new(None),
            partials: cfg.bool("ui", "live_preview").then(|| Arc::new(LatestPartials::default())),
            them_activity: Arc::default(),
            speakers,
            speaker_sources,
            writer: TranscriptWriter::new(resolve(&cfg.str("output", "directory"))),
            answerer: Answerer::default(),
            ui: UiSink { tx, ctx: OnceLock::new() },
            capture,
            chunks,
            threads: Mutex::new(Vec::new()),
            shutdown_once: Once::new(),
            cfg: Mutex::new(cfg),
        };
        core.apply_pause();
        if let Some(n) = core.speakers.as_ref().and_then(|s| s.take_notice()) {
            core.ui.send(UiEvent::Note(n));
        }
        core.ui.send(UiEvent::Note("Not recording yet: enter a session name if you like, then press Record".into()));
        (core, rx)
    }

    pub fn capture_sources(cfg: &Config) -> Vec<Source> {
        let mut s = Vec::new();
        if cfg.bool("capture", "mic") {
            s.push(Source::Me);
        }
        if cfg.bool("capture", "speakers") {
            s.push(Source::Them);
        }
        s
    }

    pub fn whisper_settings(&self) -> (String, i32, i32) {
        let c = self.cfg.lock().unwrap();
        (c.str("whisper", "model"), c.i64("whisper", "cpu_threads") as i32, c.i64("whisper", "beam_size") as i32)
    }

    // --- state ---
    pub fn state(&self) -> State {
        if self.error.lock().unwrap().is_some() {
            State::Error
        } else if !self.loaded.load(Ordering::Relaxed) {
            State::Loading
        } else if self.manual_pause.load(Ordering::Relaxed) {
            State::Paused
        } else if self.calls_only.load(Ordering::Relaxed) && self.call_app.lock().unwrap().is_none() {
            State::Waiting
        } else {
            State::Recording
        }
    }

    pub fn status(&self) -> String {
        if let Some(e) = self.error.lock().unwrap().as_ref() {
            return e.clone();
        }
        let mut parts: Vec<String> = Vec::new();
        match self.state() {
            State::Loading => {
                return match crate::models::progress() {
                    Some((text, Some(f))) => format!("{text} ({:.0}%)", f * 100.0),
                    Some((text, None)) => text,
                    None => "Loading model…".into(),
                };
            }
            State::Paused if !self.started.load(Ordering::Relaxed) => {
                parts.push("Ready – enter a session name and press Record".into())
            }
            State::Paused => parts.push("Paused".into()),
            State::Waiting => parts.push("Waiting for a call…".into()),
            _ => {
                parts.push("Recording".into());
                if let Some(app) = self.call_app.lock().unwrap().as_ref() {
                    parts.push(format!("in call ({app})"));
                }
            }
        }
        let delay = self.delay();
        if delay >= 3.0 {
            parts.push(format!("delay {delay:.0} s"));
        }
        if self.catching_up.load(Ordering::Relaxed) {
            parts.push("fast model (catching up)".into());
        }
        if let Some((text, done)) = self.retranscribing.lock().unwrap().as_ref() {
            parts.push(format!("re-transcribing: {text} {:.0} %", done * 100.0));
        }
        parts.join(" · ")
    }

    /// Work in the background (final transcripts), for the status bar and the tray: None when idle.
    pub fn background_status(&self) -> Option<String> {
        let queued = self.final_queue.lock().unwrap().0.len();
        let current = self.finalizing.lock().unwrap().clone();
        let mut text = match current {
            Some((text, done)) => {
                let paused = if self.final_paused.load(Ordering::Relaxed) { " · paused for the call" } else { "" };
                format!("Final {text} {:.0} %{paused}", done * 100.0)
            }
            None if queued > 0 => "Final transcript: starting".to_string(),
            None => return None,
        };
        if queued > 0 {
            text.push_str(&format!(" · {queued} queued"));
        }
        Some(text)
    }

    /// Recordings waiting for a final transcript, the one being made included.
    pub fn final_jobs(&self) -> usize {
        self.final_queue.lock().unwrap().0.len() + usize::from(self.finalizing())
    }

    pub fn delay(&self) -> f32 {
        f32::from_bits(self.delay.load(Ordering::Relaxed))
    }
    pub fn set_delay(&self, d: f64) {
        self.delay.store((d.max(0.0) as f32).to_bits(), Ordering::Relaxed);
    }
    pub fn set_engine(&self, info: crate::engine::EngineInfo) {
        *self.engine.lock().unwrap() = Some(info);
        self.ui.repaint();
    }
    pub fn engine(&self) -> Option<crate::engine::EngineInfo> {
        self.engine.lock().unwrap().clone()
    }
    pub fn set_catching_up(&self, on: bool) {
        self.catching_up.store(on, Ordering::Relaxed);
    }
    pub fn set_error(&self, e: String) {
        *self.error.lock().unwrap() = Some(e);
        self.ui.repaint();
    }

    pub fn on_ready(&self) {
        self.loaded.store(true, Ordering::Relaxed);
        self.apply_pause();
    }

    fn apply_pause(&self) {
        let pause = self.manual_pause.load(Ordering::Relaxed)
            || (self.calls_only.load(Ordering::Relaxed) && self.call_app.lock().unwrap().is_none());
        self.paused.store(pause, Ordering::Relaxed);
        self.ui.repaint();
    }

    fn save(&self, section: &str, key: &str, value: &Value) {
        if let Err(e) = save_setting(section, key, value) {
            log::error!("Could not save {section}.{key} to config.toml: {e:#}");
        }
    }

    /// The speaker capture ignores the next `d` (a recording is being played back).
    pub fn ignore_speakers_for(&self, d: Duration) {
        let until = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default() + d;
        self.playback_until.store(until.as_millis() as u64, Ordering::Relaxed);
    }

    /// Writes one transcript line (spoken for `seconds` from `start`): file, window and the question spotter.
    pub fn write_line(&self, start: DateTime<Local>, seconds: f32, speaker_id: &str, label: &str, text: &str, source: Source) {
        // Use the voice's current name: a line identified just before a rename or merge gets the new one.
        let current = self.speakers.as_ref().and_then(|s| s.current(speaker_id));
        let (speaker_id, label) = match &current {
            Some((id, name)) => (id.as_str(), name.as_str()),
            None => (speaker_id, label),
        };
        let time = start.format("%H:%M:%S").to_string();
        let line = format!("[{time}] [{label}] {text}");
        // Spoken before Stop / New transcript but transcribed only now: it belongs to the finished transcript,
        // not to the new one (nor its window or Claude's context).
        if let Some(previous) = self.writer.previous_for(start) {
            log::info!("[{time}] [{label}] ({} words) -> previous transcript", text.split_whitespace().count());
            self.writer.append_to(&previous, &line);
            return;
        }
        // The text only at debug level: a paragraph removed later must not stay in the log.
        log::info!("[{time}] [{label}] ({} words)", text.split_whitespace().count());
        log::debug!("{line}");
        *self.last_speech.lock().unwrap() = Instant::now();
        self.writer.append(&line);
        self.ui.send(UiEvent::Line {
            time: time.clone(),
            start: start.time(),
            seconds,
            speaker_id: speaker_id.into(),
            label: label.into(),
            text: text.into(),
        });
        self.answerer.on_line(self, source, &time, label, text);
    }

    /// Pauses recording after `capture.auto_stop_minutes` without a transcribed line (0 = never).
    /// Called every few seconds; the time only counts while actually recording.
    pub fn check_silence(&self) {
        let minutes = self.cfg.lock().unwrap().f64("capture", "auto_stop_minutes");
        let mut last = self.last_speech.lock().unwrap();
        if self.state() != State::Recording || minutes <= 0.0 {
            *last = Instant::now();
            return;
        }
        if last.elapsed() < Duration::from_secs_f64(minutes * 60.0) {
            return;
        }
        *last = Instant::now();
        drop(last);
        log::info!("No speech for {minutes} min: recording paused");
        self.manual_pause.store(true, Ordering::Relaxed);
        self.silence_paused.store(true, Ordering::Relaxed);
        self.apply_pause();
        let stamp = Local::now().format("%H:%M");
        self.ui.send(UiEvent::Note(format!("Recording paused after {minutes} min of silence {stamp} (press Resume to continue)")));
    }

    // --- actions ---
    pub fn toggle_pause(&self) {
        if !self.started.swap(true, Ordering::Relaxed) {
            log::info!("Recording started");
        }
        let paused = !self.manual_pause.fetch_xor(true, Ordering::Relaxed);
        if !paused {
            self.writer.mark_start(); // a transcript without a line yet starts now
        }
        self.silence_paused.store(false, Ordering::Relaxed);
        self.apply_pause();
    }

    /// Whether Start was pressed for the current transcript (it is reset by New transcript / Stop).
    pub fn started(&self) -> bool {
        self.started.load(Ordering::Relaxed)
    }

    /// Text for the pause button and tray item.
    pub fn pause_label(&self) -> &'static str {
        if !self.started.load(Ordering::Relaxed) {
            "Start"
        } else if self.manual_pause.load(Ordering::Relaxed) {
            "Resume"
        } else {
            "Pause"
        }
    }

    pub fn set_calls_only(&self, calls_only: bool) {
        if self.calls_only.swap(calls_only, Ordering::Relaxed) == calls_only {
            return;
        }
        log::info!("Record: {}", if calls_only { "only during calls" } else { "all audio" });
        // Only for this session: the app always starts with "All audio".
        self.cfg.lock().unwrap().set("capture", "calls_only", Value::Boolean(calls_only));
        self.apply_pause();
    }

    pub fn on_call(self: &Arc<Self>, app: Option<String>) {
        let previous = std::mem::replace(&mut *self.call_app.lock().unwrap(), app.clone());
        let stamp = Local::now().format("%H:%M");
        match (&previous, &app) {
            (None, Some(app)) => {
                if self.silence_paused.swap(false, Ordering::Relaxed) {
                    self.manual_pause.store(false, Ordering::Relaxed); // a new call: record again
                }
                if self.calls_only.load(Ordering::Relaxed) {
                    self.writer.new_file(app);
                }
                // Unnamed voices are only for the call they were heard in.
                if let Some(s) = &self.speakers {
                    s.forget_unnamed();
                }
                self.ui.send(UiEvent::Note(format!("Call started ({app}) {stamp}")));
            }
            (Some(prev), None) => {
                self.ui.send(UiEvent::Note(format!("Call ended ({prev}) {stamp}")));
                let auto = {
                    let c = self.cfg.lock().unwrap();
                    c.bool("summary", "enabled") && c.bool("summary", "auto_after_call")
                };
                if self.calls_only.load(Ordering::Relaxed) && auto {
                    self.summarize(Some(self.writer.path()), true);
                }
            }
            _ => {}
        }
        self.apply_pause();
    }

    pub fn get_settings(&self) -> Vec<(String, Value)> {
        let c = self.cfg.lock().unwrap();
        SETTING_KEYS
            .iter()
            .map(|key| {
                let (section, name) = key.split_once('.').unwrap();
                let v = if *key == "capture.calls_only" {
                    Value::Boolean(self.calls_only.load(Ordering::Relaxed))
                } else {
                    c.get(section, name).cloned().unwrap_or(Value::String(String::new()))
                };
                (key.to_string(), v)
            })
            .collect()
    }

    /// Applies settings from the window live (where possible) and saves them to config.toml.
    pub fn apply_settings(&self, changed: Vec<(String, Value)>) {
        for (key, value) in changed {
            let (section, name) = key.split_once('.').unwrap();
            if key == "capture.calls_only" {
                self.set_calls_only(value.as_bool().unwrap_or(true)); // saves itself
                continue;
            }
            if key == "summary.enabled" {
                // Only for this session: Claude always starts switched off.
                self.cfg.lock().unwrap().set(section, name, value.clone());
                log::info!("Claude {}", if value.as_bool() == Some(true) { "enabled" } else { "disabled" });
                continue;
            }
            if key == "recording.save_audio" {
                self.save_audio.store(value.as_bool() == Some(true), Ordering::Relaxed);
            }
            if key == "speakers.threshold" {
                if let (Some(s), Some(t)) = (&self.speakers, value.as_float()) {
                    s.set_threshold(t);
                }
            }
            self.cfg.lock().unwrap().set(section, name, value.clone());
            self.save(section, name, &value);
            log::info!("Setting {key} = {value}");
        }
        self.apply_pause();
    }

    pub fn summarize(self: &Arc<Self>, path: Option<PathBuf>, wait_for_backlog: bool) {
        let (model, setup, options) = {
            let c = self.cfg.lock().unwrap();
            if !c.bool("summary", "enabled") {
                return;
            }
            (c.str("summary", "model"), crate::claude::ClaudeSetup::from_config(&c), crate::claude::SummaryOptions::from_config(&c))
        };
        let path = path.unwrap_or_else(|| self.writer.path());
        self.ui.send(UiEvent::Summarizing(true));
        let core = self.clone();
        std::thread::Builder::new()
            .name("summary".into())
            .spawn(move || {
                if wait_for_backlog {
                    // Let the last sentences of the call reach the file first.
                    let deadline = Instant::now() + Duration::from_secs(180);
                    while Instant::now() < deadline && (!core.chunks.is_empty() || core.delay() > 0.0) {
                        std::thread::sleep(Duration::from_secs(1));
                    }
                }
                let name = crate::file_name(&path);
                let event = match crate::claude::summarize(&path, &model, &setup, &options) {
                    Ok(s) => UiEvent::Summary { title: format!("Summary – {name}"), text: s.text, path: s.files.into_iter().next() },
                    Err(e) => {
                        log::error!("Summary failed: {e:#}");
                        UiEvent::Summary { title: "Summary failed".into(), text: format!("{e:#}"), path: None }
                    }
                };
                core.ui.send(event);
            })
            .expect("spawn summary thread");
    }

    /// Settings → Forget voices: drops every voiceprint and name (speakers.json is deleted).
    pub fn clear_speakers(&self) {
        let Some(s) = &self.speakers else { return };
        let named = s.clear();
        let stamp = Local::now().format("%H:%M");
        self.ui.send(UiEvent::Note(format!(
            "All voices and names forgotten ({named} named) {stamp}; new voices start as new speakers"
        )));
    }

    /// Settings → Voices → Forget: drops one voiceprint and its name.
    pub fn forget_speaker(&self, speaker_id: &str) {
        let Some(name) = self.speakers.as_ref().and_then(|s| s.forget(speaker_id)) else { return };
        let stamp = Local::now().format("%H:%M");
        self.ui.send(UiEvent::Note(format!("Voice \"{name}\" forgotten {stamp}; that person starts again as a new speaker")));
    }

    pub fn rename_speaker(&self, speaker_id: &str, name: &str) -> Option<(String, String, String)> {
        let result = self.speakers.as_ref()?.rename(speaker_id, name)?;
        if let Err(e) = self.writer.rename(&result.0, &result.2) {
            log::error!("Could not update transcript file: {e}");
        }
        self.answerer.rename(&result.0, &result.2);
        Some(result)
    }

    /// "This line": one line given to another name. The transcript file, answers file and Claude's context
    /// follow; voiceprints and voice names are not changed.
    pub fn rename_line(&self, time: &str, old_label: &str, text: &str, new_label: &str) {
        if let Err(e) = self.writer.rename_line(time, old_label, text, new_label) {
            log::error!("Could not update transcript file: {e}");
        }
        self.answerer.rename_line(time, old_label, text, new_label);
        log::info!("Line {time} {old_label} -> {new_label}");
    }

    /// "This line" given to a known voice: the line's voiceprint teaches that voice (and stops counting for
    /// the voice it was taken for). `start` is the line's time of day today.
    pub fn confirm_voice(&self, speaker_id: &str, start: chrono::NaiveTime, seconds: f32) {
        let Some(s) = &self.speakers else { return };
        let Some(at) = Local::now().date_naive().and_time(start).and_local_timezone(Local).single() else { return };
        let from = at.timestamp_millis() as f64 / 1000.0;
        s.confirm(speaker_id, from, from + seconds as f64);
    }

    /// A new name for one paragraph: a named voice made from its voiceprint (None if there is none).
    pub fn voice_from_line(&self, name: &str, start: chrono::NaiveTime, seconds: f32) -> Option<(String, String)> {
        let s = self.speakers.as_ref()?;
        let at = Local::now().date_naive().and_time(start).and_local_timezone(Local).single()?;
        let from = at.timestamp_millis() as f64 / 1000.0;
        s.name_from_line(name, from, from + seconds as f64)
    }

    /// A line's text edited in the window: file and Claude's context follow.
    pub fn edit_line(&self, time: &str, label: &str, old_text: &str, new_text: &str) {
        if let Err(e) = self.writer.edit_line(time, label, old_text, new_text) {
            log::error!("Could not update transcript file: {e}");
        }
        self.answerer.replace_line(&format!("[{time}] [{label}] {old_text}"), Some(format!("[{time}] [{label}] {new_text}")));
        log::info!("Line {time} [{label}] edited");
    }

    /// Redacts a line: removed from the file, the answers file and Claude's context, and noted in the
    /// `.edits` file so the final transcript leaves it out too. Not logged with its text.
    pub fn remove_line(&self, time: &str, start: chrono::NaiveTime, seconds: f32, label: &str, text: &str) {
        if let Err(e) = self.writer.remove_line(time, start, seconds, label, text) {
            log::error!("Could not update transcript file: {e}");
        }
        self.answerer.replace_line(&format!("[{time}] [{label}] {text}"), None);
        log::info!("Line {time} [{label}] removed");
    }

    /// A written note: goes into the transcript file as `[time] [Note] text` and into Claude's context.
    /// Returns the time stamp.
    pub fn add_note(&self, text: &str) -> String {
        let time = Local::now().format("%H:%M:%S").to_string();
        self.writer.append(&format!("[{time}] [{NOTE_LABEL}] {text}"));
        self.writer.record_edit(&crate::writer::Edit::Note { time: time.clone(), text: text.to_string() });
        self.answerer.add_note(&time, NOTE_LABEL, text);
        time
    }

    /// Lines named by hand renamed together (no voice behind them): file and Claude's context follow.
    pub fn relabel_lines(&self, old_label: &str, new_label: &str) {
        if let Err(e) = self.writer.rename(old_label, new_label) {
            log::error!("Could not update transcript file: {e}");
        }
        self.answerer.rename(old_label, new_label);
    }

    /// Voices merged automatically: earlier lines in the file, the answers context and the window follow.
    pub fn apply_merges(&self, merges: Vec<crate::speakers::Merge>) {
        for m in merges {
            if let Err(e) = self.writer.rename(&m.from_name, &m.into_name) {
                log::error!("Could not update transcript file: {e}");
            }
            self.answerer.rename(&m.from_name, &m.into_name);
            self.ui.send(UiEvent::SpeakersMerged { from_id: m.from_id, into_id: m.into_id, name: m.into_name });
        }
    }

    /// "New transcript": later lines go to a new file in a new folder; Claude no longer sees the old lines.
    /// Recording stops and waits for Start again (as after launch), so the new session can be named first.
    pub fn new_transcript(&self) {
        let suffix = self.call_app.lock().unwrap().clone().unwrap_or_default();
        self.writer.new_file(&suffix);
        if let Some(s) = &self.speakers {
            s.forget_unnamed();
        }
        self.answerer.reset_context();
        self.started.store(false, Ordering::Relaxed);
        self.manual_pause.store(true, Ordering::Relaxed);
        self.silence_paused.store(false, Ordering::Relaxed);
        self.apply_pause();
        log::info!("New transcript started; waiting for Record");
        self.ui.send(UiEvent::Note(format!("New transcript {} – press Record to start", Local::now().format("%H:%M"))));
    }

    /// Names the session: appended to the transcript folder, which is renamed if it already exists.
    pub fn set_session_name(&self, name: &str) {
        let stamp = Local::now().format("%H:%M");
        match self.writer.set_tag(name) {
            Ok(()) => {
                let tag = self.writer.tag();
                log::info!("Session name: {tag:?}");
                let note = if tag.is_empty() { format!("Session name removed {stamp}") } else { format!("Session name \"{tag}\" {stamp}") };
                self.ui.send(UiEvent::Note(note));
            }
            Err(e) => {
                log::error!("Could not rename the transcript folder: {e}");
                self.ui.send(UiEvent::Note(format!("Could not rename the transcript folder ({e}); the name stays as it was")));
            }
        }
    }

    /// The recorder closed an MP3 (new transcript, call ended, or saving switched off): make the final
    /// transcript of it in the background if `[final] auto` is on and the recording is long enough.
    pub fn on_recording_finished(self: &Arc<Self>, audio: PathBuf, seconds: f64) {
        let auto = self.cfg.lock().unwrap().bool("final", "auto");
        if !auto || self.stop.load(Ordering::Relaxed) || seconds < 60.0 {
            return;
        }
        self.make_final(audio);
    }

    pub fn finalizing(&self) -> bool {
        self.finalizing.lock().unwrap().is_some()
    }

    /// While a call is being recorded, or someone spoke in a live recording recently, the final pass waits, so
    /// it doesn't slow the live transcript down (both use the GPU and CPU).
    fn live_busy(&self) -> bool {
        self.state() == State::Recording
            && (self.call_app.lock().unwrap().is_some() || self.last_speech.lock().unwrap().elapsed() < Duration::from_secs(120))
    }

    /// Blocks while the final pass has to give way to live recording.
    fn final_wait(&self) {
        if !self.live_busy() || self.stop.load(Ordering::Relaxed) {
            return;
        }
        if !self.final_paused.swap(true, Ordering::Relaxed) {
            log::info!("Final transcript paused: live recording goes first");
            self.ui.repaint();
        }
        while self.live_busy() && !self.stop.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_secs(2));
        }
        if self.final_paused.swap(false, Ordering::Relaxed) {
            log::info!("Final transcript continues");
            self.ui.repaint();
        }
    }

    /// The Obsidian vault folder, if set and present.
    pub fn obsidian_folder(&self) -> Option<PathBuf> {
        crate::obsidian::folder(&self.cfg.lock().unwrap().str("output", "obsidian_folder"))
    }

    /// Keeps the current transcript's note in the Obsidian vault up to date (every few seconds).
    pub fn start_obsidian_mirror(self: &Arc<Self>) {
        let core = self.clone();
        let handle = std::thread::Builder::new()
            .name("obsidian".into())
            .spawn(move || {
                while !core.stop.load(Ordering::Relaxed) {
                    if let Some(folder) = core.obsidian_folder() {
                        core.obsidian.sync(&folder, &core.writer.path());
                    }
                    for _ in 0..10 {
                        if core.stop.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(500));
                    }
                }
                // The last lines before quitting.
                if let Some(folder) = core.obsidian_folder() {
                    core.obsidian.sync(&folder, &core.writer.path());
                }
            })
            .expect("spawn obsidian thread");
        self.add_thread(handle, Duration::from_secs(2));
    }

    /// Queues `<transcript>_final.txt` for a recording (MP3 next to its transcript). Final transcripts are made
    /// one after the other in the background, oldest first; a call being recorded pauses them.
    pub fn make_final(self: &Arc<Self>, audio: PathBuf) {
        let start = {
            let mut q = self.final_queue.lock().unwrap();
            if q.0.contains(&audio) {
                return;
            }
            q.0.push_back(audio.clone());
            log::info!("Final transcript queued: {} ({} waiting)", crate::file_name(&audio), q.0.len());
            !std::mem::replace(&mut q.1, true)
        };
        self.ui.repaint();
        if !start {
            return; // the worker takes it when it gets there
        }
        let core = self.clone();
        std::thread::Builder::new()
            .name("final".into())
            .spawn(move || loop {
                let next = {
                    let mut q = core.final_queue.lock().unwrap();
                    match q.0.pop_front() {
                        Some(a) => a,
                        None => {
                            q.1 = false;
                            return;
                        }
                    }
                };
                if core.stop.load(Ordering::Relaxed) {
                    continue; // quitting: drop the rest of the queue
                }
                core.final_one(next);
            })
            .expect("spawn final thread");
    }

    /// Makes one final transcript (on the final thread).
    fn final_one(self: &Arc<Self>, audio: PathBuf) {
        let core = self;
        let name = crate::file_name(&audio);
        let short = audio.file_stem().map_or_else(|| name.clone(), |s| s.to_string_lossy().into_owned());
        let (job, speech, threads, beam) = {
            let c = core.cfg.lock().unwrap();
            let job = crate::finalpass::FinalJob {
                audio: audio.clone(),
                model: c.str("final", "model"),
                backend: c.str("final", "backend"),
                language: c.str("whisper", "language"),
                vocabulary: c.str("whisper", "vocabulary"),
                voice_model: core.speakers.as_ref().map_or_else(|| c.str("speakers", "model"), |s| s.model().to_string()),
                named: core.speakers.as_ref().map(|s| s.named_voiceprints()).unwrap_or_default(),
                voice_threshold: core.speakers.as_ref().map_or(0.84, |s| s.threshold()),
                cluster_threshold: c.f64("final", "cluster_threshold") as f32,
                int8: c.bool("experimental", "int8_models"),
                parallel: c.bool("experimental", "parallel_diarization"),
                voice_threads: c.i64("speakers", "threads") as i32,
            };
            let speech = crate::retranscribe::SpeechParams {
                silence_seconds: c.f64("segmenter", "silence_seconds"),
                min_speech_seconds: c.f64("segmenter", "min_speech_seconds"),
                min_rms: c.f64("segmenter", "min_rms") as f32,
                noise_ratio: c.f64("segmenter", "noise_ratio") as f32,
            };
            (job, speech, c.i64("whisper", "cpu_threads") as i32, c.i64("whisper", "beam_size") as i32)
        };
        log::info!("Final transcript of {name} with '{}' ({})", job.model, job.backend);
        *core.finalizing.lock().unwrap() = Some((format!("{short}: starting"), 0.0));
        let mut progress = |text: &str, done: f32| {
            *core.finalizing.lock().unwrap() = Some((format!("{short}: {text}"), done));
            core.ui.repaint();
        };
        let result = crate::finalpass::run(&job, speech, threads, beam, &mut progress, &|| core.final_wait());
        *core.finalizing.lock().unwrap() = None;
        core.ui.repaint();
        match result {
            Ok((out, voices)) => {
                let file = crate::file_name(&out);
                let vault = match core.obsidian_folder() {
                    Some(folder) => match core.obsidian.refresh(&folder, &out) {
                        Ok(_) => ", also in Obsidian",
                        Err(e) => {
                            log::error!("Could not put the final transcript into the vault: {e}");
                            ", could not copy it to Obsidian"
                        }
                    },
                    None => "",
                };
                core.ui.send(UiEvent::Note(format!("Final transcript ready ({voices} call voice(s)){vault}: {file}")));
                core.ui.send(UiEvent::FinalReady(out));
            }
            Err(e) => {
                log::error!("Final transcript of {name} failed: {e:#}");
                core.ui.send(UiEvent::Note(format!("Final transcript of {name} failed: {e:#}")));
            }
        }
    }

    /// The current transcript's recording, if audio is being (or was) saved for it.
    pub fn current_recording(&self) -> Option<PathBuf> {
        Some(self.writer.path().with_extension("mp3")).filter(|p| p.exists())
    }

    pub fn retranscribing(&self) -> bool {
        self.retranscribing.lock().unwrap().is_some()
    }

    /// Settings → Audio: transcribes a saved recording again in the background with the given model and engine.
    pub fn retranscribe(self: &Arc<Self>, job: crate::retranscribe::Job) {
        {
            let mut r = self.retranscribing.lock().unwrap();
            if r.is_some() {
                return;
            }
            *r = Some(("starting".into(), 0.0));
        }
        let (speech, threads, beam) = {
            let c = self.cfg.lock().unwrap();
            (
                crate::retranscribe::SpeechParams {
                    silence_seconds: c.f64("segmenter", "silence_seconds"),
                    min_speech_seconds: c.f64("segmenter", "min_speech_seconds"),
                    min_rms: c.f64("segmenter", "min_rms") as f32,
                    noise_ratio: c.f64("segmenter", "noise_ratio") as f32,
                },
                c.i64("whisper", "cpu_threads") as i32,
                c.i64("whisper", "beam_size") as i32,
            )
        };
        let core = self.clone();
        std::thread::Builder::new()
            .name("retranscribe".into())
            .spawn(move || {
                let name = crate::file_name(&job.file);
                core.ui.send(UiEvent::Note(format!("Transcribing {name} again with '{}' ({})…", job.model, job.backend)));
                let mut progress = |text: &str, done: f32| {
                    *core.retranscribing.lock().unwrap() = Some((text.to_string(), done));
                    core.ui.repaint();
                };
                let result = crate::retranscribe::run(&job, speech, threads, beam, &mut progress);
                *core.retranscribing.lock().unwrap() = None;
                match result {
                    Ok(out) => {
                        let file = crate::file_name(&out);
                        core.ui.send(UiEvent::Note(format!("Re-transcription saved: {file}")));
                        crate::shell_open(&out);
                    }
                    Err(e) => {
                        log::error!("Re-transcription failed: {e:#}");
                        core.ui.send(UiEvent::Note(format!("Re-transcription of {name} failed: {e:#}")));
                    }
                }
            })
            .expect("spawn retranscribe thread");
    }

    pub fn ask(&self, time: &str, label: &str, text: &str) {
        self.answerer.ask(self, time, label, text);
    }

    pub fn open_transcript(&self) {
        // Nothing written yet in this session/call: show the folder instead.
        let p = self.writer.path();
        crate::shell_open(if p.exists() { &p } else { self.writer.directory() });
    }

    pub fn open_folder(&self) {
        crate::shell_open(self.writer.directory());
    }
}

impl Core {
    pub fn add_thread(&self, handle: JoinHandle<()>, timeout: Duration) {
        self.threads.lock().unwrap().push((handle, timeout));
    }

    /// Stops capturing, keeps named voices and lets the model finish what was already captured.
    /// Safe to call more than once (Quit from the tray, then the end of main).
    pub fn shutdown(&self) {
        self.shutdown_once.call_once(|| {
            log::info!("Stopping...");
            self.stop.store(true, Ordering::Relaxed);
            self.capture.stop();
            if let Some(s) = &self.speakers {
                s.save(); // keeps the voice adaptation of named speakers
            }
            let threads = std::mem::take(&mut *self.threads.lock().unwrap());
            for (handle, timeout) in threads {
                let deadline = Instant::now() + timeout;
                while !handle.is_finished() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            log::info!("Stopped");
        });
    }
}
