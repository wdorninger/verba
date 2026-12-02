//! Runs Whisper over speech chunks, tells speakers apart and appends the text to the transcript file.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Local, TimeDelta};
use crossbeam_channel::{Receiver, RecvTimeoutError};

use crate::app::{Core, UiEvent};
use crate::segmenter::{Chunk, RATE, Source};
use crate::engine::Engine;
use crate::whisper::{Part, Prompt, Whisper};

/// Phrases Whisper tends to invent on near-silent audio.
const HALLUCINATIONS: &[&str] = &[
    "thank you.",
    "thanks for watching!",
    "thank you for watching.",
    "you",
    "untertitel im auftrag des zdf, 2017",
    "untertitel der amara.org-community",
    "vielen dank.",
    "danke.",
    "bis zum nächsten mal.",
];

/// Whisper's non-speech annotations, invented on noise or silence: "[INAUDIBLE]", "(chattering)", "(Pausa)",
/// "*music*", "♪ ♪", or nothing but punctuation.
fn is_annotation(text: &str) -> bool {
    let t = text.trim();
    let enclosed = |open: char, close: char| t.starts_with(open) && t.ends_with(close) && !t[1..].contains(open);
    enclosed('[', ']')
        || enclosed('(', ')')
        || (t.len() > 1 && t.starts_with('*') && t.ends_with('*'))
        || !t.chars().any(|c| c.is_alphanumeric())
        || t.chars().all(|c| c == '♪' || c == '♫' || !c.is_alphanumeric())
}

/// A word or phrase repeated more often than this in a row is a Whisper loop ("no, no, no, …"), not speech.
const MAX_REPEATS: usize = 3;

fn word_key(w: &str) -> String {
    w.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Reduces phrases of 1–4 words repeated more than `MAX_REPEATS` times in a row to one occurrence.
/// Returns the text and whether anything was removed.
pub(crate) fn collapse_repeats(text: &str) -> (String, bool) {
    let mut words: Vec<&str> = text.split_whitespace().collect();
    let mut changed = false;
    for n in 1..=4 {
        let keys: Vec<String> = words.iter().map(|w| word_key(w)).collect();
        let mut out: Vec<&str> = Vec::with_capacity(words.len());
        let mut i = 0;
        while i < words.len() {
            let mut reps = 1;
            if i + n <= words.len() && keys[i..i + n].iter().any(|k| !k.is_empty()) {
                while i + (reps + 1) * n <= words.len() && keys[i + reps * n..i + (reps + 1) * n] == keys[i..i + n] {
                    reps += 1;
                }
            }
            if reps > MAX_REPEATS {
                out.extend_from_slice(&words[i..i + n]);
                i += reps * n;
                changed = true;
            } else {
                out.push(words[i]);
                i += 1;
            }
        }
        words = out;
    }
    (words.join(" "), changed)
}

/// Drops Whisper's non-speech annotations and the phrases it invents on near-silent audio, and cuts
/// repetition loops (also across segments). Returns the parts and whether a loop was cut.
pub(crate) fn clean_parts(mut parts: Vec<Part>) -> (Vec<Part>, bool) {
    parts.retain(|p| !is_annotation(&p.2));
    let joined = parts.iter().map(|p| p.2.as_str()).collect::<Vec<_>>().join(" ").to_lowercase();
    if HALLUCINATIONS.contains(&joined.as_str()) {
        return (Vec::new(), false);
    }
    let mut shortened = false;
    for p in &mut parts {
        let (text, changed) = collapse_repeats(&p.2);
        if changed {
            log::info!("Cut a repetition loop: {:.80}…", p.2);
            p.2 = text;
            shortened = true;
        }
    }
    // The same segment again and again ("Thank you." "Thank you." …): keep the first. Short runs (up to
    // MAX_REPEATS) are real speech ("Yes." "Yes.").
    let mut out: Vec<Part> = Vec::with_capacity(parts.len());
    let mut i = 0;
    while i < parts.len() {
        let key = word_key(&parts[i].2);
        let run = parts[i..].iter().take_while(|p| word_key(&p.2) == key).count();
        if run > MAX_REPEATS {
            let mut kept = parts[i].clone();
            kept.1 = parts[i + run - 1].1; // the kept segment spans the repeats
            out.push(kept);
            shortened = true;
        } else {
            out.extend_from_slice(&parts[i..i + run]);
        }
        i += run;
    }
    // Whisper's own garbage test: text that compresses extremely well is repetitive nonsense.
    let before = out.len();
    out.retain(|p| compression_ratio(&p.2) <= MAX_COMPRESSION_RATIO);
    if out.len() < before {
        log::info!("Dropped {} repetitive segment(s)", before - out.len());
        shortened = true;
    }
    (out, shortened)
}

/// Whisper (and faster-whisper) treat output above this as a failed decode.
const MAX_COMPRESSION_RATIO: f64 = 2.4;

/// Text length divided by its zlib-compressed length; short texts don't compress and score low.
pub(crate) fn compression_ratio(text: &str) -> f64 {
    use std::io::Write;
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let _ = z.write_all(text.as_bytes());
    let compressed = z.finish().map(|v| v.len()).unwrap_or(1).max(1);
    text.len() as f64 / compressed as f64
}

/// Groups of consecutive parts for voice recognition: a long sentence alone; consecutive short sentences
/// together until they reach `min_seconds` (a voiceprint of under ~1.5 s is mostly noise).
pub(crate) fn voice_groups(parts: &[Part], min_seconds: f32) -> Vec<std::ops::Range<usize>> {
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut short_since: Option<usize> = None;
    let len = |p: &Part| (p.1 - p.0).max(0.0);
    for (i, p) in parts.iter().enumerate() {
        if len(p) >= min_seconds {
            if let Some(s) = short_since.take() {
                groups.push(s..i);
            }
            groups.push(i..i + 1);
        } else {
            let s = *short_since.get_or_insert(i);
            if parts[s..=i].iter().map(len).sum::<f32>() >= min_seconds {
                groups.push(s..i + 1);
                short_since = None;
            }
        }
    }
    if let Some(s) = short_since {
        groups.push(s..parts.len());
    }
    groups
}

/// Loudness of the speech in a chunk: the 90th percentile of its 30 ms frame levels.
pub(crate) fn speech_level(audio: &[f32]) -> f32 {
    let mut levels: Vec<f32> = audio
        .chunks(480)
        .filter(|f| f.len() == 480)
        .map(|f| (f.iter().map(|v| v * v).sum::<f32>() / f.len() as f32).sqrt())
        .collect();
    if levels.is_empty() {
        return 0.0;
    }
    levels.sort_by(f32::total_cmp);
    levels[(levels.len() * 9 / 10).min(levels.len() - 1)]
}

/// Remembers how loud the user speaks into the mic (chunks without call audio at the same time), so a quiet
/// mic chunk while others speak can be recognised as leakage or noise.
#[derive(Default)]
pub(crate) struct MicLevel {
    recent: VecDeque<f32>,
}

impl MicLevel {
    const KEEP: usize = 30;
    const MIN: usize = 5;

    pub fn add(&mut self, level: f32) {
        if self.recent.len() == Self::KEEP {
            self.recent.pop_front();
        }
        self.recent.push_back(level);
    }

    pub fn median(&self) -> Option<f32> {
        if self.recent.len() < Self::MIN {
            return None;
        }
        let mut v: Vec<f32> = self.recent.iter().copied().collect();
        v.sort_by(f32::total_cmp);
        Some(v[v.len() / 2])
    }

    /// True when a mic chunk overlapping call audio is too quiet to be the user speaking.
    pub fn is_leak(&self, level: f32, overlap: f64, ratio: f64) -> bool {
        ratio > 0.0 && overlap >= 0.5 && self.median().is_some_and(|m| (level as f64) < ratio * m as f64)
    }
}

/// The end of the text, about `max` characters, starting at a word.
fn tail(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        return text.to_string();
    }
    let start = text.char_indices().rev().nth(max - 1).map_or(0, |(i, _)| i);
    let rest = &text[start..];
    rest.split_once(' ').map_or(rest, |(_, r)| r).to_string()
}

/// Keeps letters, digits, `-`, `_` and spaces (spaces become `-`): safe in a folder name.
pub fn clean_name(s: &str) -> String {
    let clean: String = s.chars().filter(|c| c.is_alphanumeric() || "-_ ".contains(*c)).collect();
    clean.split_whitespace().collect::<Vec<_>>().join("-")
}

/// `<date_time>[_App][_TAG]`
fn folder_name(stamp: &str, suffix: &str, tag: &str) -> String {
    let mut name = stamp.to_string();
    for part in [suffix, tag] {
        let part = clean_name(part);
        if !part.is_empty() {
            name.push('_');
            name.push_str(&part);
        }
    }
    name
}

struct WriterState {
    /// Call app the transcript belongs to ("Teams"), if any.
    suffix: String,
    /// Session name chosen by the user, appended to the folder name.
    tag: String,
    /// Start time ("2026-11-13_09-17-48") once the folder exists; until then the name isn't fixed yet.
    stamp: Option<String>,
    /// Bumped by every new transcript, so the recorder notices it must start a new audio file.
    generation: u64,
    /// The MP3 being written (it may still belong to the previous transcript until the recorder finishes it).
    audio: Option<(PathBuf, std::fs::File)>,
}

impl WriterState {
    fn name(&self) -> String {
        let stamp = self.stamp.clone().unwrap_or_else(|| Local::now().format("%Y-%m-%d_%H-%M-%S").to_string());
        folder_name(&stamp, &self.suffix, &self.tag)
    }
}

pub struct TranscriptWriter {
    directory: PathBuf,
    inner: Mutex<WriterState>,
}

impl TranscriptWriter {
    pub fn new(directory: PathBuf) -> TranscriptWriter {
        let _ = std::fs::create_dir_all(&directory);
        let state = WriterState { suffix: String::new(), tag: String::new(), stamp: None, generation: 0, audio: None };
        TranscriptWriter { directory, inner: Mutex::new(state) }
    }

    pub fn directory(&self) -> &PathBuf {
        &self.directory
    }

    fn path_of(&self, s: &WriterState) -> PathBuf {
        let name = s.name();
        self.directory.join(&name).join(format!("{name}.txt"))
    }

    /// The current transcript file. Before the first line it is only the planned name (with the current time).
    pub fn path(&self) -> PathBuf {
        self.path_of(&self.inner.lock().unwrap())
    }

    pub fn tag(&self) -> String {
        self.inner.lock().unwrap().tag.clone()
    }

    pub fn generation(&self) -> u64 {
        self.inner.lock().unwrap().generation
    }

    /// Fixes the folder name (start time = now) and creates the folder.
    fn create(&self, s: &mut WriterState) -> std::io::Result<PathBuf> {
        if s.stamp.is_none() {
            s.stamp = Some(Local::now().format("%Y-%m-%d_%H-%M-%S").to_string());
        }
        let path = self.path_of(s);
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        Ok(path)
    }

    /// The current transcript's own folder (screenshots and the summary go there too), created on demand.
    pub fn folder(&self) -> std::io::Result<PathBuf> {
        let path = self.create(&mut self.inner.lock().unwrap())?;
        Ok(path.parent().map(PathBuf::from).unwrap_or_else(|| self.directory.clone()))
    }

    /// Starts a fresh transcript, e.g. one per call or from the "New transcript" button. Each transcript gets
    /// its own folder: `<directory>\<date_time>[_App][_TAG]\<same name>.txt`, created with its first line, so
    /// starts without speech leave nothing behind. A session name entered before anything was written carries
    /// over to the new transcript; otherwise it belonged to the finished one and is cleared.
    pub fn new_file(&self, suffix: &str) {
        let mut s = self.inner.lock().unwrap();
        if s.stamp.is_some() {
            s.tag.clear();
        }
        s.suffix = suffix.to_string();
        s.stamp = None;
        s.generation += 1;
        log::info!("New transcript (folder created with the first line): {}", s.name());
    }

    pub fn append(&self, line: &str) {
        let mut s = self.inner.lock().unwrap();
        let result = self.create(&mut s).and_then(|path| {
            let header = if path.exists() { String::new() } else { header(&s) };
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .and_then(|mut f| f.write_all(format!("{header}{line}\n").as_bytes()))
        });
        if let Err(e) = result {
            log::error!("Could not write {}: {e}", self.path_of(&s).display());
        }
    }

    /// Appends encoded audio to `<transcript>.mp3`; while a file is open, bytes go to it. A new file is only
    /// opened for the transcript of `generation` once it has its first line. Returns false when the bytes were
    /// not written (yet), so the caller keeps them.
    pub fn write_audio(&self, generation: u64, bytes: &[u8]) -> std::io::Result<bool> {
        let mut s = self.inner.lock().unwrap();
        if s.audio.is_none() {
            if generation != s.generation || s.stamp.is_none() || !self.path_of(&s).exists() {
                return Ok(false);
            }
            let path = self.path_of(&s).with_extension("mp3");
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
            log::info!("Saving audio to {}", path.display());
            s.audio = Some((path, file));
        }
        s.audio.as_mut().unwrap().1.write_all(bytes)?;
        Ok(true)
    }

    /// Appends to `<audio file>.timeline` (only while an audio file is open).
    pub fn write_timeline(&self, text: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap();
        let Some((path, _)) = &s.audio else { return Ok(()) };
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path.with_extension("timeline"))
            .and_then(|mut f| f.write_all(text.as_bytes()))
    }

    /// Writes the encoder's last bytes and closes the audio file; returns its path.
    pub fn close_audio(&self, tail: &[u8]) -> Option<PathBuf> {
        let mut s = self.inner.lock().unwrap();
        let (path, mut file) = s.audio.take()?;
        if let Err(e) = file.write_all(tail) {
            log::error!("Could not write {}: {e}", path.display());
        }
        Some(path)
    }

    /// Sets the session name. When the folder already exists, it and the files named after it are renamed.
    pub fn set_tag(&self, tag: &str) -> std::io::Result<()> {
        let tag = clean_name(tag);
        let mut s = self.inner.lock().unwrap();
        if s.tag == tag {
            return Ok(());
        }
        let exists = s.stamp.is_some() && self.path_of(&s).parent().is_some_and(|f| f.exists());
        if !exists {
            s.tag = tag;
            return Ok(());
        }
        let old_name = s.name();
        let old_folder = self.directory.join(&old_name);
        // Windows can't rename a folder with an open file in it: close the MP3 and reopen it afterwards.
        let reopen = match &s.audio {
            Some((p, _)) if p.parent() == Some(old_folder.as_path()) => {
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                s.audio = None;
                Some(name)
            }
            _ => None,
        };
        let old_tag = std::mem::replace(&mut s.tag, tag);
        let new_name = s.name();
        let new_folder = self.directory.join(&new_name);
        let mut result = rename_session(&old_folder, &new_folder, &old_name, &new_name);
        if result.is_ok() {
            // The header line names the session too.
            let first = header(&s);
            result = rewrite(&self.path_of(&s), |text| format!("{first}{}", text.split_once('\n').map_or("", |(_, r)| r)));
        } else {
            s.tag = old_tag;
        }
        if let Some(name) = reopen {
            let (folder, name) = if s.name() == new_name {
                (&new_folder, name.replacen(&old_name, &new_name, 1))
            } else {
                (&old_folder, name)
            };
            let path = folder.join(name);
            match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                Ok(f) => s.audio = Some((path, f)),
                Err(e) => log::error!("Could not reopen {}: {e}", path.display()),
            }
        }
        result
    }

    /// Updates lines already written in this session after a speaker was named (transcript and answers file).
    pub fn rename(&self, old_label: &str, new_label: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap(); // no folder rename in between
        let path = self.path_of(&s);
        let (old, new) = (format!("] [{old_label}] "), format!("] [{new_label}] "));
        rewrite(&path, |text| text.replace(&old, &new))?;
        rewrite(&answers_path(&path), |text| text.replace(&old, &new))
    }

    /// Gives one line already written to another name (the last matching line), and questions asked about it
    /// in the answers file.
    pub fn rename_line(&self, time: &str, old_label: &str, text: &str, new_label: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap();
        let path = self.path_of(&s);
        replace_line(&path, &format!("[{time}] [{old_label}] {text}"), Some(&format!("[{time}] [{new_label}] {text}")))?;
        let (old, new) = (format!("## [{time}] [{old_label}] "), format!("## [{time}] [{new_label}] "));
        rewrite(&answers_path(&path), |text| text.replace(&old, &new))
    }

    /// A line edited in the window: its text in the transcript file follows (the last matching line).
    pub fn edit_line(&self, time: &str, label: &str, old_text: &str, new_text: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap();
        replace_line(&self.path_of(&s), &format!("[{time}] [{label}] {old_text}"), Some(&format!("[{time}] [{label}] {new_text}")))
    }

    /// Redacts a line: removes it from the transcript file, and Claude's questions and answers about it
    /// (entries headed with the same time and speaker) from the answers file. The removal is noted in the
    /// `.edits` file (time and length, no text) for the final transcript.
    pub fn remove_line(&self, time: &str, start: chrono::NaiveTime, seconds: f32, label: &str, text: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap();
        let path = self.path_of(&s);
        replace_line(&path, &format!("[{time}] [{label}] {text}"), None)?;
        append_edit(&path, &Edit::Remove { time: start.format("%H:%M:%S%.3f").to_string(), seconds })?;
        let prefix = format!("## [{time}] [{label}] ");
        rewrite(&answers_path(&path), |text| {
            let mut skipping = false;
            let mut out = String::with_capacity(text.len());
            for line in text.split_inclusive('\n') {
                if line.starts_with("## ") || line.starts_with("# ") {
                    skipping = line.starts_with(&prefix);
                }
                if !skipping {
                    out.push_str(line);
                }
            }
            out
        })
    }

    /// Notes an edit in `<transcript>.edits` (read by the final transcript).
    pub fn record_edit(&self, edit: &Edit) {
        let s = self.inner.lock().unwrap();
        if let Err(e) = append_edit(&self.path_of(&s), edit) {
            log::error!("Could not write the edits file: {e}");
        }
    }

    /// The current transcript's recording: the MP3 being written, else `<transcript>.mp3` if it exists.
    pub fn audio_path(&self) -> Option<PathBuf> {
        let s = self.inner.lock().unwrap();
        if let Some((p, _)) = &s.audio {
            return Some(p.clone());
        }
        let p = self.path_of(&s).with_extension("mp3");
        p.exists().then_some(p)
    }

    /// Records a Claude question and answer in `<transcript>_answers.md`, next to the transcript.
    pub fn append_answer(&self, time: &str, label: &str, question: &str, model: &str, seconds: f32, answer: &str) {
        let mut s = self.inner.lock().unwrap();
        let transcript = match self.create(&mut s) {
            Ok(p) => p,
            Err(e) => {
                log::error!("Could not create the transcript folder: {e}");
                return;
            }
        };
        let path = answers_path(&transcript);
        let new = !path.exists();
        let stem = transcript.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let header = if new { format!("# Claude questions and answers ({stem})\n\n") } else { String::new() };
        let entry = format!("{header}## [{time}] [{label}] {question}\n\n*{model}, {seconds:.1} s*\n\n{}\n\n", answer.trim());
        let result = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(entry.as_bytes()));
        if let Err(e) = result {
            log::error!("Could not write {}: {e}", path.display());
        }
    }
}

fn header(s: &WriterState) -> String {
    let started = s
        .stamp
        .as_deref()
        .and_then(|st| chrono::NaiveDateTime::parse_from_str(st, "%Y-%m-%d_%H-%M-%S").ok())
        .map_or_else(|| Local::now().format("%Y-%m-%d %H:%M:%S").to_string(), |t| t.format("%Y-%m-%d %H:%M:%S").to_string());
    let app = if s.suffix.is_empty() { String::new() } else { format!(" ({})", s.suffix) };
    let tag = if s.tag.is_empty() { String::new() } else { format!(" – {}", s.tag) };
    format!("# Transcript started {started}{app}{tag}\n")
}

/// Renames the session folder, then every file in it that starts with the old name (transcript, answers,
/// summary, audio). Rolls everything back if a file can't be renamed.
fn rename_session(old_folder: &std::path::Path, new_folder: &std::path::Path, old: &str, new: &str) -> std::io::Result<()> {
    std::fs::rename(old_folder, new_folder)?;
    let mut done: Vec<(PathBuf, PathBuf)> = Vec::new();
    let result = (|| {
        for entry in std::fs::read_dir(new_folder)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix(old) {
                let to = new_folder.join(format!("{new}{rest}"));
                std::fs::rename(entry.path(), &to)?;
                done.push((entry.path(), to));
            }
        }
        Ok(())
    })();
    if result.is_err() {
        for (from, to) in done.iter().rev() {
            let _ = std::fs::rename(to, from);
        }
        let _ = std::fs::rename(new_folder, old_folder);
    }
    result
}

/// An edit of the live transcript that the final transcript (made from the recording) applies too.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum Edit {
    /// A removed (redacted) paragraph: its start time of day (HH:MM:SS.mmm) and how long it was spoken.
    Remove { time: String, seconds: f32 },
    /// A note written by the user.
    Note { time: String, text: String },
}

/// Appends an edit to `<transcript>.edits` (JSON lines), if the transcript exists.
fn append_edit(transcript: &std::path::Path, edit: &Edit) -> std::io::Result<()> {
    if !transcript.exists() {
        return Ok(());
    }
    let line = serde_json::to_string(edit).map_err(std::io::Error::other)?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(transcript.with_extension("edits"))
        .and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()))
}

/// Reads `<transcript>.edits`; unreadable lines are skipped.
pub fn read_edits(path: &std::path::Path) -> Vec<Edit> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// Replaces (or with `None` removes) the last line of `path` that is exactly `old`. Text in the file can span
/// several lines when a paragraph was edited with line breaks; it is matched as a whole.
fn replace_line(path: &std::path::Path, old: &str, new: Option<&str>) -> std::io::Result<()> {
    let old = format!("{old}\n");
    rewrite(path, |text| {
        let at = text.rmatch_indices(&old).map(|(i, _)| i).find(|&i| i == 0 || text.as_bytes()[i - 1] == b'\n');
        match at {
            Some(i) => format!("{}{}{}", &text[..i], new.map_or(String::new(), |n| format!("{n}\n")), &text[i + old.len()..]),
            None => text.to_string(),
        }
    })
}

/// Rewrites a file through `change`, if it exists; it is only written when the text changed.
fn rewrite(path: &std::path::Path, change: impl FnOnce(&str) -> String) -> std::io::Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let text = std::fs::read_to_string(path)?;
    let new = change(&text);
    if new != text {
        std::fs::write(path, new)?;
    }
    Ok(())
}

fn answers_path(transcript: &std::path::Path) -> PathBuf {
    let stem = transcript.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    transcript.with_file_name(format!("{stem}_answers.md"))
}

#[cfg(test)]
mod writer_tests {
    #[test]
    fn answers_go_to_their_own_file_and_follow_renames() {
        let dir = std::env::temp_dir().join(format!("verba-answers-{}", std::process::id()));
        let w = super::TranscriptWriter::new(dir.clone());
        w.append("[10:00:00] [Speaker 1] What is the deadline?");
        w.append_answer("10:00:00", "Speaker 1", "What is the deadline?", "haiku", 2.5, "Friday.\n");
        w.rename("Speaker 1", "Hanna").unwrap();
        let answers = std::fs::read_to_string(super::answers_path(&w.path())).unwrap();
        assert!(answers.starts_with("# Claude questions and answers"));
        assert!(answers.contains("## [10:00:00] [Hanna] What is the deadline?\n\n*haiku, 2.5 s*\n\nFriday.\n"));
        assert!(std::fs::read_to_string(w.path()).unwrap().contains("[Hanna] What"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rename_line_changes_only_that_line() {
        let dir = std::env::temp_dir().join(format!("verba-line-{}", std::process::id()));
        let w = super::TranscriptWriter::new(dir.clone());
        w.append("[10:00:00] [Speaker 1] Hello.");
        w.append("[10:00:05] [Speaker 1] What is the deadline?");
        w.append("[10:00:09] [Speaker 1] Hello.");
        w.append_answer("10:00:05", "Speaker 1", "What is the deadline?", "haiku", 2.5, "Friday.");
        w.rename_line("10:00:05", "Speaker 1", "What is the deadline?", "Mark").unwrap();
        w.rename_line("10:00:00", "Speaker 1", "Hello.", "Hanna").unwrap();
        let text = std::fs::read_to_string(w.path()).unwrap();
        assert!(text.contains("[10:00:00] [Hanna] Hello.\n[10:00:05] [Mark] What is the deadline?\n[10:00:09] [Speaker 1] Hello.\n"));
        let answers = std::fs::read_to_string(super::answers_path(&w.path())).unwrap();
        assert!(answers.contains("## [10:00:05] [Mark] What is the deadline?"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn edit_and_remove_line() {
        let dir = std::env::temp_dir().join(format!("verba-edit-{}", std::process::id()));
        let w = super::TranscriptWriter::new(dir.clone());
        w.append("[10:00:00] [Hanna] Hello.");
        w.append("[10:00:05] [Hanna] My card number is 1234.");
        w.append("[10:00:09] [Note] Ask about pricing.");
        w.append_answer("10:00:00", "Hanna", "Hello.", "haiku", 1.0, "Hi.");
        w.append_answer("10:00:05", "Hanna", "My card number is 1234.", "haiku", 1.0, "Secret.");
        w.edit_line("10:00:00", "Hanna", "Hello.", "Hello, everyone.").unwrap();
        let start = chrono::NaiveTime::from_hms_milli_opt(10, 0, 5, 250).unwrap();
        w.remove_line("10:00:05", start, 3.5, "Hanna", "My card number is 1234.").unwrap();
        w.record_edit(&super::Edit::Note { time: "10:00:09".into(), text: "Ask about pricing.".into() });
        let edits = super::read_edits(&w.path().with_extension("edits"));
        assert_eq!(
            edits,
            vec![
                super::Edit::Remove { time: "10:00:05.250".into(), seconds: 3.5 },
                super::Edit::Note { time: "10:00:09".into(), text: "Ask about pricing.".into() }
            ]
        );
        assert!(!std::fs::read_to_string(w.path().with_extension("edits")).unwrap().contains("1234"));
        let text = std::fs::read_to_string(w.path()).unwrap();
        assert!(text.contains("[10:00:00] [Hanna] Hello, everyone.\n[10:00:09] [Note] Ask about pricing.\n"));
        assert!(!text.contains("1234"));
        let answers = std::fs::read_to_string(super::answers_path(&w.path())).unwrap();
        assert!(answers.contains("## [10:00:00] [Hanna] Hello.") && answers.contains("Hi."));
        assert!(!answers.contains("1234") && !answers.contains("Secret."));
        let _ = std::fs::remove_dir_all(dir);
    }
}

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

    // A chunk can hold several voices when people talk without a pause, so identify each
    // sentence segment on its own and start a new line whenever the voice changes.
    // Consecutive short sentences are recognised together (one voiceprint), long ones on their own.
    let started = std::time::Instant::now();
    let groups = voice_groups(&parts, min_seconds);
    let group_count = groups.len();
    let mut whos: Vec<Option<(String, String)>> = vec![None; parts.len()];
    for group in groups {
        let a = ((parts[group.start].0 * RATE as f32) as usize).min(chunk.audio.len());
        let b = ((parts[group.end - 1].1 * RATE as f32) as usize).clamp(a, chunk.audio.len());
        let who = speakers.identify(&chunk.audio[a..b], chunk.source).unwrap_or_else(|e| {
            log::error!("Speaker identification failed: {e:#}");
            None
        });
        for w in &mut whos[group] {
            *w = who.clone();
        }
    }
    log::debug!("voices: {group_count} group(s) in {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
    // An unclear short sentence ("Thanks.", "Great.") usually opens the next speaker's turn,
    // so take the following sentence's voice, else the previous one, else whoever spoke last.
    let fallback = (chunk.source.id().to_string(), chunk.source.label().to_string());
    for i in 0..whos.len() {
        if whos[i].is_none() {
            let after = whos[i + 1..].iter().flatten().next().cloned();
            let before = whos[..i].iter().rev().flatten().next().cloned();
            whos[i] = Some(
                after.or(before).or_else(|| speakers.last_recent(chunk.source)).unwrap_or_else(|| fallback.clone()),
            );
        }
    }
    core.apply_merges(speakers.take_merges());
    // (start, end, id, label, texts)
    let mut turns: Vec<(f32, f32, String, String, Vec<&str>)> = Vec::new();
    for ((start, end, seg_text), who) in parts.iter().zip(whos) {
        let (id, label) = who.unwrap();
        match turns.last_mut() {
            Some(t) if t.2 == id => {
                t.1 = *end;
                t.4.push(seg_text);
            }
            _ => turns.push((*start, *end, id, label, vec![seg_text])),
        }
    }
    for (start, end, id, label, texts) in turns {
        let at = chunk.start + TimeDelta::milliseconds((start * 1000.0) as i64);
        core.write_line(at, (end - start).max(0.0), &id, &label, &texts.join(" "), chunk.source);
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

#[cfg(test)]
mod tests {
    use super::{TranscriptWriter, is_annotation};

    #[test]
    fn each_transcript_gets_its_own_folder() {
        let dir = std::env::temp_dir().join(format!("transcribe-writer-test-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        assert!(!w.path().parent().unwrap().exists(), "nothing is created before the first line");
        w.append("[10:00:00] [Hanna] Hello");
        let first = w.path();
        let folder = first.parent().unwrap().to_path_buf();
        assert_eq!(folder.parent().unwrap(), dir);
        assert_eq!(folder.file_name().unwrap(), first.file_stem().unwrap());
        assert!(first.exists());
        assert_eq!(w.folder().unwrap(), folder);
        std::thread::sleep(std::time::Duration::from_millis(1100)); // names are per second
        w.new_file("Teams");
        assert_ne!(w.path().parent(), first.parent());
        assert!(w.path().to_string_lossy().ends_with("_Teams.txt"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_name_before_the_first_line_names_the_folder() {
        let dir = std::env::temp_dir().join(format!("transcribe-tag-early-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        w.set_tag("HSBC review").unwrap();
        w.new_file("Teams"); // nothing written yet: the name carries over to the call's transcript
        w.append("[10:00:00] [Hanna] Hello");
        let path = w.path();
        assert!(path.to_string_lossy().ends_with("_Teams_HSBC-review.txt"), "{}", path.display());
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.lines().next().unwrap().ends_with("(Teams) – HSBC-review"), "{text}");
        std::thread::sleep(std::time::Duration::from_millis(1100));
        w.new_file("");
        assert_eq!(w.tag(), "", "a written transcript keeps its name, the next one starts without");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_waits_for_the_first_line() {
        let dir = std::env::temp_dir().join(format!("transcribe-audio-wait-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        let generation = w.generation();
        assert!(!w.write_audio(generation, b"abc").unwrap(), "no line yet: nothing on disk");
        assert!(!dir.read_dir().unwrap().any(|_| true));
        w.append("[10:00:00] [Hanna] Hello");
        assert!(w.write_audio(generation, b"abc").unwrap());
        assert!(w.write_audio(generation + 1, b"x").unwrap(), "an open file keeps taking bytes");
        w.close_audio(b"");
        assert!(w.path().with_extension("mp3").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_name_renames_folder_files_and_open_audio() {
        let dir = std::env::temp_dir().join(format!("transcribe-tag-late-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        w.append("[10:00:00] [Hanna] Hello");
        w.append_answer("10:00:00", "Hanna", "Why?", "haiku", 1.0, "Because.");
        let generation = w.generation();
        assert!(w.write_audio(generation, b"abc").unwrap());
        let old = w.path();
        w.set_tag("HSBC").unwrap();
        let new = w.path();
        assert!(!old.parent().unwrap().exists());
        assert!(new.to_string_lossy().ends_with("_HSBC.txt"));
        assert!(new.exists());
        assert!(super::answers_path(&new).exists());
        assert!(w.write_audio(generation, b"def").unwrap()); // the reopened MP3 keeps growing
        w.close_audio(b"!");
        assert_eq!(std::fs::read(new.with_extension("mp3")).unwrap(), b"abcdef!");
        assert!(std::fs::read_to_string(&new).unwrap().starts_with("# Transcript started"));
        assert!(std::fs::read_to_string(&new).unwrap().lines().next().unwrap().ends_with("– HSBC"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repetition_loops_are_cut() {
        use super::collapse_repeats;
        let loop_text = format!("Correct. Yes. No, no, but, {}", "but, ".repeat(200));
        let (t, changed) = collapse_repeats(&loop_text);
        assert!(changed);
        assert_eq!(t, "Correct. Yes. No, no, but,");
        let thanks = format!("Okay. {}", "Thank you. ".repeat(30));
        assert_eq!(collapse_repeats(&thanks).0, "Okay. Thank you.");
        for normal in ["No, no, no, that is wrong.", "Yes, yes. I agree.", "very very good", "one two one two"] {
            assert_eq!(collapse_repeats(normal), (normal.to_string(), false), "{normal}");
        }
        let parts: Vec<crate::whisper::Part> = (0..10).map(|i| (i as f32, i as f32 + 1.0, "Thank you.".to_string())).collect();
        let (kept, _) = super::clean_parts(parts);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, 10.0);
    }

    #[test]
    fn repetitive_text_compresses_too_well() {
        use super::compression_ratio;
        assert!(compression_ratio("Okay, so where on the SOI management I'll explain how does it happen.") < 2.4);
        assert!(compression_ratio(&"I think that is right. ".repeat(12)) > 2.4);
        let parts = vec![(0.0, 2.0, "We start on Monday.".to_string()), (2.0, 9.0, "I think that is right. I think that is fine. ".repeat(6))];
        let (kept, shortened) = super::clean_parts(parts);
        assert_eq!(kept.len(), 1);
        assert!(shortened);
    }

    #[test]
    fn short_sentences_share_a_voiceprint() {
        let p = |a: f32, b: f32| (a, b, String::new());
        // long, short, short (together 1.6 s), long, short at the end
        let parts = vec![p(0.0, 3.0), p(3.0, 3.8), p(3.8, 4.6), p(4.6, 8.0), p(8.0, 8.5)];
        let groups = super::voice_groups(&parts, 1.5);
        assert_eq!(groups, vec![0..1, 1..3, 3..4, 4..5]);
    }

    #[test]
    fn quiet_mic_during_call_audio_is_leakage() {
        let mut m = super::MicLevel::default();
        assert!(!m.is_leak(0.001, 1.0, 0.3), "no baseline yet: keep");
        for _ in 0..10 {
            m.add(0.1);
        }
        assert!(m.is_leak(0.02, 0.8, 0.3), "quiet while the call talks");
        assert!(!m.is_leak(0.08, 0.8, 0.3), "the user talking over the call");
        assert!(!m.is_leak(0.02, 0.1, 0.3), "quiet but nobody else talking");
        assert!(!m.is_leak(0.02, 0.8, 0.0), "switched off");
    }

    #[test]
    fn previous_text_keeps_the_end() {
        let t = super::tail("one two three four five six", 12);
        assert_eq!(t, "five six");
        assert_eq!(super::tail("short", 200), "short");
    }

    #[test]
    fn drops_non_speech_annotations() {
        for t in ["[INAUDIBLE]", "(chattering)", "(Pausa)", "[ Inaudible ]", "*music*", "♪ ♪", "...", " - "] {
            assert!(is_annotation(t), "{t}");
        }
        for t in ["Can you hear me?", "(laughs) That was funny.", "Yes [Peter] said so", "OK"] {
            assert!(!is_annotation(t), "{t}");
        }
    }
}
