//! The transcript files: one folder per transcript with the text, the recording, the answers, the edits and
//! the timeline; renaming a session renames all of them.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

use chrono::Local;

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
    /// When this transcript started (Start pressed, call began, New transcript): the folder's time.
    opened: chrono::DateTime<Local>,
    /// Bumped by every new transcript, so the recorder notices it must start a new audio file.
    generation: u64,
    /// The MP3 being written (it may still belong to the previous transcript until the recorder finishes it).
    audio: Option<(PathBuf, std::fs::File)>,
    /// The previous transcript's file and when it ended: speech from before then that is still being
    /// transcribed (the backlog of a call) belongs there, not to the new transcript.
    previous: Option<(PathBuf, chrono::DateTime<Local>)>,
}

impl WriterState {
    fn name(&self) -> String {
        let stamp = self.stamp.clone().unwrap_or_else(|| self.opened.format("%Y-%m-%d_%H-%M-%S").to_string());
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
        let state = WriterState { suffix: String::new(), tag: String::new(), stamp: None, opened: Local::now(), generation: 0, audio: None, previous: None };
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

    /// Recording (re)starts: a transcript without a line yet takes this as its start time.
    pub fn mark_start(&self) {
        let mut s = self.inner.lock().unwrap();
        if s.stamp.is_none() {
            s.opened = Local::now();
        }
    }

    pub fn generation(&self) -> u64 {
        self.inner.lock().unwrap().generation
    }

    /// Fixes the folder name (with the transcript's start time) and creates the folder.
    fn create(&self, s: &mut WriterState) -> std::io::Result<PathBuf> {
        if s.stamp.is_none() {
            s.stamp = Some(s.opened.format("%Y-%m-%d_%H-%M-%S").to_string());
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
            // Lines spoken before now that are still being transcribed go to this file (see `previous_for`).
            s.previous = Some((self.path_of(&s), Local::now()));
            s.tag.clear();
        }
        s.suffix = suffix.to_string();
        s.stamp = None;
        s.opened = Local::now();
        s.generation += 1;
        log::info!("New transcript (folder created with the first line): {}", s.name());
    }

    /// The previous transcript's file, if speech that started at `start` belongs to it (it was spoken before
    /// that transcript ended).
    pub fn previous_for(&self, start: chrono::DateTime<Local>) -> Option<PathBuf> {
        let s = self.inner.lock().unwrap();
        s.previous.as_ref().filter(|(_, ended)| start < *ended).map(|(path, _)| path.clone())
    }

    /// Adds a late line to a finished transcript's file.
    pub fn append_to(&self, path: &std::path::Path, line: &str) {
        let result = std::fs::OpenOptions::new().append(true).open(path).and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()));
        if let Err(e) = result {
            log::error!("Could not write {}: {e}", path.display());
        }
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
        rename_in(&self.path_of(&s), old_label, new_label)
    }

    /// Gives one line already written to another name (the last matching line), and questions asked about it
    /// in the answers file.
    pub fn rename_line(&self, time: &str, old_label: &str, text: &str, new_label: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap();
        rename_line_in(&self.path_of(&s), time, old_label, text, new_label)
    }

    /// A line edited in the window: its text in the transcript file follows (the last matching line).
    pub fn edit_line(&self, time: &str, label: &str, old_text: &str, new_text: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap();
        edit_line_in(&self.path_of(&s), time, label, old_text, new_text)
    }

    /// Redacts a line (see `remove_line_in`).
    pub fn remove_line(&self, time: &str, start: chrono::NaiveTime, seconds: f32, label: &str, text: &str) -> std::io::Result<()> {
        let s = self.inner.lock().unwrap();
        remove_line_in(&self.path_of(&s), time, start, seconds, label, text)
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
/// Every line of one speaker gets another name, in a transcript file and its answers file.
pub fn rename_in(path: &std::path::Path, old_label: &str, new_label: &str) -> std::io::Result<()> {
    let (old, new) = (format!("] [{old_label}] "), format!("] [{new_label}] "));
    rewrite(path, |text| text.replace(&old, &new))?;
    rewrite(&answers_path(path), |text| text.replace(&old, &new))
}

/// One line of a transcript file gets another name (the last matching line), and questions about it in the
/// answers file.
pub fn rename_line_in(path: &std::path::Path, time: &str, old_label: &str, text: &str, new_label: &str) -> std::io::Result<()> {
    replace_line(path, &format!("[{time}] [{old_label}] {text}"), Some(&format!("[{time}] [{new_label}] {text}")))?;
    let (old, new) = (format!("## [{time}] [{old_label}] "), format!("## [{time}] [{new_label}] "));
    rewrite(&answers_path(path), |text| text.replace(&old, &new))
}

/// A line's new text in a transcript file (the last matching line).
pub fn edit_line_in(path: &std::path::Path, time: &str, label: &str, old_text: &str, new_text: &str) -> std::io::Result<()> {
    replace_line(path, &format!("[{time}] [{label}] {old_text}"), Some(&format!("[{time}] [{label}] {new_text}")))
}

/// Redacts a line: removes it from the transcript file, and Claude's questions and answers about it (entries
/// headed with the same time and speaker) from the answers file. The removal is noted in the `.edits` file
/// (time and length, no text) for the final transcript.
pub fn remove_line_in(path: &std::path::Path, time: &str, start: chrono::NaiveTime, seconds: f32, label: &str, text: &str) -> std::io::Result<()> {
    replace_line(path, &format!("[{time}] [{label}] {text}"), None)?;
    append_edit(path, &Edit::Remove { time: start.format("%H:%M:%S%.3f").to_string(), seconds })?;
    let prefix = format!("## [{time}] [{label}] ");
    rewrite(&answers_path(path), |text| {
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

/// One paragraph of a saved transcript: `[HH:MM:SS] [Label] text`. Screenshots are `[..] [Screenshot] <file>`,
/// notes `[..] [Note] text`.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedLine {
    pub time: String,
    pub label: String,
    pub text: String,
}

/// The paragraphs of a saved transcript in their order (header and other lines are skipped).
pub fn read_transcript(path: &std::path::Path) -> std::io::Result<Vec<SavedLine>> {
    let text = std::fs::read_to_string(path)?;
    Ok(text
        .lines()
        .filter_map(|l| {
            let rest = l.strip_prefix('[')?;
            let (time, rest) = rest.split_once("] [")?;
            let (label, text) = rest.split_once("] ")?;
            chrono::NaiveTime::parse_from_str(time, "%H:%M:%S").ok()?;
            Some(SavedLine { time: time.to_string(), label: label.to_string(), text: text.trim().to_string() })
        })
        .collect())
}

/// Claude's answers saved next to a transcript (`<transcript>_answers.md`): (time, label, question, answer).
pub fn read_answers(transcript: &std::path::Path) -> Vec<(String, String, String, String)> {
    let Ok(text) = std::fs::read_to_string(answers_path(transcript)) else { return Vec::new() };
    text.split("\n## ")
        .filter_map(|section| {
            let section = section.strip_prefix("## ").unwrap_or(section);
            let (head, body) = section.split_once('\n')?;
            let rest = head.strip_prefix('[')?;
            let (time, rest) = rest.split_once("] [")?;
            let (label, question) = rest.split_once("] ")?;
            // The body starts with "*model, n s*"; the answer follows.
            let answer = body.trim().split_once("\n\n").map_or("", |(_, a)| a).trim();
            Some((time.to_string(), label.to_string(), question.trim().to_string(), answer.to_string()))
        })
        .collect()
}

fn answers_path(transcript: &std::path::Path) -> PathBuf {
    let stem = transcript.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    transcript.with_file_name(format!("{stem}_answers.md"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saved_transcript_and_its_answers_are_read_back() {
        let dir = std::env::temp_dir().join(format!("verba-read-back-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        w.append("[10:00:00] [Hanna] Hello there");
        w.append("[10:00:05] [Screenshot] 2026-12-03_10-00-05_screenshot.png");
        w.append("[10:00:09] [Note] ⭐ Bookmark");
        w.append_answer("10:00:00", "Hanna", "What is X?", "haiku", 1.5, "X is a letter.\n\nSecond paragraph.");
        w.append_answer("10:00:20", "Them", "Why?", "haiku", 2.0, "Because.");
        let lines = read_transcript(&w.path()).unwrap();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[0], SavedLine { time: "10:00:00".into(), label: "Hanna".into(), text: "Hello there".into() });
        assert_eq!(lines[1].label, "Screenshot");
        assert_eq!(lines[2].text, "⭐ Bookmark");
        let answers = read_answers(&w.path());
        assert_eq!(answers.len(), 2);
        assert_eq!(answers[0], ("10:00:00".into(), "Hanna".into(), "What is X?".into(), "X is a letter.\n\nSecond paragraph.".into()));
        assert_eq!(answers[1].3, "Because.");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn late_lines_of_the_previous_transcript_go_back_to_it() {
        let dir = std::env::temp_dir().join(format!("verba-late-lines-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        let spoken = Local::now();
        w.append("[10:00:00] [Hanna] First call");
        let old = w.path();
        std::thread::sleep(std::time::Duration::from_millis(1100));
        w.new_file("");
        assert_eq!(w.previous_for(spoken).as_deref(), Some(old.as_path()), "spoken before the new transcript");
        assert_eq!(w.previous_for(Local::now() + chrono::TimeDelta::seconds(1)), None, "spoken afterwards");
        w.append_to(&old, "[10:00:01] [Hanna] Late");
        assert!(std::fs::read_to_string(&old).unwrap().ends_with("[10:00:01] [Hanna] Late\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_folder_is_named_after_the_start_and_the_session_name_is_optional() {
        let dir = std::env::temp_dir().join(format!("verba-start-time-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        let stamp = || Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let before = stamp();
        w.mark_start();
        let after = stamp();
        std::thread::sleep(std::time::Duration::from_millis(1100));
        w.append("[10:00:00] [Hanna] Hello"); // a second later
        let folder = w.path().parent().unwrap().file_name().unwrap().to_string_lossy().into_owned();
        assert!(folder == before || folder == after, "{folder}: the start time, and no name appended without one");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn answers_go_to_their_own_file_and_follow_renames() {
        let dir = std::env::temp_dir().join(format!("verba-answers-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        w.append("[10:00:00] [Speaker 1] What is the deadline?");
        w.append_answer("10:00:00", "Speaker 1", "What is the deadline?", "haiku", 2.5, "Friday.\n");
        w.rename("Speaker 1", "Hanna").unwrap();
        let answers = std::fs::read_to_string(answers_path(&w.path())).unwrap();
        assert!(answers.starts_with("# Claude questions and answers"));
        assert!(answers.contains("## [10:00:00] [Hanna] What is the deadline?\n\n*haiku, 2.5 s*\n\nFriday.\n"));
        assert!(std::fs::read_to_string(w.path()).unwrap().contains("[Hanna] What"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rename_line_changes_only_that_line() {
        let dir = std::env::temp_dir().join(format!("verba-line-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
        w.append("[10:00:00] [Speaker 1] Hello.");
        w.append("[10:00:05] [Speaker 1] What is the deadline?");
        w.append("[10:00:09] [Speaker 1] Hello.");
        w.append_answer("10:00:05", "Speaker 1", "What is the deadline?", "haiku", 2.5, "Friday.");
        w.rename_line("10:00:05", "Speaker 1", "What is the deadline?", "Mark").unwrap();
        w.rename_line("10:00:00", "Speaker 1", "Hello.", "Hanna").unwrap();
        let text = std::fs::read_to_string(w.path()).unwrap();
        assert!(text.contains("[10:00:00] [Hanna] Hello.\n[10:00:05] [Mark] What is the deadline?\n[10:00:09] [Speaker 1] Hello.\n"));
        let answers = std::fs::read_to_string(answers_path(&w.path())).unwrap();
        assert!(answers.contains("## [10:00:05] [Mark] What is the deadline?"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn edit_and_remove_line() {
        let dir = std::env::temp_dir().join(format!("verba-edit-{}", std::process::id()));
        let w = TranscriptWriter::new(dir.clone());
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
        let answers = std::fs::read_to_string(answers_path(&w.path())).unwrap();
        assert!(answers.contains("## [10:00:00] [Hanna] Hello.") && answers.contains("Hi."));
        assert!(!answers.contains("1234") && !answers.contains("Secret."));
        let _ = std::fs::remove_dir_all(dir);
    }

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
        assert!(answers_path(&new).exists());
        assert!(w.write_audio(generation, b"def").unwrap()); // the reopened MP3 keeps growing
        w.close_audio(b"!");
        assert_eq!(std::fs::read(new.with_extension("mp3")).unwrap(), b"abcdef!");
        assert!(std::fs::read_to_string(&new).unwrap().starts_with("# Transcript started"));
        assert!(std::fs::read_to_string(&new).unwrap().lines().next().unwrap().ends_with("– HSBC"));
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn a_loaded_transcript_is_corrected_in_its_file() {
        let dir = std::env::temp_dir().join(format!("verba-loaded-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("x_final.txt");
        std::fs::write(&path, "# Final\n[10:00:01] [Speaker 1] Helo.\n[10:00:05] [Speaker 2] Yes.\n[10:00:09] [Speaker 1] Bye.\n").unwrap();
        edit_line_in(&path, "10:00:01", "Speaker 1", "Helo.", "Hello.").unwrap();
        rename_line_in(&path, "10:00:05", "Speaker 2", "Yes.", "Hanna").unwrap();
        rename_in(&path, "Speaker 1", "Tom").unwrap();
        let t = chrono::NaiveTime::from_hms_opt(10, 0, 9).unwrap();
        remove_line_in(&path, "10:00:09", t, 2.0, "Tom", "Bye.").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "# Final\n[10:00:01] [Tom] Hello.\n[10:00:05] [Hanna] Yes.\n");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
