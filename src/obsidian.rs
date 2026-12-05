//! Copies transcripts into a folder of an Obsidian vault (`[output] obsidian_folder`) as Markdown notes:
//! `<folder>\<transcript name>.md`. The note holds the final transcript once that is made, else the live one,
//! kept up to date while it grows; tags of paragraphs are added to their lines as Obsidian `#tags`, so the
//! vault's tag search finds them. Nothing is written when the setting is empty or the folder doesn't exist.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// The vault folder from the setting, if it is set and exists.
pub fn folder(setting: &str) -> Option<PathBuf> {
    let s = setting.trim().trim_matches('"');
    if s.is_empty() {
        return None;
    }
    let p = PathBuf::from(s);
    p.is_dir().then_some(p)
}

/// The live transcript a file belongs to (`x_final.txt` → `x.txt`).
fn live_of(transcript: &Path) -> PathBuf {
    let stem = transcript.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    match stem.strip_suffix("_final") {
        Some(s) => transcript.with_file_name(format!("{s}.txt")),
        None => transcript.to_path_buf(),
    }
}

fn final_of(live: &Path) -> PathBuf {
    let stem = live.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    live.with_file_name(format!("{stem}_final.txt"))
}

/// The note a transcript (or its final transcript) goes to.
pub fn note_path(folder: &Path, transcript: &Path) -> PathBuf {
    let live = live_of(transcript);
    let stem = live.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    folder.join(format!("{stem}.md"))
}

/// Markdown of a transcript file: its first `# ` line stays the title, further `# ` lines (notes about how the
/// transcript was made) become a quote, so they aren't headings; transcript lines stay as they are (Obsidian
/// shows each on its own line). Each tag goes to the last line that starts at or before its time.
pub fn to_markdown(text: &str, tags: &[crate::tags::Tag]) -> String {
    let lines: Vec<&str> = text.lines().collect();
    fn time_of(l: &str) -> Option<&str> {
        l.strip_prefix('[').and_then(|r| r.get(..8)).filter(|t| chrono::NaiveTime::parse_from_str(t, "%H:%M:%S").is_ok())
    }
    let mut extra: Vec<Vec<String>> = vec![Vec::new(); lines.len()];
    for (time, tag) in tags {
        let at = lines.iter().enumerate().filter(|(_, l)| time_of(l).is_some_and(|t| t <= time.as_str())).map(|(i, _)| i).last();
        let at = at.or_else(|| lines.iter().position(|l| time_of(l).is_some()));
        if let Some(i) = at {
            let t = crate::tags::obsidian_tag(tag);
            if !extra[i].contains(&t) {
                extra[i].push(t);
            }
        }
    }
    let mut out = String::with_capacity(text.len() + 64);
    let mut title = false;
    for (i, line) in lines.iter().enumerate() {
        if let Some(rest) = line.strip_prefix("# ") {
            if title {
                out.push_str("> ");
                out.push_str(rest);
                out.push('\n');
            } else {
                out.push_str("# ");
                out.push_str(rest);
                out.push_str("\n\n");
                title = true;
            }
            continue;
        }
        out.push_str(line);
        for t in &extra[i] {
            out.push(' ');
            out.push_str(t);
        }
        out.push('\n');
    }
    out
}

fn modified(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// What the note of a live transcript is made from, and when those files last changed.
fn sources(live: &Path) -> (PathBuf, (Option<SystemTime>, Option<SystemTime>)) {
    let fin = final_of(live);
    let source = if fin.exists() { fin } else { live.to_path_buf() };
    let stamp = (modified(&source), modified(&crate::tags::tags_path(live)));
    (source, stamp)
}

fn write(note: &Path, live: &Path, source: &Path) -> std::io::Result<()> {
    let text = std::fs::read_to_string(source)?;
    let tmp = note.with_extension("md.tmp");
    std::fs::write(&tmp, to_markdown(&text, &crate::tags::read(live)))?;
    std::fs::rename(&tmp, note)
}

/// Keeps the vault note of the current transcript in step with its files.
#[derive(Default)]
pub struct Mirror {
    /// The transcript last copied, its note and the file times copied.
    last: Mutex<Option<(PathBuf, PathBuf, (Option<SystemTime>, Option<SystemTime>))>>,
}

impl Mirror {
    /// Copies the current transcript to the vault if it (its final transcript, its tags) changed since the last
    /// copy. After a rename of the session (a new file name), the note of the old name is removed.
    pub fn sync(&self, folder: &Path, transcript: &Path) {
        let (source, stamp) = sources(transcript);
        if stamp.0.is_none() {
            return; // nothing written yet
        }
        let note = note_path(folder, transcript);
        let mut last = self.last.lock().unwrap();
        if let Some((src, old_note, was)) = last.as_ref() {
            if src == transcript && *old_note == note && *was == stamp {
                return;
            }
            // The previous file is gone: the session was renamed, so its old note goes too (a new transcript
            // leaves the previous one's note alone).
            if *old_note != note && !src.exists() {
                let _ = std::fs::remove_file(old_note);
            }
        }
        match write(&note, transcript, &source) {
            Ok(()) => *last = Some((transcript.to_path_buf(), note, stamp)),
            Err(e) => log::error!("Could not copy the transcript to {}: {e}", note.display()),
        }
    }

    /// Writes the note of any transcript now (its final transcript when there is one, with its tags), e.g. after
    /// the final transcript was made or a saved transcript was tagged. Returns the note.
    pub fn refresh(&self, folder: &Path, transcript: &Path) -> std::io::Result<PathBuf> {
        let live = live_of(transcript);
        let (source, _) = sources(&live);
        let note = note_path(folder, &live);
        write(&note, &live, &source)?;
        Ok(note)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_keeps_one_title_and_the_lines() {
        let md = to_markdown("# Final transcript of x\n# Whisper 'turbo'\n[10:00:01] [Hanna] Hello.\n", &[]);
        assert_eq!(md, "# Final transcript of x\n\n> Whisper 'turbo'\n[10:00:01] [Hanna] Hello.\n");
    }

    #[test]
    fn tags_go_to_the_line_they_belong_to() {
        let text = "# T\n[10:00:01] [Hanna] Budget.\n[10:00:30] [Me] Next.\n";
        let tags = vec![("10:00:01".to_string(), "decision".to_string()), ("10:00:35".to_string(), "action item".to_string())];
        let md = to_markdown(text, &tags);
        assert!(md.contains("[10:00:01] [Hanna] Budget. #decision\n"), "{md}");
        assert!(md.contains("[10:00:30] [Me] Next. #action-item\n"), "a tag between lines goes to the line before: {md}");
    }

    #[test]
    fn live_and_final_transcript_share_one_note_and_the_final_stays() {
        let dir = std::env::temp_dir().join(format!("verba-obsidian-{}", std::process::id()));
        let vault = dir.join("vault");
        std::fs::create_dir_all(&vault).unwrap();
        let live = dir.join("2026-12-05_10-00-00_Daily.txt");
        let fin = dir.join("2026-12-05_10-00-00_Daily_final.txt");
        std::fs::write(&live, "# Transcript started\n[10:00:01] [Me] live\n").unwrap();
        let m = Mirror::default();
        m.sync(&vault, &live);
        let note = vault.join("2026-12-05_10-00-00_Daily.md");
        assert!(std::fs::read_to_string(&note).unwrap().contains("live"));
        std::fs::write(&fin, "# Final transcript\n[10:00:01] [Me] final\n").unwrap();
        assert_eq!(m.refresh(&vault, &fin).unwrap(), note);
        std::fs::write(&live, "# Transcript started\n[10:00:01] [Me] live\n[10:00:05] [Me] more\n").unwrap();
        crate::tags::write(&live, &[("10:00:01".into(), "decision".into())]).unwrap();
        m.sync(&vault, &live);
        let text = std::fs::read_to_string(&note).unwrap();
        assert!(text.contains("final") && !text.contains("more") && text.contains("#decision"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_renamed_session_moves_its_note() {
        let dir = std::env::temp_dir().join(format!("verba-obsidian-r-{}", std::process::id()));
        let vault = dir.join("vault");
        std::fs::create_dir_all(&vault).unwrap();
        let old = dir.join("2026-12-05_10-00-00.txt");
        std::fs::write(&old, "# T\n[10:00:01] [Me] a\n").unwrap();
        let m = Mirror::default();
        m.sync(&vault, &old);
        let new = dir.join("2026-12-05_10-00-00_Daily.txt");
        std::fs::rename(&old, &new).unwrap();
        m.sync(&vault, &new);
        assert!(!vault.join("2026-12-05_10-00-00.md").exists());
        assert!(vault.join("2026-12-05_10-00-00_Daily.md").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
