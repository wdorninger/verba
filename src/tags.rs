//! Tags on transcript paragraphs: `<transcript>.tags` next to the transcript (one `HH:MM:SS<TAB>tag` per line,
//! the paragraph's time), the tags used so far (`tags.json`, so they can be picked again), and search for a tag
//! across all transcripts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// One tag on one paragraph: (paragraph time "HH:MM:SS", tag).
pub type Tag = (String, String);

pub fn tags_path(transcript: &Path) -> PathBuf {
    transcript.with_extension("tags")
}

/// A tag as typed, cleaned: no leading `#`, single spaces, at most 40 characters; None if nothing is left.
pub fn normalize(tag: &str) -> Option<String> {
    let t = tag.trim().trim_start_matches('#').split_whitespace().collect::<Vec<_>>().join(" ");
    let t: String = t.chars().filter(|c| *c != '\t').take(40).collect();
    (!t.is_empty()).then_some(t)
}

/// The tags of a transcript, by time.
pub fn read(transcript: &Path) -> Vec<Tag> {
    let Ok(text) = std::fs::read_to_string(tags_path(transcript)) else { return Vec::new() };
    let mut out: Vec<Tag> = text
        .lines()
        .filter_map(|l| {
            let (time, tag) = l.split_once('\t')?;
            chrono::NaiveTime::parse_from_str(time, "%H:%M:%S").ok()?;
            Some((time.to_string(), normalize(tag)?))
        })
        .collect();
    out.sort();
    out.dedup_by(|a, b| a.0 == b.0 && a.1.eq_ignore_ascii_case(&b.1));
    out
}

/// Saves the tags of a transcript (the file is removed when there are none).
pub fn write(transcript: &Path, tags: &[Tag]) -> std::io::Result<()> {
    let path = tags_path(transcript);
    if tags.is_empty() {
        return match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    let mut sorted = tags.to_vec();
    sorted.sort();
    let text: String = sorted.iter().map(|(time, tag)| format!("{time}\t{tag}\n")).collect();
    std::fs::write(path, text)
}

/// Tags used so far and how often, for picking them again (`tags.json` in the app folder).
#[derive(Default, Serialize, Deserialize)]
pub struct Library {
    #[serde(default)]
    tags: BTreeMap<String, u32>,
    #[serde(skip)]
    path: PathBuf,
}

impl Library {
    pub fn load(path: PathBuf) -> Library {
        let mut lib: Library = std::fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        lib.path = path;
        lib
    }

    /// Notes a tag as used (once more).
    pub fn used(&mut self, tag: &str) {
        let key = self.key_of(tag).unwrap_or_else(|| tag.to_string());
        *self.tags.entry(key).or_default() += 1;
        if let Err(e) = std::fs::write(&self.path, serde_json::to_string_pretty(self).unwrap_or_default()) {
            log::error!("Could not save {}: {e}", self.path.display());
        }
    }

    /// The spelling a tag was first used with (tags are the same regardless of case).
    pub fn key_of(&self, tag: &str) -> Option<String> {
        self.tags.keys().find(|k| k.eq_ignore_ascii_case(tag)).cloned()
    }

    /// Tags, most used first.
    pub fn list(&self) -> Vec<String> {
        let mut v: Vec<(&String, &u32)> = self.tags.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase())));
        v.into_iter().map(|(k, _)| k.clone()).collect()
    }
}

/// A tagged paragraph found by a search.
#[derive(Clone, Debug)]
pub struct Hit {
    pub transcript: PathBuf,
    pub time: String,
    pub label: String,
    pub text: String,
}

/// The transcripts under `directory` that have tags (`<folder>\<name>.txt` with `<name>.tags`).
fn tagged_transcripts(directory: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(folders) = std::fs::read_dir(directory) else { return out };
    for folder in folders.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
        let Ok(files) = std::fs::read_dir(&folder) else { continue };
        for f in files.flatten().map(|e| e.path()) {
            if f.extension().is_some_and(|e| e == "tags") {
                out.push(f.with_extension("txt"));
            }
        }
    }
    out.sort();
    out
}

/// Every tag used in the transcripts under `directory`, with how many paragraphs have it.
pub fn all_tags(directory: &Path) -> Vec<(String, usize)> {
    let mut count: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for t in tagged_transcripts(directory) {
        for (_, tag) in read(&t) {
            count.entry(tag.to_lowercase()).or_insert_with(|| (tag.clone(), 0)).1 += 1;
        }
    }
    let mut v: Vec<(String, usize)> = count.into_values().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase())));
    v
}

/// The paragraphs tagged `tag` (case ignored) in the transcripts under `directory`, newest transcript first.
pub fn search(directory: &Path, tag: &str) -> Vec<Hit> {
    let mut hits = Vec::new();
    for t in tagged_transcripts(directory).into_iter().rev() {
        let times: Vec<String> = read(&t).into_iter().filter(|(_, g)| g.eq_ignore_ascii_case(tag)).map(|(time, _)| time).collect();
        if times.is_empty() {
            continue;
        }
        let lines = crate::writer::read_transcript(&t).unwrap_or_default();
        for time in times {
            let line = lines.iter().find(|l| l.time == time);
            hits.push(Hit {
                transcript: t.clone(),
                time,
                label: line.map(|l| l.label.clone()).unwrap_or_default(),
                text: line.map(|l| l.text.clone()).unwrap_or_default(),
            });
        }
    }
    hits
}

/// A tag as an Obsidian tag: `#` and no spaces or characters Obsidian doesn't allow in tags.
pub fn obsidian_tag(tag: &str) -> String {
    let body: String = tag
        .chars()
        .map(|c| if c.is_whitespace() { '-' } else { c })
        .filter(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '/'))
        .collect();
    // A tag of digits only is not a tag in Obsidian.
    if body.chars().all(|c| c.is_ascii_digit()) { format!("#tag-{body}") } else { format!("#{body}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_are_cleaned_saved_and_found() {
        let dir = std::env::temp_dir().join(format!("verba-tags-{}", std::process::id()));
        let folder = dir.join("2026-12-05_10-00-00_Daily");
        std::fs::create_dir_all(&folder).unwrap();
        let t = folder.join("2026-12-05_10-00-00_Daily.txt");
        std::fs::write(&t, "# Transcript\n[10:00:01] [Hanna] Budget is approved.\n[10:00:09] [Me] Next steps.\n").unwrap();
        assert_eq!(normalize("  #Action   item "), Some("Action item".into()));
        assert_eq!(normalize(" # "), None);
        write(&t, &[("10:00:09".into(), "todo".into()), ("10:00:01".into(), "Decision".into())]).unwrap();
        assert_eq!(read(&t), vec![("10:00:01".to_string(), "Decision".to_string()), ("10:00:09".to_string(), "todo".to_string())]);
        let hits = search(&dir, "decision");
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].label.as_str(), hits[0].text.as_str()), ("Hanna", "Budget is approved."));
        assert_eq!(all_tags(&dir), vec![("Decision".to_string(), 1), ("todo".to_string(), 1)]);
        write(&t, &[]).unwrap();
        assert!(!tags_path(&t).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn library_remembers_most_used_first() {
        let path = std::env::temp_dir().join(format!("verba-taglib-{}.json", std::process::id()));
        let mut lib = Library::load(path.clone());
        lib.used("Decision");
        lib.used("todo");
        lib.used("decision");
        assert_eq!(lib.list(), vec!["Decision".to_string(), "todo".to_string()]);
        assert_eq!(Library::load(path.clone()).list(), lib.list(), "kept on disk");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn obsidian_tags_have_no_spaces() {
        assert_eq!(obsidian_tag("action item"), "#action-item");
        assert_eq!(obsidian_tag("Q3/budget"), "#Q3/budget");
        assert_eq!(obsidian_tag("2026"), "#tag-2026");
    }
}
