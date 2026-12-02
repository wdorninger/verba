//! config.toml next to the executable, merged over built-in defaults. Settings changed in the app are
//! written back line by line so comments and layout survive.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::Result;
use regex::Regex;
use toml::{Table, Value};

pub const DEFAULT_CONFIG: &str = include_str!("default_config.toml");

/// Folder holding config.toml, speakers.json, transcripts/ and logs/: the executable's folder,
/// or `TRANSCRIBE_HOME` if set.
pub fn root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        if let Some(home) = std::env::var_os("TRANSCRIBE_HOME") {
            return PathBuf::from(home);
        }
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("."))
    })
}

/// Downloaded models (Whisper, voice, VAD) live outside the synced project folder.
pub fn model_dir() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("transcribe-models")
}

pub fn resolve(path: &str) -> PathBuf {
    let p = PathBuf::from(path);
    if p.is_absolute() { p } else { root().join(p) }
}

fn config_path() -> PathBuf {
    root().join("config.toml")
}

#[derive(Clone)]
pub struct Config {
    table: Table,
}

impl Config {
    pub fn load() -> Config {
        let mut table: Table = DEFAULT_CONFIG.parse().expect("built-in default config is valid TOML");
        let path = config_path();
        if !path.exists() {
            if let Err(e) = std::fs::write(&path, DEFAULT_CONFIG) {
                log::warn!("Could not create {}: {e}", path.display());
            }
        }
        match std::fs::read_to_string(&path).map(|s| s.parse::<Table>()) {
            Ok(Ok(user)) => {
                for (section, values) in user {
                    match (table.get_mut(&section), values) {
                        (Some(Value::Table(base)), Value::Table(values)) => base.extend(values),
                        (_, values) => {
                            table.insert(section, values);
                        }
                    }
                }
            }
            Ok(Err(e)) => log::error!("config.toml is not valid TOML, using defaults: {e}"),
            Err(e) => log::warn!("Could not read config.toml: {e}"),
        }
        let mut cfg = Config { table };
        cfg.migrate();
        cfg
    }

    /// Old defaults that turned out wrong are replaced once in config.toml (a value the user chose is kept).
    fn migrate(&mut self) {
        // 0.75 let different people's voices match on call audio (measured: they score 0.67–0.78 typically).
        if self.get("speakers", "threshold").and_then(Value::as_float) == Some(0.75) {
            let new = Value::Float(0.84);
            log::info!("[speakers] threshold: old default 0.75 replaced by 0.84");
            if let Err(e) = save_setting("speakers", "threshold", &new) {
                log::warn!("Could not update config.toml: {e:#}");
            }
            if let Some(Value::Table(t)) = self.table.get_mut("speakers") {
                t.insert("threshold".into(), new);
            }
        }
    }

    pub fn get(&self, section: &str, key: &str) -> Option<&Value> {
        self.table.get(section)?.get(key)
    }

    pub fn str(&self, section: &str, key: &str) -> String {
        match self.get(section, key) {
            Some(Value::String(s)) => s.clone(),
            Some(v) => v.to_string(),
            None => String::new(),
        }
    }

    pub fn bool(&self, section: &str, key: &str) -> bool {
        matches!(self.get(section, key), Some(Value::Boolean(true)))
    }

    pub fn f64(&self, section: &str, key: &str) -> f64 {
        match self.get(section, key) {
            Some(Value::Float(f)) => *f,
            Some(Value::Integer(i)) => *i as f64,
            _ => 0.0,
        }
    }

    pub fn i64(&self, section: &str, key: &str) -> i64 {
        match self.get(section, key) {
            Some(Value::Integer(i)) => *i,
            Some(Value::Float(f)) => *f as i64,
            _ => 0,
        }
    }

    pub fn str_list(&self, section: &str, key: &str) -> Vec<String> {
        match self.get(section, key) {
            Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
            _ => Vec::new(),
        }
    }

    pub fn set(&mut self, section: &str, key: &str, value: Value) {
        let entry = self.table.entry(section.to_string()).or_insert_with(|| Value::Table(Table::new()));
        if let Value::Table(t) = entry {
            t.insert(key.to_string(), value);
        }
    }
}

fn toml_value(value: &Value) -> String {
    match value {
        Value::Boolean(b) => b.to_string(),
        Value::Integer(i) => i.to_string(),
        Value::Float(f) => format!("{f:?}"),
        Value::String(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
        Value::Array(a) => format!("[{}]", a.iter().map(toml_value).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

/// Rewrites one setting in config.toml, keeping comments and layout; appends it if missing.
pub fn save_setting(section: &str, key: &str, value: &Value) -> Result<()> {
    let path = config_path();
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    std::fs::write(&path, with_setting(&text, section, key, value)?)?;
    Ok(())
}

/// `text` (config.toml) with one setting changed or added.
fn with_setting(text: &str, section: &str, key: &str, value: &Value) -> Result<String> {
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_string).collect();
    let pattern = Regex::new(&format!(
        r#"(?s)^(\s*{}\s*=\s*)(\[[^\]]*\]|"(?:[^"\\]|\\.)*"|[^#\s]+)(.*)$"#,
        regex::escape(key)
    ))?;
    let header = Regex::new(r"^\s*\[([^\]]+)\]")?;
    let mut current: Option<String> = None;
    let mut section_end: Option<usize> = None;
    for i in 0..lines.len() {
        if let Some(h) = header.captures(&lines[i]) {
            if current.as_deref() == Some(section) {
                section_end = Some(i);
                break;
            }
            current = Some(h[1].trim().to_string());
            continue;
        }
        if current.as_deref() == Some(section) {
            if let Some(m) = pattern.captures(&lines[i]) {
                lines[i] = format!("{}{}{}", &m[1], toml_value(value), &m[3]);
                return Ok(lines.concat());
            }
        }
    }
    let new_line = format!("{key} = {}\n", toml_value(value));
    if current.as_deref() == Some(section) && section_end.is_none() {
        section_end = Some(lines.len()); // the section is the last one in the file
        if lines.last().is_some_and(|l| !l.ends_with('\n')) {
            lines.last_mut().unwrap().push('\n');
        }
    }
    match section_end {
        Some(i) => lines.insert(i, new_line),
        None => lines.push(format!("\n[{section}]\n{new_line}")),
    }
    Ok(lines.concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_rewritten_in_place() {
        let text = "[speakers]\nenabled = true  # on\nsources = [\"them\", \"me\"]  # \"them\" = call\n\n[ui]\ntheme = \"dark\"\n";
        let them = Value::Array(vec![Value::String("them".into())]);
        let out = with_setting(text, "speakers", "sources", &them).unwrap();
        assert!(out.contains("sources = [\"them\"]  # \"them\" = call\n"), "{out}");
        let out = with_setting(&out, "speakers", "enabled", &Value::Boolean(false)).unwrap();
        assert!(out.contains("enabled = false  # on\n"), "{out}");
        let out = with_setting(&out, "experimental", "int8_models", &Value::Boolean(true)).unwrap();
        assert!(out.ends_with("\n[experimental]\nint8_models = true\n"), "{out}");
        let parsed: Table = out.parse().unwrap();
        assert_eq!(parsed["speakers"]["sources"].as_array().unwrap().len(), 1);
    }
}
