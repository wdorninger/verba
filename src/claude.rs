//! Claude Code CLI (`claude -p`) calls: meeting summaries and live answers. Only used when the user enabled it.

use std::io::{Read, Write};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const SUMMARY_TIMEOUT: Duration = Duration::from_secs(300);

const SUMMARY_PROMPT: &str = "You summarize meeting transcripts produced by automatic speech recognition. \
Lines look like '[HH:MM:SS] [Speaker] text'; speaker names and some words may be misrecognized. \
{language} \
Output Markdown with exactly these sections: Summary (3-6 sentences), Decisions, \
Action items (who / what / until when, if mentioned) and Open questions. \
Write 'none' (translated) for empty sections. Do not invent facts that are not in the transcript. \
Lines labelled [Note] were written by the user during the meeting; a ⭐ marks a moment the user flagged as \
important, so give those moments weight.";

/// The Claude Code program: the one set in `[claude] exe` if it exists, else the first in the usual places.
pub fn find_claude(configured: Option<&Path>) -> Option<PathBuf> {
    configured.filter(|p| p.is_file()).map(Path::to_path_buf).or_else(|| find_exe(&Places::from_env()))
}

/// The folders searched for Claude Code and its configuration (from the environment; replaceable in tests).
#[derive(Clone, Debug, Default)]
pub struct Places {
    pub path: Vec<PathBuf>,
    pub profile: Option<PathBuf>,
    pub appdata: Option<PathBuf>,
    pub local_appdata: Option<PathBuf>,
}

impl Places {
    pub fn from_env() -> Places {
        let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
        Places {
            path: std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default(),
            profile: var("USERPROFILE"),
            appdata: var("APPDATA"),
            local_appdata: var("LOCALAPPDATA"),
        }
    }
}

/// Claude Code in the usual places: PATH, then the native installer (`~\.local\bin`), npm and WinGet.
pub fn find_exe(places: &Places) -> Option<PathBuf> {
    let on_path = places.path.iter().flat_map(|d| ["claude.exe", "claude.cmd", "claude.bat"].map(|n| d.join(n)));
    let usual = [
        places.profile.as_ref().map(|p| p.join(".local").join("bin").join("claude.exe")),
        places.appdata.as_ref().map(|p| p.join("npm").join("claude.cmd")),
        places.local_appdata.as_ref().map(|p| p.join("Microsoft").join("WinGet").join("Links").join("claude.exe")),
    ];
    on_path.chain(usual.into_iter().flatten()).find(|p| p.is_file())
}

/// MCP servers found in a configuration of Claude Code or Claude Desktop.
#[derive(Clone, Debug, PartialEq)]
pub struct FoundServers {
    /// Where they were found, for people ("Claude Code settings").
    pub source: String,
    pub file: PathBuf,
    pub names: Vec<String>,
    /// `{"mcpServers": {...}}` only.
    pub json: serde_json::Value,
}

/// What a search for Claude Code found.
#[derive(Clone, Debug, Default)]
pub struct Found {
    pub exe: Option<PathBuf>,
    pub servers: Option<FoundServers>,
    /// `~\.claude\settings.json`: Claude Code reads it itself, so it is only reported.
    pub user_settings: Option<PathBuf>,
}

/// Looks for Claude Code, its MCP servers and its user settings in the usual places (files only; nothing runs).
/// Servers: Claude Code's user-wide ones (`~\.claude.json`), else `~\.mcp.json`, else Claude Desktop's.
pub fn search(places: &Places) -> Found {
    let mut sources = Vec::new();
    if let Some(p) = &places.profile {
        sources.push(("Claude Code settings", p.join(".claude.json")));
        sources.push((".mcp.json in your user folder", p.join(".mcp.json")));
    }
    if let Some(a) = &places.appdata {
        sources.push(("Claude Desktop", a.join("Claude").join("claude_desktop_config.json")));
    }
    let servers = sources.into_iter().find_map(|(source, file)| {
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).ok()?).ok()?;
        let servers = json.get("mcpServers")?.as_object().filter(|m| !m.is_empty())?;
        Some(FoundServers {
            source: source.to_string(),
            names: servers.keys().cloned().collect(),
            json: serde_json::json!({ "mcpServers": servers }),
            file,
        })
    });
    Found {
        exe: find_exe(places),
        servers,
        user_settings: places.profile.as_ref().map(|p| p.join(".claude").join("settings.json")).filter(|p| p.is_file()),
    }
}

/// Saves found MCP servers as Verba's own server file (only the servers, not the rest of the file they came
/// from) and returns its path.
pub fn write_servers(found: &FoundServers, folder: &Path) -> Result<PathBuf> {
    let path = folder.join("claude-mcp.json");
    std::fs::write(&path, serde_json::to_string_pretty(&found.json)?).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

/// The `[claude]` settings to fill from a search: only those still empty (`exe`, `mcp_config`); found servers
/// are saved as Verba's own file in `folder` first.
pub fn fill_empty(found: &Found, exe_now: &str, mcp_now: &str, folder: &Path) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    if exe_now.trim().is_empty() {
        if let Some(exe) = &found.exe {
            out.push(("exe", exe.to_string_lossy().into_owned()));
        }
    }
    if mcp_now.trim().is_empty() {
        if let Some(servers) = &found.servers {
            match write_servers(servers, folder) {
                Ok(file) => out.push(("mcp_config", file.to_string_lossy().into_owned())),
                Err(e) => log::error!("Could not save the MCP servers found: {e:#}"),
            }
        }
    }
    out
}

/// At the first start: looks for Claude Code and its MCP servers once and fills the empty `[claude]` settings
/// (config.toml too). Returns a line for the status bar, or None when this was done before.
pub fn first_search(cfg: &mut crate::config::Config) -> Option<String> {
    if cfg.bool("claude", "searched") {
        return None;
    }
    let found = search(&Places::from_env());
    let fill = fill_empty(&found, &cfg.str("claude", "exe"), &cfg.str("claude", "mcp_config"), crate::config::root());
    for (key, value) in fill.into_iter().map(|(k, v)| (k, toml::Value::String(v))).chain([("searched", toml::Value::Boolean(true))]) {
        if let Err(e) = crate::config::save_setting("claude", key, &value) {
            log::warn!("Could not update config.toml: {e:#}");
        }
        cfg.set("claude", key, value);
    }
    let line = describe(&found);
    log::info!("First start: {line}");
    Some(format!("{line} – see Settings → Claude"))
}

/// One line about a search, for the status bar and Settings.
pub fn describe(found: &Found) -> String {
    let exe = match &found.exe {
        Some(p) => format!("Claude Code found ({})", p.display()),
        None => "Claude Code not found (install it, then Settings → Claude → Search)".to_string(),
    };
    match &found.servers {
        Some(s) => format!("{exe}; {} MCP server(s) from {}", s.names.len(), s.source),
        None => exe,
    }
}

/// Claude Code configuration for Verba's calls (`[claude]`, Settings → Claude): an extra settings file (like a
/// project's `.claude/settings.local.json`: permissions, env, model provider, hooks) and MCP servers
/// (connections) Claude may use. Without them, calls run with no MCP servers and no tools beyond web search.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClaudeSetup {
    pub exe: Option<PathBuf>,
    pub settings: Option<PathBuf>,
    pub mcp_config: Option<PathBuf>,
}

impl ClaudeSetup {
    pub fn from_config(cfg: &crate::config::Config) -> ClaudeSetup {
        ClaudeSetup {
            exe: resolve(&cfg.str("claude", "exe")),
            settings: resolve(&cfg.str("claude", "settings")),
            mcp_config: resolve(&cfg.str("claude", "mcp_config")),
        }
    }

    /// Extra arguments for `claude`, and the MCP tools to allow (all tools of the configured servers).
    fn args(&self) -> Result<(Vec<String>, Vec<String>)> {
        let mut args = Vec::new();
        let mut allowed = Vec::new();
        if let Some(s) = &self.settings {
            anyhow::ensure!(s.is_file(), "Claude settings file not found: {} (Settings → Claude)", s.display());
            args.extend(["--settings".to_string(), s.to_string_lossy().into_owned()]);
        }
        if let Some(m) = &self.mcp_config {
            anyhow::ensure!(m.is_file(), "MCP server file not found: {} (Settings → Claude)", m.display());
            args.extend(["--mcp-config".to_string(), m.to_string_lossy().into_owned()]);
            allowed.extend(mcp_server_names(m)?.into_iter().map(|n| format!("mcp__{n}")));
        }
        Ok((args, allowed))
    }
}

/// A configured path: empty means none; relative paths are relative to Verba's folder.
fn resolve(path: &str) -> Option<PathBuf> {
    let path = path.trim();
    if path.is_empty() {
        return None;
    }
    let p = PathBuf::from(path);
    Some(if p.is_absolute() { p } else { crate::config::root().join(p) })
}

/// The server names in an MCP config file (`{"mcpServers": {"name": {...}}}`, as in `.mcp.json`).
pub fn mcp_server_names(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let json: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("{} is not valid JSON", path.display()))?;
    let servers = json.get("mcpServers").and_then(|s| s.as_object()).with_context(|| format!("{} has no \"mcpServers\"", path.display()))?;
    Ok(servers.keys().cloned().collect())
}

/// One non-interactive `claude -p` call without a session. Built-in tools only as listed in `tools` (none by
/// default); MCP servers only from `setup` (none by default), whose tools are allowed.
pub fn run_claude(
    prompt: &str,
    system_prompt: &str,
    model: &str,
    timeout: Duration,
    cwd: &Path,
    tools: &[&str],
    setup: &ClaudeSetup,
) -> Result<String> {
    let exe = find_claude(setup.exe.as_deref())
        .context("Claude Code CLI ('claude') not found. Install it, then Settings → Claude → Search for Claude.")?;
    let (extra, mcp_tools) = setup.args()?;
    let mut cmd = Command::new(exe);
    cmd.args(["-p", "--model", model, "--no-session-persistence", "--strict-mcp-config"]);
    cmd.args(["--system-prompt", system_prompt]);
    cmd.args(&extra);
    cmd.args(["--tools", &tools.join(",")]);
    let allowed: Vec<String> = tools.iter().map(|t| t.to_string()).chain(mcp_tools).collect();
    if !allowed.is_empty() {
        cmd.args(["--allowedTools", &allowed.join(",")]);
    }
    let mut child = cmd
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .context("could not start claude")?;
    let mut stdin = child.stdin.take().unwrap();
    let input = prompt.to_string();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(input.as_bytes());
    });
    let read = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        })
    };
    let out = read(Box::new(child.stdout.take().unwrap()));
    let err = read(Box::new(child.stderr.take().unwrap()));
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            bail!("claude did not answer within {} s", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let _ = writer.join();
    let stdout = out.join().unwrap_or_default();
    let stderr = err.join().unwrap_or_default();
    if !status.success() || stdout.trim().is_empty() {
        let msg = if stderr.trim().is_empty() { stdout.trim() } else { stderr.trim() };
        bail!("{}", if msg.is_empty() { format!("claude exited with {status}") } else { msg.to_string() });
    }
    Ok(stdout.trim().to_string())
}

/// How summaries are written (`[summary]`, Settings → Claude).
#[derive(Clone, Debug, PartialEq)]
pub struct SummaryOptions {
    /// Language to write in; "" = the transcript's main language.
    pub language: String,
    /// The user's own instructions for how the summary should look.
    pub instructions: String,
    /// Save `<transcript>_summary.md` / `<transcript>_summary.docx`.
    pub markdown: bool,
    pub word: bool,
}

impl SummaryOptions {
    pub fn from_config(cfg: &crate::config::Config) -> SummaryOptions {
        SummaryOptions {
            language: cfg.str("summary", "language").trim().to_string(),
            instructions: cfg.str("summary", "instructions").trim().to_string(),
            markdown: cfg.get("summary", "markdown").and_then(toml::Value::as_bool).unwrap_or(true),
            word: cfg.bool("summary", "word"),
        }
    }

    /// The system prompt: Verba's format, the language, then the user's instructions.
    pub fn system_prompt(&self) -> String {
        let language = if self.language.is_empty() {
            "Write everything, including the section headings, in the main language of the transcript.".to_string()
        } else {
            format!("Write everything, including the section headings, in {}.", self.language)
        };
        let mut prompt = SUMMARY_PROMPT.replace("{language}", &language);
        if !self.instructions.is_empty() {
            prompt.push_str(
                "\n\nThe user's own instructions for the summary follow. Follow them; where they ask for a different \
                 format or other sections than above, theirs win:\n",
            );
            prompt.push_str(&self.instructions);
        }
        prompt
    }
}

/// A finished summary: its text (Markdown) and the files it was saved to.
pub struct Summary {
    pub text: String,
    pub files: Vec<PathBuf>,
}

/// An empty folder Claude runs in, so it picks up no project instructions or settings from the folders around
/// the transcripts (Claude Code reads CLAUDE.md and .claude\ files of the folder it runs in and its parents).
pub fn work_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("verba-claude");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Runs the CLI on the transcript and saves the summary next to it (`<transcript>_summary.md` / `.docx`, as
/// set in `options`).
pub fn summarize(transcript: &Path, model: &str, setup: &ClaudeSetup, options: &SummaryOptions) -> Result<Summary> {
    let text = std::fs::read_to_string(transcript).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    anyhow::ensure!(!lines.is_empty(), "The transcript is still empty.");
    let name = crate::file_name(&transcript);
    log::info!("Summarizing {name} with Claude ({model}, {} lines)", lines.len());
    let answer = run_claude(
        &format!("Summarize this meeting transcript:\n\n{}", lines.join("\n")),
        &options.system_prompt(),
        model,
        SUMMARY_TIMEOUT,
        &work_dir(),
        &[],
        setup,
    )?;
    let text = format!("# Summary of {name}\n\n{answer}\n");
    let stem = transcript.file_stem().unwrap_or_default().to_string_lossy();
    let mut files = Vec::new();
    if options.markdown {
        let out = transcript.with_file_name(format!("{stem}_summary.md"));
        std::fs::write(&out, &text)?;
        files.push(out);
    }
    if options.word {
        let out = transcript.with_file_name(format!("{stem}_summary.docx"));
        crate::docx::write(&text, &out)?;
        files.push(out);
    }
    for f in &files {
        log::info!("Summary written to {}", f.display());
    }
    Ok(Summary { text, files })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_servers_are_read_and_allowed() {
        let dir = std::env::temp_dir().join(format!("verba-mcp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mcp = dir.join("mcp.json");
        std::fs::write(&mcp, r#"{"mcpServers": {"jira": {"command": "x"}, "docs": {"type": "http", "url": "https://example.invalid"}}}"#).unwrap();
        let settings = dir.join("settings.local.json");
        std::fs::write(&settings, "{}").unwrap();
        let setup = ClaudeSetup { exe: None, settings: Some(settings.clone()), mcp_config: Some(mcp.clone()) };
        let (args, mut allowed) = setup.args().unwrap();
        allowed.sort();
        assert_eq!(allowed, ["mcp__docs", "mcp__jira"]);
        assert!(args.windows(2).any(|w| w[0] == "--settings" && w[1] == settings.to_string_lossy()));
        assert!(args.windows(2).any(|w| w[0] == "--mcp-config" && w[1] == mcp.to_string_lossy()));
        let missing = ClaudeSetup { exe: None, settings: Some(dir.join("nope.json")), mcp_config: None };
        assert!(format!("{:#}", missing.args().unwrap_err()).contains("not found"));
        assert_eq!(ClaudeSetup::default().args().unwrap(), (Vec::new(), Vec::new()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_finds_claude_and_its_servers_in_the_usual_places() {
        let dir = std::env::temp_dir().join(format!("verba-claude-search-{}", std::process::id()));
        let profile = dir.join("profile");
        let appdata = dir.join("appdata");
        std::fs::create_dir_all(profile.join(".local").join("bin")).unwrap();
        std::fs::create_dir_all(appdata.join("Claude")).unwrap();
        let places = Places { path: vec![dir.join("empty")], profile: Some(profile.clone()), appdata: Some(appdata.clone()), local_appdata: None };
        let nothing = search(&places);
        assert!(nothing.exe.is_none() && nothing.servers.is_none() && nothing.user_settings.is_none());

        let exe = profile.join(".local").join("bin").join("claude.exe");
        std::fs::write(&exe, "").unwrap();
        std::fs::write(appdata.join("Claude").join("claude_desktop_config.json"), r#"{"mcpServers": {"desktop": {"command": "d"}}}"#).unwrap();
        // Claude Code's own file holds much more than servers; its servers win over Claude Desktop's.
        std::fs::write(profile.join(".claude.json"), r#"{"numStartups": 3, "projects": {}, "mcpServers": {"jira": {"command": "j", "env": {"T": "x"}}}}"#).unwrap();
        let found = search(&places);
        assert_eq!(found.exe.as_deref(), Some(exe.as_path()));
        let servers = found.servers.clone().unwrap();
        assert_eq!((servers.source.as_str(), servers.names.clone()), ("Claude Code settings", vec!["jira".to_string()]));
        let file = write_servers(&servers, &dir).unwrap();
        let written: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(written.as_object().unwrap().keys().collect::<Vec<_>>(), ["mcpServers"], "only the servers are copied");
        assert_eq!(mcp_server_names(&file).unwrap(), ["jira"]);
        assert!(describe(&found).contains("1 MCP server(s) from Claude Code settings"));

        // A configured program that exists wins; one that doesn't falls back to the search.
        assert_eq!(find_claude(Some(&exe)), Some(exe.clone()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn summary_prompt_has_the_language_and_the_users_instructions() {
        let mut o = SummaryOptions { language: String::new(), instructions: String::new(), markdown: true, word: false };
        assert!(o.system_prompt().contains("in the main language of the transcript"));
        o.language = "English".into();
        o.instructions = "Start with a one-line TL;DR.".into();
        let p = o.system_prompt();
        assert!(p.contains("in English.") && !p.contains("main language"));
        assert!(p.ends_with("Start with a one-line TL;DR."));
    }
}
