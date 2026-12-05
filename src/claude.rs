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
Write everything, including the section headings, in the main language of the transcript. \
Output Markdown with exactly these sections: Summary (3-6 sentences), Decisions, \
Action items (who / what / until when, if mentioned) and Open questions. \
Write 'none' (translated) for empty sections. Do not invent facts that are not in the transcript. \
Lines labelled [Note] were written by the user during the meeting; a ⭐ marks a moment the user flagged as \
important, so give those moments weight.";

pub fn find_claude() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["claude.exe", "claude.cmd", "claude.bat"] {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let fallback = PathBuf::from(std::env::var_os("USERPROFILE")?).join(".local").join("bin").join("claude.exe");
    fallback.is_file().then_some(fallback)
}

/// Claude Code configuration for Verba's calls (`[claude]`, Settings → Claude): an extra settings file (like a
/// project's `.claude/settings.local.json`: permissions, env, model provider, hooks) and MCP servers
/// (connections) Claude may use. Without them, calls run with no MCP servers and no tools beyond web search.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClaudeSetup {
    pub settings: Option<PathBuf>,
    pub mcp_config: Option<PathBuf>,
}

impl ClaudeSetup {
    pub fn from_config(cfg: &crate::config::Config) -> ClaudeSetup {
        ClaudeSetup { settings: resolve(&cfg.str("claude", "settings")), mcp_config: resolve(&cfg.str("claude", "mcp_config")) }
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
    let exe = find_claude().context("Claude Code CLI ('claude') not found. Install it or add it to PATH.")?;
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

/// Runs the CLI on the transcript and writes <transcript>_summary.md next to it.
pub fn summarize(transcript: &Path, model: &str, setup: &ClaudeSetup) -> Result<PathBuf> {
    let text = std::fs::read_to_string(transcript).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    anyhow::ensure!(!lines.is_empty(), "The transcript is still empty.");
    let name = crate::file_name(&transcript);
    log::info!("Summarizing {name} with Claude ({model}, {} lines)", lines.len());
    let answer = run_claude(
        &format!("Summarize this meeting transcript:\n\n{}", lines.join("\n")),
        SUMMARY_PROMPT,
        model,
        SUMMARY_TIMEOUT,
        transcript.parent().unwrap_or(Path::new(".")),
        &[],
        setup,
    )?;
    let stem = transcript.file_stem().unwrap_or_default().to_string_lossy();
    let out = transcript.with_file_name(format!("{stem}_summary.md"));
    std::fs::write(&out, format!("# Summary of {name}\n\n{answer}\n"))?;
    log::info!("Summary written to {}", out.display());
    Ok(out)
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
        let setup = ClaudeSetup { settings: Some(settings.clone()), mcp_config: Some(mcp.clone()) };
        let (args, mut allowed) = setup.args().unwrap();
        allowed.sort();
        assert_eq!(allowed, ["mcp__docs", "mcp__jira"]);
        assert!(args.windows(2).any(|w| w[0] == "--settings" && w[1] == settings.to_string_lossy()));
        assert!(args.windows(2).any(|w| w[0] == "--mcp-config" && w[1] == mcp.to_string_lossy()));
        let missing = ClaudeSetup { settings: Some(dir.join("nope.json")), mcp_config: None };
        assert!(format!("{:#}", missing.args().unwrap_err()).contains("not found"));
        assert_eq!(ClaudeSetup::default().args().unwrap(), (Vec::new(), Vec::new()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
