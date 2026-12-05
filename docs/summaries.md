# Summaries and answers

[README](../README.md) · [Getting started](getting-started.md) · [Usage](usage.md) ·
[Configuration](configuration.md) · **Summaries and answers** · [Privacy](privacy.md) ·
[Development](development.md)

Verba can summarise a transcript and answer questions asked during a call. Both features use the Claude Code
CLI installed on the same computer. They are optional: transcription works without them, and nothing is sent
while the **Claude** switch in the window is off. The switch is off at every start.

## Features

- **Summary**: summary, decisions, action items and open questions, written in the language of the call (or
  the one you choose) and saved as `<transcript>_summary.md` and, if you like, `<transcript>_summary.docx`
  (Word) in the transcript's folder. Your own instructions (Settings → Claude → *How the summary should
  look*) are added to Verba's prompt. Start it with *Summarize* (in a loaded transcript: that transcript), or
  automatically at the end of each call with `[summary] auto_after_call = true` (*Only calls* mode).
- **Live answers**: with *Answer questions* on, questions asked in the call are answered in a side panel,
  optionally with web search. Right-click any line and choose *Ask Claude about this* to ask about it directly.
  Every answer is also saved to `<transcript>_answers.md` with the question, who asked it, the model and the
  answer. Speaker renames update this file too.

## Setup

1. **Account**: a Claude subscription (Pro, Max, Team or Enterprise) or an Anthropic Console account. The
   available models depend on the plan.
2. **Install the Claude Code CLI**, for example with the native installer in PowerShell:

   ```powershell
   irm https://claude.ai/install.ps1 | iex
   ```

   At its first start Verba looks for Claude Code once: `claude.exe` / `claude.cmd` on `PATH`, then
   `%USERPROFILE%\.local\bin\claude.exe` (native installer), `%APPDATA%\npm\claude.cmd` (npm) and
   `%LOCALAPPDATA%\Microsoft\WinGet\Links\claude.exe` (WinGet), and fills in `[claude] exe`. It also takes
   your MCP servers, if it finds any, into `[claude] mcp_config` (see below). It only fills empty settings and
   reports what it found in the status bar. Installed Claude later? Settings → *Claude* → *Search for Claude*.
3. **Sign in**: run `claude` once in a terminal and log in. Verba uses this login and stores no keys itself.
4. **Keep it current**: Verba passes `-p`, `--model`, `--system-prompt`, `--tools`, `--allowedTools`,
   `--no-session-persistence` and `--strict-mcp-config`, and `--settings` / `--mcp-config` when configured
   (see below). It has been tested with Claude Code 2.1.334. Update
   older installations with `claude update`.
5. **Network**: the CLI needs access to Anthropic. Behind a proxy, set `HTTPS_PROXY` as usual.

Check the setup from a terminal:

```
echo Say hello | claude -p --model haiku
```

## How the CLI is used

- Each request is a new, non-interactive session with no saved history, no MCP servers and no tools, unless
  you configure them (*Settings file* and *MCP servers* below). Your own Claude Code settings
  (`%USERPROFILE%\.claude\settings.json`) and login are used as always.
- Claude runs in an empty folder (`%TEMP%\verba-claude`), so project instructions (`CLAUDE.md`, `.claude\`)
  from the folders around your transcripts don't reach it.
- With `[answers] web_search = true`, only the `WebSearch` tool is allowed. It must be available for your
  account; organisations can disable it.
- Time limits: 300 s per summary, 90 s per answer, 150 s per answer with web search.
- Errors such as *CLI not found*, *not signed in* or a timeout appear in the summary window or the answers
  panel, and in `logs\transcribe.log`.

## What is sent

| Feature | Data sent to Anthropic |
|---|---|
| Summary | The whole transcript |
| Answer | The question and the last `context_lines` lines of the transcript |

Nothing is sent while the Claude switch is off. Audio and screenshots are never sent.

## Settings

### `[summary]`

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Ignored at start; the switch is always off until turned on in the window |
| `model` | `"sonnet"` | `haiku`, `sonnet`, `opus`, or a full model name |
| `auto_after_call` | `false` | Summarise automatically when a call ends (*Only calls* mode) |
| `language` | `""` | Language of summaries, e.g. `"English"`; `""` = the transcript's main language |
| `instructions` | `""` | Your instructions for how the summary should look (sections, length, a table for action items, …), added to Verba's prompt; where they ask for another format, they win |
| `markdown` | `true` | Save `<transcript>_summary.md` |
| `word` | `false` | Save `<transcript>_summary.docx` (Word: headings, bullets, tables) |

### `[answers]`

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Answer questions live; needs the Claude switch on |
| `model` | `"haiku"` | `haiku` is fastest; `sonnet` and `opus` are better but slower |
| `web_search` | `false` | Allow web search (slower) |
| `sources` | `"all"` | Whose questions to answer: `"all"`, `"them"` (call side) or `"me"` (microphone) |
| `context_lines` | `15` | Recent transcript lines sent with a question |

### `[claude]`: settings file and connections

Settings → *Claude* → *Claude Code configuration*. Both apply to every summary and answer from the next one on.

| Key | Default | Description |
|---|---|---|
| `exe` | `""` | The Claude Code program. `""` = look on `PATH` and in the usual install folders; filled in at the first start and by *Search for Claude* |
| `searched` | `false` | Set once Verba has looked for Claude Code at its first start |
| `settings` | `""` | A Claude Code settings file passed with `--settings`, e.g. a project's `.claude\settings.local.json`: permissions, environment variables (model provider, proxy), hooks. Relative paths are relative to Verba's folder. |
| `mcp_config` | `""` | MCP servers (connections such as Jira, Confluence or a database) in the `.mcp.json` format, passed with `--mcp-config`. Only these servers are used, and all their tools are allowed (`mcp__<server>`), so Claude can read, and where a server offers it change, data there. The first start and *Search for Claude* take the servers of Claude Code (`%USERPROFILE%\.claude.json`), else `%USERPROFILE%\.mcp.json`, else Claude Desktop (`%APPDATA%\Claude\claude_desktop_config.json`), and save only the servers as `claude-mcp.json` in Verba's folder (it can contain the servers' tokens, like the original). |

Example `mcp.json`:

```json
{
  "mcpServers": {
    "jira": { "type": "http", "url": "https://mcp.example.com/jira" }
  }
}
```

With connections, answers can use your systems' data, take longer, and what Claude reads there goes to Anthropic
along with the request. A missing or invalid file is reported in the summary window or answers panel.
| `min_words` | `4` | Shorter questions are ignored |

Models are chosen from drop-downs in Settings. A full model name set in `config.toml` is shown there and kept.
