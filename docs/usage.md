# Usage

[README](../README.md) · [Getting started](getting-started.md) · **Usage** · [Configuration](configuration.md) ·
[Summaries and answers](summaries.md) · [Privacy](privacy.md) · [Development](development.md)

## Tray icon

| Colour | State |
|---|---|
| Orange | Loading models |
| Green | Recording |
| Yellow | Making a final transcript in the background (while not recording) |
| Blue | Waiting for a call (*Only calls* mode) |
| Grey | Paused |
| Red | Error; see the tooltip or `logs\transcribe.log` |

Double-click the icon to open the live window. The tray menu has *Show live window*, *Pause*,
*Only during calls*, *Take screenshot*, *New transcript*, *Open transcript*, *Open transcripts folder*,
*Restart audio devices* and *Quit*. The tooltip shows the active speech recognition engine and the final
transcript being made, if any.

## Live window

Closing the window hides it to the tray, and a notification says that Verba is still running. Quit from the
tray menu, or set `[ui] close_to_tray = false` to quit when the window is closed.

**Top row**: status, the engine badge, the recorder buttons, Settings and a menu with *Always on top*,
*Load transcript…*,
*Open transcript*, *Open folder*, *Copy* and *Clear*.

Verba does **not record at start**: the status says *Ready* until you press **● Record**, so you can name the
session first. The recorder buttons work like a cassette recorder: the red **●** records, **⏸** pauses and **▶**
resumes (the same transcript continues), and **⏹ Stop** ends the transcript and clears the window, so the next ●
starts a new transcript in a new folder. Speech from before Stop that is still being transcribed goes to the
finished transcript, not the new one. The tray menu has the same *Start / Pause / Resume* item.

**Status bar** (the thin line at the bottom): the latest message (call started, final transcript ready, …;
hover it for the earlier ones) and, on the right, the final transcript being made and how many are queued.
Messages no longer take space in the transcript.

**Listening from a paragraph**: with *Save audio* on, hovering a paragraph shows **▶** next to its time; click it
(or the time) to play the recording from that paragraph on. It keeps playing until you stop it: **⏹** on the
paragraph, or *⏹ Stop* in the status bar. Clicking another paragraph's ▶ jumps there. Quiet recordings are
played louder. Final transcripts play their call's recording too.

The engine badge is green for **GPU · OpenVINO** and orange for **CPU · whisper.cpp**. If the GPU engine could
not start, the badge says *fallback*; hover over it to see why.

**Second row**: language, record mode, **session name**, search (Enter jumps to the next match), screenshot,
and text size (A− / A+ or Ctrl + mouse wheel).

The **session name** is optional and added to the end of the transcript folder name, e.g.
`2026-11-13_09-17-48_HSBC`; without one the folder is just `2026-11-13_09-17-48`. The time is when the transcript
started: when you press *Start*, a call begins or a new transcript starts. Press
Enter (or click elsewhere) to apply it. A name entered before anything was written is used for the next
transcript (also for a call in *Only calls* mode). If the folder already exists, it and its files are renamed,
also while recording. A new transcript starts without a name.

**Bottom row**: the **Claude** switch, *Answer questions*, *Summarize*, *New transcript*, *Copy all* and *Clear*.
*New transcript* starts a new file and folder and clears both the window and the context used for answers.
Recording stops and the button shows *Start* again, so you can name the new session before it begins.

Light and dark mode follow Windows unless `[ui] theme` is set.

## Loading a transcript

⋯ menu → *Load transcript…* (when not recording) shows a saved transcript in the window as it looked
during the call: the paragraphs in order with the speakers' names and colours, notes and bookmarks, screenshots
as thumbnails (click to open) and Claude's answers in the side panel. You can correct it like the live
transcript (edit a paragraph's text, rename a speaker for one paragraph or all lines, redact, tag); changes are
saved to that file, and voices are not changed. With a saved recording, clicking a line's time plays from there. Pressing ● (or a call starting) returns to a new, empty transcript.

## Saving the audio and transcribing it again

Settings → *Audio* → **Save audio as MP3 in the transcript folder** (off by default) also writes
`<transcript>.mp3` next to the transcript: 16 kHz stereo, left channel = your microphone, right channel = the
speakers (mono when only one is recorded), about 21 MB per hour at the default 48 kbps
(`[recording] bitrate_kbps`). Pauses are not recorded.

**Transcribe a recording again** (same tab) runs a saved MP3 or WAV through a Whisper model and engine of your
choice, to compare the quality with the live transcript. It runs in the background (progress in the status
line). The result is saved next to the recording as `<recording>_<model>-<gpu|cpu>.txt` and opened. Each channel
is transcribed separately (`[Me]` / `[Them]`), long silences are skipped, and the header shows how long it took.
There is no voice recognition here. The same is available on the command line:
`verba.exe --transcribe file.mp3 --model medium --backend gpu`.

## Final transcript

With *Save audio* on, Verba makes a **final transcript** after each recording (new transcript, call ended):
`<transcript>_final.txt` next to the live one, which stays as it was.

- The text comes from a bigger Whisper model (`[final] model`, default `large-v3-turbo` on the GPU; the first use
  downloads it, about 1.6 GB), with your vocabulary.
- Voices are decided over the whole call at once (speaker diarization), which is much more stable than live
  sentence by sentence. Named voices keep their names. Other voices take the name most of their live lines had
  ("Speaker 3"), else *Voice A*, *B*, ….
- Times are the same clock times as in the live transcript.
- Final transcripts are **queued** and made one after the other in the background, oldest first, so a long
  one never holds up the next call. While a call is being recorded (or someone spoke in the last two minutes),
  the final transcript pauses, transcription and voice clustering alike, and continues when the call is over;
  that call's own final transcript joins the end of the queue. Progress and the queue are shown in the status
  bar, the tray icon is yellow while one is made, and a message says when it is ready (⋯ menu → *Open final
  transcript*). The queue is not kept when Verba quits.

Make one on demand from the ⋯ menu (*Make final transcript*, for the current recording) or in Settings →
*Audio* (*Final transcript* for a chosen MP3). Switch the automatic run off with *Final transcript after each
recording* (`[final] auto`). On the command line: `verba.exe --final file.mp3`.

## Tags

Point at a paragraph and click its **tag** button (next to the time) to tag it: type a new tag and press Enter,
or click one of the tags used before (most used first; typing filters them). Clicking a tag that the paragraph
already has removes it; *Done* or Esc closes the picker. Tags show as chips next to the time. This works in the
live transcript and in a loaded one.

- **Find**: the **tag** button in the toolbar opens the tag browser: every tag with how many paragraphs have it;
  choose one to list those paragraphs in all transcripts (newest first), and click one to show it (the
  transcript is loaded; while recording, its file is opened instead). Clicking a chip does the same
  for that tag. In the search box, `#tag` jumps between the paragraphs of the window that have that tag.
- **Files**: `<transcript>.tags` next to the transcript (`HH:MM:SS<TAB>tag` per line, the paragraph's time);
  the tags used so far are remembered in `tags.json` in the app folder.
- **Obsidian**: tags are added to their lines in the vault note as Obsidian tags (`#action-item`: spaces become
  `-`), so Obsidian's tag pane and search find them too, also in the final transcript.

## Obsidian

Settings → *Audio* → **Obsidian folder**: a folder inside your Obsidian vault (e.g. `…\Vault\Meetings`). Each
transcript is also kept there as a note, `<transcript name>.md`, updated every few seconds while recording (and
renamed with the session). When the final transcript is made, it replaces the note, and the live copy no
longer touches it. Tags of paragraphs are added as Obsidian tags. Nothing is written when the setting is empty or the folder doesn't exist
(`[output] obsidian_folder`).

## Language

English is the default. Choose another language (German, French, Spanish, Italian and others) or automatic
detection in the window. Automatic detection is free on the GPU engine but doubles the cost on the CPU engine,
so set a language when running on the CPU.

## Record modes

- **All audio** (selected at every start): records the microphone and the speaker output continuously.
- **Only calls**: recording starts when an application starts using the microphone and stops 10 seconds after
  it releases it. Each call gets its own transcript. The choice applies to the current session.

### Pause after silence

Recording pauses by itself when nothing has been transcribed for one minute. The window notes it and the tray
icon turns grey. Press *Resume* to continue; a new call resumes recording automatically. Change the time under
Settings → *Stop recording after silence* (`[capture] auto_stop_minutes`, `0` disables it).

## Speakers

Voices are told apart automatically and labelled *Speaker 1*, *Speaker 2* and so on, counted per call. Only
**named** voices are kept for later calls; the unnamed *Speaker N* voices are forgotten when a call starts, on
⏹ Stop and on *New transcript*.

- **Name this paragraph** (the default): click a name, type a name and press Enter (or click *This paragraph*;
  Esc cancels). Only that paragraph gets the name (in the window, the transcript file and the answers context);
  the other lines keep theirs. A new name becomes a named voice made from that paragraph's voiceprint, so the
  person is recognised by the name from then on, in this call and later ones. A known name gives the paragraph
  to that speaker, and that voice learns from it. Lines without voice recognition (*Me*, *Them*) offer only this.
- **All lines**: type the name and click *All lines* to rename the voice everywhere: every earlier line in the
  window, the transcript file and the answers context changes, and every later line of that voice uses the new
  name, including in later sessions.
- **Merge**: give two voices the same name. This is the fix when one person has been split into two speakers.
- **Forget**: Settings → *Voices* lists the known voices. *Forget* (click twice) deletes one voiceprint and
  name; *Forget all voices* deletes all of them. Lines that were already written keep their names.

Named voices are stored in `speakers.json`. The file contains voiceprints of real people; keep it private.

Recognition strictness is set with `[speakers] threshold`; see [Configuration](configuration.md#speakers).
Voices heard on the microphone and through the speakers are kept apart, so a call participant is never
labelled with the name of someone in the room (or yours). When a sentence sounds about equally like two
voices, or is too short to tell, it takes the voice of the sentences around it instead of a guess; the person
who was just talking keeps the turn when it is a close call. Only clear, long sentences change how a voice is
remembered, so a named voice doesn't drift towards someone else. Two "Speaker N" that turn out to be the same
person are merged automatically (earlier lines in the window and the file are relabelled).

## Editing the transcript

- **Edit**: click a paragraph to change its text in place. Enter saves, Esc cancels, clicking elsewhere saves.
  The transcript file and Claude's context follow.
- **Vocabulary from corrections**: when an edit brings in a name or term (a capitalised word in mid-sentence,
  or one with a digit or inner capital, such as *SAP*, *Q3*, *iPhone*), a bar offers to add it to the
  vocabulary, so Whisper spells it right from the next sentence on. *Not now* doesn't ask again this session.
- **Listen**: with *Save audio* on, click a line's time (or ▶) to play the recording from just before that line
  on, until you stop it (click again, or *⏹ Stop* in the status bar). The speaker capture ignores the playback,
  so it isn't transcribed again. Playback ends where a running recording has got to.
- **Remove (redact)**: right-click a paragraph → *Remove (redact)* → confirm. For 10 seconds the paragraph shows
  as *Paragraph removed · Undo*; then (or as soon as you ask Claude, summarize, start a new transcript or quit)
  it is removed from the window, the transcript file and Claude's context, together with Claude's questions and
  answers about it. The final transcript made from the recording silences that stretch of audio, so the text
  doesn't come back there. The MP3 recording itself is not changed. The log file contains only time, speaker
  and word count of each line (the text only at debug level).
- **Notes**: type in the field above the bottom bar and press Enter. The note is added as `[HH:MM:SS] [Note] …`
  to the transcript, so summaries and answers see it, and to the final transcript. Notes can be edited and
  removed like any paragraph.
- **Bookmarks**: ⭐ in the toolbar, *Add bookmark* in the tray menu, Ctrl+Enter in the note field (the note
  becomes "⭐ …"), or the hotkey. Summaries give bookmarked moments weight.

## Hotkeys

These work in any app, for example while the call app has the focus (Settings → *Appearance*, or
`[hotkeys]`; changes apply after a restart):

| Default | Action |
|---|---|
| Ctrl+Alt+B | Bookmark this moment (⭐) |
| Ctrl+Alt+N | Open the window with the note field focused; after Enter (or Esc) the window is minimised again, so you are back in the call app |
| Ctrl+Alt+S | Take a screenshot |
| Ctrl+Alt+P | Pause / resume |

A hotkey another app already uses is reported in the window and skipped.

## Screenshots

- **On demand**: the camera button in the window, or *Take screenshot* in the tray menu.
- **Automatic**: under Settings → *Screenshots*, turn on automatic screenshots. While recording, the screen is
  checked every `check_seconds` and saved when at least `change_percent` % of it has changed since the last
  screenshot.

Choose the screen (primary, all, or a specific one) in the same tab. Screenshots are saved in the transcript's
folder as `YYYY-MM-DD_HH-MM-SS_screenshot.png` (when it was taken), noted in the transcript and shown in the window as a thumbnail; a click
opens the full image. The Verba window is left out of screenshots: they show what is behind it
(`[screenshots] hide_window`). This uses Windows' capture exclusion, so screen sharing in Teams or Zoom doesn't
show the Verba window either.

## Accuracy

- **Vocabulary**: list names and terms that come up in your calls (Settings → *Transcription* →
  *Vocabulary*, comma-separated). Whisper then spells them that way instead of guessing similar-sounding
  words.
- **Context**: the end of what was just said on the same side is passed to Whisper with each new piece of
  speech (`[whisper] use_previous_text`), which helps with sentences cut by a pause.
- **Model**: larger models (`medium`, `large-v3-turbo`) are more accurate but slower. Try them on a saved
  recording first (Settings → *Audio* → *Transcribe a recording again*); the result shows how fast it ran.
- **Speed vs. quality**: Settings → *Performance* has profiles (*Fastest*, *Balanced*, *Best quality*) and
  the individual settings behind them, including switching voice recognition off and experimental speed-ups
  ([details](configuration.md#tuning)). Live settings apply after a restart.

## Filtering

Whisper tends to produce stock phrases on silence, such as `[INAUDIBLE]` or "Thank you for watching". These
are removed, and repetition loops ("no, no, no, …" many times over) are cut to one occurrence. An "And so on."
or "Etc." on its own, which Whisper adds over the silence at the end of a piece of speech, is removed too. Lines where the
microphone only picked up the speaker output are dropped as well (`[output] echo_dedupe`). Quiet microphone
audio while the call is talking is skipped (`[output] mic_leak_ratio`).

## Summaries and live answers

The **Claude** switch enables summaries and answers for the current session. It is off at every start. See
[Summaries and answers](summaries.md).
