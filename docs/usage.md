# Usage

[README](../README.md) · [Getting started](getting-started.md) · **Usage** · [Configuration](configuration.md) ·
[Summaries and answers](summaries.md) · [Privacy](privacy.md) · [Development](development.md)

## Tray icon

| Colour | State |
|---|---|
| Orange | Loading models |
| Green | Recording |
| Blue | Waiting for a call (*Only calls* mode) |
| Grey | Paused |
| Red | Error; see the tooltip or `logs\transcribe.log` |

Double-click the icon to open the live window. The tray menu has *Show live window*, *Pause*,
*Only during calls*, *Take screenshot*, *New transcript*, *Open transcript*, *Open transcripts folder*,
*Restart audio devices* and *Quit*. The tooltip shows the active speech recognition engine.

## Live window

Closing the window hides it to the tray, and a notification says that Verba is still running. Quit from the
tray menu, or set `[ui] close_to_tray = false` to quit when the window is closed.

**Top row**: status, the engine badge, *Start/Pause/Resume*, Settings and a menu with *Always on top*,
*Open transcript*, *Open folder*, *Copy* and *Clear*.

Verba does **not record at start**: the status says *Ready* until you press **Start**, so you can name the
session first. The tray menu has the same *Start* item.

The engine badge is green for **GPU · OpenVINO** and orange for **CPU · whisper.cpp**. If the GPU engine could
not start, the badge says *fallback*; hover over it to see why.

**Second row**: language, record mode, **session name**, search (Enter jumps to the next match), screenshot,
and text size (A− / A+ or Ctrl + mouse wheel).

The **session name** is added to the end of the transcript folder name, e.g. `2026-11-13_09-17-48_HSBC`. Press
Enter (or click elsewhere) to apply it. A name entered before anything was written is used for the next
transcript (also for a call in *Only calls* mode). If the folder already exists, it and its files are renamed,
also while recording. A new transcript starts without a name.

**Bottom row**: the **Claude** switch, *Answer questions*, *Summarize*, *New transcript*, *Copy all* and *Clear*.
*New transcript* starts a new file and folder and clears both the window and the context used for answers.
Recording stops and the button shows *Start* again, so you can name the new session before it begins.

Light and dark mode follow Windows unless `[ui] theme` is set.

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
- It waits while a live call is talking, so the live transcript isn't slowed down. Progress is shown in the
  status line, and a note appears when it is ready (⋯ menu → *Open final transcript*).

Make one on demand from the ⋯ menu (*Make final transcript*, for the current recording) or in Settings →
*Audio* (*Final transcript* for a chosen MP3). Switch the automatic run off with *Final transcript after each
recording* (`[final] auto`). On the command line: `verba.exe --final file.mp3`.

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

Voices are told apart automatically and labelled *Speaker 1*, *Speaker 2* and so on.

- **Rename**: click a name, type the new one and press Enter or click *All lines* (Esc cancels). Every earlier
  line in the window, in the transcript file and in the answers context changes, and every later line of that
  voice uses the new name, including in later sessions.
- **One line only**: click a name, type a name and click *This line*. Only that paragraph gets the name (in the
  window, the transcript file and the answers context); the voice it was taken for keeps its name. Typing a
  known name gives the line to that speaker, and that voice learns from the line, so it is recognised better
  from then on. Lines without voice recognition (*Me*, *Them*)
  offer only this.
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
- **Hear a moment**: with *Save audio* on, click a line's time to hear it from the recording (from just before
  to just after the line); click again to stop. The speaker capture ignores the playback, so it isn't
  transcribed again. The last few seconds of a running recording may not be playable yet.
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
folder as `screenshot_HH-MM-SS.png`, noted in the transcript and shown in the window as a thumbnail; a click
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
