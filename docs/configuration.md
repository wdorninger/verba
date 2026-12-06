# Configuration

[README](../README.md) · [Getting started](getting-started.md) · [Usage](usage.md) · **Configuration** ·
[Summaries and answers](summaries.md) · [Privacy](privacy.md) · [Development](development.md)

Most settings can be changed in the Settings dialog, which has the tabs *Claude*, *Transcription*, *Audio*,
*Voices*, *Screenshots* and *Appearance*. All settings are stored in `config.toml` next to the executable. The file is
created with comments on first start, and changes made in the dialog are written back without removing them.

Some settings always start with a fixed value, regardless of the file: the Claude switch is off, the record
mode is *All audio*, and recording waits for *Start*.

## Speech recognition engines

Set with `[whisper] backend` or in Settings. The engine is chosen at start, so restart Verba after changing it.

| Engine | Description |
|---|---|
| `"gpu"` (default) | OpenVINO GenAI on the Intel GPU through its C API. About 1.3 s for 10 s of speech, including language detection. A Silero voice-activity check skips silent chunks. |
| `"cpu"` | whisper.cpp with an 8-bit quantized model (`small` becomes `small-q8_0`: about twice as fast at practically the same accuracy). Used automatically if the GPU engine cannot start. When it falls more than `catchup_seconds` behind, it switches to `base-q8_0` until it has caught up. |

The GPU engine needs the Intel graphics driver (see [Getting started](getting-started.md#requirements)). If it
cannot start, the badge in the window says *fallback* and shows the reason.

## Settings reference

### `[whisper]`

| Key | Default | Description |
|---|---|---|
| `model` | `"small"` | `tiny`, `base`, `small`, `medium`, `large-v3`; on the GPU also `large-v3-turbo`; on the CPU also quantized names such as `small-q8_0` |
| `backend` | `"gpu"` | `"gpu"` or `"cpu"` |
| `language` | `"en"` | Language code, or `""` for automatic detection. Can also be changed in the window. |
| `redetect_every` | `1` | With automatic detection: detect the language every N chunks |
| `beam_size` | `1` | `1` is fastest (greedy); `5` is slightly more accurate |
| `cpu_threads` | `0` | `0` chooses automatically |
| `catchup_seconds` | `30` | CPU only: backlog after which the faster `base` model is used temporarily |
| `vocabulary` | `""` | Comma-separated names and terms (people, products, abbreviations) that Whisper should spell this way. Also in Settings → *Transcription*. |
| `use_previous_text` | `true` | Give Whisper the end of what was just said on the same side as context, so sentences cut by a pause continue sensibly |

### `[capture]`

| Key | Default | Description |
|---|---|---|
| `mic` | `true` | Record the microphone |
| `speakers` | `true` | Record everything played through the default output device |
| `calls_only` | `false` | Ignored at start; *Only calls* is chosen per session in the window |
| `auto_stop_minutes` | `1` | Pause after this many minutes without speech; `0` = never |

Verba follows changes of the default audio devices and restarts a microphone stream that stops delivering
audio, for example after sleep.

### `[segmenter]`

Controls how audio is cut into chunks for recognition.

| Key | Default | Description |
|---|---|---|
| `silence_seconds` | `0.8` | Pause length that ends a chunk. Lower is faster but cuts more sentences. |
| `max_chunk_seconds` | `15.0` | Maximum chunk length during continuous speech |
| `min_chunk_seconds` | `4.0` | A chunk with less speech than this is only cut at a pause of 1.5 s, so short replies stay whole sentences. `0` = off |
| `min_speech_seconds` | `0.4` | Shorter sounds are ignored |
| `min_rms` | `0.005` | Minimum loudness counted as speech |
| `noise_ratio` | `3.0` | How much louder than the background noise speech must be |

### `[recording]`

| Key | Default | Description |
|---|---|---|
| `save_audio` | `false` | Also save the audio as `<transcript>.mp3` in the transcript folder (left = mic, right = speakers) |
| `bitrate_kbps` | `48` | MP3 bitrate, 16–160; 48 kbps is about 21 MB per hour |

### `[final]`

| Key | Default | Description |
|---|---|---|
| `auto` | `true` | With *Save audio*: make `<transcript>_final.txt` after each recording |
| `model` | `"large-v3-turbo"` | Whisper model for the final transcript |
| `backend` | `"gpu"` | `"gpu"` or `"cpu"` |
| `cluster_threshold` | `0.5` | Voice clustering over the whole call: larger means fewer speakers |

### `[output]`

| Key | Default | Description |
|---|---|---|
| `directory` | `"transcripts"` | Where transcript folders are created |
| `obsidian_folder` | `""` | A folder in your Obsidian vault: each transcript is also kept there as `<name>.md`, replaced by the final transcript when that is made. `""` = off |
| `echo_dedupe` | `true` | Drop microphone lines that are only the speaker output echoing into the microphone |
| `mic_leak_ratio` | `0.3` | While the call is talking, skip microphone audio quieter than this share of your usual speaking level (headset leakage and noise, which Whisper turns into invented sentences). `0` = off |

### `[speakers]`

| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | Tell voices apart |
| `sources` | `["them", "me"]` | `"them"` = call participants, `"me"` = people in the room on your microphone |
| `threshold` | `0.84` | Higher is stricter: one person may be split in two (fix by giving both the same name). Lower may merge different people, which cannot be undone. On call audio two different people typically score 0.67–0.78 and the same person 0.84–0.95, so values below 0.8 mix people up. The old default 0.75 is replaced by 0.84 once. |
| `min_seconds` | `1.5` | Shorter sentences never create a new speaker; consecutive short sentences are recognised together |
| `model` | `"wespeaker_en_voxceleb_resnet34_LM.onnx"` | Voice model from the sherpa-onnx `speaker-recongition-models` release (Settings → Performance → *Voice model*). The listed models (WeSpeaker ResNet34-LM, ResNet152-LM, CAM++-LM; NeMo TitaNet small and large; 3D-Speaker CAM++, ERes2Net, ERes2NetV2) are calibrated: their scores are mapped onto the default model's scale, so `threshold` means the same for all of them (measured with `--voices … --calibrate` on real calls). Other models use their raw scores. Changing it sets the named voices aside (`speakers.<model>.json`) until you switch back. |
| `threads` | `2` | CPU threads for voiceprints |

### `[experimental]`

Performance options to try (Settings → *Performance*). All off is the normal behaviour.

| Key | Default | Description |
|---|---|---|
| `int8_models` | `false` | GPU engine: use OpenVINO's int8 Whisper model (`OpenVINO/whisper-<model>-int8-ov`) where one exists, usually faster on Intel GPUs. First use downloads it; without one, the fp16 model is used. The engine badge's tooltip says "(int8)" when it runs. `--int8` / `--fp16` override it for `--transcribe` and `--final`. |
| `parallel_diarization` | `false` | Final transcript: tell the voices apart on the CPU while Whisper runs on the GPU, instead of afterwards. `--parallel` / `--sequential` override it for `--final`. |
| `background_voices` | `false` | Live: recognise voices on their own thread, so Whisper can start on the next piece of speech meanwhile |
| `preview_tail_seconds` | `0` | Live preview: transcribe only the last N seconds of unfinished speech (`0` = all of it) |

### `[summary]`, `[answers]` and `[claude]`

See [Summaries and answers](summaries.md#settings). `[summary]` also sets the language, your own instructions
and whether summaries are saved as Markdown and/or Word. `[claude] exe`, `settings` and `mcp_config` point
Verba's Claude calls at the Claude Code program, a settings file and MCP servers (connections); Verba fills in
the program and the servers at its first start if it finds them.

### `[screenshots]`

| Key | Default | Description |
|---|---|---|
| `monitor` | `"primary"` | `"primary"`, `"all"`, or a screen number (Settings lists them) |
| `auto` | `false` | Save a screenshot while recording whenever enough of the screen has changed |
| `change_percent` | `10` | Share of the screen, in percent, that must differ from the last screenshot |
| `check_seconds` | `2` | How often the screen is checked |
| `hide_window` | `true` | Leave the Verba windows out of screenshots (they also don't show in screen sharing) |

### `[hotkeys]`

| Key | Default | Description |
|---|---|---|
| `bookmark` | `"Ctrl+Alt+B"` | Add a ⭐ bookmark to the transcript |
| `note` | `"Ctrl+Alt+N"` | Open the window with the note field focused |
| `screenshot` | `"Ctrl+Alt+S"` | Take a screenshot |
| `pause` | `"Ctrl+Alt+P"` | Pause / resume recording |

Modifiers `Ctrl`, `Alt`, `Shift`, `Win` plus one letter, digit or `F1`–`F24`; at least one modifier. Empty turns a
hotkey off. Applied at start.

### `[ui]`

| Key | Default | Description |
|---|---|---|
| `show_window_on_start` | `true` | Open the live window on start |
| `close_to_tray` | `true` | `true`: closing the window hides it; `false`: closing quits |
| `always_on_top` | `false` | |
| `live_preview` | `false` | Grey preview text while someone is speaking (extra processing) |
| `font_size` | `11` | |
| `theme` | `"system"` | `"system"`, `"light"` or `"dark"` |

## Tuning

Settings → *Performance* holds the speed-related settings in one place, with profiles that set them together:

| Setting | Fastest | Balanced (defaults) | Best quality |
|---|---|---|---|
| Whisper model (live) | `base` | `small` | `medium` |
| Beam size | 1 | 1 | 5 |
| Previous sentence as context | off | on | on |
| Longest chunk / pause that ends a chunk | 8 s / 0.6 s | 15 s / 0.8 s | 20 s / 1.0 s |
| Recognise voices | off | on (call and mic) | on (call and mic) |
| Final transcript model | `small` | `large-v3-turbo` | `large-v3-turbo` |
| int8 models / parallel voices / background voices | on / on / off | off / off / off | off / on / on |

The profile shown is worked out from the current values; any other mix shows as *Custom*. Engine, CPU threads,
language, vocabulary and whether a final transcript is made (Settings → *Audio*) are not part of profiles. Live settings apply after a restart.

If the transcript lags behind on the GPU engine, try these in order:

1. Lower `[segmenter] max_chunk_seconds` from 15 to 8 or 10.
2. Lower `[segmenter] silence_seconds`.
3. Turn off `[ui] live_preview`.

On the CPU engine, set a fixed language and keep the default quantized model.
