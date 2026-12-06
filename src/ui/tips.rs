//! Tooltips of the Settings dialog: what each setting means and what changing it does, keyed like
//! config.toml ("section.key"). Kept apart so the dialog code stays readable.

/// The tooltip for a setting (empty if there is none).
pub(super) fn tip(key: &str) -> &'static str {
    match key {
        // Claude
        "summary.enabled" => "Lets Verba send transcript text to Claude (via the Claude Code CLI) for summaries and live answers. \
            The text leaves your PC; nothing is sent while this is off. Off at every start.",
        "answers.enabled" => "Spots questions in the conversation and asks Claude for a short answer, shown beside the transcript. \
            Each question is one Claude request with the recent lines as context.",
        "answers.web_search" => "Claude may search the web for an answer. Better for facts outside the call, \
            but an answer takes noticeably longer and uses more of your Claude quota.",
        "summary.auto_after_call" => "When a call ends (Only calls mode), the transcript is summarized automatically: \
            decisions, action items and open questions, saved next to the transcript.",
        "answers.model" => "Claude model for live answers. Haiku: fastest and cheapest, good enough for most questions. \
            Sonnet: better answers, slower. Opus: best, slowest.",
        "answers.sources" => "Whose questions get answered: everyone, only the other side of the call (speakers), \
            or only you (microphone).",
        "answers.context_lines" => "How many recent transcript lines Claude sees with each question. \
            More = better understanding of what is meant, but slower and more text sent.",
        "summary.model" => "Claude model for summaries. Sonnet is a good balance; Opus writes the best summaries \
            of long calls but takes longer; Haiku is quickest.",

        "summary.language" => "Language Claude writes summaries in. \"Same as the transcript\" uses the language most of the call was in; choose one to always get summaries in that language.",
        "summary.instructions" => "Your own instructions for how summaries should look, added to Verba's prompt: sections, length, tone, a table for action items, a TL;DR line, names of your team, … Where they ask for another format than Verba's (Summary, Decisions, Action items, Open questions), yours win.",
        "summary.markdown" => "Save each summary as <transcript>_summary.md next to the transcript (Markdown: opens in any text editor, Obsidian, VS Code).",
        "summary.word" => "Also save each summary as <transcript>_summary.docx (Word), with headings, bullets and tables, to send or edit in Word.",
        "claude.exe" => "The Claude Code program (claude.exe) Verba runs for summaries and answers. Empty = look on PATH and in the usual install folders (native installer, npm, WinGet). Search fills it in.",
        "claude.settings" => "A Claude Code settings file (JSON) used for Verba's Claude calls, e.g. a project's \
            .claude\\settings.local.json: permissions (which tools and connections may be used without asking), \
            environment variables (e.g. a model provider or proxy), hooks. Empty = only your normal Claude settings.",
        "claude.mcp_config" => "MCP servers (connections such as Jira, Confluence or a database) that Claude may use for answers \
            and summaries, in the .mcp.json format ({\"mcpServers\": {...}}). All tools of these servers are allowed, \
            so Claude can read (and, if a server offers it, change) data there; answers can take longer. \
            Empty = no connections.",

        // Transcription
        "whisper.language" => "Language spoken in the calls. A fixed language is faster and more reliable; \
            Auto-detect handles calls in changing languages (free on the GPU engine, doubles the work on the CPU).",
        "whisper.vocabulary" => "Comma-separated names and terms (people, products, abbreviations). Whisper spells them \
            like this instead of guessing similar-sounding words. Keep it short: a long list can make Whisper repeat it.",
        "capture.calls_only" => "All audio: records the microphone and speakers all the time (after Start). \
            Only calls: recording starts when an app uses the microphone and stops when it releases it; \
            each call gets its own transcript.",
        "capture.auto_stop_minutes" => "Pauses recording when nothing has been transcribed for this long, so a forgotten \
            session doesn't keep recording. Press Resume (or a new call) to continue. 0 = never.",

        // Audio
        "output.obsidian_folder" => "A folder in your Obsidian vault. Each transcript is also kept there as a note \
            (<transcript name>.md), updated every few seconds while recording. When the final transcript is made, \
            it replaces the note. Empty = off.",
        "recording.save_audio" => "Also saves the call as MP3 next to the transcript (left = microphone, right = speakers, \
            about 21 MB per hour). Needed for the final transcript and to hear a line by clicking its time. \
            The recording contains real people's voices: keep it private.",
        "final.auto" => "After each recording (with Save audio on), the whole call is transcribed again with a bigger model \
            and the voices are decided over the whole call: <transcript>_final.txt. Queued: one at a time in the background, \
            oldest first; a call being recorded goes first (the final transcript pauses until it is over). Takes about \
            as long as the call on this GPU.",
        "retx.file" => "A saved recording (MP3 or WAV) to transcribe again, e.g. to compare models on the same audio.",
        "retx.model" => "Whisper model for this one transcription. Bigger models (medium, large-v3-turbo) are more accurate \
            but slower; the result shows how long it took.",
        "retx.backend" => "Intel GPU (OpenVINO): fast. CPU (whisper.cpp): slower, used when the GPU engine can't run.",
        "retx.language" => "Language of the recording, or Auto-detect.",

        // Voices
        "speakers.threshold" => "How alike a sentence must sound to a known voice to get its name. \
            Higher: different people are mixed up less, but one person is split into several voices more often \
            (fix by giving both the same name). Lower: fewer splits, but new people may get a known name. \
            On call audio different people typically score 0.67–0.78, the same person 0.84–0.95. The same scale             applies to every voice model (each is calibrated to it). Applies at once.",
        "speakers.model" => "The model that turns speech into voiceprints. All are calibrated to the same match             threshold. Measured on 12 real calls, TitaNet and 3D-Speaker models told people apart better than the             WeSpeaker ones. Changing it sets named voices aside (they come back with that model): name people             again. Applies after a restart; the first use downloads the model (25–100 MB).",

        // Screenshots
        "screenshots.monitor" => "Which screen a screenshot captures: the primary one, all screens as one image, \
            or a specific screen.",
        "screenshots.hide_window" => "Leaves the Verba windows out of screenshots, so they show what is behind them. \
            This also hides Verba from screen sharing in Teams or Zoom.",
        "screenshots.auto" => "While recording, takes a screenshot whenever enough of the screen has changed \
            (e.g. a new slide). Saved in the transcript folder and linked in the transcript.",
        "screenshots.change_percent" => "How much of the screen must differ from the last screenshot before an automatic one \
            is taken. Lower = more screenshots (also for small changes); higher = only for big changes like a new slide.",

        // Performance
        "profile" => "Sets the speed-related settings below together. Fastest: lowest delay and load, less accurate, \
            no voice names. Balanced: the defaults. Best quality: better text, more delay and GPU load. \
            Shows Custom when the values match no profile.",
        "whisper.model" => "Speech recognition model for the live transcript. tiny/base: fastest, more mistakes. \
            small: the default balance. medium/large: more accurate, but more delay and GPU load. Applies after a restart.",
        "whisper.backend" => "Intel GPU (OpenVINO): fast, the default. CPU (whisper.cpp): slower, \
            used automatically if the GPU engine can't start. Applies after a restart.",
        "whisper.beam_size" => "How many alternatives Whisper weighs per word. 1 = fastest (greedy). \
            5 = slightly more accurate, about twice the work.",
        "whisper.cpu_threads" => "Processor threads for the CPU engine (not used on the GPU). 0 = automatic. \
            More threads are faster but leave less for other apps.",
        "segmenter.max_chunk_seconds" => "Continuous speech is cut into pieces of at most this length for recognition. \
            Shorter: text appears sooner, but more sentences are cut in the middle. Longer: better sentences, more delay.",
        "segmenter.silence_seconds" => "A pause this long ends a piece of speech. Shorter: text appears sooner, \
            but sentences with a short pause get split. Longer: whole sentences, more delay.",
        "whisper.use_previous_text" => "Gives Whisper the end of what was just said on the same side, so a sentence cut by \
            a pause continues sensibly and names are spelled consistently. Rarely, Whisper then repeats phrases.",
        "ui.live_preview" => "Shows grey preview text while someone is still speaking. Costs extra recognition work, \
            which can add delay on slower machines.",
        "experimental.preview_tail_seconds" => "Live preview only: transcribe just the last this many seconds of the unfinished \
            sentence. Cheaper previews during long speech. 0 = the whole sentence.",
        "speakers.enabled" => "Tells voices apart and labels lines with names (Speaker 1, or names you give). \
            Off: lines are only Me / Them, and the voice model isn't loaded (less CPU). Applies after a restart.",
        "speakers.sources" => "Also tells apart people in the room on your microphone, not only call participants. \
            Off: your microphone is always labelled Me.",
        "speakers.threads" => "Processor threads for voiceprints. More = voices are recognised a little faster, \
            at the cost of CPU for other apps.",
        "final.model" => "Whisper model for the final transcript after a recording. large-v3-turbo: most accurate \
            (first use downloads about 1.6 GB), roughly as long as the call. small: much faster, less accurate.",
        "experimental.int8_models" => "Uses OpenVINO's 8-bit Whisper models on the GPU where one exists: usually faster \
            at practically the same accuracy. First use downloads them; otherwise the normal model is used.",
        "experimental.parallel_diarization" => "Final transcript: tells the voices apart on the CPU while Whisper runs on the GPU, \
            instead of afterwards. About 10 % faster in a test, same result.",
        "experimental.background_voices" => "Live: recognises voices on their own thread, so the next piece of speech \
            doesn't wait for it. Saves roughly 0.5–1 s per piece; lines still appear in order.",

        // Appearance
        "ui.theme" => "Light or dark window, or follow the Windows setting.",
        _ => "",
    }
}

/// The tooltip for a hotkey field.
pub(super) fn hotkey_tip(action: &str) -> String {
    format!(
        "Global hotkey for \"{action}\": works in any app, e.g. while the call app has the focus. \
         Modifiers Ctrl, Alt, Shift, Win plus a letter, digit or F1–F24, e.g. Ctrl+Alt+B. Empty = off. \
         A combination another app already uses is skipped. Applies after a restart."
    )
}
