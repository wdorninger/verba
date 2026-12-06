//! The Settings dialog: one function per tab, all built from the `Form` helpers. Values are edited in a copy
//! keyed like config.toml ("section.key") and only written on Save.

use super::*;
use super::tips::{hotkey_tip, tip};

const SETTINGS_TABS: [&str; 7] = ["Claude", "Transcription", "Audio", "Voices", "Screenshots", "Performance", "Appearance"];
const LABEL_W: f32 = 170.0;
/// Height of the settings tabs' content: the same for all, so Save / Cancel don't move between tabs.
const SETTINGS_TAB_HEIGHT: f32 = 340.0;
const ENGINES: &[(&str, &str)] = &[("gpu", "Intel GPU (OpenVINO)"), ("cpu", "CPU (whisper.cpp)")];

/// Voice models (sherpa-onnx release files), all calibrated to the same threshold scale (`speakers::calibration`).
const VOICE_MODELS: &[(&str, &str)] = &[
    ("wespeaker_en_voxceleb_resnet34_LM.onnx", "WeSpeaker ResNet34-LM (default)"),
    ("nemo_en_titanet_small.onnx", "NeMo TitaNet small"),
    ("nemo_en_titanet_large.onnx", "NeMo TitaNet large"),
    ("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", "3D-Speaker CAM++ (zh/en, advanced)"),
    ("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", "3D-Speaker CAM++ (en)"),
    ("3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx", "3D-Speaker ERes2Net (en)"),
    ("3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx", "3D-Speaker ERes2NetV2 (zh)"),
    ("wespeaker_en_voxceleb_CAM++_LM.onnx", "WeSpeaker CAM++-LM"),
    ("wespeaker_en_voxceleb_resnet152_LM.onnx", "WeSpeaker ResNet152-LM"),
];

type Values = BTreeMap<String, Value>;

/// Settings dialog values, keyed like config.toml ("section.key").
pub(super) struct SettingsDialog {
    values: Values,
    original: Values,
    /// "Forget all voices" was clicked once; the second click confirms.
    confirm_forget: bool,
    /// A voice's "Forget" was clicked once (its id); the second click confirms.
    confirm_voice: Option<String>,
    tab: usize,
    /// Audio tab: a recording to transcribe again, and with what.
    retx_file: Option<PathBuf>,
    retx_model: String,
    retx_backend: String,
    retx_language: String,
    /// Screen choices, listed once when the dialog opens (listing them is slow).
    screens: Vec<(String, String)>,
    /// Claude tab: the Claude Code program found (checked when the dialog opens and on Search), and what the
    /// last Search found.
    claude_exe: Option<PathBuf>,
    claude_search: Option<String>,
}

impl SettingsDialog {
    pub(super) fn new(values: Values) -> SettingsDialog {
        let get = |k: &str| values.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let claude_exe = crate::claude::find_claude(Some(std::path::Path::new(&get("claude.exe"))));
        SettingsDialog {
            retx_file: None,
            retx_model: get("whisper.model"),
            retx_backend: get("whisper.backend"),
            retx_language: get("whisper.language"),
            original: values.clone(),
            values,
            confirm_forget: false,
            confirm_voice: None,
            tab: 0,
            screens: crate::screenshots::monitor_choices(),
            claude_exe,
            claude_search: None,
        }
    }
}

/// What the buttons inside the tabs asked for, carried out after the dialog is drawn.
#[derive(Default)]
struct Actions {
    retranscribe: Option<crate::retranscribe::Job>,
    make_final: Option<PathBuf>,
    forget_all: bool,
    forget_one: Option<String>,
}

/// State the tabs show but don't own.
struct Status {
    voices: Option<Vec<(String, String, bool)>>,
    retranscribing: bool,
    final_jobs: usize,
    transcripts: PathBuf,
}

/// The rows every tab is made of, in one style.
struct Form<'a> {
    p: &'a Palette,
}

fn number_of(v: &Values, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_float().or(x.as_integer().map(|i| i as f64)))
}

fn options(list: &[&'static str]) -> Vec<(&'static str, &'static str)> {
    list.iter().map(|m| (*m, *m)).collect()
}

fn languages() -> Vec<(&'static str, &'static str)> {
    LANGUAGES.iter().map(|(n, c)| (*c, *n)).collect()
}

impl Form<'_> {
    /// A row label; hovering it shows `tip` (what the setting means and does).
    fn label(&self, ui: &mut egui::Ui, t: &str, tip: &str) {
        let r = ui.add_sized([LABEL_W, 22.0], Label::new(t).truncate());
        if !tip.is_empty() {
            r.on_hover_text(tip);
        }
    }

    fn hint(&self, ui: &mut egui::Ui, t: &str) {
        ui.label(RichText::new(t).size(11.0).color(self.p.muted));
    }

    fn heading(&self, ui: &mut egui::Ui, t: &str) {
        ui.add_space(6.0);
        ui.label(RichText::new(t).strong());
    }

    fn toggle(&self, ui: &mut egui::Ui, v: &mut Values, key: &str, text: &str) {
        let mut on = v.get(key).and_then(Value::as_bool).unwrap_or(false);
        if switch(ui, &mut on, text, self.p).on_hover_text(tip(key)).changed() {
            v.insert(key.into(), Value::Boolean(on));
        }
    }

    /// A dropdown. A value that isn't in the list (set by hand in config.toml) is shown as an extra entry, so
    /// it stays selectable and is kept on Save.
    fn choice(&self, ui: &mut egui::Ui, v: &mut Values, key: &str, text: &str, options: &[(&str, &str)]) {
        let mut current = v.get(key).and_then(Value::as_str).unwrap_or("").to_string();
        self.combo(ui, key, text, tip(key), &mut current, options, true);
        v.insert(key.into(), Value::String(current));
    }

    #[allow(clippy::too_many_arguments)]
    fn combo(&self, ui: &mut egui::Ui, id: &str, text: &str, tip: &str, value: &mut String, options: &[(&str, &str)], keep_custom: bool) {
        ui.horizontal(|ui| {
            self.label(ui, text, tip);
            let custom = (keep_custom && !options.iter().any(|(val, _)| *val == value.as_str())).then(|| value.clone());
            let shown = options.iter().find(|(val, _)| *val == value.as_str()).map_or(value.clone(), |(_, l)| l.to_string());
            let r = egui::ComboBox::from_id_salt(id).selected_text(shown).width(180.0).show_ui(ui, |ui| {
                if let Some(c) = &custom {
                    ui.selectable_value(value, c.clone(), c);
                }
                for (val, l) in options {
                    ui.selectable_value(value, val.to_string(), *l);
                }
            });
            if !tip.is_empty() {
                r.response.on_hover_text(tip);
            }
        });
    }

    /// A file path with a "…" button to pick it (JSON files); empty = none.
    fn json_file(&self, ui: &mut egui::Ui, v: &mut Values, key: &str, text: &str) {
        self.file(ui, v, key, text, "JSON", &["json"]);
    }

    /// A file path with a "…" button to choose the file.
    fn file(&self, ui: &mut egui::Ui, v: &mut Values, key: &str, text: &str, kind: &str, extensions: &[&str]) {
        let tip = tip(key);
        ui.horizontal(|ui| {
            self.label(ui, text, tip);
            let mut path = v.get(key).and_then(Value::as_str).unwrap_or("").to_string();
            let r = ui.add(egui::TextEdit::singleline(&mut path).hint_text("none").desired_width(150.0)).on_hover_text(tip);
            let mut changed = r.changed();
            if ui.button("…").on_hover_text("Choose the file").clicked() {
                let start = std::path::Path::new(&path).parent().filter(|d| d.is_dir()).map(PathBuf::from).unwrap_or_else(|| crate::config::root().to_path_buf());
                if let Some(f) = rfd::FileDialog::new().add_filter(kind, extensions).set_directory(start).pick_file() {
                    path = f.to_string_lossy().into_owned();
                    changed = true;
                }
            }
            if changed {
                v.insert(key.into(), Value::String(path.trim().to_string()));
            }
        });
    }

    /// A number (written as an integer with `decimals` 0, else as a float; config.toml may hold either).
    fn number(&self, ui: &mut egui::Ui, v: &mut Values, key: &str, text: &str, range: std::ops::RangeInclusive<f64>, decimals: usize, suffix: &str) {
        let tip = tip(key);
        ui.horizontal(|ui| {
            self.label(ui, text, tip);
            let mut n = number_of(v, key).unwrap_or(*range.start());
            let speed = if decimals == 0 { 0.1 } else { 0.02 };
            let r = ui.add(egui::DragValue::new(&mut n).range(range).speed(speed).fixed_decimals(decimals).suffix(suffix));
            if r.on_hover_text(tip).changed() {
                let scale = 10f64.powi(decimals as i32);
                let value = if decimals == 0 { Value::Integer(n.round() as i64) } else { Value::Float((n * scale).round() / scale) };
                v.insert(key.into(), value);
            }
        });
    }
}

const SUMMARY_LANGUAGES: &[(&str, &str)] = &[
    ("", "Same as the transcript"),
    ("English", "English"),
    ("German", "German"),
    ("French", "French"),
    ("Spanish", "Spanish"),
    ("Italian", "Italian"),
    ("Dutch", "Dutch"),
    ("Portuguese", "Portuguese"),
];

fn claude_tab(ui: &mut egui::Ui, f: &Form, d: &mut SettingsDialog) {
    let models = options(MODELS);
    let v = &mut d.values;
    f.toggle(ui, v, "summary.enabled", "Allow Claude usage (summaries and answers)");
    f.toggle(ui, v, "answers.enabled", "Answer questions automatically");
    f.toggle(ui, v, "answers.web_search", "Allow web search for answers (slower)");
    f.toggle(ui, v, "summary.auto_after_call", "Summarize automatically after each call");
    ui.add_space(4.0);
    f.choice(ui, v, "answers.model", "Answer model", &models);
    f.choice(ui, v, "answers.sources", "Answer questions from", &[("all", "Everyone"), ("them", "Only others (speakers)"), ("me", "Only me (mic)")]);
    f.number(ui, v, "answers.context_lines", "Context lines per question", 5.0..=50.0, 0, "");

    f.heading(ui, "Summaries");
    f.choice(ui, v, "summary.model", "Summary model", &models);
    f.choice(ui, v, "summary.language", "Language", SUMMARY_LANGUAGES);
    f.label(ui, "How the summary should look", tip("summary.instructions"));
    let mut text = v.get("summary.instructions").and_then(Value::as_str).unwrap_or("").to_string();
    let r = ui.add(
        egui::TextEdit::multiline(&mut text)
            .hint_text("e.g. Start with a one-line TL;DR. List action items as a table with owner and date. Keep it under 200 words.")
            .desired_rows(3)
            .desired_width(f32::INFINITY),
    );
    if r.on_hover_text(tip("summary.instructions")).changed() {
        v.insert("summary.instructions".into(), Value::String(text));
    }
    f.toggle(ui, v, "summary.markdown", "Save as Markdown (.md)");
    f.toggle(ui, v, "summary.word", "Save as Word document (.docx)");
    f.hint(ui, "Saved next to the transcript as <transcript>_summary.md / .docx.");

    f.heading(ui, "Claude Code");
    match &d.claude_exe {
        Some(p) => f.hint(ui, &format!("Found: {}", p.display())),
        None => {
            ui.label(RichText::new("Claude Code not found: install it, then Search.").size(11.0).color(f.p.error));
        }
    }
    f.file(ui, v, "claude.exe", "Program", "Program", &["exe", "cmd", "bat"]);
    f.json_file(ui, v, "claude.settings", "Settings file");
    f.json_file(ui, v, "claude.mcp_config", "MCP servers");
    ui.horizontal(|ui| {
        let search = ui
            .button("Search for Claude")
            .on_hover_text("Look for Claude Code and its MCP servers in the usual places and fill in the fields that are still empty");
        if search.clicked() {
            let found = crate::claude::search(&crate::claude::Places::from_env());
            let get = |v: &Values, k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
            let fill = crate::claude::fill_empty(&found, &get(v, "claude.exe"), &get(v, "claude.mcp_config"), crate::config::root());
            let filled = fill.len();
            for (key, value) in fill {
                v.insert(format!("claude.{key}"), Value::String(value));
            }
            let mut line = crate::claude::describe(&found);
            if let Some(us) = &found.user_settings {
                line.push_str(&format!(". Your settings ({}) are used automatically", us.display()));
            }
            if filled == 0 && (found.exe.is_some() || found.servers.is_some()) {
                line.push_str(". Fields already set were kept (empty them to take what was found)");
            }
            d.claude_exe = crate::claude::find_claude(Some(std::path::Path::new(&get(v, "claude.exe"))));
            d.claude_search = Some(line);
        }
    });
    if let Some(line) = &d.claude_search {
        f.hint(ui, line);
    }
    f.hint(ui, "Used by every summary and answer from the next one on. Without MCP servers Claude has no connections.");
}

fn transcription_tab(ui: &mut egui::Ui, f: &Form, v: &mut Values) {
    f.choice(ui, v, "whisper.language", "Language", &languages());
    ui.horizontal(|ui| {
        f.label(ui, "Vocabulary", tip("whisper.vocabulary"));
        let mut text = v.get("whisper.vocabulary").and_then(Value::as_str).unwrap_or("").to_string();
        let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("names, terms, …").desired_width(180.0));
        if r.on_hover_text(tip("whisper.vocabulary")).changed() {
            v.insert("whisper.vocabulary".into(), Value::String(text));
        }
    });
    ui.horizontal(|ui| {
        f.label(ui, "Record", tip("capture.calls_only"));
        let mut calls = v.get("capture.calls_only").and_then(Value::as_bool).unwrap_or(true);
        egui::ComboBox::from_id_salt("rec").selected_text(if calls { RECORD_CALLS } else { RECORD_ALL }).width(180.0).show_ui(ui, |ui| {
            ui.selectable_value(&mut calls, true, RECORD_CALLS);
            ui.selectable_value(&mut calls, false, RECORD_ALL);
        })
        .response
        .on_hover_text(tip("capture.calls_only"));
        v.insert("capture.calls_only".into(), Value::Boolean(calls));
    });
    ui.horizontal(|ui| {
        f.label(ui, "Stop after silence", tip("capture.auto_stop_minutes"));
        let mut m = number_of(v, "capture.auto_stop_minutes").map_or(1, |x| x.round() as i64);
        let r = ui.add(egui::DragValue::new(&mut m).range(0..=240).custom_formatter(|n, _| if n <= 0.0 { "never".into() } else { format!("{n:.0} min") }));
        if r.on_hover_text(tip("capture.auto_stop_minutes")).changed() {
            v.insert("capture.auto_stop_minutes".into(), Value::Integer(m));
        }
    });
    ui.add_space(6.0);
    f.hint(ui, "Whisper model, engine and speed settings: Performance tab.");
}

fn audio_tab(ui: &mut egui::Ui, f: &Form, d: &mut SettingsDialog, status: &Status, actions: &mut Actions) {
    let v = &mut d.values;
    f.toggle(ui, v, "recording.save_audio", "Save audio as MP3 in the transcript folder");
    f.hint(ui, "Left channel = your microphone, right = the speakers. Nothing is saved while paused.");
    f.toggle(ui, v, "final.auto", "Final transcript after each recording");
    f.hint(ui, "A bigger model (Performance tab) and voices decided over the whole call: <transcript>_final.txt. Queued and made in the background; a call being recorded goes first.");
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        f.label(ui, "Obsidian folder", tip("output.obsidian_folder"));
        let mut text = v.get("output.obsidian_folder").and_then(Value::as_str).unwrap_or("").to_string();
        let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("off").desired_width(220.0));
        let mut changed = r.on_hover_text(tip("output.obsidian_folder")).changed();
        if ui.button("Choose…").clicked() {
            let mut dialog = rfd::FileDialog::new();
            if !text.trim().is_empty() {
                dialog = dialog.set_directory(text.trim());
            }
            if let Some(dir) = dialog.pick_folder() {
                text = dir.display().to_string();
                changed = true;
            }
        }
        if changed {
            v.insert("output.obsidian_folder".into(), Value::String(text));
        }
    });
    let folder = v.get("output.obsidian_folder").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if !folder.is_empty() && !std::path::Path::new(&folder).is_dir() {
        f.hint(ui, "This folder doesn't exist: nothing is copied until it does.");
    }
    ui.add_space(10.0);
    ui.label(RichText::new("Transcribe a recording again").strong());
    f.hint(ui, "To compare models and engines: the text is saved next to the recording and opened.");
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        f.label(ui, "Recording", tip("retx.file"));
        if ui.button("Choose file…").on_hover_text(tip("retx.file")).clicked() {
            let start = d.retx_file.as_ref().and_then(|f| f.parent().map(PathBuf::from)).unwrap_or_else(|| status.transcripts.clone());
            if let Some(file) = rfd::FileDialog::new().add_filter("Audio", &["mp3", "wav"]).set_directory(start).pick_file() {
                d.retx_file = Some(file);
            }
        }
    });
    if let Some(file) = &d.retx_file {
        ui.horizontal(|ui| {
            ui.add_space(LABEL_W + 8.0);
            ui.add(Label::new(RichText::new(crate::file_name(file)).size(12.0)).truncate()).on_hover_text(file.display().to_string());
        });
    }
    f.combo(ui, "retx_model", "Whisper model", tip("retx.model"), &mut d.retx_model, &options(WHISPER_MODELS), false);
    f.combo(ui, "retx_backend", "Run on", tip("retx.backend"), &mut d.retx_backend, ENGINES, false);
    f.combo(ui, "retx_lang", "Language", tip("retx.language"), &mut d.retx_language, &languages(), false);
    ui.horizontal(|ui| {
        ui.add_space(LABEL_W + 8.0);
        let busy = status.retranscribing;
        let r = accent_button(ui, if busy { "Transcribing…" } else { "Transcribe" }, f.p, d.retx_file.is_some() && !busy);
        let is_mp3 = d.retx_file.as_ref().is_some_and(|f| f.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp3")));
        let queued = status.final_jobs;
        let label = if queued > 0 { format!("Final transcript ({queued} in queue)") } else { "Final transcript".to_string() };
        let fin = ui.add_enabled(is_mp3, egui::Button::new(label));
        if fin.on_hover_text("Bigger model plus voices over the whole call, using the transcript next to the recording for names. Queued behind other final transcripts; runs in the background and waits while a call is recorded.").clicked() {
            actions.make_final = d.retx_file.clone();
        }
        if r.on_hover_text("Runs in the background; progress is shown in the status line.").clicked() {
            let v = &d.values;
            actions.retranscribe = d.retx_file.clone().map(|file| crate::retranscribe::Job {
                file,
                model: d.retx_model.clone(),
                backend: d.retx_backend.clone(),
                language: d.retx_language.clone(),
                vocabulary: v.get("whisper.vocabulary").and_then(Value::as_str).unwrap_or("").to_string(),
                int8: v.get("experimental.int8_models").and_then(Value::as_bool).unwrap_or(false),
                use_previous: v.get("whisper.use_previous_text").and_then(Value::as_bool).unwrap_or(true),
            });
        }
    });
}

fn voices_tab(ui: &mut egui::Ui, f: &Form, d: &mut SettingsDialog, status: &Status, actions: &mut Actions) {
    let Some(voices) = &status.voices else {
        f.hint(ui, "Voice recognition is off (Performance → Recognise voices; applies after a restart).");
        return;
    };
    let v = &mut d.values;
    ui.horizontal(|ui| {
        f.label(ui, "Match threshold", tip("speakers.threshold"));
        let mut t = number_of(v, "speakers.threshold").unwrap_or(0.84);
        let r = ui.add(egui::DragValue::new(&mut t).range(0.6..=0.97).speed(0.01).fixed_decimals(2));
        if r.on_hover_text(tip("speakers.threshold")).changed() {
            v.insert("speakers.threshold".into(), Value::Float((t * 100.0).round() / 100.0));
        }
    });
    ui.add_space(4.0);
    f.hint(ui, "Named voices are remembered between sessions; Speaker N only for this one. Forgetting cannot be undone; lines already written keep their names.");
    ui.add_space(2.0);
    egui::Frame::NONE.stroke(egui::Stroke::new(1.0, f.p.muted.gamma_multiply(0.4))).corner_radius(4.0).inner_margin(Margin::same(6)).show(ui, |ui| {
        egui::ScrollArea::vertical().max_height(120.0).auto_shrink([false, true]).show(ui, |ui| {
            if voices.is_empty() {
                f.hint(ui, "No voices yet.");
            }
            for (id, name, named) in voices {
                ui.horizontal(|ui| {
                    ui.label(name);
                    if !named {
                        f.hint(ui, "(this session)");
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let confirming = d.confirm_voice.as_deref() == Some(id.as_str());
                        if ui.small_button(if confirming { "Click again" } else { "Forget" }).clicked() {
                            if confirming {
                                actions.forget_one = Some(id.clone());
                                d.confirm_voice = None;
                            } else {
                                d.confirm_voice = Some(id.clone());
                            }
                        }
                    });
                });
            }
        });
    });
    ui.add_space(6.0);
    let text = if d.confirm_forget { "Click again to forget all" } else { "Forget all voices…" };
    let r = ui.add_enabled(!voices.is_empty(), egui::Button::new(text));
    if r.on_hover_text("Deletes every stored voiceprint and name (speakers.json).").clicked() {
        actions.forget_all = d.confirm_forget;
        d.confirm_forget = !d.confirm_forget;
    }
}

fn screenshots_tab(ui: &mut egui::Ui, f: &Form, d: &mut SettingsDialog) {
    let screens: Vec<(&str, &str)> = d.screens.iter().map(|(k, l)| (k.as_str(), l.as_str())).collect();
    let v = &mut d.values;
    if let Some(Value::Integer(n)) = v.get("screenshots.monitor").cloned() {
        v.insert("screenshots.monitor".into(), Value::String(n.to_string())); // a number written without quotes
    }
    f.choice(ui, v, "screenshots.monitor", "Screen to capture", &screens);
    f.toggle(ui, v, "screenshots.hide_window", "Leave Verba out of screenshots");
    f.hint(ui, "Screenshots show what is behind the Verba window. Screen sharing (Teams, Zoom) then doesn't show it either.");
    f.toggle(ui, v, "screenshots.auto", "Auto screenshot when the screen changes");
    f.number(ui, v, "screenshots.change_percent", "Change needed", 1.0..=100.0, 0, " %");
    f.hint(ui, "Auto screenshots are taken while recording, when this share of the screen differs from the last one.");
}

fn performance_tab(ui: &mut egui::Ui, f: &Form, v: &mut Values) {
    // The profile is worked out from the values, so it shows "Custom" once anything differs.
    let current = crate::profiles::detect(v);
    let mut pick: Option<&str> = None;
    ui.horizontal(|ui| {
        f.label(ui, "Profile", tip("profile"));
        egui::ComboBox::from_id_salt("profile").selected_text(current.map_or("Custom", |p| p.name)).width(180.0).show_ui(ui, |ui| {
            for prof in crate::profiles::PROFILES {
                let on = current.is_some_and(|c| c.name == prof.name);
                if ui.selectable_label(on, prof.name).on_hover_text(prof.description).clicked() {
                    pick = Some(prof.name);
                }
            }
        })
        .response
        .on_hover_text(tip("profile"));
    });
    if let Some(name) = pick {
        crate::profiles::apply(name, v);
    }
    f.hint(ui, crate::profiles::detect(v).map_or("Your own mix of the settings below.", |p| p.description));
    f.hint(ui, "Live settings apply after a restart; the final transcript and re-transcribing use them right away.");

    f.heading(ui, "Live transcription");
    let models = options(WHISPER_MODELS);
    f.choice(ui, v, "whisper.model", "Whisper model", &models);
    f.choice(ui, v, "whisper.backend", "Run on", ENGINES);
    f.number(ui, v, "whisper.beam_size", "Beam size", 1.0..=5.0, 0, "");
    f.number(ui, v, "whisper.cpu_threads", "CPU threads", 0.0..=32.0, 0, "");
    f.number(ui, v, "segmenter.max_chunk_seconds", "Longest chunk", 4.0..=28.0, 1, " s");
    f.number(ui, v, "segmenter.silence_seconds", "Pause that ends a chunk", 0.3..=2.0, 1, " s");
    f.toggle(ui, v, "whisper.use_previous_text", "Use the previous sentence as context");
    f.toggle(ui, v, "ui.live_preview", "Live preview while someone speaks");
    f.number(ui, v, "experimental.preview_tail_seconds", "Preview only the last", 0.0..=15.0, 0, " s");

    f.heading(ui, "Voices");
    f.toggle(ui, v, "speakers.enabled", "Recognise voices (speaker names)");
    let mut mic = v.get("speakers.sources").and_then(Value::as_array).is_some_and(|a| a.iter().any(|x| x.as_str() == Some("me")));
    if switch(ui, &mut mic, "Also on my microphone (people in the room)", f.p).on_hover_text(tip("speakers.sources")).changed() {
        let list: &[&str] = if mic { &["them", "me"] } else { &["them"] };
        v.insert("speakers.sources".into(), Value::Array(list.iter().map(|s| Value::String((*s).into())).collect()));
    }
    f.choice(ui, v, "speakers.model", "Voice model", VOICE_MODELS);
    f.hint(ui, "The match threshold means the same with every model. Changing the model sets your named voices aside (they come back if you switch back): name people again. Applies after a restart; the first use downloads the model.");
    f.number(ui, v, "speakers.threads", "Voiceprint threads", 1.0..=8.0, 0, "");

    f.heading(ui, "Final transcript");
    f.choice(ui, v, "final.model", "Final transcript model", &models);
    f.hint(ui, "Whether one is made after each recording: Audio tab.");

    f.heading(ui, "Experimental");
    f.toggle(ui, v, "experimental.int8_models", "Faster int8 models on the GPU");
    f.hint(ui, "OpenVINO's int8 Whisper models where one exists (downloaded on first use), else the usual one.");
    f.toggle(ui, v, "experimental.parallel_diarization", "Final transcript: voices while the text runs");
    f.toggle(ui, v, "experimental.background_voices", "Live: recognise voices on their own thread");
}

fn appearance_tab(ui: &mut egui::Ui, f: &Form, v: &mut Values) {
    f.choice(ui, v, "ui.theme", "Theme", &[("system", "Follow Windows"), ("light", "Light"), ("dark", "Dark")]);
    ui.add_space(8.0);
    for (key, _, text) in crate::hotkeys::HOTKEYS {
        let k = format!("hotkeys.{key}");
        let hint = hotkey_tip(text);
        ui.horizontal(|ui| {
            f.label(ui, text, &hint);
            let mut value = v.get(&k).and_then(Value::as_str).unwrap_or("").to_string();
            let bad = !value.trim().is_empty() && crate::hotkeys::parse(&value).is_none();
            let r = ui.add(egui::TextEdit::singleline(&mut value).hint_text("off").desired_width(140.0)).on_hover_text(&hint);
            if bad {
                ui.colored_label(f.p.error, "?").on_hover_text("Not understood. Example: Ctrl+Alt+B (letters, digits, F1–F24)");
            }
            if r.changed() {
                v.insert(k.clone(), Value::String(value));
            }
        });
    }
    f.hint(ui, "Hotkeys work in any app, e.g. during a call. Changes apply after a restart.");
}

impl LiveApp {
    pub(super) fn settings_dialog(&mut self, ctx: &egui::Context, p: &Palette) {
        let status = Status {
            voices: self.core.speakers.as_ref().map(|s| s.list()),
            retranscribing: self.core.retranscribing(),
            final_jobs: self.core.final_jobs(),
            transcripts: self.core.writer.directory().clone(),
        };
        let Some(d) = &mut self.settings else { return };
        let mut actions = Actions::default();
        let (mut close, mut save) = (false, false);
        egui::Modal::new(Id::unique("settings")).show(ctx, |ui| {
            ui.set_width(400.0);
            let f = Form { p };
            // Tabs (wrapped: seven don't fit in one row)
            ui.horizontal_wrapped(|ui| {
                for (i, name) in SETTINGS_TABS.iter().enumerate() {
                    let on = d.tab == i;
                    let text = RichText::new(*name).color(if on { p.text } else { p.muted });
                    if ui.selectable_label(on, if on { text.strong() } else { text }).clicked() {
                        d.tab = i;
                    }
                }
            });
            ui.separator();
            // Every tab gets the same height (scrolling when it holds more), so the dialog keeps its size and
            // Save / Cancel stay at the bottom.
            let tab = d.tab;
            egui::ScrollArea::vertical()
                .id_salt(("settings_tab", tab))
                .max_height(SETTINGS_TAB_HEIGHT)
                .min_scrolled_height(SETTINGS_TAB_HEIGHT)
                .auto_shrink([false, false])
                .show(ui, |ui| match tab {
                    0 => claude_tab(ui, &f, d),
                    1 => transcription_tab(ui, &f, &mut d.values),
                    2 => audio_tab(ui, &f, d, &status, &mut actions),
                    3 => voices_tab(ui, &f, d, &status, &mut actions),
                    4 => screenshots_tab(ui, &f, d),
                    5 => performance_tab(ui, &f, &mut d.values),
                    _ => appearance_tab(ui, &f, &mut d.values),
                });
            ui.separator();
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                save = accent_button(ui, "Save", p, true).clicked();
                close = ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(Key::Escape));
            });
        });
        self.carry_out(actions);
        if save || close {
            let d = self.settings.take().unwrap();
            if save {
                self.save_settings(ctx, d);
            }
        }
    }

    fn carry_out(&self, actions: Actions) {
        if actions.forget_all {
            self.core.clear_speakers();
        }
        if let Some(job) = actions.retranscribe {
            self.core.retranscribe(job);
        }
        if let Some(audio) = actions.make_final {
            self.core.make_final(audio);
        }
        if let Some(id) = actions.forget_one {
            self.core.forget_speaker(&id);
        }
    }

    /// Writes the changed values and mirrors them in the window's own controls.
    fn save_settings(&mut self, ctx: &egui::Context, d: SettingsDialog) {
        let changed: Vec<(String, Value)> = d.values.into_iter().filter(|(k, val)| d.original.get(k) != Some(val)).collect();
        for (k, val) in &changed {
            match k.as_str() {
                "summary.enabled" => self.claude_on = val.as_bool().unwrap_or(false),
                "answers.enabled" => {
                    self.answers_on = val.as_bool().unwrap_or(false);
                    self.answers_visible = self.answers_on;
                }
                "whisper.language" => self.language = val.as_str().unwrap_or("").into(),
                "ui.theme" => {
                    self.theme_mode = val.as_str().unwrap_or("system").into();
                    self.apply_theme(ctx);
                }
                _ => {}
            }
        }
        if !changed.is_empty() {
            self.core.apply_settings(changed);
        }
    }
}
