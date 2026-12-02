//! Live transcript window (egui). Closing it only hides it; the tray brings it back.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crossbeam_channel::Receiver;
use eframe::egui::{
    self, Align, Align2, Color32, CursorIcon, FontFamily, FontId, Id, Key, Label, Layout, Margin, RichText, Sense,
    TextFormat, ThemePreference, ViewportBuilder, ViewportCommand, ViewportId, WindowLevel, text::LayoutJob,
};
use toml::Value;

use crate::app::{Core, State, UiEvent};
use crate::markdown;
use crate::theme::{self, Palette};
use crate::tray::{Tray, TrayAction};

const LANGUAGES: &[(&str, &str)] =
    &[("Auto-detect", ""), ("Deutsch", "de"), ("English", "en"), ("Français", "fr"), ("Español", "es"), ("Italiano", "it")];
const RECORD_CALLS: &str = "Only calls";
const RECORD_ALL: &str = "All audio";
const FIXED_IDS: &[&str] = &["me", "them", NOTE_ID]; // not recognised voices: only single lines can be renamed
/// Text of a bookmark note.
const BOOKMARK: &str = "⭐ Bookmark";
/// Speaker id of notes the user writes into the transcript.
const NOTE_ID: &str = "note";
/// Speaker id prefix for lines given a name by hand ("This line"), with no voiceprint behind it.
const LINE_LABEL: &str = "label:";
const MODELS: &[&str] = &["haiku", "sonnet", "opus"];
const WHISPER_MODELS: &[&str] = &["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo", "large-v3-turbo-q5_0"];

enum Entry {
    /// `seconds`: how long it was spoken (0 for notes).
    /// `start`: exact start time (`time` is to the second).
    Line { time: String, start: chrono::NaiveTime, seconds: f32, speaker_id: String, text: String },
    /// A paragraph just removed: shown as "removed · Undo" until the removal is carried out.
    Removed(Box<Entry>),
    Note(String),
    Shot { time: String, path: PathBuf, thumb: Option<egui::TextureHandle> },
}

struct SpeakerUi {
    name: String,
    color_index: usize,
}

enum AnswerState {
    Thinking,
    Done(String),
    Error(String),
}

struct Card {
    qid: u64,
    time: String,
    label: String,
    question: String,
    state: AnswerState,
}

/// Inline rename of a speaker, edited in place of the name on one transcript entry.
struct Rename {
    entry: usize,
    speaker_id: String,
    name: String,
    focus: bool,
}

/// A paragraph's text edited in place.
struct EditText {
    entry: usize,
    text: String,
    focus: bool,
}

struct Summary {
    id: u64,
    title: String,
    text: String,
    path: Option<PathBuf>,
    open: bool,
}

/// Settings dialog values, keyed like config.toml ("section.key").
struct SettingsDialog {
    values: BTreeMap<String, Value>,
    original: BTreeMap<String, Value>,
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
}

impl SettingsDialog {
    fn new(values: BTreeMap<String, Value>) -> SettingsDialog {
        let get = |k: &str| values.get(k).and_then(Value::as_str).unwrap_or("").to_string();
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
        }
    }
}

const SETTINGS_TABS: [&str; 7] = ["Claude", "Transcription", "Audio", "Voices", "Screenshots", "Performance", "Appearance"];
const LABEL_W: f32 = 170.0;
/// Height of the settings tabs' content: the same for all, so Save / Cancel don't move between tabs.
const SETTINGS_TAB_HEIGHT: f32 = 340.0;

pub struct LiveApp {
    core: Arc<Core>,
    events: Receiver<UiEvent>,
    tray: Option<(Tray, Receiver<TrayAction>)>,
    entries: Vec<Entry>,
    heights: Vec<f32>,
    layout_key: (u32, u32),
    speakers: HashMap<String, SpeakerUi>,
    partials: BTreeMap<String, String>,
    cards: Vec<Card>,
    answers_visible: bool,
    claude_on: bool,
    answers_on: bool,
    summarizing: bool,
    language: String,
    search: String,
    current_match: Option<(usize, usize)>,
    scroll_to: Option<usize>,
    font_size: f32,
    on_top: bool,
    theme_mode: String,
    rename: Option<Rename>,
    edit: Option<EditText>,
    /// A removed paragraph that can still be undone: its entry index and when it was removed.
    pending_removal: Option<(usize, std::time::Instant)>,
    /// The note being typed (field above the bottom bar).
    note: String,
    /// Words from a correction offered for the vocabulary, and words declined this session (lowercase).
    vocab_offer: Vec<String>,
    vocab_declined: std::collections::HashSet<String>,
    /// Focus the note field on the next frame (note hotkey).
    focus_note: bool,
    /// The note hotkey opened the window from another app: minimise again after the note.
    note_return: bool,
    settings: Option<SettingsDialog>,
    summaries: Vec<Summary>,
    next_summary: u64,
    quitting: bool,
    /// Session name field (appended to the transcript folder name).
    session: String,
    session_editing: bool,
    focus_session: bool,
    /// The last final transcript made in this session (menu: Open final transcript).
    last_final: Option<PathBuf>,
    /// When the windows were last marked to be left out of screenshots (and `has_audio` refreshed).
    exclusion_checked: std::time::Instant,
    /// The current transcript has a recording, so a line's time can be clicked to hear it.
    has_audio: bool,
}

/// Names and terms a correction introduced, worth adding to the Whisper vocabulary: new words (not in the old
/// text) that are capitalised other than at the start of a sentence, or contain a digit or an inner capital
/// ("SAP", "Kubernetes", "Q3", "iPhone"). Words already in `vocabulary` (comma-separated) are left out.
fn vocabulary_candidates(old: &str, new: &str, vocabulary: &str) -> Vec<String> {
    let clean = |w: &str| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'').to_string();
    // Old words count as they were written ("rakesh" corrected to "Rakesh" is new); the vocabulary ignores case.
    let old_words: std::collections::HashSet<String> = old.split_whitespace().map(clean).collect();
    let in_vocabulary: std::collections::HashSet<String> = vocabulary.split(',').map(|v| v.trim().to_lowercase()).collect();
    let mut out: Vec<String> = Vec::new();
    let mut sentence_start = true;
    for raw in new.split_whitespace() {
        let w = clean(raw);
        let starts_sentence = sentence_start;
        sentence_start = raw.ends_with(['.', '?', '!', ':']);
        if w.chars().count() < 2 || old_words.contains(&w) || in_vocabulary.contains(&w.to_lowercase()) || out.iter().any(|o| o.eq_ignore_ascii_case(&w)) {
            continue;
        }
        let capital = w.chars().next().is_some_and(char::is_uppercase);
        let inner_capital = w.chars().skip(1).any(char::is_uppercase);
        let digit = w.chars().any(|c| c.is_ascii_digit()) && w.chars().any(char::is_alphabetic);
        if (capital && !starts_sentence) || inner_capital || digit {
            out.push(w);
        }
    }
    out
}

/// Collapses whitespace and line breaks: one paragraph is one line in the transcript file.
fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Case-insensitive matches as byte ranges.
fn find_all(hay: &str, needle: &str) -> Vec<(usize, usize)> {
    if needle.is_empty() {
        return Vec::new();
    }
    let hay_l: Vec<(usize, char)> = hay.char_indices().flat_map(|(i, c)| c.to_lowercase().map(move |l| (i, l))).collect();
    let needle_l: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + needle_l.len() <= hay_l.len() {
        if hay_l[i..i + needle_l.len()].iter().map(|(_, c)| *c).eq(needle_l.iter().copied()) {
            let start = hay_l[i].0;
            let last = hay_l[i + needle_l.len() - 1].0;
            let end = last + hay[last..].chars().next().map_or(1, char::len_utf8);
            out.push((start, end));
            i += needle_l.len();
        } else {
            i += 1;
        }
    }
    out
}

/// Windows 11 style toggle switch with a label.
fn switch(ui: &mut egui::Ui, on: &mut bool, label: &str, p: &Palette) -> egui::Response {
    ui.horizontal(|ui| {
        let size = egui::vec2(36.0, 18.0);
        let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click());
        let text = ui.add(Label::new(label).sense(Sense::click()));
        if resp.clicked() || text.clicked() {
            *on = !*on;
            resp.mark_changed();
        }
        let enabled = ui.is_enabled();
        let t = ui.ctx().animate_bool_responsive(resp.id, *on);
        let radius = rect.height() / 2.0;
        let (fill, knob, stroke) = if *on {
            (p.accent, p.on_accent, egui::Stroke::NONE)
        } else {
            (Color32::TRANSPARENT, p.muted, egui::Stroke::new(1.0, p.muted))
        };
        let fill = if enabled { fill } else { fill.gamma_multiply(0.4) };
        ui.painter().rect(rect, radius, fill, stroke, egui::StrokeKind::Inside);
        let x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), t);
        ui.painter().circle_filled(egui::pos2(x, rect.center().y), radius * 0.55, knob);
        resp | text
    })
    .inner
}

fn accent_button(ui: &mut egui::Ui, text: &str, p: &Palette, enabled: bool) -> egui::Response {
    ui.add_enabled(enabled, egui::Button::new(RichText::new(text).color(p.on_accent)).fill(p.accent))
}

impl LiveApp {
    pub fn new(cc: &eframe::CreationContext<'_>, core: Arc<Core>, events: Receiver<UiEvent>) -> LiveApp {
        theme::install_fonts(&cc.egui_ctx);
        theme::install_style(&cc.egui_ctx);
        cc.egui_ctx.options_mut(|o| o.zoom_with_keyboard = false);
        let _ = core.ui.ctx.set(cc.egui_ctx.clone());
        let tray = match Tray::new(cc.egui_ctx.clone(), core.clone()) {
            Ok(t) => Some(t),
            Err(e) => {
                log::error!("No tray icon: {e:#}");
                None
            }
        };
        let (claude_on, answers_on, language, font_size, on_top, theme_mode) = {
            let c = core.cfg.lock().unwrap();
            (
                c.bool("summary", "enabled"),
                c.bool("answers", "enabled"),
                c.str("whisper", "language"),
                c.f64("ui", "font_size") as f32,
                c.bool("ui", "always_on_top"),
                c.str("ui", "theme"),
            )
        };
        let app = LiveApp {
            core,
            events,
            tray,
            entries: Vec::new(),
            heights: Vec::new(),
            layout_key: (0, 0),
            speakers: HashMap::new(),
            partials: BTreeMap::new(),
            cards: Vec::new(),
            answers_visible: answers_on,
            claude_on,
            answers_on,
            summarizing: false,
            language,
            search: String::new(),
            current_match: None,
            scroll_to: None,
            font_size: font_size.clamp(7.0, 32.0),
            on_top,
            theme_mode,
            rename: None,
            edit: None,
            pending_removal: None,
            note: String::new(),
            vocab_offer: Vec::new(),
            vocab_declined: Default::default(),
            focus_note: false,
            note_return: false,
            settings: None,
            summaries: Vec::new(),
            next_summary: 1,
            quitting: false,
            session: String::new(),
            session_editing: false,
            focus_session: true,
            last_final: None,
            exclusion_checked: std::time::Instant::now() - std::time::Duration::from_secs(10),
            has_audio: false,
        };
        if let Some((tray, _)) = &app.tray {
            let bindings = {
                let c = app.core.cfg.lock().unwrap();
                crate::hotkeys::HOTKEYS.iter().map(|(key, action, _)| (c.str("hotkeys", key), *action)).collect()
            };
            let core = app.core.clone();
            crate::hotkeys::start(bindings, tray.sender(), cc.egui_ctx.clone(), move |problem| {
                log::warn!("{problem}");
                core.ui.send(UiEvent::Note(problem));
            });
        }
        app.apply_theme(&cc.egui_ctx);
        if on_top {
            cc.egui_ctx.send_viewport_cmd(ViewportCommand::WindowLevel(WindowLevel::AlwaysOnTop));
        }
        app
    }

    fn apply_theme(&self, ctx: &egui::Context) {
        ctx.set_theme(match self.theme_mode.as_str() {
            "dark" => ThemePreference::Dark,
            "light" => ThemePreference::Light,
            _ => ThemePreference::System,
        });
    }

    fn save(&self, section: &str, key: &str, value: Value) {
        self.core.apply_settings(vec![(format!("{section}.{key}"), value)]);
    }

    /// Text size for the transcript: config points as in Tk, egui sizes are pixels.
    fn px(&self) -> f32 {
        self.font_size * 4.0 / 3.0
    }

    fn speaker_color(&self, id: &str, p: &Palette) -> Color32 {
        match id {
            "me" => p.me,
            "them" => p.them,
            NOTE_ID => p.note,
            _ => p.speakers[self.speakers.get(id).map_or(0, |s| s.color_index) % p.speakers.len()],
        }
    }

    fn show_window(ctx: &egui::Context) {
        ctx.send_viewport_cmd(ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
        ctx.send_viewport_cmd(ViewportCommand::Focus);
    }

    // ------------------------------------------------------------------ events
    fn handle_events(&mut self, ctx: &egui::Context) {
        while let Ok(e) = self.events.try_recv() {
            match e {
                UiEvent::Line { time, start, seconds, speaker_id, label, text } => {
                    self.ensure_speaker(&speaker_id, &label); // the name may have changed elsewhere (rename, merge)
                    self.entries.push(Entry::Line { time, start, seconds, speaker_id, text });
                }
                UiEvent::Partial { label, text } => {
                    self.partials.insert(label, text);
                }
                UiEvent::Note(n) => self.entries.push(Entry::Note(n)),
                UiEvent::Screenshot { time, path, thumb } => {
                    let thumb = thumb.map(|(size, rgba)| {
                        let image = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                        ctx.load_texture(format!("shot {}", path.display()), image, egui::TextureOptions::LINEAR)
                    });
                    self.entries.push(Entry::Shot { time, path, thumb });
                }
                UiEvent::Summarizing(b) => self.summarizing = b,
                UiEvent::Summary { title, text, path } => {
                    self.summarizing = false;
                    self.summaries.push(Summary { id: self.next_summary, title, text, path, open: true });
                    self.next_summary += 1;
                    Self::show_window(ctx);
                }
                UiEvent::AnswerPending { qid, time, label, question } => {
                    self.cards.push(Card { qid, time, label, question, state: AnswerState::Thinking })
                }
                UiEvent::AnswerDone { qid, text } => {
                    if let Some(c) = self.cards.iter_mut().find(|c| c.qid == qid) {
                        c.state = AnswerState::Done(text);
                    }
                }
                UiEvent::AnswerError { qid, message } => {
                    if let Some(c) = self.cards.iter_mut().find(|c| c.qid == qid) {
                        c.state = AnswerState::Error(message);
                    }
                }
                UiEvent::AnswerSkipped(qid) => self.cards.retain(|c| c.qid != qid),
                UiEvent::SpeakersMerged { from_id, into_id, name } => self.relabel(&from_id, &into_id, name),
                UiEvent::FinalReady(path) => self.last_final = Some(path),
            }
        }
    }

    fn handle_tray(&mut self, ctx: &egui::Context) {
        let Some((_, rx)) = &self.tray else { return };
        let actions: Vec<TrayAction> = rx.try_iter().collect();
        for a in actions {
            match a {
                TrayAction::Show => Self::show_window(ctx),
                TrayAction::Pause => self.core.toggle_pause(),
                TrayAction::CallsOnly => self.core.set_calls_only(!self.core.calls_only.load(Ordering::Relaxed)),
                TrayAction::Summarize => {
                    self.commit_removal();
                    self.core.summarize(None, false);
                }
                TrayAction::Screenshot => crate::screenshots::capture_now(self.core.clone()),
                TrayAction::Bookmark => self.add_note_text(BOOKMARK.to_string()),
                TrayAction::Note => {
                    // From a hotkey: after the note, give the focus back to the app the user came from.
                    self.note_return = !ctx.input(|i| i.viewport().focused.unwrap_or(false));
                    self.focus_note = true;
                    Self::show_window(ctx);
                }
                TrayAction::NewTranscript => self.new_transcript(),
                TrayAction::OpenTranscript => self.core.open_transcript(),
                TrayAction::OpenFolder => self.core.open_folder(),
                TrayAction::RestartAudio => self.core.capture.restart(),
                TrayAction::Quit => {
                    self.commit_removal();
                    crate::tray::quit(&self.core);
                }
            }
        }
    }

    // ------------------------------------------------------------------ actions
    fn clear(&mut self) {
        self.commit_removal();
        self.entries.clear();
        self.heights.clear();
        self.partials.clear();
        self.current_match = None;
    }

    fn new_transcript(&mut self) {
        self.clear();
        self.core.new_transcript();
    }

    fn copy_all(&self, ctx: &egui::Context) {
        let mut out = String::new();
        for e in &self.entries {
            match e {
                Entry::Line { time, speaker_id, text, .. } => {
                    let name = self.speakers.get(speaker_id).map_or("?", |s| s.name.as_str());
                    out.push_str(&format!("[{time}] [{name}] {text}\n"));
                }
                Entry::Removed(_) => {}
                Entry::Note(n) => out.push_str(&format!("{n}\n")),
                Entry::Shot { time, path, .. } => {
                    let name = crate::file_name(&path);
                    out.push_str(&format!("[{time}] [Screenshot] {name}\n"));
                }
            }
        }
        ctx.copy_text(out);
    }

    fn zoom(&mut self, step: f32) {
        let size = (self.font_size + step).clamp(7.0, 32.0);
        if size != self.font_size {
            self.font_size = size;
            self.save("ui", "font_size", Value::Integer(size as i64));
        }
    }

    fn find_next(&mut self) {
        let matches: Vec<(usize, usize)> = self
            .entries
            .iter()
            .enumerate()
            .flat_map(|(i, e)| match e {
                Entry::Line { text, .. } => (0..find_all(text, &self.search).len()).map(|k| (i, k)).collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .collect();
        if matches.is_empty() {
            self.current_match = None;
            return;
        }
        let next = match self.current_match {
            Some(cur) => matches.iter().find(|m| **m > cur).copied().unwrap_or(matches[0]),
            None => matches[0],
        };
        self.current_match = Some(next);
        self.scroll_to = Some(next.0);
    }

    fn set_claude(&mut self, on: bool) {
        self.claude_on = on;
        self.save("summary", "enabled", Value::Boolean(on));
    }

    fn set_answers(&mut self, on: bool) {
        self.answers_on = on;
        self.answers_visible = on;
        self.save("answers", "enabled", Value::Boolean(on));
    }

    fn set_language(&mut self, code: &str) {
        self.language = code.to_string();
        log::info!("Language set to {}", if code.is_empty() { "auto-detect" } else { code });
        self.save("whisper", "language", Value::String(code.into()));
    }

    // ------------------------------------------------------------------ layout
    fn header(&mut self, ui: &mut egui::Ui, p: &Palette, dark: bool) {
        ui.horizontal(|ui| {
            let state = self.core.state();
            let (rect, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), Sense::hover());
            ui.painter().circle_filled(rect.center(), 5.0, theme::status_color(state, dark));
            if state == State::Loading {
                // Start-up progress: a bar while downloading, a spinner otherwise.
                let progress = crate::models::progress();
                match progress.as_ref().and_then(|(_, f)| *f) {
                    Some(f) => {
                        ui.add(egui::ProgressBar::new(f).desired_width(120.0).show_percentage());
                    }
                    None => {
                        ui.add(egui::Spinner::new().size(14.0));
                    }
                }
                let text = progress.map_or_else(|| "Loading model…".to_string(), |(t, _)| t);
                ui.label(RichText::new(text).font(FontId::new(14.0, theme::bold())));
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            } else {
                ui.label(RichText::new(self.core.status()).font(FontId::new(14.0, theme::bold())));
            }
            self.engine_badge(ui, dark);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.menu_button("⋯", |ui| {
                    if ui.checkbox(&mut self.on_top, "Always on top").changed() {
                        let level = if self.on_top { WindowLevel::AlwaysOnTop } else { WindowLevel::Normal };
                        ui.ctx().send_viewport_cmd(ViewportCommand::WindowLevel(level));
                        self.save("ui", "always_on_top", Value::Boolean(self.on_top));
                    }
                    ui.separator();
                    if ui.button("Open transcript").clicked() {
                        self.core.open_transcript();
                    }
                    if ui.button("Open transcripts folder").clicked() {
                        self.core.open_folder();
                    }
                    ui.separator();
                    let recording = self.core.current_recording();
                    let can = recording.is_some() && !self.core.finalizing();
                    let r = ui.add_enabled(can, egui::Button::new("Make final transcript"));
                    if r.on_disabled_hover_text("Needs Settings → Audio → Save audio (and no final transcript running)").clicked() {
                        if let Some(audio) = recording {
                            self.core.make_final(audio);
                        }
                    }
                    if let Some(f) = self.last_final.clone() {
                        if ui.button("Open final transcript").clicked() {
                            crate::shell_open(&f);
                        }
                    }
                    ui.separator();
                    if ui.button("Copy all").clicked() {
                        self.copy_all(ui.ctx());
                    }
                    if ui.button("Clear window").clicked() {
                        self.clear();
                    }
                });
                if ui.button(theme::icon(theme::ICON_SETTINGS, "⚙")).on_hover_text("Settings").clicked() {
                    let values: BTreeMap<String, Value> = self.core.get_settings().into_iter().collect();
                    self.settings = Some(SettingsDialog::new(values));
                }
                if accent_button(ui, self.core.pause_label(), p, state != State::Loading).clicked() {
                    self.core.toggle_pause();
                }
            });
        });
    }

    /// Shows what speech recognition runs on, so a slow CPU fallback is obvious.
    fn engine_badge(&self, ui: &mut egui::Ui, dark: bool) {
        let Some(info) = self.core.engine() else { return };
        let color = if info.gpu {
            theme::status_color(State::Recording, dark)
        } else {
            Color32::from_rgb(0xe0, 0x7b, 0x00) // orange: works, but slower
        };
        let text = if info.fallback.is_some() { format!("{} (fallback)", info.label) } else { info.label.clone() };
        let mut tip = info.detail.clone();
        if let Some(reason) = &info.fallback {
            tip.push_str(&format!("

The GPU backend could not start, so transcription is slower.
Reason: {reason}"));
        } else if !info.gpu {
            tip.push_str("

Set [whisper] backend = \"gpu\" (or ⚙ Settings → Run on) for faster transcription.");
        }
        ui.add_space(6.0);
        egui::Frame::NONE
            .fill(color.gamma_multiply(0.16))
            .stroke(egui::Stroke::new(1.0, color.gamma_multiply(0.6)))
            .corner_radius(10)
            .inner_margin(Margin::symmetric(8, 2))
            .show(ui, |ui| ui.label(RichText::new(text).size(12.0).color(color)))
            .response
            .on_hover_text(tip);
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let current = LANGUAGES.iter().find(|(_, c)| *c == self.language).map_or(self.language.as_str(), |(n, _)| n);
            let mut chosen = None;
            egui::ComboBox::from_id_salt("language").selected_text(current).width(120.0).show_ui(ui, |ui| {
                for (name, code) in LANGUAGES {
                    if ui.selectable_label(self.language == *code, *name).clicked() {
                        chosen = Some(*code);
                    }
                }
            });
            if let Some(code) = chosen {
                self.set_language(code);
            }
            let calls_only = self.core.calls_only.load(Ordering::Relaxed);
            let mut mode = calls_only;
            egui::ComboBox::from_id_salt("record")
                .selected_text(if mode { RECORD_CALLS } else { RECORD_ALL })
                .width(100.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut mode, true, RECORD_CALLS);
                    ui.selectable_value(&mut mode, false, RECORD_ALL);
                });
            if mode != calls_only {
                self.core.set_calls_only(mode);
            }
            ui.add_space(8.0);
            self.session_field(ui);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("A+").clicked() {
                    self.zoom(1.0);
                }
                if ui.button("A−").clicked() {
                    self.zoom(-1.0);
                }
                if ui.button("⭐").on_hover_text("Bookmark this moment (also Ctrl+Enter in the note field, and a hotkey: Settings → Appearance)").clicked() {
                    self.add_note_text(BOOKMARK.to_string());
                }
                if ui.button(theme::icon(theme::ICON_CAMERA, "📷")).on_hover_text("Take a screenshot (screen and auto mode: Settings → Screenshots)").clicked() {
                    crate::screenshots::capture_now(self.core.clone());
                }
                ui.add_space(8.0);
                let resp = ui.add(egui::TextEdit::singleline(&mut self.search).hint_text("🔍 Search").desired_width(180.0));
                if resp.changed() {
                    self.current_match = None;
                }
                if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    self.find_next();
                    resp.request_focus();
                }
                if resp.has_focus() && ui.input(|i| i.key_pressed(Key::Escape)) {
                    self.search.clear();
                    self.current_match = None;
                }
            });
        });
    }

    /// Session name: applied with Enter or when the field loses focus; otherwise it follows the transcript
    /// (cleared when a new transcript starts).
    fn session_field(&mut self, ui: &mut egui::Ui) {
        if !self.session_editing {
            let tag = self.core.writer.tag();
            if tag != self.session {
                self.session = tag;
            }
        }
        let resp = ui.add(egui::TextEdit::singleline(&mut self.session).hint_text("Session name").desired_width(150.0));
        let resp = resp.on_hover_text("Added to the transcript folder name, e.g. 2026-11-13_09-17-48_HSBC. Press Enter to apply.");
        if self.focus_session {
            resp.request_focus();
            self.focus_session = false;
        }
        if resp.gained_focus() || resp.changed() {
            self.session_editing = true;
        }
        if resp.lost_focus() {
            self.session_editing = false;
            if self.session.trim() != self.core.writer.tag() {
                self.core.set_session_name(self.session.trim());
            }
            self.session = self.core.writer.tag();
        }
    }

    /// Field for written notes; Enter adds the note to the transcript. Above it, after a correction, the offer
    /// to add new names and terms to the vocabulary.
    fn note_bar(&mut self, ui: &mut egui::Ui) {
        if !self.vocab_offer.is_empty() {
            let words = self.vocab_offer.iter().map(|w| format!("“{w}”")).collect::<Vec<_>>().join(", ");
            let mut done = None;
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Add {words} to the vocabulary, so Whisper spells it like this?"));
                if ui.button("Add").clicked() {
                    done = Some(true);
                }
                if ui.button("Not now").clicked() {
                    done = Some(false);
                }
            });
            match done {
                Some(true) => {
                    let current = self.core.cfg.lock().unwrap().str("whisper", "vocabulary");
                    let current = current.trim().trim_end_matches(',').trim();
                    let added = self.vocab_offer.join(", ");
                    let value = if current.is_empty() { added } else { format!("{current}, {added}") };
                    self.core.apply_settings(vec![("whisper.vocabulary".into(), Value::String(value))]);
                    self.vocab_offer.clear();
                }
                Some(false) => {
                    self.vocab_declined.extend(self.vocab_offer.drain(..).map(|w| w.to_lowercase()));
                }
                None => {}
            }
            ui.add_space(4.0);
        }
        let id = Id::unique("note_field");
        // Ctrl+Enter: the note as a bookmark (⭐). Taken before the field sees the key.
        let bookmark = ui.memory(|m| m.has_focus(id)) && ui.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, Key::Enter));
        let resp = ui.add(
            egui::TextEdit::singleline(&mut self.note)
                .id(id)
                .hint_text("✎ Write a note into the transcript (Enter adds it, Ctrl+Enter as a ⭐ bookmark)")
                .desired_width(f32::INFINITY),
        );
        if self.focus_note {
            resp.request_focus();
            self.focus_note = false;
        }
        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
        if bookmark || enter {
            let text = one_line(&self.note);
            self.note.clear();
            if bookmark {
                self.add_note_text(if text.is_empty() { BOOKMARK.to_string() } else { format!("⭐ {text}") });
            } else {
                self.add_note_text(text);
            }
            if self.note_return {
                // Opened by the note hotkey: back to the call app.
                self.note_return = false;
                ui.ctx().send_viewport_cmd(ViewportCommand::Minimized(true));
            } else {
                resp.request_focus();
            }
        }
        if resp.has_focus() && ui.input(|i| i.key_pressed(Key::Escape)) && self.note_return {
            self.note_return = false;
            ui.ctx().send_viewport_cmd(ViewportCommand::Minimized(true));
        }
    }

    fn bottom_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.horizontal(|ui| {
            let mut claude = self.claude_on;
            if switch(ui, &mut claude, "Claude", p).changed() {
                self.set_claude(claude);
            }
            ui.add_space(10.0);
            let mut answers = self.answers_on;
            let changed = ui.add_enabled_ui(self.claude_on, |ui| switch(ui, &mut answers, "Answer questions", p).changed()).inner;
            if changed {
                self.set_answers(answers);
            }
            ui.add_space(10.0);
            let label = if self.summarizing { "Summarizing…" } else { "Summarize" };
            if accent_button(ui, label, p, self.claude_on && !self.summarizing).clicked() {
                self.summarizing = true;
                self.commit_removal();
                self.core.summarize(None, false);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Clear").clicked() {
                    self.clear();
                }
                if ui.button("Copy all").clicked() {
                    self.copy_all(ui.ctx());
                }
                if ui.button("➕ New transcript").on_hover_text("Start a new transcript file and folder; clears the window").clicked() {
                    self.new_transcript();
                }
            });
        });
    }

    fn body_job(&self, text: &str, index: usize, p: &Palette) -> LayoutJob {
        let fmt = TextFormat::simple(FontId::new(self.px(), FontFamily::Proportional), p.text);
        let mut job = LayoutJob::default();
        let mut pos = 0;
        for (k, (s, e)) in find_all(text, &self.search).into_iter().enumerate() {
            job.append(&text[pos..s], 0.0, fmt.clone());
            let bg = if self.current_match == Some((index, k)) { p.current } else { p.found };
            job.append(&text[s..e], 0.0, TextFormat { background: bg, ..fmt.clone() });
            pos = e;
        }
        job.append(&text[pos..], 0.0, fmt);
        job
    }

    /// One transcript entry; returns a rename request or an "ask Claude" request.
    fn entry_ui(
        &self,
        ui: &mut egui::Ui,
        index: usize,
        p: &Palette,
        actions: &mut Vec<EntryAction>,
        rename: &mut Option<Rename>,
        edit: &mut Option<EditText>,
    ) {
        match &self.entries[index] {
            Entry::Note(n) => {
                ui.add_space(10.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(n).font(FontId::new(self.px(), theme::italic())).color(p.note));
                });
            }
            Entry::Shot { time, path, thumb } => {
                ui.add_space(10.0);
                ui.vertical_centered(|ui| {
                    let name = crate::file_name(&path);
                    if let Some(tex) = thumb {
                        // Thumbnail, at most 360 px wide (less in a narrow window); click opens the full image.
                        let [w, h] = tex.size();
                        let width = (w as f32).min(360.0).min(ui.available_width() - 20.0).max(60.0);
                        let size = egui::vec2(width, width * h as f32 / w.max(1) as f32);
                        let img = ui.add(egui::Image::new((tex.id(), size)).corner_radius(4.0).sense(Sense::click()));
                        ui.painter().rect_stroke(img.rect, 4.0, egui::Stroke::new(1.0, p.muted.gamma_multiply(0.5)), egui::StrokeKind::Outside);
                        if img.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if img.on_hover_text(&name).clicked() {
                            crate::shell_open(path);
                        }
                    }
                    let link = ui.add(
                        Label::new(RichText::new(format!("📷  Screenshot {time}")).font(FontId::new(self.px(), theme::italic())).color(p.accent))
                            .sense(Sense::click()),
                    );
                    if link.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                    if link.on_hover_text(name).clicked() {
                        crate::shell_open(path);
                    }
                });
            }
            Entry::Removed(_) => {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Paragraph removed").font(FontId::new(self.px(), theme::italic())).color(p.note));
                    if ui.link("Undo").on_hover_text("Put it back (possible for 10 seconds)").clicked() {
                        actions.push(EntryAction::Undo);
                    }
                });
            }
            Entry::Line { time, speaker_id, text, .. } => {
                let name = self.speakers.get(speaker_id).map_or("?", |s| s.name.as_str()).to_string();
                // Recognised voices can be renamed everywhere; every line can be given to another name.
                let voice = !FIXED_IDS.contains(&speaker_id.as_str());
                let note = speaker_id == NOTE_ID;
                let avatar = (self.px() * 1.75).round();
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let (rect, resp) = ui.allocate_exact_size(egui::vec2(avatar, avatar), if note { Sense::hover() } else { Sense::click() });
                    // Avatars keep the saturated light-theme colours so white initials stay readable.
                    let fill = self.speaker_color(speaker_id, &theme::LIGHT);
                    ui.painter().circle_filled(rect.center(), avatar / 2.0, fill);
                    let initials = if note { "✎".to_string() } else { theme::initials(&name) };
                    let size = avatar * if initials.chars().count() <= 2 { 0.42 } else { 0.34 };
                    ui.painter().text(rect.center(), Align2::CENTER_CENTER, initials, FontId::new(size, theme::bold()), Color32::WHITE);
                    ui.add_space(4.0);
                    let font = FontId::new(self.px(), theme::bold());
                    match rename.as_mut().filter(|r| r.entry == index) {
                        Some(r) => {
                            // Editing this name in place: Enter or clicking elsewhere saves, Esc cancels.
                            let edit = ui.add(
                                egui::TextEdit::singleline(&mut r.name)
                                    .font(font)
                                    .desired_width(220.0)
                                    .hint_text("Name (an existing name merges)"),
                            );
                            if r.focus {
                                edit.request_focus();
                                r.focus = false;
                            }
                            // Clicking a button also takes the focus from the field in the same frame, so decide
                            // after both are drawn: "This line" wins over the focus loss.
                            let all = voice
                                && ui
                                    .small_button("All lines")
                                    .on_hover_text("Rename this voice everywhere (Enter); an existing name merges both voices")
                                    .clicked();
                            let one = ui
                                .small_button("This line")
                                .on_hover_text("Give only this paragraph to that name; the voice keeps its name")
                                .clicked();
                            if ui.input(|i| i.key_pressed(Key::Escape)) {
                                actions.push(EntryAction::CancelRename);
                            } else if one {
                                actions.push(EntryAction::CommitRename { only_line: true });
                            } else if all || edit.lost_focus() {
                                actions.push(EntryAction::CommitRename { only_line: !voice });
                            }
                        }
                        None if note => {
                            ui.label(RichText::new(&name).font(font).color(self.speaker_color(speaker_id, p)));
                        }
                        None => {
                            let label = ui.add(
                                Label::new(RichText::new(&name).font(font).color(self.speaker_color(speaker_id, p)))
                                    .sense(Sense::click())
                                    .selectable(false),
                            );
                            if label.hovered() || resp.hovered() {
                                ui.ctx().set_cursor_icon(CursorIcon::Text);
                            }
                            let tip = if voice { "Click to rename" } else { "Click to give this line a name" };
                            if resp.clicked() || label.on_hover_text(tip).clicked() {
                                actions.push(EntryAction::Rename(index, speaker_id.clone(), name.clone()));
                            }
                        }
                    }
                    let time_text = RichText::new(time).size((self.px() - 2.0).max(9.0)).color(p.muted);
                    if self.has_audio && !note {
                        // With a recording: click the time to hear that moment (again to stop).
                        let t = ui.add(Label::new(time_text).sense(Sense::click()).selectable(false));
                        if t.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if t.on_hover_text("Play this moment of the recording (click again to stop)").clicked() {
                            let seconds = match &self.entries[index] {
                                Entry::Line { seconds, .. } => *seconds,
                                _ => 0.0,
                            };
                            actions.push(EntryAction::Play(time.clone(), seconds));
                        }
                    } else {
                        ui.label(time_text);
                    }
                });
                let indent = avatar + 12.0;
                egui::Frame::NONE.inner_margin(Margin { left: indent as i8, ..Default::default() }).show(ui, |ui| {
                    if let Some(e) = edit.as_mut().filter(|e| e.entry == index) {
                        // Editing the text in place: Enter saves, Shift+Enter breaks the line, Esc cancels,
                        // clicking elsewhere saves. Enter is taken before the field sees it.
                        let enter = ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Enter));
                        let field = ui.add(
                            egui::TextEdit::multiline(&mut e.text)
                                .font(FontId::new(self.px(), FontFamily::Proportional))
                                .desired_width(f32::INFINITY)
                                .desired_rows(1),
                        );
                        if e.focus {
                            field.request_focus();
                            e.focus = false;
                        }
                        if ui.input(|i| i.key_pressed(Key::Escape)) {
                            actions.push(EntryAction::CancelEdit);
                        } else if (enter && field.has_focus()) || field.lost_focus() {
                            actions.push(EntryAction::CommitEdit);
                        }
                        return;
                    }
                    let resp = ui.add(Label::new(self.body_job(text, index, p)).wrap().sense(Sense::click()));
                    if resp.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::Text);
                    }
                    if resp.clicked() {
                        actions.push(EntryAction::Edit(index));
                    }
                    resp.context_menu(|ui| {
                        if ui.add_enabled(self.claude_on, egui::Button::new("✦ Ask Claude about this")).clicked() {
                            actions.push(EntryAction::Ask(time.clone(), name.clone(), text.clone()));
                        }
                        if ui.button("✏ Edit").clicked() {
                            actions.push(EntryAction::Edit(index));
                        }
                        if ui.button("Copy").clicked() {
                            ui.ctx().copy_text(text.clone());
                        }
                        ui.separator();
                        // Two steps, so a slip of the mouse doesn't delete anything.
                        ui.menu_button("🗑 Remove (redact)", |ui| {
                            if ui.button("Remove this paragraph from the window and the transcript file").clicked() {
                                actions.push(EntryAction::Remove(index));
                            }
                        });
                    });
                });
            }
        }
    }

    fn transcript(&mut self, ui: &mut egui::Ui, p: &Palette) {
        // Ctrl + mouse wheel zooms the text.
        if ui.ui_contains_pointer() {
            let zoom = ui.input(|i| i.zoom_delta());
            if zoom > 1.0 {
                self.zoom(1.0);
            } else if zoom < 1.0 {
                self.zoom(-1.0);
            }
        }
        let key = (ui.available_width().round() as u32, self.font_size as u32);
        if key != self.layout_key {
            self.layout_key = key;
            self.heights.clear();
        }
        self.heights.resize(self.entries.len(), f32::NAN);
        let mut actions = Vec::new();
        let mut rename = self.rename.take();
        let mut edit = self.edit.take();
        egui::Frame::NONE.fill(p.bg).inner_margin(Margin::symmetric(18, 8)).show(ui, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show_viewport(ui, |ui, viewport| {
                let origin = ui.min_rect().top();
                for i in 0..self.entries.len() {
                    let top = ui.cursor().top() - origin;
                    let h = self.heights[i];
                    let target = self.scroll_to == Some(i);
                    let editing = rename.as_ref().is_some_and(|r| r.entry == i) || edit.as_ref().is_some_and(|e| e.entry == i);
                    // Off-screen entries with a known height only reserve their space.
                    if !h.is_nan() && !target && !editing && (top + h < viewport.min.y - 300.0 || top > viewport.max.y + 300.0) {
                        ui.allocate_space(egui::vec2(ui.available_width(), h));
                        continue;
                    }
                    let resp = ui.scope(|ui| self.entry_ui(ui, i, p, &mut actions, &mut rename, &mut edit)).response;
                    self.heights[i] = resp.rect.height();
                    if target {
                        ui.scroll_to_rect(resp.rect, Some(Align::Center));
                        self.scroll_to = None;
                    }
                }
                for (label, text) in &self.partials {
                    if !text.is_empty() {
                        ui.add_space(8.0);
                        ui.label(RichText::new(format!("{label}:  {text}")).font(FontId::new(self.px(), theme::italic())).color(p.partial));
                    }
                }
                if self.entries.is_empty() && self.partials.values().all(String::is_empty) {
                    ui.add_space(40.0);
                    ui.vertical_centered(|ui| ui.label(RichText::new("Transcript appears here.").color(p.note)));
                }
            });
        });
        self.rename = rename;
        self.edit = edit;
        for a in actions {
            match a {
                EntryAction::Rename(entry, id, name) => self.rename = Some(Rename { entry, speaker_id: id, name, focus: true }),
                EntryAction::CancelRename => self.rename = None,
                EntryAction::CommitRename { only_line } => {
                    if let Some(r) = self.rename.take() {
                        if only_line {
                            self.apply_line_rename(r.entry, &r.name);
                        } else {
                            self.apply_rename(&r.speaker_id, &r.name);
                        }
                    }
                }
                EntryAction::Edit(entry) => {
                    if let Some(Entry::Line { text, .. }) = self.entries.get(entry) {
                        self.edit = Some(EditText { entry, text: text.clone(), focus: true });
                    }
                }
                EntryAction::CancelEdit => self.edit = None,
                EntryAction::CommitEdit => {
                    if let Some(e) = self.edit.take() {
                        self.apply_edit(e.entry, &e.text);
                    }
                }
                EntryAction::Remove(entry) => {
                    self.remove_entry(entry);
                    break; // later actions refer to indices that may have moved
                }
                EntryAction::Undo => self.undo_removal(),
                EntryAction::Play(time, seconds) => {
                    let at = chrono::NaiveTime::parse_from_str(&time, "%H:%M:%S");
                    if let (Some(audio), Ok(at)) = (self.core.writer.audio_path(), at) {
                        crate::playback::toggle(self.core.clone(), audio, at, seconds as f64);
                    }
                }
                EntryAction::Ask(time, label, text) => {
                    self.commit_removal(); // a removed paragraph must not reach Claude
                    self.answers_visible = true;
                    self.core.ask(&time, &label, &text);
                }
            }
        }
    }

    fn answers_panel(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("✦  Claude answers").font(FontId::new(14.0, theme::bold())));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Clear").clicked() {
                    self.cards.clear();
                }
            });
        });
        egui::Frame::NONE.fill(p.bg).inner_margin(Margin::symmetric(14, 6)).show(ui, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                let size = self.px();
                for c in &self.cards {
                    ui.add_space(14.0);
                    ui.label(RichText::new(format!("{}  ·  {}", c.time, c.label)).size((size - 2.0).max(9.0)).color(p.muted));
                    ui.add(Label::new(RichText::new(format!("“{}”", c.question)).font(FontId::new(size, theme::italic())).color(p.muted)).wrap());
                    match &c.state {
                        AnswerState::Thinking => {
                            ui.label(RichText::new("Thinking…").font(FontId::new(size, theme::italic())).color(p.partial));
                        }
                        AnswerState::Done(text) => markdown::show(ui, text, size, p.text),
                        AnswerState::Error(e) => {
                            ui.add(Label::new(RichText::new(format!("Claude: {e}")).size(size).color(p.error)).wrap());
                        }
                    }
                }
            });
        });
    }

    // ------------------------------------------------------------------ dialogs
    /// Names a voice (an existing name merges both) and updates every line already shown.
    fn apply_rename(&mut self, speaker_id: &str, name: &str) {
        let name = name.trim();
        let old_name = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
        if name.is_empty() || old_name == name {
            return;
        }
        if speaker_id.starts_with(LINE_LABEL) {
            // Lines named by hand have no voice behind them: relabel them (or hand them to a known speaker).
            let (target, final_name) = self.speaker_for_name(name, speaker_id);
            self.core.relabel_lines(&old_name, &final_name);
            self.relabel(speaker_id, &target, final_name);
            return;
        }
        let Some((_, surviving, final_name)) = self.core.rename_speaker(speaker_id, name) else { return };
        self.relabel(speaker_id, &surviving, final_name.clone());
        // Single lines given this name earlier now belong to the voice as well.
        let lower = final_name.to_lowercase();
        let same: Vec<(String, String)> = self
            .speakers
            .iter()
            .filter(|(id, s)| id.starts_with(LINE_LABEL) && s.name.to_lowercase() == lower)
            .map(|(id, s)| (id.clone(), s.name.clone()))
            .collect();
        for (id, label) in same {
            if label != final_name {
                self.core.relabel_lines(&label, &final_name);
            }
            self.relabel(&id, &surviving, final_name.clone());
        }
    }

    /// The window's entry for a speaker, created with the next colour if new; its name is set to `name`.
    fn ensure_speaker(&mut self, id: &str, name: &str) -> &mut SpeakerUi {
        let count = self.speakers.keys().filter(|k| !FIXED_IDS.contains(&k.as_str())).count();
        let sp = self.speakers.entry(id.to_string()).or_insert_with(|| SpeakerUi { name: String::new(), color_index: count });
        if sp.name != name {
            sp.name = name.to_string();
        }
        sp
    }

    /// One entry changed: only it is measured again on the next frame.
    fn invalidate(&mut self, entry: usize) {
        if let Some(h) = self.heights.get_mut(entry) {
            *h = f32::NAN;
        }
    }

    /// A paragraph's text edited in place; an emptied paragraph is left as it was (Remove redacts).
    fn apply_edit(&mut self, entry: usize, new_text: &str) {
        // One paragraph is one line in the file: line breaks typed with Shift+Enter become spaces there.
        let new_text = one_line(new_text);
        let Some(Entry::Line { time, speaker_id, text, .. }) = self.entries.get(entry) else { return };
        if new_text.is_empty() || new_text == *text {
            return;
        }
        let label = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
        self.core.edit_line(time, &label, text, &new_text);
        // A corrected name or term: offer it for the vocabulary, so later sentences get it right.
        let vocabulary = self.core.cfg.lock().unwrap().str("whisper", "vocabulary");
        let offer: Vec<String> = vocabulary_candidates(text, &new_text, &vocabulary)
            .into_iter()
            .filter(|w| !self.vocab_declined.contains(&w.to_lowercase()))
            .collect();
        if !offer.is_empty() {
            self.vocab_offer = offer;
        }
        if let Some(Entry::Line { text, .. }) = self.entries.get_mut(entry) {
            *text = new_text;
        }
        self.invalidate(entry);
    }

    /// Remove (redact): the paragraph is replaced by "removed · Undo"; the removal itself is carried out
    /// after 10 s or earlier when needed (`commit_removal`).
    fn remove_entry(&mut self, mut entry: usize) {
        if let Some(gone) = self.commit_removal() {
            if gone < entry {
                entry -= 1;
            }
        }
        if !matches!(self.entries.get(entry), Some(Entry::Line { .. })) {
            return;
        }
        let line = std::mem::replace(&mut self.entries[entry], Entry::Note(String::new()));
        self.entries[entry] = Entry::Removed(Box::new(line));
        self.pending_removal = Some((entry, std::time::Instant::now()));
        self.rename = None;
        self.edit = None;
        self.current_match = None;
        self.invalidate(entry);
    }

    /// Puts the paragraph waiting for removal back.
    fn undo_removal(&mut self) {
        let Some((entry, _)) = self.pending_removal.take() else { return };
        if let Some(Entry::Removed(_)) = self.entries.get(entry) {
            if let Entry::Removed(line) = std::mem::replace(&mut self.entries[entry], Entry::Note(String::new())) {
                self.entries[entry] = *line;
            }
            self.invalidate(entry);
        }
    }

    /// Carries out a pending removal: gone from the window, the transcript file, Claude's context, and Claude's
    /// questions and answers about it (and noted for the final transcript). Returns the index it had.
    fn commit_removal(&mut self) -> Option<usize> {
        let (entry, _) = self.pending_removal.take()?;
        let Some(Entry::Removed(line)) = self.entries.get(entry) else { return None };
        if let Entry::Line { time, start, seconds, speaker_id, text } = line.as_ref() {
            let label = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
            self.core.remove_line(time, *start, *seconds, &label, text);
            let time = time.clone();
            self.cards.retain(|c| !(c.time == time && c.label == label));
        }
        self.entries.remove(entry);
        self.heights.clear();
        self.rename = None;
        self.edit = None;
        self.current_match = None;
        Some(entry)
    }

    /// Adds a note to the transcript (window and file).
    fn add_note_text(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        let time = self.core.add_note(&text);
        self.ensure_speaker(NOTE_ID, crate::app::NOTE_LABEL);
        let start = chrono::Local::now().time();
        self.entries.push(Entry::Line { time, start, seconds: 0.0, speaker_id: NOTE_ID.to_string(), text });
    }

    /// "This line": gives one paragraph to another name, without touching the voice it was identified as.
    fn apply_line_rename(&mut self, entry: usize, name: &str) {
        let name = name.trim();
        let Some(Entry::Line { time, speaker_id, text, .. }) = self.entries.get(entry) else { return };
        let old_name = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
        if name.is_empty() || old_name == name {
            return;
        }
        let (time, text) = (time.clone(), text.clone());
        let (target, final_name) = self.speaker_for_name(name, "");
        if final_name == old_name {
            return;
        }
        self.core.rename_line(&time, &old_name, &text, &final_name);
        self.ensure_speaker(&target, &final_name);
        if let Some(Entry::Line { speaker_id, .. }) = self.entries.get_mut(entry) {
            *speaker_id = target;
        }
        self.invalidate(entry);
    }

    /// The speaker a typed name refers to (case-insensitive): a known voice, a speaker in the window, or a new
    /// label for lines named by hand. `except` is left out of the search.
    fn speaker_for_name(&self, name: &str, except: &str) -> (String, String) {
        let lower = name.to_lowercase();
        let voice = self
            .core
            .speakers
            .as_ref()
            .and_then(|s| s.list().into_iter().find(|(id, n, _)| id != except && n.to_lowercase() == lower));
        if let Some((id, n, _)) = voice {
            return (id, n);
        }
        let shown = self.speakers.iter().filter(|(id, _)| id.as_str() != except && id.as_str() != NOTE_ID).find(|(_, s)| s.name.to_lowercase() == lower);
        if let Some((id, s)) = shown {
            return (id.clone(), s.name.clone());
        }
        (format!("{LINE_LABEL}{name}"), name.to_string())
    }

    /// Shows the survivor's name (and colour) on every line of `old_id`, after a rename or a merge.
    fn relabel(&mut self, old_id: &str, surviving: &str, final_name: String) {
        let survivor_color = self.ensure_speaker(surviving, &final_name).color_index;
        if surviving != old_id {
            // Merged: earlier lines of this voice now belong to the survivor.
            for e in &mut self.entries {
                if let Entry::Line { speaker_id, .. } = e {
                    if speaker_id.as_str() == old_id {
                        *speaker_id = surviving.to_string();
                    }
                }
            }
            if let Some(old) = self.speakers.get_mut(old_id) {
                old.name = final_name;
                old.color_index = survivor_color;
            }
        }
        self.heights.clear();
    }

    fn settings_dialog(&mut self, ctx: &egui::Context, p: &Palette) {
        let voices = self.core.speakers.as_ref().map(|s| s.list());
        let busy = self.core.retranscribing();
        let finalizing = self.core.finalizing();
        let mut make_final: Option<PathBuf> = None;
        let transcripts = self.core.writer.directory().clone();
        let mut retranscribe: Option<crate::retranscribe::Job> = None;
        let Some(d) = &mut self.settings else { return };
        let mut close = false;
        let mut save = false;
        let mut forget_all = false;
        let mut forget_one: Option<String> = None;
        egui::Modal::new(Id::unique("settings")).show(ctx, |ui| {
            ui.set_width(400.0);
            let v = &mut d.values;
            let label = |ui: &mut egui::Ui, t: &str| {
                ui.add_sized([LABEL_W, 22.0], Label::new(t).truncate());
            };
            let toggle = |ui: &mut egui::Ui, v: &mut BTreeMap<String, Value>, key: &str, text: &str| {
                let mut on = v.get(key).and_then(Value::as_bool).unwrap_or(false);
                if switch(ui, &mut on, text, p).changed() {
                    v.insert(key.into(), Value::Boolean(on));
                }
            };
            // One dropdown style everywhere. A value that isn't in the list (set by hand in config.toml) is
            // shown as an extra entry, so it stays selectable and is kept on Save.
            let choice = |ui: &mut egui::Ui, v: &mut BTreeMap<String, Value>, key: &str, text: &str, options: &[(&str, &str)]| {
                ui.horizontal(|ui| {
                    label(ui, text);
                    let mut current = v.get(key).and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let custom = (!options.iter().any(|(val, _)| *val == current)).then(|| current.clone());
                    let shown = options.iter().find(|(val, _)| *val == current).map_or(current.clone(), |(_, l)| l.to_string());
                    egui::ComboBox::from_id_salt(key).selected_text(shown).width(180.0).show_ui(ui, |ui| {
                        if let Some(c) = &custom {
                            ui.selectable_value(&mut current, c.clone(), c);
                        }
                        for (value, label) in options {
                            ui.selectable_value(&mut current, value.to_string(), *label);
                        }
                    });
                    v.insert(key.into(), Value::String(current));
                });
            };
            let hint = |ui: &mut egui::Ui, t: &str| {
                ui.label(RichText::new(t).size(11.0).color(p.muted));
            };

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
            egui::ScrollArea::vertical().id_salt(("settings_tab", tab)).max_height(SETTINGS_TAB_HEIGHT).min_scrolled_height(SETTINGS_TAB_HEIGHT).auto_shrink([false, false]).show(ui, |ui| {
                match tab {
                    0 => {
                        let models: Vec<(&str, &str)> = MODELS.iter().map(|m| (*m, *m)).collect();
                        toggle(ui, v, "summary.enabled", "Allow Claude usage (summaries and answers)");
                        toggle(ui, v, "answers.enabled", "Answer questions automatically");
                        toggle(ui, v, "answers.web_search", "Allow web search for answers (slower)");
                        toggle(ui, v, "summary.auto_after_call", "Summarize automatically after each call");
                        ui.add_space(4.0);
                        choice(ui, v, "answers.model", "Answer model", &models);
                        choice(ui, v, "answers.sources", "Answer questions from", &[("all", "Everyone"), ("them", "Only others (speakers)"), ("me", "Only me (mic)")]);
                        ui.horizontal(|ui| {
                            label(ui, "Context lines per question");
                            let mut n = v.get("answers.context_lines").and_then(Value::as_integer).unwrap_or(15);
                            if ui.add(egui::DragValue::new(&mut n).range(5..=50)).changed() {
                                v.insert("answers.context_lines".into(), Value::Integer(n));
                            }
                        });
                        choice(ui, v, "summary.model", "Summary model", &models);
                    }
                    1 => {
                        let langs: Vec<(&str, &str)> = LANGUAGES.iter().map(|(n, c)| (*c, *n)).collect();
                        choice(ui, v, "whisper.language", "Language", &langs);
                        ui.horizontal(|ui| {
                            label(ui, "Vocabulary");
                            let mut text = v.get("whisper.vocabulary").and_then(Value::as_str).unwrap_or("").to_string();
                            let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("names, terms, …").desired_width(180.0));
                            if r.on_hover_text("Comma-separated names and terms (people, products, abbreviations). Whisper spells them like this instead of guessing.").changed() {
                                v.insert("whisper.vocabulary".into(), Value::String(text));
                            }
                        });
                        ui.horizontal(|ui| {
                            label(ui, "Record");
                            let mut calls = v.get("capture.calls_only").and_then(Value::as_bool).unwrap_or(true);
                            egui::ComboBox::from_id_salt("rec").selected_text(if calls { RECORD_CALLS } else { RECORD_ALL }).width(180.0).show_ui(ui, |ui| {
                                ui.selectable_value(&mut calls, true, RECORD_CALLS);
                                ui.selectable_value(&mut calls, false, RECORD_ALL);
                            });
                            v.insert("capture.calls_only".into(), Value::Boolean(calls));
                        });
                        ui.horizontal(|ui| {
                            label(ui, "Stop after silence");
                            let mut m = v.get("capture.auto_stop_minutes").and_then(|x| x.as_integer().or(x.as_float().map(|f| f.round() as i64))).unwrap_or(1);
                            let r = ui.add(egui::DragValue::new(&mut m).range(0..=240).custom_formatter(|n, _| {
                                if n <= 0.0 { "never".into() } else { format!("{n:.0} min") }
                            }));
                            if r.on_hover_text("Pauses recording when nobody has spoken for this long; press Resume to continue. 0 = never.").changed() {
                                v.insert("capture.auto_stop_minutes".into(), Value::Integer(m));
                            }
                        });
                        ui.add_space(6.0);
                        hint(ui, "Whisper model, engine and speed settings: Performance tab.");
                    }
                    2 => {
                        toggle(ui, v, "recording.save_audio", "Save audio as MP3 in the transcript folder");
                        hint(ui, "Left channel = your microphone, right = the speakers. Nothing is saved while paused.");
                        toggle(ui, v, "final.auto", "Final transcript after each recording");
                        hint(ui, "A bigger model (Performance tab) and voices decided over the whole call: <transcript>_final.txt. Waits while a call is talking.");
                        ui.add_space(10.0);
                        ui.label(RichText::new("Transcribe a recording again").strong());
                        hint(ui, "To compare models and engines: the text is saved next to the recording and opened.");
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            label(ui, "Recording");
                            if ui.button("Choose file…").clicked() {
                                let start = d.retx_file.as_ref().and_then(|f| f.parent().map(PathBuf::from)).unwrap_or_else(|| transcripts.clone());
                                if let Some(f) = rfd::FileDialog::new().add_filter("Audio", &["mp3", "wav"]).set_directory(start).pick_file() {
                                    d.retx_file = Some(f);
                                }
                            }
                        });
                        if let Some(f) = &d.retx_file {
                            ui.horizontal(|ui| {
                                ui.add_space(LABEL_W + 8.0);
                                ui.add(Label::new(RichText::new(crate::file_name(&f)).size(12.0)).truncate())
                                    .on_hover_text(f.display().to_string());
                            });
                        }
                        let combo = |ui: &mut egui::Ui, id: &str, text: &str, value: &mut String, options: &[(&str, &str)]| {
                            ui.horizontal(|ui| {
                                label(ui, text);
                                let shown = options.iter().find(|(val, _)| *val == value.as_str()).map_or(value.clone(), |(_, l)| l.to_string());
                                egui::ComboBox::from_id_salt(id).selected_text(shown).width(180.0).show_ui(ui, |ui| {
                                    for (val, l) in options {
                                        ui.selectable_value(value, val.to_string(), *l);
                                    }
                                });
                            });
                        };
                        let wm: Vec<(&str, &str)> = WHISPER_MODELS.iter().map(|m| (*m, *m)).collect();
                        let langs: Vec<(&str, &str)> = LANGUAGES.iter().map(|(n, c)| (*c, *n)).collect();
                        combo(ui, "retx_model", "Whisper model", &mut d.retx_model, &wm);
                        combo(ui, "retx_backend", "Run on", &mut d.retx_backend, &[("gpu", "Intel GPU (OpenVINO)"), ("cpu", "CPU (whisper.cpp)")]);
                        combo(ui, "retx_lang", "Language", &mut d.retx_language, &langs);
                        ui.horizontal(|ui| {
                            ui.add_space(LABEL_W + 8.0);
                            let r = accent_button(ui, if busy { "Transcribing…" } else { "Transcribe" }, p, d.retx_file.is_some() && !busy);
                            let is_mp3 = d.retx_file.as_ref().is_some_and(|f| f.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp3")));
                            let f = ui.add_enabled(is_mp3 && !finalizing, egui::Button::new(if finalizing { "Final transcript…" } else { "Final transcript" }));
                            if f.on_hover_text("Bigger model plus voices over the whole call, using the transcript next to the recording for names.").clicked() {
                                make_final = d.retx_file.clone();
                            }
                            if r.on_hover_text("Runs in the background; progress is shown in the status line.").clicked() {
                                retranscribe = d.retx_file.clone().map(|file| crate::retranscribe::Job {
                                    file,
                                    model: d.retx_model.clone(),
                                    backend: d.retx_backend.clone(),
                                    language: d.retx_language.clone(),
                                    vocabulary: v.get("whisper.vocabulary").and_then(Value::as_str).unwrap_or("").to_string(),
                                    int8: v.get("experimental.int8_models").and_then(Value::as_bool).unwrap_or(false),
                                });
                            }
                        });
                    }
                    3 => match &voices {
                        None => hint(ui, "Voice recognition is off (Performance → Recognise voices; applies after a restart)."),
                        Some(voices) => {
                            ui.horizontal(|ui| {
                                label(ui, "Match threshold");
                                let mut t = v.get("speakers.threshold").and_then(|x| x.as_float().or(x.as_integer().map(|i| i as f64))).unwrap_or(0.75);
                                let r = ui.add(egui::DragValue::new(&mut t).range(0.5..=0.95).speed(0.01).fixed_decimals(2));
                                if r.on_hover_text("Higher = stricter (one person may split in two); lower = different people may be merged.").changed() {
                                    v.insert("speakers.threshold".into(), Value::Float((t * 100.0).round() / 100.0));
                                }
                            });
                            ui.add_space(4.0);
                            hint(ui, "Named voices are remembered between sessions; Speaker N only for this one. Forgetting cannot be undone; lines already written keep their names.");
                            ui.add_space(2.0);
                            egui::Frame::NONE.stroke(egui::Stroke::new(1.0, p.muted.gamma_multiply(0.4))).corner_radius(4.0).inner_margin(Margin::same(6)).show(ui, |ui| {
                                egui::ScrollArea::vertical().max_height(120.0).auto_shrink([false, true]).show(ui, |ui| {
                                    if voices.is_empty() {
                                        hint(ui, "No voices yet.");
                                    }
                                    for (id, name, named) in voices {
                                        ui.horizontal(|ui| {
                                            ui.label(name);
                                            if !named {
                                                hint(ui, "(this session)");
                                            }
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                let confirming = d.confirm_voice.as_deref() == Some(id.as_str());
                                                if ui.small_button(if confirming { "Click again" } else { "Forget" }).clicked() {
                                                    if confirming {
                                                        forget_one = Some(id.clone());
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
                                if d.confirm_forget {
                                    forget_all = true;
                                    d.confirm_forget = false;
                                } else {
                                    d.confirm_forget = true;
                                }
                            }
                        }
                    },
                    4 => {
                        let screens: Vec<(&str, &str)> = d.screens.iter().map(|(k, l)| (k.as_str(), l.as_str())).collect();
                        if let Some(Value::Integer(n)) = v.get("screenshots.monitor").cloned() {
                            v.insert("screenshots.monitor".into(), Value::String(n.to_string())); // a number written without quotes
                        }
                        choice(ui, v, "screenshots.monitor", "Screen to capture", &screens);
                        toggle(ui, v, "screenshots.hide_window", "Leave Verba out of screenshots");
                        hint(ui, "Screenshots show what is behind the Verba window. Screen sharing (Teams, Zoom) then doesn't show it either.");
                        toggle(ui, v, "screenshots.auto", "Auto screenshot when the screen changes");
                        ui.horizontal(|ui| {
                            label(ui, "Change needed");
                            let mut pct = v.get("screenshots.change_percent").and_then(|x| x.as_integer().or(x.as_float().map(|f| f as i64))).unwrap_or(10);
                            if ui.add(egui::DragValue::new(&mut pct).range(1..=100).suffix(" %")).changed() {
                                v.insert("screenshots.change_percent".into(), Value::Integer(pct));
                            }
                        });
                        hint(ui, "Auto screenshots are taken while recording, when this share of the screen differs from the last one.");
                    }
                    5 => {
                        // Numbers may be written as integers or floats in config.toml.
                        let number = |ui: &mut egui::Ui, v: &mut BTreeMap<String, Value>, key: &str, text: &str, range: std::ops::RangeInclusive<f64>, decimals: usize, suffix: &str, tip: &str| {
                            ui.horizontal(|ui| {
                                label(ui, text);
                                let mut n = v.get(key).and_then(|x| x.as_float().or(x.as_integer().map(|i| i as f64))).unwrap_or(*range.start());
                                let speed = if decimals == 0 { 0.1 } else { 0.02 };
                                let r = ui.add(egui::DragValue::new(&mut n).range(range).speed(speed).fixed_decimals(decimals).suffix(suffix));
                                if r.on_hover_text(tip).changed() {
                                    let scale = 10f64.powi(decimals as i32);
                                    let value = if decimals == 0 { Value::Integer(n.round() as i64) } else { Value::Float((n * scale).round() / scale) };
                                    v.insert(key.into(), value);
                                }
                            });
                        };
                        let heading = |ui: &mut egui::Ui, t: &str| {
                            ui.add_space(6.0);
                            ui.label(RichText::new(t).strong());
                        };
                        // Profile: worked out from the values, so it shows "Custom" once anything differs.
                        let current = crate::profiles::detect(v);
                        let mut pick: Option<&str> = None;
                        ui.horizontal(|ui| {
                            label(ui, "Profile");
                            egui::ComboBox::from_id_salt("profile").selected_text(current.map_or("Custom", |p| p.name)).width(180.0).show_ui(ui, |ui| {
                                for prof in crate::profiles::PROFILES {
                                    let on = current.is_some_and(|c| c.name == prof.name);
                                    if ui.selectable_label(on, prof.name).on_hover_text(prof.description).clicked() {
                                        pick = Some(prof.name);
                                    }
                                }
                            });
                        });
                        if let Some(name) = pick {
                            crate::profiles::apply(name, v);
                        }
                        let current = crate::profiles::detect(v);
                        hint(ui, current.map_or("Your own mix of the settings below.", |p| p.description));
                        hint(ui, "Live settings apply after a restart; the final transcript and re-transcribing use them right away.");
                        {
                            heading(ui, "Live transcription");
                            let wm: Vec<(&str, &str)> = WHISPER_MODELS.iter().map(|m| (*m, *m)).collect();
                            choice(ui, v, "whisper.model", "Whisper model", &wm);
                            choice(ui, v, "whisper.backend", "Run on", &[("gpu", "Intel GPU (OpenVINO)"), ("cpu", "CPU (whisper.cpp)")]);
                            number(ui, v, "whisper.beam_size", "Beam size", 1.0..=5.0, 0, "", "1 = fastest (greedy); 5 = slightly more accurate, slower.");
                            number(ui, v, "whisper.cpu_threads", "CPU threads", 0.0..=32.0, 0, "", "CPU engine only. 0 = automatic.");
                            number(ui, v, "segmenter.max_chunk_seconds", "Longest chunk", 4.0..=28.0, 1, " s", "Continuous speech is cut after this long. Shorter = text appears sooner, more mid-sentence cuts.");
                            number(ui, v, "segmenter.silence_seconds", "Pause that ends a chunk", 0.3..=2.0, 1, " s", "Lower = faster, but more sentences cut in the middle.");
                            toggle(ui, v, "whisper.use_previous_text", "Use the previous sentence as context");
                            toggle(ui, v, "ui.live_preview", "Live preview while someone speaks");
                            number(ui, v, "experimental.preview_tail_seconds", "Preview only the last", 0.0..=15.0, 0, " s", "0 = the whole unfinished sentence. Shorter = cheaper previews on long speech.");

                            heading(ui, "Voices");
                            toggle(ui, v, "speakers.enabled", "Recognise voices (speaker names)");
                            let mut mic = v.get("speakers.sources").and_then(Value::as_array).is_some_and(|a| a.iter().any(|x| x.as_str() == Some("me")));
                            if switch(ui, &mut mic, "Also on my microphone (people in the room)", p).changed() {
                                let list: &[&str] = if mic { &["them", "me"] } else { &["them"] };
                                v.insert("speakers.sources".into(), Value::Array(list.iter().map(|s| Value::String((*s).into())).collect()));
                            }
                            number(ui, v, "speakers.threads", "Voiceprint threads", 1.0..=8.0, 0, "", "CPU threads for voice recognition.");

                            heading(ui, "Final transcript");
                            let fm: Vec<(&str, &str)> = WHISPER_MODELS.iter().map(|m| (*m, *m)).collect();
                            choice(ui, v, "final.model", "Final transcript model", &fm);
                            hint(ui, "Whether one is made after each recording: Audio tab.");

                            heading(ui, "Experimental");
                            toggle(ui, v, "experimental.int8_models", "Faster int8 models on the GPU");
                            hint(ui, "OpenVINO's int8 Whisper models where one exists (downloaded on first use), else the usual one.");
                            toggle(ui, v, "experimental.parallel_diarization", "Final transcript: voices while the text runs");
                            toggle(ui, v, "experimental.background_voices", "Live: recognise voices on their own thread");
                        }
                    }
                    _ => {
                        choice(ui, v, "ui.theme", "Theme", &[("system", "Follow Windows"), ("light", "Light"), ("dark", "Dark")]);
                        ui.add_space(8.0);
                        for (key, _, text) in crate::hotkeys::HOTKEYS {
                            let k = format!("hotkeys.{key}");
                            ui.horizontal(|ui| {
                                label(ui, text);
                                let mut value = v.get(&k).and_then(Value::as_str).unwrap_or("").to_string();
                                let bad = !value.trim().is_empty() && crate::hotkeys::parse(&value).is_none();
                                let r = ui.add(egui::TextEdit::singleline(&mut value).hint_text("off").desired_width(140.0));
                                if bad {
                                    ui.colored_label(p.error, "?").on_hover_text("Not understood. Example: Ctrl+Alt+B (letters, digits, F1–F24)");
                                }
                                if r.changed() {
                                    v.insert(k.clone(), Value::String(value));
                                }
                            });
                        }
                        hint(ui, "Hotkeys work in any app, e.g. during a call. Changes apply after a restart.");
                    }
                }
            });

            ui.separator();
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if accent_button(ui, "Save", p, true).clicked() {
                    save = true;
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(Key::Escape)) {
                    close = true;
                }
            });
        });
        if forget_all {
            self.core.clear_speakers();
        }
        if let Some(job) = retranscribe {
            self.core.retranscribe(job);
        }
        if let Some(audio) = make_final {
            self.core.make_final(audio);
        }
        if let Some(id) = forget_one {
            self.core.forget_speaker(&id);
        }
        if !(save || close) {
            return;
        }
        let d = self.settings.take().unwrap();
        if !save {
            return;
        }
        let changed: Vec<(String, Value)> =
            d.values.into_iter().filter(|(k, val)| d.original.get(k) != Some(val)).collect();
        if changed.is_empty() {
            return;
        }
        // Mirror the saved settings in the window's own controls.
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
        self.core.apply_settings(changed);
    }

    fn summary_windows(&mut self, ctx: &egui::Context, p: &Palette) {
        let size = self.px();
        for s in &mut self.summaries {
            let builder = ViewportBuilder::default().with_title(&s.title).with_inner_size([680.0, 560.0]);
            ctx.show_viewport_immediate(ViewportId::from_hash_of(("summary", s.id)), builder, |ui, _| {
                if ui.input(|i| i.viewport().close_requested()) {
                    s.open = false;
                }
                egui::Panel::bottom("buttons").show(ui, |ui| {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Copy").clicked() {
                            ui.ctx().copy_text(s.text.clone());
                        }
                        if let Some(path) = &s.path {
                            if ui.button("Open file").clicked() {
                                crate::shell_open(path);
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if accent_button(ui, "Close", p, true).clicked() {
                                s.open = false;
                            }
                        });
                    });
                    ui.add_space(4.0);
                });
                egui::CentralPanel::default().frame(egui::Frame::NONE.fill(p.bg).inner_margin(Margin::symmetric(22, 14))).show(ui, |ui| {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| markdown::show(ui, &s.text, size, p.text));
                });
            });
        }
        self.summaries.retain(|s| s.open);
    }
}

enum EntryAction {
    Rename(usize, String, String),
    CommitRename { only_line: bool },
    CancelRename,
    Edit(usize),
    CommitEdit,
    CancelEdit,
    Remove(usize),
    Undo,
    /// Play the recording at this time of day for this many seconds.
    Play(String, f32),
    Ask(String, String, String),
}

impl eframe::App for LiveApp {
    /// Runs even while the window is hidden, so tray clicks and new lines are always handled.
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.exclusion_checked.elapsed() >= std::time::Duration::from_secs(1) {
            // Also catches windows opened since (summaries, toasts) and a changed setting.
            self.exclusion_checked = std::time::Instant::now();
            crate::screenshots::exclude_own_windows(self.core.cfg.lock().unwrap().bool("screenshots", "hide_window"));
            self.has_audio = self.core.writer.audio_path().is_some();
        }
        if self.pending_removal.is_some_and(|(_, at)| at.elapsed() >= std::time::Duration::from_secs(10)) {
            self.commit_removal();
            ctx.request_repaint();
        }
        self.handle_tray(ctx);
        self.handle_events(ctx);
        if let Some((tray, _)) = &mut self.tray {
            tray.update(&self.core);
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(500)); // status line, tray state
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if ctx.input(|i| i.viewport().close_requested()) && !self.quitting {
            if self.core.cfg.lock().unwrap().bool("ui", "close_to_tray") {
                // Closing just hides the window; Quit is in the tray menu. Say so, or it looks like it quit.
                ctx.send_viewport_cmd(ViewportCommand::CancelClose);
                ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                let ctx2 = ctx.clone();
                crate::toast::show(
                    "Verba is still running",
                    "It keeps recording in the system tray. Click here or the tray icon to open the window; quit from the tray menu.",
                    theme::palette(ui.style().visuals.dark_mode),
                    move || {
                        Self::show_window(&ctx2);
                        ctx2.request_repaint();
                    },
                );
            } else {
                self.quitting = true;
                self.commit_removal();
                crate::tray::quit(&self.core);
            }
        }
        let dark = ui.style().visuals.dark_mode;
        let p = theme::palette(dark);
        egui::Panel::top("header").frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin { left: 14, right: 10, top: 10, bottom: 8 })).show(ui, |ui| {
            self.header(ui, p, dark);
        });
        egui::Panel::top("toolbar").frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin::symmetric(12, 8))).show(ui, |ui| {
            self.toolbar(ui);
        });
        egui::Panel::bottom("bottom").frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin { left: 14, right: 12, top: 8, bottom: 10 })).show(ui, |ui| {
            self.bottom_bar(ui, p);
        });
        egui::Panel::bottom("note_bar").frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin { left: 14, right: 12, top: 6, bottom: 6 })).show(ui, |ui| {
            self.note_bar(ui);
        });
        if self.answers_visible {
            egui::Panel::right("answers").resizable(true).default_size(320.0).min_size(220.0).show(ui, |ui| {
                self.answers_panel(ui, p);
            });
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            self.transcript(ui, p);
        });
        self.settings_dialog(&ctx, p);
        self.summary_windows(&ctx, p);
    }

    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        visuals.panel_fill.to_normalized_gamma_f32()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn corrections_offer_names_and_terms() {
        let v = |old, new, voc| super::vocabulary_candidates(old, new, voc);
        assert_eq!(v("We moved the import.", "We moved the SAP import.", ""), ["SAP"]);
        assert_eq!(v("Ask rakesh about cuban eddies.", "Ask Rakesh about Kubernetes.", ""), ["Rakesh", "Kubernetes"]);
        assert_eq!(v("Target for queue three.", "Target for Q3.", ""), ["Q3"]);
        assert!(v("thanks", "Thanks. Great.", "").is_empty(), "capitals at a sentence start don't count");
        assert!(v("ask rakesh", "ask Rakesh", "Rakesh, SLA").is_empty(), "already in the vocabulary");
        assert!(v("the SAP import", "the SAP import, done", "").is_empty(), "already in the old text");
        assert_eq!(v("an phone", "an iPhone", ""), ["iPhone"]);
    }

    #[test]
    fn find_all_is_case_insensitive() {
        assert_eq!(super::find_all("Hallo hallo", "HALLO"), vec![(0, 5), (6, 11)]);
        assert_eq!(super::find_all("Straße", "ße"), vec![(4, 7)]);
        assert!(super::find_all("abc", "").is_empty());
    }
}
