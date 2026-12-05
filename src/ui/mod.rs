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

mod bars;
mod settings;
mod summary;
mod tagging;
mod tips;
mod transcript;
mod widgets;

use settings::SettingsDialog;
use transcript::one_line;
use widgets::{accent_button, switch};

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

/// Tagging one paragraph: the picker shown under its name.
struct TagEdit {
    entry: usize,
    time: String,
    /// A new tag being typed (also filters the known tags).
    text: String,
    focus: bool,
}

/// The tag browser (toolbar 🏷): every tag, and the paragraphs with the chosen one in all transcripts.
struct TagBrowser {
    all: Vec<(String, usize)>,
    selected: Option<String>,
    hits: Vec<crate::tags::Hit>,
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

pub struct LiveApp {
    core: Arc<Core>,
    events: Receiver<UiEvent>,
    tray: Option<(Tray, Receiver<TrayAction>)>,
    entries: Vec<Entry>,
    /// Status messages (time, text), newest last: shown in the status bar, not in the transcript.
    messages: Vec<(String, String)>,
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
    /// The paragraph under the mouse pointer (last frame): it shows the ▶ and tag buttons.
    hovered_entry: Option<usize>,
    /// Tags of the paragraphs shown (paragraph time -> tags), as in `<transcript>.tags`.
    tags: HashMap<String, Vec<String>>,
    /// Tags used so far, to pick from.
    tag_library: crate::tags::Library,
    tagging: Option<TagEdit>,
    tag_browser: Option<TagBrowser>,
    /// The live transcript the tags were read for (a new transcript reloads them).
    tags_generation: u64,
    /// A previous transcript shown (⋯ → Load transcript); corrections go to its file; recording leaves it.
    viewing: Option<PathBuf>,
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
            messages: Vec::new(),
            exclusion_checked: std::time::Instant::now() - std::time::Duration::from_secs(10),
            has_audio: false,
            hovered_entry: None,
            tags: HashMap::new(),
            tag_library: crate::tags::Library::load(crate::config::root().join("tags.json")),
            tagging: None,
            tag_browser: None,
            tags_generation: u64::MAX,
            viewing: None,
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
                    self.leave_view(); // recording again (e.g. a call started): the live transcript takes over
                    self.ensure_speaker(&speaker_id, &label); // the name may have changed elsewhere (rename, merge)
                    self.entries.push(Entry::Line { time, start, seconds, speaker_id, text });
                }
                UiEvent::Partial { label, text } => {
                    self.partials.insert(label, text);
                }
                UiEvent::Note(n) => self.status_message(n),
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
        self.leave_view();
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

    // ------------------------------------------------------------------ dialogs

}

impl eframe::App for LiveApp {
    /// Runs even while the window is hidden, so tray clicks and new lines are always handled.
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.exclusion_checked.elapsed() >= std::time::Duration::from_secs(1) {
            // Also catches windows opened since (summaries, toasts) and a changed setting.
            self.exclusion_checked = std::time::Instant::now();
            crate::screenshots::exclude_own_windows(self.core.cfg.lock().unwrap().bool("screenshots", "hide_window"));
            self.has_audio = match &self.viewing {
                Some(t) => crate::playback::audio_for(t).is_some(),
                None => self.core.writer.audio_path().is_some(),
            };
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
        // Outermost bottom panel: the status bar sits below everything.
        egui::Panel::bottom("status_bar").frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin { left: 14, right: 12, top: 2, bottom: 3 })).show(ui, |ui| {
            self.status_bar(ui, p);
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
        self.tags_window(&ctx, p);
        self.summary_windows(&ctx, p);
    }

    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        visuals.panel_fill.to_normalized_gamma_f32()
    }
}
