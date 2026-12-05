//! The rows around the transcript: header, toolbar, session name, note field and bottom bar.

use super::*;

/// The record button's dot: red, as wide as the stop button's square (12 px).
const RECORD_RED: Color32 = Color32::from_rgb(0xe0, 0x2f, 0x2f);
const RECORD_DOT: f32 = 12.0;
/// Status messages kept for the status bar's tooltip.
const MAX_MESSAGES: usize = 50;

impl LiveApp {
    pub(super) fn header(&mut self, ui: &mut egui::Ui, p: &Palette, dark: bool) {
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
                    let can_open = !self.core.started();
                    let r = ui.add_enabled(can_open, egui::Button::new("Load transcript…"));
                    let r = r.on_hover_text("Loads a saved transcript and shows it here as it looked while recording, with its screenshots and Claude's answers. Corrections you make are saved to that file.");
                    if r.on_disabled_hover_text("Stop recording first (⏹)").clicked() {
                        let start = self.core.writer.directory().clone();
                        if let Some(f) = rfd::FileDialog::new().add_filter("Transcript", &["txt"]).set_directory(start).pick_file() {
                            self.open_previous(ui.ctx(), f);
                        }
                        ui.close();
                    }
                    ui.separator();
                    let recording = self.core.current_recording();
                    let r = ui.add_enabled(recording.is_some(), egui::Button::new("Make final transcript"));
                    let r = r.on_hover_text("Queued behind other final transcripts; runs in the background and waits while a call is recorded");
                    if r.on_disabled_hover_text("Needs Settings → Audio → Save audio").clicked() {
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
                self.transport(ui, p, state);
            });
        });
    }

    /// The recorder buttons, like a cassette recorder: ● (Record), ⏸ (Pause) or ▶ (Resume), and ⏹ (Stop, which
    /// ends the transcript; the next ● starts a new one). Laid out right to left, so ⏹ is added first.
    fn transport(&mut self, ui: &mut egui::Ui, p: &Palette, state: State) {
        let loaded = state != State::Loading;
        let started = self.core.started();
        let stop = ui.add_enabled(loaded && started, egui::Button::new(theme::icon(theme::ICON_STOP, "⏹")));
        let stop_size = stop.rect.size();
        let stop = stop.on_hover_text("Stop: ends this transcript and clears the window. The next ● starts a new transcript (new file and folder).");
        if stop.on_disabled_hover_text("Stop: nothing is being recorded yet").clicked() {
            self.new_transcript();
        }
        let label = self.core.pause_label();
        let (text, tip) = match label {
            "Pause" => (theme::icon(theme::ICON_PAUSE, "⏸").color(p.on_accent), "Pause: stops recording for now; ▶ continues the same transcript"),
            "Resume" => (theme::icon(theme::ICON_PLAY, "▶").color(p.on_accent), "Resume: continues recording into the same transcript"),
            // Record, like a cassette recorder: a red dot, drawn below in the size of the stop square.
            _ => (RichText::new(""), "Record: starts a new transcript (microphone and speakers, or the next call in Only calls mode)"),
        };
        let record = label == "Start";
        let button = if record { egui::Button::new(text).min_size(stop_size) } else { egui::Button::new(text).fill(p.accent) };
        let r = ui.add_enabled(loaded, button);
        if record {
            let color = if loaded { RECORD_RED } else { RECORD_RED.gamma_multiply(0.4) };
            ui.painter().circle_filled(r.rect.center(), RECORD_DOT / 2.0, color);
        }
        if r.on_hover_text(tip).clicked() {
            if record {
                self.leave_view();
            }
            self.core.toggle_pause();
        }
    }

    /// Shows what speech recognition runs on, so a slow CPU fallback is obvious.
    pub(super) fn engine_badge(&self, ui: &mut egui::Ui, dark: bool) {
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

    pub(super) fn toolbar(&mut self, ui: &mut egui::Ui) {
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
                if ui.button(theme::icon(theme::ICON_TAG, "#")).on_hover_text("Tags: find tagged paragraphs in all transcripts (tag a paragraph with the tag button shown when you point at it)").clicked() {
                    self.open_tag_browser(None);
                }
                if ui.button(theme::icon(theme::ICON_CAMERA, "📷")).on_hover_text("Take a screenshot (screen and auto mode: Settings → Screenshots)").clicked() {
                    crate::screenshots::capture_now(self.core.clone());
                }
                ui.add_space(8.0);
                let resp = ui.add(egui::TextEdit::singleline(&mut self.search).hint_text("🔍 Search (#tag for tags)").desired_width(180.0));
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
    pub(super) fn session_field(&mut self, ui: &mut egui::Ui) {
        if !self.session_editing {
            let tag = self.core.writer.tag();
            if tag != self.session {
                self.session = tag;
            }
        }
        let resp = ui.add(egui::TextEdit::singleline(&mut self.session).hint_text("Session name (optional)").desired_width(150.0));
        let resp = resp.on_hover_text("Optional session name, added to the transcript folder name, e.g. 2026-11-13_09-17-48_HSBC. Press Enter to apply. Leave it empty for just the date and time.");
        if self.focus_session {
            resp.request_focus();
            self.focus_session = false;
        }
        if resp.gained_focus() || resp.changed() {
            self.session_editing = true;
        }
        if resp.lost_focus() {
            self.session_editing = false;
            let name = self.session.trim().to_string();
            if name != self.core.writer.tag() {
                self.core.set_session_name(&name);
            }
            self.session = self.core.writer.tag();
        }
    }

    /// A status message for the status bar (kept for its tooltip; the newest is shown).
    pub(super) fn status_message(&mut self, text: String) {
        let time = chrono::Local::now().format("%H:%M").to_string();
        log::debug!("Status: {text}");
        self.messages.push((time, text));
        if self.messages.len() > MAX_MESSAGES {
            self.messages.remove(0);
        }
    }

    /// One thin line at the bottom: the latest message (earlier ones on hover) and, on the right, what runs in
    /// the background (final transcripts and their queue).
    pub(super) fn status_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let small = |t: &str| RichText::new(t).size(12.0).color(p.muted);
        ui.horizontal(|ui| {
            ui.set_min_height(18.0);
            let background = self.core.background_status();
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                // A playback runs on until stopped, also when its paragraph is scrolled away: stop it here.
                if let Some(at) = crate::playback::playing_at() {
                    if ui.small_button("⏹ Stop").on_hover_text("Stop the playback").clicked() {
                        crate::playback::stop();
                    }
                    ui.label(small(&format!("▶ Playing from {}", at.format("%H:%M:%S"))));
                    ui.add_space(12.0);
                }
                if let Some(b) = &background {
                    let waiting = b.contains("paused");
                    if !waiting {
                        ui.add(egui::Spinner::new().size(11.0));
                    }
                    ui.add(Label::new(small(b)).truncate()).on_hover_text(b);
                    ui.ctx().request_repaint_after(std::time::Duration::from_secs(1));
                    ui.add_space(12.0);
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let Some((time, text)) = self.messages.last() else { return };
                    let r = ui.add(Label::new(small(&format!("{time}  {text}"))).truncate());
                    if self.messages.len() > 1 {
                        let history: Vec<String> = self.messages.iter().rev().take(20).map(|(t, m)| format!("{t}  {m}")).collect();
                        r.on_hover_text(history.join("\n"));
                    } else {
                        r.on_hover_text(text.as_str());
                    }
                });
            });
        });
    }

    /// Field for written notes; Enter adds the note to the transcript. Above it, after a correction, the offer
    /// to add new names and terms to the vocabulary.
    pub(super) fn note_bar(&mut self, ui: &mut egui::Ui) {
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

    pub(super) fn bottom_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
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
                // A loaded transcript is summarized itself, not the (empty) live one.
                self.core.summarize(self.viewing.clone(), false);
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
}
