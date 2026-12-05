//! The transcript itself: drawing the paragraphs and editing them (rename, edit, remove, notes).

use super::*;

/// Names and terms a correction introduced, worth adding to the Whisper vocabulary: new words (not in the old
/// text) that are capitalised other than at the start of a sentence, or contain a digit or an inner capital
/// ("SAP", "Kubernetes", "Q3", "iPhone"). Words already in `vocabulary` (comma-separated) are left out.
pub(super) fn vocabulary_candidates(old: &str, new: &str, vocabulary: &str) -> Vec<String> {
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
pub(super) fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Case-insensitive matches as byte ranges.
pub(super) fn find_all(hay: &str, needle: &str) -> Vec<(usize, usize)> {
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

pub(super) enum EntryAction {
    Rename(usize, String, String),
    CommitRename { only_line: bool },
    CancelRename,
    Edit(usize),
    CommitEdit,
    CancelEdit,
    Remove(usize),
    Undo,
    /// Play the recording from this time of day on (until stopped).
    Play(String),
    /// Open the tag picker on a paragraph; add or remove a tag (paragraph time, tag); add the typed tag; close.
    TagOpen(usize),
    TagToggle(String, String),
    TagAdd,
    TagClose,
    /// Show where a tag is used, in all transcripts.
    TagSearch(String),
    Ask(String, String, String),
}

/// Speaker id for a label read back from a saved transcript: the fixed ones keep their colours.
fn saved_speaker_id(label: &str) -> String {
    match label {
        "Me" => "me".into(),
        "Them" => "them".into(),
        l if l == crate::app::NOTE_LABEL => NOTE_ID.into(),
        l => format!("saved:{l}"),
    }
}

impl LiveApp {
    /// Load transcript (⋯ menu): shows a saved transcript (corrections go to its file), the way it looked while recording: its paragraphs in order with the
    /// speakers' names and colours, notes and bookmarks, screenshots as thumbnails and Claude's answers.
    pub(super) fn open_previous(&mut self, ctx: &egui::Context, path: PathBuf) {
        let lines = match crate::writer::read_transcript(&path) {
            Ok(l) => l,
            Err(e) => {
                self.status_message(format!("Could not open {}: {e}", crate::file_name(&path)));
                return;
            }
        };
        self.clear();
        self.cards.clear();
        self.speakers.retain(|id, _| FIXED_IDS.contains(&id.as_str()));
        let name = crate::file_name(&path);
        self.status_message(format!("{name} loaded: changes are saved to it. Press ● to record a new transcript."));
        let folder = path.parent().map(PathBuf::from).unwrap_or_default();
        let times: Vec<Option<chrono::NaiveTime>> =
            lines.iter().map(|l| chrono::NaiveTime::parse_from_str(&l.time, "%H:%M:%S").ok()).collect();
        for (i, l) in lines.iter().enumerate() {
            let Some(start) = times[i] else { continue };
            if l.label == "Screenshot" {
                let shot = folder.join(&l.text);
                let thumb = crate::screenshots::saved_thumbnail(&shot).map(|(size, rgba)| {
                    let image = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                    ctx.load_texture(format!("shot {}", shot.display()), image, egui::TextureOptions::LINEAR)
                });
                self.entries.push(Entry::Shot { time: l.time.clone(), path: shot, thumb });
                continue;
            }
            // How long it was spoken isn't saved: until the next paragraph, at most 30 s (for playing it back).
            let next = times[i + 1..].iter().flatten().next();
            let seconds = next.map_or(10.0, |n| (*n - start).num_milliseconds() as f32 / 1000.0).clamp(1.0, 30.0);
            let id = saved_speaker_id(&l.label);
            self.ensure_speaker(&id, &l.label);
            let seconds = if id == NOTE_ID { 0.0 } else { seconds };
            self.entries.push(Entry::Line { time: l.time.clone(), start, seconds, speaker_id: id, text: l.text.clone() });
        }
        for (qid, (time, label, question, answer)) in crate::writer::read_answers(&path).into_iter().enumerate() {
            self.cards.push(Card { qid: u64::MAX - qid as u64, time, label, question, state: AnswerState::Done(answer) });
        }
        self.answers_visible = !self.cards.is_empty();
        self.has_audio = crate::playback::audio_for(&path).is_some();
        self.viewing = Some(path);
        self.reload_tags();
        self.scroll_to = Some(0);
    }

    /// Back from a loaded transcript to the live one (empty until something is recorded).
    pub(super) fn leave_view(&mut self) {
        if self.viewing.take().is_some() {
            self.clear();
            self.cards.clear();
            self.speakers.retain(|id, _| FIXED_IDS.contains(&id.as_str()));
            self.reload_tags();
        }
    }

    pub(super) fn find_next(&mut self) {
        // "#tag": the paragraphs with that tag.
        if let Some(tag) = self.search.trim().strip_prefix('#').and_then(crate::tags::normalize) {
            let matches: Vec<(usize, usize)> = (0..self.entries.len())
                .filter(|&i| matches!(&self.entries[i], Entry::Line { time, .. } if self.has_tag(time, &tag)))
                .map(|i| (i, 0))
                .collect();
            self.current_match = match self.current_match {
                Some(cur) => matches.iter().find(|m| **m > cur).or(matches.first()).copied(),
                None => matches.first().copied(),
            };
            self.scroll_to = self.current_match.map(|m| m.0);
            return;
        }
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

    pub(super) fn body_job(&self, text: &str, index: usize, p: &Palette) -> LayoutJob {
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
    pub(super) fn entry_ui(
        &self,
        ui: &mut egui::Ui,
        index: usize,
        p: &Palette,
        actions: &mut Vec<EntryAction>,
        rename: &mut Option<Rename>,
        edit: &mut Option<EditText>,
        tagging: &mut Option<TagEdit>,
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
                            // after both are drawn: a button wins over the focus loss.
                            let one = ui
                                .small_button("This paragraph")
                                .on_hover_text("Give only this paragraph to that name (Enter); the other lines keep theirs. The person is recognised by this name from now on.");
                            let all = voice.then(|| {
                                ui.small_button("All lines")
                                    .on_hover_text("Rename this voice everywhere, earlier lines included; an existing name merges both voices")
                            });
                            // Pressing a button takes the focus from the field before the button reports its click
                            // (on release): that focus loss must not save as "this paragraph".
                            let on_button = one.hovered() || all.as_ref().is_some_and(|a| a.hovered());
                            if ui.input(|i| i.key_pressed(Key::Escape)) {
                                actions.push(EntryAction::CancelRename);
                            } else if all.is_some_and(|a| a.clicked()) {
                                actions.push(EntryAction::CommitRename { only_line: false });
                            } else if one.clicked() || (edit.lost_focus() && !on_button) {
                                actions.push(EntryAction::CommitRename { only_line: true });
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
                        // With a recording: click the time, or the ▶ shown while the pointer is over the
                        // paragraph, to hear that moment (again to stop).
                        let t = ui.add(Label::new(time_text).sense(Sense::click()).selectable(false));
                        if t.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        let mut play = t.on_hover_text("Play the recording from here on (click again, or ⏹, to stop)").clicked();
                        let playing = chrono::NaiveTime::parse_from_str(time, "%H:%M:%S").ok().is_some_and(|t| crate::playback::playing_at() == Some(t));
                        if playing || self.hovered_entry == Some(index) {
                            let (icon, tip) = if playing {
                                (theme::icon(theme::ICON_STOP, "⏹"), "Stop playback")
                            } else {
                                (theme::icon(theme::ICON_PLAY, "▶"), "Play the recording from this paragraph on, until you stop it")
                            };
                            let b = ui.add(egui::Button::new(icon.size((self.px() - 3.0).max(9.0)).color(p.muted)).small().frame(false));
                            play |= b.on_hover_text(tip).clicked();
                        }
                        if play {
                            actions.push(EntryAction::Play(time.clone()));
                        }
                    } else {
                        ui.label(time_text);
                    }
                    self.tag_chips(ui, index, time, p, actions, tagging);
                });
                let indent = avatar + 12.0;
                egui::Frame::NONE.inner_margin(Margin { left: indent as i8, ..Default::default() }).show(ui, |ui| {
                    if let Some(t) = tagging.as_mut().filter(|t| t.entry == index) {
                        self.tag_picker(ui, t, p, actions);
                    }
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

    pub(super) fn transcript(&mut self, ui: &mut egui::Ui, p: &Palette) {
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
        let mut tagging = self.tagging.take();
        let mut hovered = None;
        let generation = self.core.writer.generation();
        if self.viewing.is_none() && generation != self.tags_generation {
            self.tags_generation = generation;
            self.reload_tags();
        }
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
                    let resp = ui.scope(|ui| self.entry_ui(ui, i, p, &mut actions, &mut rename, &mut edit, &mut tagging)).response;
                    self.heights[i] = resp.rect.height();
                    if resp.contains_pointer() {
                        hovered = Some(i);
                    }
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
        self.tagging = tagging;
        self.hovered_entry = hovered;
        if self.viewing.is_some() {
            // A loaded transcript can be edited, renamed, redacted, tagged and listened to; its changes go to its
            // file. Asking Claude works on the live call only.
            actions.retain(|a| !matches!(a, EntryAction::Ask(..)));
        }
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
                EntryAction::Play(time) => {
                    let at = chrono::NaiveTime::parse_from_str(&time, "%H:%M:%S");
                    let audio = match &self.viewing {
                        Some(t) => crate::playback::audio_for(t),
                        None => self.core.writer.audio_path(),
                    };
                    if let (Some(audio), Ok(at)) = (audio, at) {
                        crate::playback::toggle(self.core.clone(), audio, at);
                    }
                }
                EntryAction::TagOpen(entry) => {
                    if let Some(Entry::Line { time, .. }) = self.entries.get(entry) {
                        self.tagging = Some(TagEdit { entry, time: time.clone(), text: String::new(), focus: true });
                    }
                }
                EntryAction::TagToggle(time, tag) => self.toggle_tag(&time, &tag),
                EntryAction::TagAdd => {
                    let typed = self.tagging.as_mut().map(|t| (t.time.clone(), std::mem::take(&mut t.text)));
                    if let Some((time, text)) = typed {
                        if let Some(tag) = crate::tags::normalize(&text) {
                            if !self.has_tag(&time, &tag) {
                                self.toggle_tag(&time, &tag);
                            }
                        }
                        if let Some(t) = self.tagging.as_mut() {
                            t.focus = true;
                        }
                    }
                }
                EntryAction::TagClose => self.tagging = None,
                EntryAction::TagSearch(tag) => self.open_tag_browser(Some(tag)),
                EntryAction::Ask(time, label, text) => {
                    self.commit_removal(); // a removed paragraph must not reach Claude
                    self.answers_visible = true;
                    self.core.ask(&time, &label, &text);
                }
            }
        }
    }

    /// Names a voice (an existing name merges both) and updates every line already shown.
    pub(super) fn apply_rename(&mut self, speaker_id: &str, name: &str) {
        let name = name.trim();
        let old_name = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
        if name.is_empty() || old_name == name {
            return;
        }
        if let Some(path) = self.viewing.clone() {
            // A loaded transcript: its lines get the new name in its file; voices are not touched.
            if let Err(e) = crate::writer::rename_in(&path, &old_name, name) {
                self.status_message(format!("Could not save the change: {e}"));
                return;
            }
            let target = saved_speaker_id(name);
            self.relabel(speaker_id, &target, name.to_string());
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
    pub(super) fn ensure_speaker(&mut self, id: &str, name: &str) -> &mut SpeakerUi {
        let count = self.speakers.keys().filter(|k| !FIXED_IDS.contains(&k.as_str())).count();
        let sp = self.speakers.entry(id.to_string()).or_insert_with(|| SpeakerUi { name: String::new(), color_index: count });
        if sp.name != name {
            sp.name = name.to_string();
        }
        sp
    }

    /// One entry changed: only it is measured again on the next frame.
    pub(super) fn invalidate(&mut self, entry: usize) {
        if let Some(h) = self.heights.get_mut(entry) {
            *h = f32::NAN;
        }
    }

    /// A paragraph's text edited in place; an emptied paragraph is left as it was (Remove redacts).
    pub(super) fn apply_edit(&mut self, entry: usize, new_text: &str) {
        // One paragraph is one line in the file: line breaks typed with Shift+Enter become spaces there.
        let new_text = one_line(new_text);
        let Some(Entry::Line { time, speaker_id, text, .. }) = self.entries.get(entry) else { return };
        if new_text.is_empty() || new_text == *text {
            return;
        }
        let label = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
        match &self.viewing {
            Some(path) => {
                if let Err(e) = crate::writer::edit_line_in(path, time, &label, text, &new_text) {
                    self.status_message(format!("Could not save the change: {e}"));
                    return;
                }
                log::info!("Line {time} [{label}] edited in {}", crate::file_name(path));
            }
            None => self.core.edit_line(time, &label, text, &new_text),
        }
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
    pub(super) fn remove_entry(&mut self, mut entry: usize) {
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
    pub(super) fn undo_removal(&mut self) {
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
    pub(super) fn commit_removal(&mut self) -> Option<usize> {
        let (entry, _) = self.pending_removal.take()?;
        let Some(Entry::Removed(line)) = self.entries.get(entry) else { return None };
        if let Entry::Line { time, start, seconds, speaker_id, text } = line.as_ref() {
            let label = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
            match &self.viewing {
                Some(path) => match crate::writer::remove_line_in(path, time, *start, *seconds, &label, text) {
                    Ok(()) => log::info!("Line {time} [{label}] removed from {}", crate::file_name(path)),
                    Err(e) => log::error!("Could not update {}: {e}", path.display()),
                },
                None => self.core.remove_line(time, *start, *seconds, &label, text),
            }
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
    pub(super) fn add_note_text(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        let time = self.core.add_note(&text);
        self.ensure_speaker(NOTE_ID, crate::app::NOTE_LABEL);
        let start = chrono::Local::now().time();
        self.entries.push(Entry::Line { time, start, seconds: 0.0, speaker_id: NOTE_ID.to_string(), text });
    }

    /// "This line": gives one paragraph to another name, without touching the voice it was identified as.
    pub(super) fn apply_line_rename(&mut self, entry: usize, name: &str) {
        let name = name.trim();
        let Some(Entry::Line { time, start, seconds, speaker_id, text }) = self.entries.get(entry) else { return };
        let old_name = self.speakers.get(speaker_id).map(|s| s.name.clone()).unwrap_or_default();
        if name.is_empty() || old_name == name {
            return;
        }
        let (time, start, seconds, text) = (time.clone(), *start, *seconds, text.clone());
        if let Some(path) = self.viewing.clone() {
            // A loaded transcript: this line gets the name in its file; voices are not touched.
            let shown = self.speakers.values().find(|s| s.name.to_lowercase() == name.to_lowercase()).map(|s| s.name.clone());
            let final_name = shown.unwrap_or_else(|| name.to_string());
            if let Err(e) = crate::writer::rename_line_in(&path, &time, &old_name, &text, &final_name) {
                self.status_message(format!("Could not save the change: {e}"));
                return;
            }
            let target = saved_speaker_id(&final_name);
            self.ensure_speaker(&target, &final_name);
            if let Some(Entry::Line { speaker_id, .. }) = self.entries.get_mut(entry) {
                *speaker_id = target;
            }
            self.invalidate(entry);
            return;
        }
        let (mut target, mut final_name) = self.speaker_for_name(name, "");
        if final_name == old_name {
            return;
        }
        // A name nobody has yet: a named voice from this paragraph, so the person keeps the name from now on.
        let mut created = false;
        if target.starts_with(LINE_LABEL) && self.viewing.is_none() {
            if let Some((id, n)) = self.core.voice_from_line(name, start, seconds) {
                (target, final_name, created) = (id, n, true);
            }
        }
        self.core.rename_line(&time, &old_name, &text, &final_name);
        if !target.starts_with(LINE_LABEL) && !created {
            self.core.confirm_voice(&target, start, seconds); // a known voice learns from the correction
        }
        self.ensure_speaker(&target, &final_name);
        if let Some(Entry::Line { speaker_id, .. }) = self.entries.get_mut(entry) {
            *speaker_id = target;
        }
        self.invalidate(entry);
    }

    /// The speaker a typed name refers to (case-insensitive): a known voice, a speaker in the window, or a new
    /// label for lines named by hand. `except` is left out of the search.
    pub(super) fn speaker_for_name(&self, name: &str, except: &str) -> (String, String) {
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
    pub(super) fn relabel(&mut self, old_id: &str, surviving: &str, final_name: String) {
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
