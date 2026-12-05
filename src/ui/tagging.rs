//! Tags on paragraphs: the chips and tag button on a paragraph, the picker, and the tag browser that finds
//! tagged paragraphs in all transcripts.

use super::*;
use super::transcript::EntryAction;

impl LiveApp {
    /// The transcript file shown: a loaded one, else the live one.
    fn shown_transcript(&self) -> PathBuf {
        self.viewing.clone().unwrap_or_else(|| self.core.writer.path())
    }

    /// Reads the tags of the transcript shown.
    pub(super) fn reload_tags(&mut self) {
        self.tags.clear();
        for (time, tag) in crate::tags::read(&self.shown_transcript()) {
            self.tags.entry(time).or_default().push(tag);
        }
    }

    pub(super) fn has_tag(&self, time: &str, tag: &str) -> bool {
        self.tags.get(time).is_some_and(|v| v.iter().any(|t| t.eq_ignore_ascii_case(tag)))
    }

    /// Adds a tag to the paragraph at `time`, or removes it if it has it. Saved at once (`<transcript>.tags`);
    /// a loaded transcript's Obsidian note follows (the live one's is kept in step anyway).
    pub(super) fn toggle_tag(&mut self, time: &str, tag: &str) {
        let path = self.shown_transcript();
        let mut all = crate::tags::read(&path); // the file, not the window: lines cleared from the window keep theirs
        let had = all.iter().any(|(t, g)| t == time && g.eq_ignore_ascii_case(tag));
        if had {
            all.retain(|(t, g)| !(t == time && g.eq_ignore_ascii_case(tag)));
        } else {
            let tag = self.tag_library.key_of(tag).unwrap_or_else(|| tag.to_string());
            all.push((time.to_string(), tag.clone()));
            self.tag_library.used(&tag);
        }
        if let Err(e) = crate::tags::write(&path, &all) {
            self.status_message(format!("Could not save the tags: {e}"));
            return;
        }
        log::info!("Tag {tag:?} {} at {time}", if had { "removed" } else { "added" });
        self.reload_tags();
        if self.viewing.is_some() {
            if let Some(folder) = self.core.obsidian_folder() {
                if let Err(e) = self.core.obsidian.refresh(&folder, &path) {
                    log::error!("Could not update the Obsidian note: {e}");
                }
            }
        }
    }

    /// The paragraph's tags as chips (click: where else it is used) and, while pointed at, the tag button.
    pub(super) fn tag_chips(&self, ui: &mut egui::Ui, index: usize, time: &str, p: &Palette, actions: &mut Vec<EntryAction>, tagging: &Option<TagEdit>) {
        let size = (self.px() - 3.0).max(9.0);
        for tag in self.tags.get(time).into_iter().flatten() {
            let chip = egui::Button::new(RichText::new(format!("#{tag}")).size(size).color(p.accent))
                .small()
                .fill(p.accent.gamma_multiply(0.12))
                .corner_radius(8.0);
            if ui.add(chip).on_hover_text("Find this tag in all transcripts").clicked() {
                actions.push(EntryAction::TagSearch(tag.clone()));
            }
        }
        let open = tagging.as_ref().is_some_and(|t| t.entry == index);
        if !open && self.hovered_entry == Some(index) {
            let b = ui.add(egui::Button::new(theme::icon(theme::ICON_TAG, "#").size(size).color(p.muted)).small().frame(false));
            if b.on_hover_text("Tag this paragraph").clicked() {
                actions.push(EntryAction::TagOpen(index));
            }
        }
    }

    /// The picker under a paragraph's name: a field for a new tag (Enter adds it) and the known tags to click
    /// (on = this paragraph has it). The typed text filters the known tags.
    pub(super) fn tag_picker(&self, ui: &mut egui::Ui, t: &mut TagEdit, p: &Palette, actions: &mut Vec<EntryAction>) {
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            let field = ui.add(egui::TextEdit::singleline(&mut t.text).hint_text("New tag, Enter adds it").desired_width(150.0));
            if t.focus {
                field.request_focus();
                t.focus = false;
            }
            if field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                actions.push(EntryAction::TagAdd);
            }
            let filter = t.text.trim().trim_start_matches('#').to_lowercase();
            let known = self.tag_library.list();
            let shown: Vec<&String> = known.iter().filter(|g| filter.is_empty() || g.to_lowercase().contains(&filter)).take(30).collect();
            for tag in shown {
                let on = self.has_tag(&t.time, tag);
                if ui.selectable_label(on, format!("#{tag}")).on_hover_text(if on { "Remove from this paragraph" } else { "Add to this paragraph" }).clicked() {
                    actions.push(EntryAction::TagToggle(t.time.clone(), tag.clone()));
                }
            }
            if known.is_empty() {
                ui.label(RichText::new("Tags you use are remembered here").size(11.0).color(p.muted));
            }
            if ui.small_button("Done").clicked() || ui.input(|i| i.key_pressed(Key::Escape)) {
                actions.push(EntryAction::TagClose);
            }
        });
        ui.add_space(2.0);
    }

    /// Opens the tag browser, showing where `tag` is used if given.
    pub(super) fn open_tag_browser(&mut self, tag: Option<String>) {
        let dir = self.core.writer.directory().clone();
        let mut all = crate::tags::all_tags(&dir);
        // Remembered tags not used in any transcript any more are listed too (with 0).
        for t in self.tag_library.list() {
            if !all.iter().any(|(a, _)| a.eq_ignore_ascii_case(&t)) {
                all.push((t, 0));
            }
        }
        let hits = tag.as_deref().map(|t| crate::tags::search(&dir, t)).unwrap_or_default();
        self.tag_browser = Some(TagBrowser { all, selected: tag, hits });
    }

    /// The tag browser window: tags with how often they are used; the chosen tag's paragraphs in all
    /// transcripts, newest first; clicking one shows it.
    pub(super) fn tags_window(&mut self, ctx: &egui::Context, p: &Palette) {
        let dir = self.core.writer.directory().clone();
        let Some(b) = &mut self.tag_browser else { return };
        let (mut open, mut pick, mut jump) = (true, None, None);
        // At the right, so the transcript stays visible beside it when a paragraph is shown.
        egui::Window::new("Tags")
            .open(&mut open)
            .default_size([360.0, 380.0])
            .default_pos(ctx.content_rect().right_top() + egui::vec2(-372.0, 96.0))
            .collapsible(false)
            .show(ctx, |ui| {
            if b.all.is_empty() {
                ui.label("No tags yet. Point at a paragraph and click its tag button to tag it.");
                return;
            }
            ui.horizontal_wrapped(|ui| {
                for (tag, n) in &b.all {
                    let on = b.selected.as_deref().is_some_and(|s| s.eq_ignore_ascii_case(tag));
                    if ui.selectable_label(on, format!("#{tag}  {n}")).clicked() {
                        pick = Some(tag.clone());
                    }
                }
            });
            ui.separator();
            match &b.selected {
                None => {
                    ui.label(RichText::new("Choose a tag to see the paragraphs that have it.").color(p.muted));
                }
                Some(tag) if b.hits.is_empty() => {
                    ui.label(RichText::new(format!("#{tag} is not used in any transcript.")).color(p.muted));
                }
                Some(_) => {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        let mut last_folder = String::new();
                        for hit in &b.hits {
                            let folder = hit.transcript.parent().and_then(|f| f.file_name()).map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
                            if folder != last_folder {
                                ui.add_space(6.0);
                                ui.label(RichText::new(&folder).strong());
                                last_folder = folder;
                            }
                            let text: String = hit.text.chars().take(160).collect();
                            let line = format!("[{}] {}: {text}", hit.time, hit.label);
                            let r = ui.add(Label::new(RichText::new(line)).sense(Sense::click()).wrap());
                            if r.hovered() {
                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                            }
                            if r.on_hover_text("Show this paragraph").clicked() {
                                jump = Some(hit.clone());
                            }
                        }
                    });
                }
            }
        });
        if let Some(tag) = pick {
            b.hits = crate::tags::search(&dir, &tag);
            b.selected = Some(tag);
        }
        if !open {
            self.tag_browser = None;
        }
        if let Some(hit) = jump {
            self.jump_to(ctx, hit);
        }
    }

    /// Shows a tagged paragraph: in the window if its transcript is shown, else the transcript is loaded
    /// (read-only); while recording, another transcript can't be loaded, so its file is opened instead.
    fn jump_to(&mut self, ctx: &egui::Context, hit: crate::tags::Hit) {
        let shown = self.shown_transcript();
        if shown != hit.transcript {
            if self.core.started() {
                self.status_message("Recording: stop it (⏹) to show another transcript here; its file was opened instead".into());
                crate::shell_open(&hit.transcript);
                return;
            }
            self.open_previous(ctx, hit.transcript.clone());
        }
        let at = self.entries.iter().position(|e| matches!(e, Entry::Line { time, .. } if *time == hit.time));
        if let Some(i) = at {
            self.scroll_to = Some(i);
            self.current_match = Some((i, 0));
        }
    }
}
