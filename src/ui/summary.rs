//! Claude's answers panel and the summary windows.

use super::*;

impl LiveApp {
    pub(super) fn answers_panel(&mut self, ui: &mut egui::Ui, p: &Palette) {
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

    pub(super) fn summary_windows(&mut self, ctx: &egui::Context, p: &Palette) {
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
