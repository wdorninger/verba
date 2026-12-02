//! Small widgets in the Windows 11 look.

use super::*;

/// Windows 11 style toggle switch with a label.
pub(super) fn switch(ui: &mut egui::Ui, on: &mut bool, label: &str, p: &Palette) -> egui::Response {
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

pub(super) fn accent_button(ui: &mut egui::Ui, text: &str, p: &Palette, enabled: bool) -> egui::Response {
    ui.add_enabled(enabled, egui::Button::new(RichText::new(text).color(p.on_accent)).fill(p.accent))
}
