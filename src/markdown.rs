//! Minimal Markdown display for Claude's output: #/## headings, - bullets, **bold**, | tables |, [links](url) as
//! text.

use eframe::egui::{self, Color32, FontFamily, FontId, RichText, text::LayoutJob};
use regex::Regex;

use crate::theme;

pub fn show(ui: &mut egui::Ui, text: &str, size: f32, color: Color32) {
    let link = Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap();
    let bullet = Regex::new(r"^[-*]\s+").unwrap();
    let mut table: Vec<Vec<String>> = Vec::new();
    let mut tables = 0;
    for line in text.lines().chain(std::iter::once("")) {
        let stripped = link.replace_all(line.trim(), "$1").into_owned();
        // Table rows are collected and shown together once the table ends.
        if stripped.starts_with('|') {
            let cells: Vec<String> = stripped.trim_matches('|').split('|').map(|c| c.trim().to_string()).collect();
            let rule = cells.iter().all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')));
            if !rule {
                table.push(cells);
            }
            continue;
        }
        if !table.is_empty() {
            show_table(ui, &std::mem::take(&mut table), size, color, tables);
            tables += 1;
        }
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('#') {
            let level = stripped.chars().take_while(|c| *c == '#').count();
            let heading = stripped.trim_start_matches('#').trim();
            ui.add_space(if level == 1 { 6.0 } else { 8.0 });
            ui.label(RichText::new(heading).font(FontId::new(size + if level == 1 { 6.0 } else { 3.0 }, theme::bold())).color(color));
            continue;
        }
        let (prefix, body) = if bullet.is_match(&stripped) {
            ("•  ", bullet.replace(&stripped, "").into_owned())
        } else {
            ("", stripped)
        };
        ui.add(egui::Label::new(inline(prefix, &body, size, color, false)).wrap());
    }
}

/// A line of text with **bold** parts (all bold if `bold`), after an optional prefix such as a bullet.
fn inline(prefix: &str, body: &str, size: f32, color: Color32, bold: bool) -> LayoutJob {
    let mut job = LayoutJob::default();
    let normal = egui::TextFormat::simple(FontId::new(size, if bold { theme::bold() } else { FontFamily::Proportional }), color);
    let strong = egui::TextFormat::simple(FontId::new(size, theme::bold()), color);
    job.append(prefix, if prefix.is_empty() { 0.0 } else { 6.0 }, normal.clone());
    for (i, part) in body.split("**").enumerate() {
        job.append(part, 0.0, if i % 2 == 1 { strong.clone() } else { normal.clone() });
    }
    job
}

/// A Markdown table: the first row as bold headings, columns sharing the width.
fn show_table(ui: &mut egui::Ui, rows: &[Vec<String>], size: f32, color: Color32, n: usize) {
    let columns = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
    let width = ((ui.available_width() - 16.0 * columns as f32) / columns as f32).max(60.0);
    ui.add_space(4.0);
    egui::Grid::new(("md-table", n)).striped(true).spacing([16.0, 6.0]).max_col_width(width).show(ui, |ui| {
        for (i, row) in rows.iter().enumerate() {
            for c in 0..columns {
                let cell = row.get(c).map(String::as_str).unwrap_or("");
                ui.add(egui::Label::new(inline("", cell, size, color, i == 0)).wrap());
            }
            ui.end_row();
        }
    });
    ui.add_space(4.0);
}
