//! Word version of a summary: the same small Markdown subset Claude's summaries use (# headings, - bullets,
//! **bold**, | tables |, [links](url) as text), written as a .docx with the `docx-rs` library.

use std::path::Path;

use anyhow::{Context, Result};
use docx_rs::{Docx, Paragraph, Run, Table, TableCell, TableRow};
use regex::Regex;

/// A paragraph of runs, with **bold** parts (all bold if `bold`), at `size` half-points.
fn runs(text: &str, size: usize, bold: bool) -> Paragraph {
    let mut p = Paragraph::new();
    for (i, part) in text.split("**").enumerate() {
        if part.is_empty() {
            continue;
        }
        let mut r = Run::new().add_text(part).size(size);
        if bold || i % 2 == 1 {
            r = r.bold();
        }
        p = p.add_run(r);
    }
    p
}

fn table(rows: &[Vec<String>]) -> Table {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(1);
    Table::new(
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                TableRow::new(
                    (0..columns)
                        .map(|c| TableCell::new().add_paragraph(runs(row.get(c).map(String::as_str).unwrap_or(""), 21, i == 0)))
                        .collect(),
                )
            })
            .collect(),
    )
}

/// The document for a Markdown summary.
pub fn build(markdown: &str) -> Docx {
    let link = Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap();
    let bullet = Regex::new(r"^[-*]\s+").unwrap();
    let mut doc = Docx::new().default_size(21);
    let mut rows: Vec<Vec<String>> = Vec::new();
    for line in markdown.lines().chain(std::iter::once("")) {
        let line = link.replace_all(line.trim(), "$1").into_owned();
        if line.starts_with('|') {
            let cells: Vec<String> = line.trim_matches('|').split('|').map(|c| c.trim().to_string()).collect();
            if !cells.iter().all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))) {
                rows.push(cells);
            }
            continue;
        }
        if !rows.is_empty() {
            doc = doc.add_table(table(&std::mem::take(&mut rows))).add_paragraph(Paragraph::new());
        }
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            let level = line.chars().take_while(|c| *c == '#').count();
            let text = line.trim_start_matches('#').trim().replace("**", "");
            doc = doc.add_paragraph(runs(&text, if level == 1 { 32 } else { 26 }, true));
        } else if bullet.is_match(&line) {
            doc = doc.add_paragraph(runs(&format!("•  {}", bullet.replace(&line, "")), 21, false));
        } else if line != "---" {
            doc = doc.add_paragraph(runs(&line, 21, false));
        }
    }
    doc
}

pub fn write(markdown: &str, path: &Path) -> Result<()> {
    let file = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    build(markdown).build().pack(file).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_summary_becomes_a_word_document() {
        let path = std::env::temp_dir().join(format!("verba-summary-{}.docx", std::process::id()));
        let md = "# Summary of x.txt\n\n## Decisions\n- Go-live in **December**\n\n## Action items\n| Who | What |\n|---|---|\n| Hanna | Send the [report](https://example.invalid) |\n";
        super::write(md, &path).unwrap();
        // A .docx is a zip with the text in word/document.xml.
        let mut zip = zip::ZipArchive::new(std::fs::File::open(&path).unwrap()).unwrap();
        let mut xml = String::new();
        std::io::Read::read_to_string(&mut zip.by_name("word/document.xml").unwrap(), &mut xml).unwrap();
        for text in ["Summary of x.txt", "Decisions", "December", "Hanna", "Send the report", "w:tbl"] {
            assert!(xml.contains(text), "{text} missing");
        }
        assert!(!xml.contains("**") && !xml.contains("|---"));
        let _ = std::fs::remove_file(&path);
    }
}
