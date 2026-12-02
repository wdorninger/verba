//! Cleaning up what Whisper returns: invented phrases and annotations, repetition loops, over-compressible
//! text, and the loudness checks that tell the user's speech from headset leakage.

use std::collections::VecDeque;

use crate::whisper::Part;

/// Segments Whisper invents on their own at the end of a chunk (over the trailing silence), more often when
/// it was given the previous text as context: "And so on." stood alone at the end of line after line of a
/// real call (16 times in 30 min with context, 6 without; never in the final transcript).
const INVENTED_SEGMENTS: &[&str] = &["and so on", "and so forth", "etc", "et cetera", "and so on and so forth"];

fn is_invented_segment(text: &str) -> bool {
    let t = text.trim().trim_end_matches(['.', ',', '!', '…']).trim().to_lowercase();
    INVENTED_SEGMENTS.contains(&t.as_str())
}

/// Phrases Whisper tends to invent on near-silent audio.
const HALLUCINATIONS: &[&str] = &[
    "thank you.",
    "thanks for watching!",
    "thank you for watching.",
    "you",
    "untertitel im auftrag des zdf, 2017",
    "untertitel der amara.org-community",
    "vielen dank.",
    "danke.",
    "bis zum nächsten mal.",
];

/// Whisper's non-speech annotations, invented on noise or silence: "[INAUDIBLE]", "(chattering)", "(Pausa)",
/// "*music*", "♪ ♪", or nothing but punctuation.
pub(crate) fn is_annotation(text: &str) -> bool {
    let t = text.trim();
    let enclosed = |open: char, close: char| t.starts_with(open) && t.ends_with(close) && !t[1..].contains(open);
    enclosed('[', ']')
        || enclosed('(', ')')
        || (t.len() > 1 && t.starts_with('*') && t.ends_with('*'))
        || !t.chars().any(|c| c.is_alphanumeric())
        || t.chars().all(|c| c == '♪' || c == '♫' || !c.is_alphanumeric())
}

/// A word or phrase repeated more often than this in a row is a Whisper loop ("no, no, no, …"), not speech.
const MAX_REPEATS: usize = 3;

fn word_key(w: &str) -> String {
    w.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Reduces phrases of 1–4 words repeated more than `MAX_REPEATS` times in a row to one occurrence.
/// Returns the text and whether anything was removed.
pub(crate) fn collapse_repeats(text: &str) -> (String, bool) {
    let mut words: Vec<&str> = text.split_whitespace().collect();
    let mut changed = false;
    for n in 1..=4 {
        let keys: Vec<String> = words.iter().map(|w| word_key(w)).collect();
        let mut out: Vec<&str> = Vec::with_capacity(words.len());
        let mut i = 0;
        while i < words.len() {
            let mut reps = 1;
            if i + n <= words.len() && keys[i..i + n].iter().any(|k| !k.is_empty()) {
                while i + (reps + 1) * n <= words.len() && keys[i + reps * n..i + (reps + 1) * n] == keys[i..i + n] {
                    reps += 1;
                }
            }
            if reps > MAX_REPEATS {
                out.extend_from_slice(&words[i..i + n]);
                i += reps * n;
                changed = true;
            } else {
                out.push(words[i]);
                i += 1;
            }
        }
        words = out;
    }
    (words.join(" "), changed)
}

/// Drops Whisper's non-speech annotations and the phrases it invents on near-silent audio, and cuts
/// repetition loops (also across segments). Returns the parts and whether a loop was cut.
pub(crate) fn clean_parts(mut parts: Vec<Part>) -> (Vec<Part>, bool) {
    parts.retain(|p| !is_annotation(&p.2) && !is_invented_segment(&p.2));
    let joined = parts.iter().map(|p| p.2.as_str()).collect::<Vec<_>>().join(" ").to_lowercase();
    if HALLUCINATIONS.contains(&joined.as_str()) {
        return (Vec::new(), false);
    }
    let mut shortened = false;
    for p in &mut parts {
        let (text, changed) = collapse_repeats(&p.2);
        if changed {
            log::info!("Cut a repetition loop: {:.80}…", p.2);
            p.2 = text;
            shortened = true;
        }
    }
    // The same segment again and again ("Thank you." "Thank you." …): keep the first. Short runs (up to
    // MAX_REPEATS) are real speech ("Yes." "Yes.").
    let mut out: Vec<Part> = Vec::with_capacity(parts.len());
    let mut i = 0;
    while i < parts.len() {
        let key = word_key(&parts[i].2);
        let run = parts[i..].iter().take_while(|p| word_key(&p.2) == key).count();
        if run > MAX_REPEATS {
            let mut kept = parts[i].clone();
            kept.1 = parts[i + run - 1].1; // the kept segment spans the repeats
            out.push(kept);
            shortened = true;
        } else {
            out.extend_from_slice(&parts[i..i + run]);
        }
        i += run;
    }
    // Whisper's own garbage test: text that compresses extremely well is repetitive nonsense.
    let before = out.len();
    out.retain(|p| compression_ratio(&p.2) <= MAX_COMPRESSION_RATIO);
    if out.len() < before {
        log::info!("Dropped {} repetitive segment(s)", before - out.len());
        shortened = true;
    }
    (out, shortened)
}

/// Whisper (and faster-whisper) treat output above this as a failed decode.
const MAX_COMPRESSION_RATIO: f64 = 2.4;

/// Text length divided by its zlib-compressed length; short texts don't compress and score low.
pub(crate) fn compression_ratio(text: &str) -> f64 {
    use std::io::Write;
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let _ = z.write_all(text.as_bytes());
    let compressed = z.finish().map(|v| v.len()).unwrap_or(1).max(1);
    text.len() as f64 / compressed as f64
}

/// Loudness of the speech in a chunk: the 90th percentile of its 30 ms frame levels.
pub(crate) fn speech_level(audio: &[f32]) -> f32 {
    let mut levels: Vec<f32> = audio
        .chunks(480)
        .filter(|f| f.len() == 480)
        .map(|f| (f.iter().map(|v| v * v).sum::<f32>() / f.len() as f32).sqrt())
        .collect();
    if levels.is_empty() {
        return 0.0;
    }
    levels.sort_by(f32::total_cmp);
    levels[(levels.len() * 9 / 10).min(levels.len() - 1)]
}

/// Remembers how loud the user speaks into the mic (chunks without call audio at the same time), so a quiet
/// mic chunk while others speak can be recognised as leakage or noise.
#[derive(Default)]
pub(crate) struct MicLevel {
    recent: VecDeque<f32>,
}

impl MicLevel {
    const KEEP: usize = 30;
    const MIN: usize = 5;

    pub fn add(&mut self, level: f32) {
        if self.recent.len() == Self::KEEP {
            self.recent.pop_front();
        }
        self.recent.push_back(level);
    }

    pub fn median(&self) -> Option<f32> {
        if self.recent.len() < Self::MIN {
            return None;
        }
        let mut v: Vec<f32> = self.recent.iter().copied().collect();
        v.sort_by(f32::total_cmp);
        Some(v[v.len() / 2])
    }

    /// True when a mic chunk overlapping call audio is too quiet to be the user speaking.
    pub fn is_leak(&self, level: f32, overlap: f64, ratio: f64) -> bool {
        ratio > 0.0 && overlap >= 0.5 && self.median().is_some_and(|m| (level as f64) < ratio * m as f64)
    }
}

/// The end of the text, about `max` characters, starting at a word.
pub(crate) fn tail(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        return text.to_string();
    }
    let start = text.char_indices().rev().nth(max - 1).map_or(0, |(i, _)| i);
    let rest = &text[start..];
    rest.split_once(' ').map_or(rest, |(_, r)| r).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filler_phrase_on_its_own_is_dropped() {
        let p = |t: &str| (0.0, 1.0, t.to_string());
        let (kept, _) = clean_parts(vec![p("We test the feeds."), p("And so on."), p("Etc.")]);
        assert_eq!(kept.iter().map(|k| k.2.as_str()).collect::<Vec<_>>(), ["We test the feeds."]);
        let (kept, _) = clean_parts(vec![p("The feeds, the prices and so on.")]);
        assert_eq!(kept.len(), 1, "said within a sentence: kept");
    }

    #[test]
    fn repetition_loops_are_cut() {
        use collapse_repeats;
        let loop_text = format!("Correct. Yes. No, no, but, {}", "but, ".repeat(200));
        let (t, changed) = collapse_repeats(&loop_text);
        assert!(changed);
        assert_eq!(t, "Correct. Yes. No, no, but,");
        let thanks = format!("Okay. {}", "Thank you. ".repeat(30));
        assert_eq!(collapse_repeats(&thanks).0, "Okay. Thank you.");
        for normal in ["No, no, no, that is wrong.", "Yes, yes. I agree.", "very very good", "one two one two"] {
            assert_eq!(collapse_repeats(normal), (normal.to_string(), false), "{normal}");
        }
        let parts: Vec<crate::whisper::Part> = (0..10).map(|i| (i as f32, i as f32 + 1.0, "Thank you.".to_string())).collect();
        let (kept, _) = clean_parts(parts);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, 10.0);
    }

    #[test]
    fn repetitive_text_compresses_too_well() {
        use compression_ratio;
        assert!(compression_ratio("Okay, so where on the SOI management I'll explain how does it happen.") < 2.4);
        assert!(compression_ratio(&"I think that is right. ".repeat(12)) > 2.4);
        let parts = vec![(0.0, 2.0, "We start on Monday.".to_string()), (2.0, 9.0, "I think that is right. I think that is fine. ".repeat(6))];
        let (kept, shortened) = clean_parts(parts);
        assert_eq!(kept.len(), 1);
        assert!(shortened);
    }

    #[test]
    fn quiet_mic_during_call_audio_is_leakage() {
        let mut m = MicLevel::default();
        assert!(!m.is_leak(0.001, 1.0, 0.3), "no baseline yet: keep");
        for _ in 0..10 {
            m.add(0.1);
        }
        assert!(m.is_leak(0.02, 0.8, 0.3), "quiet while the call talks");
        assert!(!m.is_leak(0.08, 0.8, 0.3), "the user talking over the call");
        assert!(!m.is_leak(0.02, 0.1, 0.3), "quiet but nobody else talking");
        assert!(!m.is_leak(0.02, 0.8, 0.0), "switched off");
    }

    #[test]
    fn previous_text_keeps_the_end() {
        let t = tail("one two three four five six", 12);
        assert_eq!(t, "five six");
        assert_eq!(tail("short", 200), "short");
    }

    #[test]
    fn drops_non_speech_annotations() {
        for t in ["[INAUDIBLE]", "(chattering)", "(Pausa)", "[ Inaudible ]", "*music*", "♪ ♪", "...", " - "] {
            assert!(is_annotation(t), "{t}");
        }
        for t in ["Can you hear me?", "(laughs) That was funny.", "Yes [Peter] said so", "OK"] {
            assert!(!is_annotation(t), "{t}");
        }
    }

}
