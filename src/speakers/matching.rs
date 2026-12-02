//! The decision rules of voice recognition: which known voice a voiceprint belongs to, when voices learn from a
//! sentence and when two voices turn out to be one person. Pure logic on voiceprints (no model, no files), so
//! the rules can be tested and replayed over a recording (`verba.exe --voices`).
//!
//! Measured on real calls (`--voices --scores`), two different people's sentences score 0.67–0.78 (median) and
//! up to ~0.9, the same person's 0.84–0.95: the bars are set from that, a doubtful match is "unclear" rather
//! than a guess, and only clear, long matches teach a voice, so a named voice never drifts towards someone else.
//! (Keeping several example voiceprints per voice and scoring by the closest ones was tried: it picks up the
//! high tail of other people's scores and merged voices, so each voice is just its average.)
//! (Taking out the voiceprint all voices of a call share was tried too: it acted like a higher threshold, with
//! fewer mix-ups but more splits, so it was left out.)

use std::collections::HashMap;

use crate::segmenter::Source;

/// Short chunks are attributed to whoever spoke on the source within this many seconds.
pub const RECENT_SECONDS: f64 = 10.0;
/// Caps the average's weight so a voice can keep adapting.
const MAX_COUNT: u32 = 50;
/// Two voices this close for one sentence: unclear, the neighbouring sentences decide.
const AMBIGUOUS: f32 = 0.05;
/// A long sentence this close below the threshold goes to the best voice (without teaching it) instead of
/// starting a new "Speaker N".
const GREY_ZONE: f32 = 0.05;
/// Short sentences score lower (less audio), so their bar is this much lower; they never create a voice.
const SHORT_DROP: f32 = 0.10;
/// Whoever spoke last on the source keeps the turn when within this of the best voice...
const STICKY_GAP: f32 = 0.04;
/// ...and no further than this below the bar.
const STICKY_FLOOR: f32 = 0.10;
/// Two unnamed voices are merged when their averages are this much above the threshold alike (a named voice
/// absorbs an unnamed one already at the threshold).
const UNNAMED_MERGE_EXTRA: f32 = 0.03;
pub fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn weighted(a: &[f32], wa: u32, b: &[f32], wb: u32) -> Vec<f32> {
    normalize(a.iter().zip(b).map(|(x, y)| x * wa as f32 + y * wb as f32).collect())
}

/// Whether the second-best voice is about as close as the best one.
fn close_second(scored: &[(usize, f32)]) -> bool {
    scored.len() >= 2 && scored[0].1 - scored[1].1 < AMBIGUOUS
}

#[derive(Clone)]
pub struct Speaker {
    pub id: String,
    pub name: String,
    /// Average voiceprint.
    pub centroid: Vec<f32>,
    pub count: u32,
    pub named: bool,
    /// Where the voice was first heard. Mic and speaker voices are kept apart, so a call participant is never
    /// matched to someone on the mic. `None` for voices saved by older versions: they match either source once.
    pub source: Option<Source>,
}

impl Speaker {
    pub fn new(id: String, name: String, emb: Vec<f32>, source: Option<Source>) -> Speaker {
        Speaker { id, name, centroid: emb, count: 1, named: false, source }
    }

    /// How alike a voiceprint is to this voice.
    pub fn score(&self, emb: &[f32]) -> f32 {
        dot(emb, &self.centroid)
    }

    /// Learns from a clear sentence (`weight` 1), or one the user confirmed (more).
    pub fn learn(&mut self, emb: &[f32], weight: u32) {
        self.centroid = weighted(&self.centroid, self.count, emb, weight);
        self.count = (self.count + weight).min(MAX_COUNT);
    }
}

/// Two voices turned out to be one: earlier lines labelled `from_name` now belong to `into_name`.
#[derive(Clone, Debug, PartialEq)]
pub struct Merge {
    pub from_id: String,
    pub from_name: String,
    pub into_id: String,
    pub into_name: String,
}

/// Who spoke last on a source, and when (seconds on the caller's clock).
pub struct LastSpeaker {
    pub source: Source,
    pub id: String,
    pub at: f64,
}

/// How much audio a voiceprint was made from, which decides what it may do.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Evidence {
    /// Under `min_seconds`, or several short sentences together (which may be two people): may only pick a
    /// voice that is clearly the best, or the one that has the turn.
    Short,
    /// One sentence of at least `min_seconds`: may also teach a voice and create a new one.
    Long,
}

/// What a voiceprint is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Decision {
    /// This voice (index); `learn`: clear enough to teach it.
    Voice { index: usize, learn: bool },
    /// Can't tell (too short, or two voices about equally close): the neighbouring sentences decide.
    Unclear,
    /// Nobody known: a new voice.
    New,
}

#[derive(Default)]
pub struct Voices {
    pub speakers: Vec<Speaker>,
    pub next_number: u32,
    pub last: Vec<LastSpeaker>,
    /// Voices merged into another one: old id -> surviving id.
    pub merged: HashMap<String, String>,
}

impl Voices {
    pub fn new() -> Voices {
        Voices { next_number: 1, ..Default::default() }
    }

    /// Follows merges, so an id from before a merge leads to the voice it was merged into.
    pub fn resolve<'a>(&'a self, mut id: &'a str) -> &'a str {
        while let Some(next) = self.merged.get(id) {
            id = next;
        }
        id
    }

    pub fn index_of(&self, id: &str) -> Option<usize> {
        let id = self.resolve(id);
        self.speakers.iter().position(|s| s.id == id)
    }

    /// The voice that spoke on `source` less than `RECENT_SECONDS` before `at`.
    pub fn recent(&self, source: Source, at: f64) -> Option<&Speaker> {
        let l = self.last.iter().find(|l| l.source == source && at - l.at < RECENT_SECONDS)?;
        self.speakers.iter().find(|s| s.id == l.id)
    }

    pub fn set_last(&mut self, source: Source, id: String, at: f64) {
        self.last.retain(|l| l.source != source);
        self.last.push(LastSpeaker { source, id, at });
    }

    /// Merges voice `from` into voice `into` (indices); returns the new index of `into`.
    pub fn merge(&mut self, from: usize, into: usize) -> usize {
        let sp = self.speakers.remove(from);
        let into = if into > from { into - 1 } else { into };
        let other = &mut self.speakers[into];
        other.centroid = weighted(&other.centroid, other.count, &sp.centroid, sp.count);
        other.count = (other.count + sp.count).min(MAX_COUNT);
        let oid = other.id.clone();
        for l in self.last.iter_mut() {
            if l.id == sp.id {
                l.id = oid.clone();
            }
        }
        self.merged.insert(sp.id, oid);
        into
    }

    /// Decides what a voiceprint from `source` is. In order:
    /// - two voices about equally close: the one with the turn if it is one of them, else unclear;
    /// - the voice with the turn keeps it when nearly as close as the best;
    /// - the best voice at or above the bar (taught if long);
    /// - long: just below the bar, the best voice (not taught); further below, a new voice;
    /// - short: unclear.
    pub fn decide(&self, emb: &[f32], source: Source, threshold: f32, evidence: Evidence, last: Option<&str>) -> Decision {
        let long = evidence == Evidence::Long;
        let bar = if long { threshold } else { threshold - SHORT_DROP };
        let mut scored: Vec<(usize, f32)> = self
            .speakers
            .iter()
            .enumerate()
            .filter(|(_, sp)| sp.source.is_none_or(|s| s == source))
            .map(|(i, sp)| (i, sp.score(emb)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some(&(best, score)) = scored.first() else {
            return if long { Decision::New } else { Decision::Unclear };
        };
        let last_match = last.and_then(|id| scored.iter().find(|(i, _)| self.speakers[*i].id == id)).copied();
        if let Some((l, s)) = last_match {
            if s >= bar - STICKY_FLOOR && s >= score - STICKY_GAP {
                return Decision::Voice { index: l, learn: long && s >= threshold && l == best && !close_second(&scored) };
            }
        }
        if score >= bar - GREY_ZONE && close_second(&scored) {
            return Decision::Unclear;
        }
        if score >= bar {
            Decision::Voice { index: best, learn: long }
        } else if long && score >= bar - GREY_ZONE {
            Decision::Voice { index: best, learn: false }
        } else if long {
            Decision::New
        } else {
            Decision::Unclear
        }
    }


    /// Merges voice `i` into (or absorbs) another voice of the same source whose average is alike: a named
    /// voice survives, else the older one. Two named voices are never merged. Returns the surviving index.
    fn merge_alike(&mut self, mut i: usize, threshold: f32, merges: &mut Vec<Merge>) -> usize {
        loop {
            let me = &self.speakers[i];
            let other = self
                .speakers
                .iter()
                .enumerate()
                .filter(|(j, sp)| *j != i && sp.source == me.source && !(sp.named && me.named))
                .map(|(j, sp)| (j, dot(&me.centroid, &sp.centroid), sp.named || me.named))
                .filter(|(_, s, named)| *s >= if *named { threshold } else { threshold + UNNAMED_MERGE_EXTRA })
                .max_by(|a, b| a.1.total_cmp(&b.1));
            let Some((j, s, _)) = other else { return i };
            let (from, into) = if self.speakers[i].named || (!self.speakers[j].named && i < j) { (j, i) } else { (i, j) };
            let (from_id, from_name) = (self.speakers[from].id.clone(), self.speakers[from].name.clone());
            log::info!("{from_name} sounds like {} ({s:.2}): merged", self.speakers[into].name);
            let into = self.merge(from, into);
            merges.push(Merge { from_id, from_name, into_id: self.speakers[into].id.clone(), into_name: self.speakers[into].name.clone() });
            i = into;
        }
    }

    /// Decides, teaches the chosen voice with a clear voiceprint, ties an old voice to its source and merges
    /// voices that turn out to be the same person. Returns the decision with the surviving index.
    pub fn assign(&mut self, emb: &[f32], source: Source, threshold: f32, evidence: Evidence, last: Option<&str>, merges: &mut Vec<Merge>) -> Decision {
        let decision = self.decide(emb, source, threshold, evidence, last);
        let Decision::Voice { index, learn } = decision else { return decision };
        self.speakers[index].source.get_or_insert(source);
        let index = if learn {
            self.speakers[index].learn(emb, 1);
            // Only a voice that changed can have come closer to another one.
            self.merge_alike(index, threshold, merges)
        } else {
            index
        };
        Decision::Voice { index, learn }
    }

    /// Best score of a voiceprint against the voices of `source` (for the log).
    pub fn best_score(&self, emb: &[f32], source: Source) -> f32 {
        self.speakers.iter().filter(|s| s.source.is_none_or(|x| x == source)).map(|s| s.score(emb)).fold(-1.0f32, f32::max)
    }

    /// Adds a new unnamed voice ("Speaker N"); returns its index.
    pub fn add(&mut self, id: String, emb: Vec<f32>, source: Source) -> usize {
        let name = format!("Speaker {}", self.next_number);
        self.next_number += 1;
        self.speakers.push(Speaker::new(id, name, emb, Some(source)));
        self.speakers.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voices(list: &[(&str, &str, &[f32], bool)]) -> Voices {
        Voices {
            speakers: list
                .iter()
                .map(|(id, name, c, named)| {
                    let mut sp = Speaker::new(id.to_string(), name.to_string(), normalize(c.to_vec()), Some(Source::Them));
                    sp.count = 5;
                    sp.named = *named;
                    sp
                })
                .collect(),
            next_number: 3,
            ..Default::default()
        }
    }

    const THEM: Source = Source::Them;
    use Evidence::{Long, Short};

    /// A voiceprint `cos` alike to [1, 0, 0] and unlike [0, 1, 0].
    fn unit(cos: f32) -> Vec<f32> {
        vec![cos, 0.0, (1.0 - cos * cos).max(0.0).sqrt()]
    }

    fn pick(i: &mut Voices, emb: &[f32]) -> Decision {
        i.assign(&normalize(emb.to_vec()), THEM, 0.75, Long, None, &mut Vec::new())
    }

    #[test]
    fn clear_matches_new_voices_and_ties() {
        let mut i = voices(&[("a", "Hanna", &[1.0, 0.0], true), ("b", "Speaker 2", &[0.0, 1.0], false)]);
        assert_eq!(pick(&mut i, &[0.95, 0.31]), Decision::Voice { index: 0, learn: true });
        // About equally close to both (0.70 / 0.71): unclear rather than a guess (the old rule gave Hanna).
        assert_eq!(pick(&mut i, &[0.70, 0.714]), Decision::Unclear);
        // Clearly someone else: 0.6 to Hanna, 0.8 to the unnamed voice.
        assert_eq!(pick(&mut i, &[0.6, 0.8]), Decision::Voice { index: 1, learn: true });
        // Nobody close: a new voice.
        let mut j = voices(&[("a", "Hanna", &[1.0, 0.0, 0.0], true)]);
        assert_eq!(pick(&mut j, &[0.0, 0.0, 1.0]), Decision::New);
    }

    #[test]
    fn short_audio_never_takes_a_name_it_is_unsure_of() {
        let i = voices(&[("a", "Hanna", &[1.0, 0.0, 0.0], true), ("b", "Speaker 2", &[0.0, 1.0, 0.0], false)]);
        // 0.55 to Hanna: the old rules accepted a named voice down to 0.52 for short audio.
        assert_eq!(i.decide(&unit(0.55), THEM, 0.75, Short, None), Decision::Unclear);
        // Clearly Hanna (0.7 > 0.65 bar, far from the other voice): Hanna, but short audio never teaches.
        assert_eq!(i.decide(&unit(0.7), THEM, 0.75, Short, None), Decision::Voice { index: 0, learn: false });
        // Short audio never creates a voice.
        assert_eq!(i.decide(&[0.0, 0.0, 1.0], THEM, 0.75, Short, None), Decision::Unclear);
    }

    #[test]
    fn a_grey_zone_match_does_not_change_the_voice() {
        let mut i = voices(&[("b", "Hanna", &[1.0, 0.0, 0.0], true)]);
        let before = i.speakers[0].centroid.clone();
        assert_eq!(i.assign(&unit(0.72), THEM, 0.75, Long, None, &mut Vec::new()), Decision::Voice { index: 0, learn: false });
        assert_eq!(i.speakers[0].centroid, before, "not taught");
        assert_eq!(i.assign(&unit(0.5), THEM, 0.75, Long, None, &mut Vec::new()), Decision::New);
    }

    #[test]
    fn mic_and_speaker_voices_are_kept_apart() {
        let mut i = voices(&[("a", "Hanna", &[1.0, 0.0], true)]);
        assert_eq!(i.assign(&[1.0, 0.0], Source::Me, 0.75, Long, None, &mut Vec::new()), Decision::New);
        // An old saved voice (no source) matches once and then belongs to that source.
        i.speakers[0].source = None;
        assert!(matches!(i.assign(&[1.0, 0.0], Source::Me, 0.75, Long, None, &mut Vec::new()), Decision::Voice { index: 0, .. }));
        assert_eq!(i.speakers[0].source, Some(Source::Me));
        assert_eq!(i.assign(&[1.0, 0.0], THEM, 0.75, Long, None, &mut Vec::new()), Decision::New);
    }

    #[test]
    fn the_last_speaker_keeps_the_turn_when_nearly_as_close() {
        let i = voices(&[("a", "Speaker 1", &[1.0, 0.0, 0.0], false), ("b", "Speaker 2", &[0.0, 1.0, 0.0], false)]);
        let emb = normalize(vec![0.70, 0.72, 0.0]); // b slightly closer, a spoke last
        assert_eq!(i.decide(&emb, THEM, 0.75, Long, Some("a")), Decision::Voice { index: 0, learn: false });
        assert_eq!(i.decide(&emb, THEM, 0.75, Long, None), Decision::Unclear);
    }

    #[test]
    fn unnamed_voice_that_sounds_like_a_named_one_is_merged() {
        // "c" was created for Hanna's voice before she was named (averages 0.8 alike).
        let mut i = voices(&[("a", "Hanna", &[1.0, 0.0, 0.0], true), ("c", "Speaker 3", &[0.8, 0.6, 0.0], false)]);
        let mut merges = Vec::new();
        let d = i.assign(&normalize(vec![0.5, 0.86, 0.0]), THEM, 0.75, Long, None, &mut merges);
        assert_eq!(i.speakers.len(), 1);
        assert!(matches!(d, Decision::Voice { index: 0, .. }));
        assert_eq!(i.resolve("c"), "a");
        assert_eq!((merges[0].from_name.as_str(), merges[0].into_name.as_str()), ("Speaker 3", "Hanna"));
    }

    #[test]
    fn two_unnamed_voices_of_one_person_are_merged() {
        let mut i = voices(&[("a", "Speaker 1", &[1.0, 0.0, 0.0], false), ("b", "Speaker 2", &[0.82, 0.57, 0.0], false)]);
        let mut merges = Vec::new();
        i.assign(&normalize(vec![0.75, 0.66, 0.0]), THEM, 0.75, Long, Some("b"), &mut merges);
        assert_eq!(i.speakers.len(), 1);
        assert_eq!(i.speakers[0].id, "a", "the older voice survives");
        assert_eq!(merges[0].from_name, "Speaker 2");
        // Different people (0.6 alike) stay apart.
        let mut j = voices(&[("a", "Speaker 1", &[1.0, 0.0], false), ("b", "Speaker 2", &[0.6, 0.8], false)]);
        j.assign(&[1.0, 0.0], THEM, 0.75, Long, None, &mut Vec::new());
        assert_eq!(j.speakers.len(), 2);
    }
}
