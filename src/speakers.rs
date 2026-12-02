//! Tells call participants apart by voice and remembers the ones the user has named.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig};

use crate::segmenter::{RATE, Source};

/// Default voice model: wespeaker ResNet34 fine-tuned with a large margin (same size and speed as the plain
/// ResNet34, lower error). Others from the same sherpa-onnx release can be set in `[speakers] model`.
pub const DEFAULT_MODEL: &str = "wespeaker_en_voxceleb_resnet34_LM.onnx";
const MODEL_BASE_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/";

/// The voice model file (downloaded on first use).
pub fn model_path(model: &str) -> Result<PathBuf> {
    let model = if model.trim().is_empty() { DEFAULT_MODEL } else { model.trim() };
    crate::models::ensure(model, &format!("{MODEL_BASE_URL}{model}"))
}
const RECENT_SECONDS: f64 = 10.0; // short chunks are attributed to whoever spoke within this window
const MAX_COUNT: u32 = 50; // caps the centroid weight so a voice can keep adapting
/// How far below the threshold a named voice may still match (and win over unnamed ones). Different people
/// can score around 0.7 on call audio, so this stays small.
const NAMED_MARGIN: f32 = 0.08;
/// A long sentence this close below the threshold goes to the best voice (without refining it) instead of
/// starting a new "Speaker N": call audio makes one person score anywhere around the threshold.
const GREY_ZONE: f32 = 0.05;
/// Whoever spoke last on the source keeps the turn when within this of the best voice...
const STICKY_GAP: f32 = 0.04;
/// ...and no further than this below the threshold.
const STICKY_FLOOR: f32 = 0.10;
/// Two unnamed voices are merged when their voiceprints are this much above the threshold alike (named
/// voices absorb unnamed ones already at the threshold).
const UNNAMED_MERGE_EXTRA: f32 = 0.03;

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn weighted(a: &[f32], wa: u32, b: &[f32], wb: u32) -> Vec<f32> {
    normalize(a.iter().zip(b).map(|(x, y)| x * wa as f32 + y * wb as f32).collect())
}

/// Voice embeddings (voiceprints) computed by sherpa-onnx.
pub struct Embedder {
    extractor: SpeakerEmbeddingExtractor,
}

impl Embedder {
    /// `threads` below 1 means the default, 2.
    pub fn load(model: &str, threads: i32) -> Result<Embedder> {
        let path = model_path(model)?;
        let config = SpeakerEmbeddingExtractorConfig {
            model: Some(path.to_string_lossy().into_owned()),
            num_threads: if threads < 1 { 2 } else { threads.min(16) },
            ..Default::default()
        };
        let extractor = SpeakerEmbeddingExtractor::create(&config).context("could not load the voice model")?;
        Ok(Embedder { extractor })
    }

    pub fn embed(&self, audio: &[f32]) -> Result<Vec<f32>> {
        let stream = self.extractor.create_stream().context("voice model stream")?;
        stream.accept_waveform(RATE as i32, audio);
        stream.input_finished();
        anyhow::ensure!(self.extractor.is_ready(&stream), "audio too short for a voiceprint");
        Ok(normalize(self.extractor.compute(&stream).context("voiceprint failed")?))
    }
}

#[derive(Clone)]
struct Speaker {
    id: String,
    name: String,
    centroid: Vec<f32>,
    count: u32,
    named: bool,
    /// Where the voice was first heard. Mic and speaker voices are kept apart, so a call participant is never
    /// matched to someone on the mic. `None` for voices saved by older versions: they match either source once.
    source: Option<Source>,
}

#[derive(Serialize, Deserialize)]
struct SavedSpeaker {
    id: String,
    name: String,
    count: u32,
    centroid: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
}

/// Two voices turned out to be one: earlier lines labelled `from_name` now belong to `into_name`.
#[derive(Clone, Debug, PartialEq)]
pub struct Merge {
    pub from_id: String,
    pub from_name: String,
    pub into_id: String,
    pub into_name: String,
}

#[derive(Serialize, Deserialize)]
struct SavedFile {
    model: String,
    speakers: Vec<SavedSpeaker>,
}

struct Inner {
    speakers: Vec<Speaker>,
    next_number: u32,
    last: Vec<(Source, String, Instant)>, // source -> (speaker id, time)
    /// Voices merged into another one: old id -> surviving id.
    merged: HashMap<String, String>,
}

impl Inner {
    /// Follows merges, so an id from before a merge leads to the voice it was merged into.
    fn resolve<'a>(&'a self, mut id: &'a str) -> &'a str {
        while let Some(next) = self.merged.get(id) {
            id = next;
        }
        id
    }

    /// Merges voice `from` into voice `into` (indices); returns the new index of `into`.
    fn merge(&mut self, from: usize, into: usize) -> usize {
        let sp = self.speakers.remove(from);
        let into = if into > from { into - 1 } else { into };
        let other = &mut self.speakers[into];
        other.centroid = weighted(&other.centroid, other.count, &sp.centroid, sp.count);
        other.count = (other.count + sp.count).min(MAX_COUNT);
        let oid = other.id.clone();
        for entry in self.last.iter_mut() {
            if entry.1 == sp.id {
                entry.1 = oid.clone();
            }
        }
        self.merged.insert(sp.id, oid);
        into
    }

    /// Picks the voice for a voiceprint from `source`, or None (unclear short audio, or a new voice). Returns
    /// the index and whether the voiceprint is reliable enough to refine that voice.
    ///
    /// In order: a named voice within `margin` of the threshold and nearly as close as the best match wins (a
    /// renamed person keeps the name when a sentence sounds a little different); the source's last speaker
    /// keeps the turn when nearly as close as the best; the best voice at or above the threshold; for long
    /// sentences, the best voice just below it (grey zone, not refined).
    fn choose(&self, emb: &[f32], source: Source, threshold: f32, margin: f32, long: bool, last: Option<&str>) -> Option<(usize, bool)> {
        let (mut best, mut score) = (None, -1.0f32);
        let (mut named, mut named_score) = (None, -1.0f32);
        let mut last_match = None;
        for (i, sp) in self.speakers.iter().enumerate() {
            if sp.source.is_some_and(|s| s != source) {
                continue;
            }
            let s = dot(emb, &sp.centroid);
            if s > score {
                best = Some(i);
                score = s;
            }
            if sp.named && s > named_score {
                named = Some(i);
                named_score = s;
            }
            if last == Some(sp.id.as_str()) {
                last_match = Some((i, s));
            }
        }
        if let Some(n) = named {
            if named_score >= threshold - margin && named_score >= score - margin / 2.0 {
                return Some((n, long));
            }
        }
        if let Some((l, s)) = last_match {
            if s >= threshold - STICKY_FLOOR && s >= score - STICKY_GAP {
                return Some((l, long && s >= threshold));
            }
        }
        let b = best?;
        if score >= threshold {
            Some((b, long))
        } else if long && score >= threshold - GREY_ZONE {
            Some((b, false))
        } else {
            None
        }
    }

    /// Merges voice `i` into (or absorbs) another voice of the same source whose averaged voiceprint is alike:
    /// a named voice survives, else the older one. Returns the surviving index.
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

    /// Chooses the voice, refines it with a reliable voiceprint, ties an old voice to its source and merges
    /// voices that turn out to be the same person. None: unclear (short) or a new voice (long).
    fn assign(&mut self, emb: &[f32], source: Source, base: f32, long: bool, last: Option<&str>, merges: &mut Vec<Merge>) -> Option<usize> {
        // Short voiceprints are noisier and score lower, so they get a looser bar (but never create a voice).
        let threshold = if long { base } else { base - 0.15 };
        let (i, refine) = self.choose(emb, source, threshold, NAMED_MARGIN, long, last)?;
        self.speakers[i].source.get_or_insert(source);
        // Compare the averaged voiceprints first, then refine whichever voice survives.
        let i = self.merge_alike(i, base, merges);
        if refine {
            let sp = &mut self.speakers[i];
            sp.centroid = weighted(&sp.centroid, sp.count, emb, 1);
            sp.count = (sp.count + 1).min(MAX_COUNT);
        }
        Some(i)
    }
}

pub struct SpeakerRegistry {
    path: PathBuf,
    /// Voice model file name; voiceprints of different models can't be compared.
    model: String,
    /// Shown once in the window (e.g. names set aside after a model change).
    notice: Mutex<Option<String>>,
    threshold: Mutex<f32>,
    min_samples: usize,
    inner: Mutex<Inner>,
    embedder: Mutex<Option<Embedder>>,
    /// Automatic merges not yet passed on to the transcript and window.
    merges: Mutex<Vec<Merge>>,
}

fn random_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
    format!("{:08x}", h.finish() as u32)
}

impl SpeakerRegistry {
    pub fn new(path: PathBuf, model: &str, threshold: f64, min_seconds: f64) -> SpeakerRegistry {
        let model = if model.trim().is_empty() { DEFAULT_MODEL.to_string() } else { model.trim().to_string() };
        let r = SpeakerRegistry {
            path,
            model,
            notice: Mutex::new(None),
            threshold: Mutex::new(threshold as f32),
            min_samples: (min_seconds * RATE as f64) as usize,
            inner: Mutex::new(Inner { speakers: Vec::new(), next_number: 1, last: Vec::new(), merged: HashMap::new() }),
            embedder: Mutex::new(None),
            merges: Mutex::new(Vec::new()),
        };
        r.load();
        r
    }

    pub fn set_threshold(&self, t: f64) {
        *self.threshold.lock().unwrap() = t as f32;
    }

    /// `threads`: CPU threads for voiceprints (`[speakers] threads`).
    pub fn load_model(&self, threads: i32) -> Result<()> {
        let e = Embedder::load(&self.model, threads)?;
        *self.embedder.lock().unwrap() = Some(e);
        log::info!("Speaker model loaded ({} known speakers)", self.inner.lock().unwrap().speakers.len());
        Ok(())
    }

    /// The current (id, name) of a voice, following renames and merges. Lines identified before a rename or merge
    /// are written with this, so the new name is used everywhere from then on.
    pub fn current(&self, speaker_id: &str) -> Option<(String, String)> {
        let inner = self.inner.lock().unwrap();
        let id = inner.resolve(speaker_id);
        inner.speakers.iter().find(|s| s.id == id).map(|s| (s.id.clone(), s.name.clone()))
    }

    /// Whoever spoke on this source within the last few seconds, as a fallback for audio too short to tell.
    pub fn last_recent(&self, source: Source) -> Option<(String, String)> {
        let inner = self.inner.lock().unwrap();
        let (_, id, at) = inner.last.iter().find(|(s, _, _)| *s == source)?;
        if at.elapsed().as_secs_f64() >= RECENT_SECONDS {
            return None;
        }
        let sp = inner.speakers.iter().find(|s| &s.id == id)?;
        Some((sp.id.clone(), sp.name.clone()))
    }

    /// Returns (speaker_id, name), or None when short audio matches no known voice clearly.
    pub fn identify(&self, audio: &[f32], source: Source) -> Result<Option<(String, String)>> {
        let emb = {
            let e = self.embedder.lock().unwrap();
            let Some(e) = e.as_ref() else { return Ok(None) };
            // Below 0.5 s a voiceprint is mostly noise; otherwise short audio may still match a known voice.
            if audio.len() >= RATE / 2 { Some(e.embed(audio)?) } else { None }
        };
        let long_enough = audio.len() >= self.min_samples;
        let base = *self.threshold.lock().unwrap();
        let mut inner = self.inner.lock().unwrap();
        let last = inner
            .last
            .iter()
            .find(|(s, _, at)| *s == source && at.elapsed().as_secs_f64() < RECENT_SECONDS)
            .map(|(_, id, _)| id.clone());
        let mut merges = Vec::new();
        let chosen = emb.as_ref().and_then(|e| inner.assign(e, source, base, long_enough, last.as_deref(), &mut merges));
        if !merges.is_empty() {
            self.merges.lock().unwrap().extend(merges);
        }
        log::debug!(
            "{:.1}s: voice {:?}",
            audio.len() as f32 / RATE as f32,
            chosen.map(|i| inner.speakers[i].name.clone())
        );
        let index = match chosen {
            Some(i) => i,
            None if long_enough => {
                let emb = emb.unwrap();
                let score = inner
                    .speakers
                    .iter()
                    .filter(|s| s.source.is_none_or(|x| x == source))
                    .map(|s| dot(&emb, &s.centroid))
                    .fold(-1.0f32, f32::max);
                let name = format!("Speaker {}", inner.next_number);
                inner.next_number += 1;
                log::info!("New voice: {name} (best previous match {score:.2})");
                inner.speakers.push(Speaker { id: random_id(), name, centroid: emb, count: 1, named: false, source: Some(source) });
                inner.speakers.len() - 1
            }
            None => return Ok(None), // the caller decides from the neighbouring sentences
        };
        let (id, name) = (inner.speakers[index].id.clone(), inner.speakers[index].name.clone());
        inner.last.retain(|(s, _, _)| *s != source);
        inner.last.push((source, id.clone(), Instant::now()));
        Ok(Some((id, name)))
    }

    pub fn take_notice(&self) -> Option<String> {
        self.notice.lock().unwrap().take()
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Named voices as (name, voiceprint, source), for matching the voices of a whole recording afterwards.
    pub fn named_voiceprints(&self) -> Vec<(String, Vec<f32>, Option<Source>)> {
        let inner = self.inner.lock().unwrap();
        inner.speakers.iter().filter(|s| s.named).map(|s| (s.name.clone(), s.centroid.clone(), s.source)).collect()
    }

    pub fn threshold(&self) -> f32 {
        *self.threshold.lock().unwrap()
    }

    /// Voices merged automatically since the last call, so earlier lines can be relabelled.
    pub fn take_merges(&self) -> Vec<Merge> {
        std::mem::take(&mut *self.merges.lock().unwrap())
    }

    /// Names a speaker; an existing name merges both voices. Returns (old_name, surviving_id, name).
    pub fn rename(&self, speaker_id: &str, new_name: &str) -> Option<(String, String, String)> {
        let new_name = new_name.trim();
        let mut inner = self.inner.lock().unwrap();
        let speaker_id = inner.resolve(speaker_id).to_string();
        let speaker_id = speaker_id.as_str();
        let i = inner.speakers.iter().position(|s| s.id == speaker_id)?;
        if new_name.is_empty() {
            return None;
        }
        let old_name = inner.speakers[i].name.clone();
        let other =
            inner.speakers.iter().position(|o| o.id != speaker_id && o.name.to_lowercase() == new_name.to_lowercase());
        let (surviving_id, final_name) = if let Some(o) = other {
            let o = inner.merge(i, o);
            let other = &mut inner.speakers[o];
            other.named = true;
            (other.id.clone(), other.name.clone())
        } else {
            let sp = &mut inner.speakers[i];
            sp.name = new_name.to_string();
            sp.named = true;
            (sp.id.clone(), sp.name.clone())
        };
        if let Err(e) = self.save_locked(&inner) {
            log::error!("Could not save {}: {e:#}", self.path.display());
        }
        log::info!("Renamed {old_name} -> {final_name}");
        Some((old_name, surviving_id, final_name))
    }

    /// Known voices as (id, name, named), named ones first.
    pub fn list(&self) -> Vec<(String, String, bool)> {
        let inner = self.inner.lock().unwrap();
        let mut v: Vec<_> = inner.speakers.iter().map(|s| (s.id.clone(), s.name.clone(), s.named)).collect();
        v.sort_by_key(|s| !s.2);
        v
    }

    /// Forgets one voice (its voiceprint and name); returns its name. Later sentences of that person start
    /// again as a new speaker.
    pub fn forget(&self, speaker_id: &str) -> Option<String> {
        let mut inner = self.inner.lock().unwrap();
        let id = inner.resolve(speaker_id).to_string();
        let i = inner.speakers.iter().position(|s| s.id == id)?;
        let sp = inner.speakers.remove(i);
        inner.merged.retain(|from, into| *from != id && *into != id);
        inner.last.retain(|(_, l, _)| *l != id);
        if let Err(e) = self.save_locked(&inner) {
            log::error!("Could not save {}: {e:#}", self.path.display());
        }
        log::info!("Forgot voice {}", sp.name);
        Some(sp.name)
    }

    /// Forgets every voice and name and deletes speakers.json; returns how many named voices were dropped.
    /// Numbering continues, so new voices never reuse a "Speaker N" label already in the transcript.
    pub fn clear(&self) -> usize {
        let mut inner = self.inner.lock().unwrap();
        let named = inner.speakers.iter().filter(|s| s.named).count();
        inner.speakers.clear();
        inner.merged.clear();
        inner.last.clear();
        if self.path.exists() {
            if let Err(e) = std::fs::remove_file(&self.path) {
                log::error!("Could not delete {}: {e}", self.path.display());
            }
        }
        log::info!("Forgot all voices ({named} named)");
        named
    }

    // --- persistence (only named speakers survive a restart) ---
    /// Where named voices of another voice model are kept: `speakers.<model>.json`.
    fn set_aside_path(&self, model: &str) -> PathBuf {
        let stem = model.trim_end_matches(".onnx");
        self.path.with_file_name(format!("speakers.{stem}.json"))
    }

    fn read(path: &std::path::Path) -> Result<SavedFile> {
        Ok(serde_json::from_str::<SavedFile>(&std::fs::read_to_string(path)?)?)
    }

    fn load(&self) {
        if !self.path.exists() {
            return;
        }
        let mut parsed = Self::read(&self.path);
        if let Ok(data) = &parsed {
            if data.model != self.model {
                // Voiceprints of another model can't be compared: keep them aside (they come back if that model is
                // chosen again) and use the ones saved for this model, if any.
                let aside = self.set_aside_path(&data.model);
                let named = data.speakers.len();
                if let Err(e) = std::fs::rename(&self.path, &aside) {
                    log::error!("Could not set aside {}: {e}", self.path.display());
                    return;
                }
                log::warn!("speakers.json was made with {}; kept as {}", data.model, aside.display());
                let mine = self.set_aside_path(&self.model);
                parsed = if mine.exists() {
                    let r = Self::read(&mine);
                    let _ = std::fs::rename(&mine, &self.path);
                    r
                } else {
                    *self.notice.lock().unwrap() = Some(format!(
                        "New voice model: the {named} named voice(s) need to be named again once (the old ones are kept in {})",
                        crate::file_name(&aside)
                    ));
                    return;
                };
            }
        }
        match parsed {
            Ok(data) => {
                let mut inner = self.inner.lock().unwrap();
                for s in data.speakers {
                    inner.speakers.push(Speaker {
                        id: s.id,
                        name: s.name,
                        centroid: normalize(s.centroid),
                        count: s.count,
                        named: true,
                        source: s.source.as_deref().and_then(Source::from_id),
                    });
                }
            }
            Err(e) => log::error!("Could not read {}: {e:#}", self.path.display()),
        }
    }

    pub fn save(&self) {
        let inner = self.inner.lock().unwrap();
        if let Err(e) = self.save_locked(&inner) {
            log::error!("Could not save {}: {e:#}", self.path.display());
        }
    }

    fn save_locked(&self, inner: &Inner) -> Result<()> {
        let data = SavedFile {
            model: self.model.clone(),
            speakers: inner
                .speakers
                .iter()
                .filter(|s| s.named)
                .map(|s| SavedSpeaker {
                    id: s.id.clone(),
                    name: s.name.clone(),
                    count: s.count,
                    centroid: s.centroid.iter().map(|x| (x * 1e5).round() / 1e5).collect(),
                    source: s.source.map(|x| x.id().to_string()),
                })
                .collect(),
        };
        let tmp = self.path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(&data)?)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> SpeakerRegistry {
        let path = std::env::temp_dir().join(format!("transcribe-test-{}.json", random_id()));
        let r = SpeakerRegistry::new(path, "", 0.75, 1.5);
        let mut inner = r.inner.lock().unwrap();
        for (id, name, c) in [("a", "Speaker 1", [1.0, 0.0]), ("b", "Speaker 2", [0.0, 1.0])] {
            inner.speakers.push(Speaker { id: id.into(), name: name.into(), centroid: c.to_vec(), count: 1, named: false, source: Some(Source::Them) });
        }
        drop(inner);
        r
    }

    #[test]
    fn renamed_voice_keeps_its_new_name() {
        let r = registry();
        assert_eq!(r.rename("a", "Hanna"), Some(("Speaker 1".into(), "a".into(), "Hanna".into())));
        assert_eq!(r.current("a"), Some(("a".into(), "Hanna".into())));
        let _ = std::fs::remove_file(&r.path);
    }

    fn inner(voices: &[(&str, &str, &[f32], bool)]) -> Inner {
        Inner {
            speakers: voices
                .iter()
                .map(|(id, name, c, named)| Speaker {
                    id: id.to_string(),
                    name: name.to_string(),
                    centroid: normalize(c.to_vec()),
                    count: 5,
                    named: *named,
                    source: Some(Source::Them),
                })
                .collect(),
            next_number: 3,
            last: Vec::new(),
            merged: HashMap::new(),
        }
    }

    const THEM: Source = Source::Them;

    fn pick(i: &mut Inner, emb: &[f32]) -> Option<usize> {
        i.assign(&normalize(emb.to_vec()), THEM, 0.75, true, None, &mut Vec::new())
    }

    #[test]
    fn named_voice_wins_just_below_the_threshold() {
        let mut i = inner(&[("a", "Hanna", &[1.0, 0.0], true), ("b", "Speaker 2", &[0.0, 1.0], false)]);
        // 0.70 to Hanna (below 0.75, within the margin), 0.71 to the unnamed voice: Hanna.
        assert_eq!(pick(&mut i, &[0.70, 0.714]), Some(0));
        // Clearly someone else: 0.6 to Hanna, 0.8 to the unnamed voice.
        assert_eq!(pick(&mut i, &[0.6, 0.8]), Some(1));
        // Nobody close: a new voice (None).
        let mut j = inner(&[("a", "Hanna", &[1.0, 0.0, 0.0], true)]);
        assert_eq!(pick(&mut j, &[0.0, 0.0, 1.0]), None);
    }

    #[test]
    fn unnamed_voice_that_sounds_like_a_named_one_is_merged() {
        // "c" was created for Hanna's voice before she was named (voiceprints 0.8 alike).
        let mut i = inner(&[("a", "Hanna", &[1.0, 0.0, 0.0], true), ("c", "Speaker 3", &[0.8, 0.6, 0.0], false)]);
        let mut merges = Vec::new();
        let chosen = i.assign(&normalize(vec![0.3, 0.95, 0.0]), THEM, 0.75, true, None, &mut merges);
        assert_eq!(chosen.map(|k| i.speakers[k].name.as_str()), Some("Hanna"));
        assert_eq!(i.speakers.len(), 1);
        assert_eq!(i.resolve("c"), "a");
        assert_eq!(merges.len(), 1);
        assert_eq!((merges[0].from_name.as_str(), merges[0].into_name.as_str()), ("Speaker 3", "Hanna"));
    }

    #[test]
    fn mic_and_speaker_voices_are_kept_apart() {
        let mut i = inner(&[("a", "Hanna", &[1.0, 0.0], true)]);
        // The same voiceprint on the mic is not Hanna (who was heard through the speakers).
        assert_eq!(i.assign(&[1.0, 0.0], Source::Me, 0.75, true, None, &mut Vec::new()), None);
        // An old saved voice (no source) matches once and then belongs to that source.
        i.speakers[0].source = None;
        assert_eq!(i.assign(&[1.0, 0.0], Source::Me, 0.75, true, None, &mut Vec::new()), Some(0));
        assert_eq!(i.speakers[0].source, Some(Source::Me));
        assert_eq!(i.assign(&[1.0, 0.0], THEM, 0.75, true, None, &mut Vec::new()), None);
    }

    #[test]
    fn just_below_the_threshold_joins_the_best_voice_without_changing_it() {
        let mut i = inner(&[("b", "Speaker 2", &[1.0, 0.0], false)]);
        let emb = normalize(vec![0.72, (1.0f32 - 0.72 * 0.72).sqrt()]); // 0.72: grey zone
        assert_eq!(i.assign(&emb, THEM, 0.75, true, None, &mut Vec::new()), Some(0));
        assert_eq!(i.speakers[0].centroid, vec![1.0, 0.0], "not refined");
        // Short audio in the grey zone of a lower bar still matches, but never creates a voice either way.
        let far = normalize(vec![0.5, 0.866]);
        assert_eq!(i.assign(&far, THEM, 0.75, true, None, &mut Vec::new()), None);
    }

    #[test]
    fn the_last_speaker_keeps_the_turn_when_nearly_as_close() {
        let mut i = inner(&[("a", "Speaker 1", &[1.0, 0.0, 0.0], false), ("b", "Speaker 2", &[0.0, 1.0, 0.0], false)]);
        let emb = normalize(vec![0.70, 0.72, 0.0]); // b slightly closer, a spoke last
        assert_eq!(i.assign(&emb, THEM, 0.75, true, Some("a"), &mut Vec::new()), Some(0));
        assert_eq!(i.assign(&emb, THEM, 0.75, true, None, &mut Vec::new()), Some(1));
    }

    #[test]
    fn two_unnamed_voices_of_one_person_are_merged() {
        let mut i = inner(&[("a", "Speaker 1", &[1.0, 0.0, 0.0], false), ("b", "Speaker 2", &[0.82, 0.57, 0.0], false)]);
        let mut merges = Vec::new();
        let chosen = i.assign(&normalize(vec![0.9, 0.43, 0.0]), THEM, 0.75, true, None, &mut merges);
        assert_eq!(i.speakers.len(), 1);
        assert_eq!(chosen.map(|k| i.speakers[k].id.as_str()), Some("a"), "the older voice survives");
        assert_eq!(i.resolve("b"), "a");
        assert_eq!(merges[0].from_name, "Speaker 2");
        // Different people (0.6 alike) stay apart.
        let mut j = inner(&[("a", "Speaker 1", &[1.0, 0.0], false), ("b", "Speaker 2", &[0.6, 0.8], false)]);
        j.assign(&[1.0, 0.0], THEM, 0.75, true, None, &mut Vec::new());
        assert_eq!(j.speakers.len(), 2);
    }

    #[test]
    fn clear_forgets_voices_and_the_file() {
        let r = registry();
        r.rename("a", "Hanna");
        assert!(r.path.exists());
        assert_eq!(r.clear(), 1);
        assert!(!r.path.exists());
        assert_eq!(r.current("a"), None);
        assert!(r.inner.lock().unwrap().speakers.is_empty());
    }

    #[test]
    fn forget_drops_one_voice() {
        let r = registry();
        r.rename("a", "Hanna");
        assert_eq!(r.list().iter().map(|s| s.1.as_str()).collect::<Vec<_>>(), ["Hanna", "Speaker 2"]);
        assert_eq!(r.forget("a"), Some("Hanna".into()));
        assert_eq!(r.current("a"), None);
        assert_eq!(r.current("b"), Some(("b".into(), "Speaker 2".into())));
        assert!(!std::fs::read_to_string(&r.path).unwrap().contains("Hanna"));
        let _ = std::fs::remove_file(&r.path);
    }

    #[test]
    fn merged_voice_resolves_to_the_survivor() {
        let r = registry();
        r.rename("a", "Hanna");
        // Same name: "b" is merged into "a"; lines identified as "b" earlier now resolve to Hanna.
        assert_eq!(r.rename("b", "hanna"), Some(("Speaker 2".into(), "a".into(), "Hanna".into())));
        assert_eq!(r.current("b"), Some(("a".into(), "Hanna".into())));
        r.rename("b", "Hanna Meier"); // renaming via the old id renames the survivor
        assert_eq!(r.current("a"), Some(("a".into(), "Hanna Meier".into())));
        let _ = std::fs::remove_file(&r.path);
    }
}
