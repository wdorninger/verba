//! Tells call participants apart by voice and remembers the ones the user has named. The decision rules are in
//! `matching`; this module adds the voice model, the shared state and `speakers.json`.

pub mod calibration;
mod matching;

use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig};

pub use matching::Merge;
pub use matching::normalize;
use matching::{Decision, Evidence, Speaker, Voices};

use crate::segmenter::{RATE, Source};
use crate::whisper::Part;

/// Default voice model: wespeaker ResNet34 fine-tuned with a large margin (same size and speed as the plain
/// ResNet34, lower error). Others from the same sherpa-onnx release can be set in `[speakers] model`.
pub const DEFAULT_MODEL: &str = "wespeaker_en_voxceleb_resnet34_LM.onnx";
const MODEL_BASE_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/";

/// The voice model file (downloaded on first use).
pub fn model_path(model: &str) -> Result<PathBuf> {
    let model = if model.trim().is_empty() { DEFAULT_MODEL } else { model.trim() };
    crate::models::ensure(model, &format!("{MODEL_BASE_URL}{model}"))
}

/// Below this many samples (0.5 s) a voiceprint is mostly noise.
const MIN_EMBED_SAMPLES: usize = RATE / 2;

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
        calibration::activate(if model.trim().is_empty() { DEFAULT_MODEL } else { model });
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

/// A named voice, for matching the voices of a whole recording afterwards (final transcript).
#[derive(Clone, Debug)]
pub struct NamedVoice {
    pub name: String,
    pub voiceprint: Vec<f32>,
    pub source: Option<Source>,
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

#[derive(Serialize, Deserialize)]
struct SavedFile {
    model: String,
    speakers: Vec<SavedSpeaker>,
}

/// Who a line is: (speaker id, name).
pub type Who = (String, String);

pub struct SpeakerRegistry {
    path: PathBuf,
    /// Voice model file name; voiceprints of different models can't be compared.
    model: String,
    /// Shown once in the window (e.g. names set aside after a model change).
    notice: Mutex<Option<String>>,
    threshold: Mutex<f32>,
    min_samples: usize,
    inner: Mutex<Voices>,
    embedder: Mutex<Option<Embedder>>,
    /// Automatic merges not yet passed on to the transcript and window.
    merges: Mutex<Vec<Merge>>,
    /// This session's voiceprints with their time span and source, so a sentence the user gives to a voice
    /// ("This line") can teach it.
    prints: Mutex<std::collections::VecDeque<HeardPrint>>,
}

struct HeardPrint {
    from: f64,
    to: f64,
    source: Source,
    print: Vec<f32>,
}

impl HeardPrint {
    /// Mostly (over half) inside `from..to`: a voiceprint of that paragraph, not of the sentence next to it.
    fn within(&self, from: f64, to: f64) -> bool {
        let overlap = (self.to.min(to + 0.3) - self.from.max(from - 0.3)).max(0.0);
        overlap > 0.5 * (self.to - self.from).max(0.01)
    }
}

/// Voiceprints kept for "This line" (a few hours of sentences).
const MAX_PRINTS: usize = 3000;

fn random_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
    format!("{:08x}", h.finish() as u32)
}

/// Groups of consecutive parts for voice recognition: a long sentence alone; consecutive short sentences
/// together until they reach `min_seconds` (a voiceprint of under ~1.5 s is mostly noise).
pub fn voice_groups(parts: &[Part], min_seconds: f32) -> Vec<std::ops::Range<usize>> {
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut short_since: Option<usize> = None;
    let len = |p: &Part| (p.1 - p.0).max(0.0);
    for (i, p) in parts.iter().enumerate() {
        if len(p) >= min_seconds {
            if let Some(s) = short_since.take() {
                groups.push(s..i);
            }
            groups.push(i..i + 1);
        } else {
            let s = *short_since.get_or_insert(i);
            if parts[s..=i].iter().map(len).sum::<f32>() >= min_seconds {
                groups.push(s..i + 1);
                short_since = None;
            }
        }
    }
    if let Some(s) = short_since {
        groups.push(s..parts.len());
    }
    groups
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
            inner: Mutex::new(Voices::new()),
            embedder: Mutex::new(None),
            merges: Mutex::new(Vec::new()),
            prints: Mutex::new(std::collections::VecDeque::new()),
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

    /// The voiceprint of some audio with the loaded model; None without a model, for too short audio or on error.
    pub fn embed(&self, audio: &[f32]) -> Option<Vec<f32>> {
        if audio.len() < MIN_EMBED_SAMPLES {
            return None;
        }
        let e = self.embedder.lock().unwrap();
        match e.as_ref()?.embed(audio) {
            Ok(v) => Some(v),
            Err(err) => {
                log::error!("Speaker identification failed: {err:#}");
                None
            }
        }
    }

    /// The current (id, name) of a voice, following renames and merges. Lines identified before a rename or merge
    /// are written with this, so the new name is used everywhere from then on.
    pub fn current(&self, speaker_id: &str) -> Option<Who> {
        let inner = self.inner.lock().unwrap();
        let id = inner.resolve(speaker_id);
        inner.speakers.iter().find(|s| s.id == id).map(|s| (s.id.clone(), s.name.clone()))
    }

    /// Whoever spoke on this source shortly before `at` (seconds), as a fallback for audio too short to tell.
    pub fn last_recent(&self, source: Source, at: f64) -> Option<Who> {
        let inner = self.inner.lock().unwrap();
        inner.recent(source, at).map(|sp| (sp.id.clone(), sp.name.clone()))
    }

    /// The voice of a voiceprint (`emb`, None if there was too little audio) of `samples` samples heard on
    /// `source` at `at` (seconds on any steady clock). `single`: one sentence (several short sentences together
    /// may be two people, so they never teach or create a voice). None when it can't be told.
    pub fn identify(&self, emb: Option<&[f32]>, samples: usize, single: bool, source: Source, at: f64) -> Option<Who> {
        let emb = emb?;
        let evidence = if single && samples >= self.min_samples { Evidence::Long } else { Evidence::Short };
        let threshold = *self.threshold.lock().unwrap();
        let mut inner = self.inner.lock().unwrap();
        let last = inner.recent(source, at).map(|s| s.id.clone());
        let mut merges = Vec::new();
        let decision = inner.assign(emb, source, threshold, evidence, last.as_deref(), &mut merges);
        if !merges.is_empty() {
            self.merges.lock().unwrap().extend(merges);
        }
        let index = match decision {
            Decision::Voice { index, .. } => index,
            Decision::New => {
                let score = inner.best_score(emb, source);
                let i = inner.add(random_id(), emb.to_vec(), source);
                log::info!("New voice: {} (best previous match {score:.2})", inner.speakers[i].name);
                i
            }
            Decision::Unclear => {
                log::debug!("{:.1}s: voice unclear", samples as f32 / RATE as f32);
                return None; // the caller decides from the neighbouring sentences
            }
        };
        log::debug!("{:.1}s: voice {} ({decision:?})", samples as f32 / RATE as f32, inner.speakers[index].name);
        let (id, name) = (inner.speakers[index].id.clone(), inner.speakers[index].name.clone());
        inner.set_last(source, id.clone(), at);
        Some((id, name))
    }

    /// The user gave the sentence(s) heard from `from` to `to` (seconds, the clock of `identify`) to voice
    /// `speaker_id`: their voiceprints teach that voice (with double weight: the user is sure).
    pub fn confirm(&self, speaker_id: &str, from: f64, to: f64) {
        let prints: Vec<Vec<f32>> = {
            let heard = self.prints.lock().unwrap();
            heard.iter().filter(|p| p.within(from, to)).map(|p| p.print.clone()).collect()
        };
        let mut inner = self.inner.lock().unwrap();
        let Some(i) = inner.index_of(speaker_id) else { return };
        let source = inner.speakers[i].source;
        let heard_source = self.prints.lock().unwrap().iter().find(|p| p.within(from, to)).map(|p| p.source);
        if source.is_some() && heard_source.is_some() && source != heard_source {
            return; // a call voice is never taught with the microphone, or the other way round
        }
        for p in &prints {
            inner.speakers[i].learn(p, 2);
        }
        log::info!("{} voiceprint(s) confirmed for {}", prints.len(), inner.speakers[i].name);
        if inner.speakers[i].named && !prints.is_empty() {
            if let Err(e) = self.save_locked(&inner) {
                log::error!("Could not save {}: {e:#}", self.path.display());
            }
        }
    }

    /// A new name given to one paragraph only (heard from `from` to `to`, the clock of `identify`): a new named
    /// voice made from that paragraph's voiceprints, so the person is recognised by this name from now on
    /// (and in later calls). Other lines of the voice the paragraph was taken for keep their name. None when no
    /// voiceprint of that time is known (e.g. a loaded transcript) or the paragraph mixes mic and call.
    pub fn name_from_line(&self, name: &str, from: f64, to: f64) -> Option<Who> {
        let name = name.trim();
        let heard: Vec<(Source, Vec<f32>)> = {
            let prints = self.prints.lock().unwrap();
            prints.iter().filter(|p| p.within(from, to)).map(|p| (p.source, p.print.clone())).collect()
        };
        let source = heard.first()?.0;
        if name.is_empty() || heard.iter().any(|h| h.0 != source) {
            return None;
        }
        let dim = heard[0].1.len();
        let sum: Vec<f32> = (0..dim).map(|d| heard.iter().map(|h| h.1[d]).sum()).collect();
        let mut inner = self.inner.lock().unwrap();
        let id = random_id();
        let mut sp = Speaker::new(id.clone(), name.to_string(), normalize(sum), Some(source));
        sp.named = true;
        sp.count = (heard.len() as u32 * 2).max(2); // the user is sure, like a confirmed line
        for other in inner.speakers.iter().filter(|o| o.source == Some(source)) {
            log::info!("{name} vs {}: {:.2}", other.name, other.score(&sp.centroid));
        }
        inner.speakers.push(sp);
        if let Err(e) = self.save_locked(&inner) {
            log::error!("Could not save {}: {e:#}", self.path.display());
        }
        log::info!("New named voice {name} from one paragraph ({} voiceprint(s))", heard.len());
        Some((id, name.to_string()))
    }

    /// Who said each part of a chunk from `source` starting at `at` (seconds): voices are recognised per
    /// group (`voice_groups`), and a part too short to tell takes the voice of the next part, else the previous
    /// one, else whoever spoke last, else the source's label. `embed` computes a voiceprint (or None).
    pub fn label_parts(
        &self,
        audio: &[f32],
        parts: &[Part],
        source: Source,
        at: f64,
        min_seconds: f32,
        embed: &mut dyn FnMut(&[f32]) -> Option<Vec<f32>>,
    ) -> Vec<Who> {
        let mut whos: Vec<Option<Who>> = vec![None; parts.len()];
        for group in voice_groups(parts, min_seconds) {
            let a = ((parts[group.start].0 * RATE as f32) as usize).min(audio.len());
            let b = ((parts[group.end - 1].1 * RATE as f32) as usize).clamp(a, audio.len());
            let emb = embed(&audio[a..b]);
            let (from, to) = (at + parts[group.start].0 as f64, at + parts[group.end - 1].1 as f64);
            if let Some(print) = &emb {
                let mut heard = self.prints.lock().unwrap();
                if heard.len() >= MAX_PRINTS {
                    heard.pop_front();
                }
                heard.push_back(HeardPrint { from, to, source, print: print.clone() });
            }
            let who = self.identify(emb.as_deref(), b - a, group.len() == 1, source, from);
            for w in &mut whos[group] {
                *w = who.clone();
            }
        }
        // An unclear short sentence ("Thanks.", "Great.") usually opens the next speaker's turn, so take the
        // following sentence's voice, else the previous one, else whoever spoke last.
        let end = at + parts.last().map_or(0.0, |p| p.1 as f64);
        let fallback = (source.id().to_string(), source.label().to_string());
        (0..whos.len())
            .map(|i| {
                whos[i].clone().unwrap_or_else(|| {
                    let after = whos[i + 1..].iter().flatten().next().cloned();
                    let before = whos[..i].iter().rev().flatten().next().cloned();
                    after.or(before).or_else(|| self.last_recent(source, end)).unwrap_or_else(|| fallback.clone())
                })
            })
            .collect()
    }

    pub fn take_notice(&self) -> Option<String> {
        self.notice.lock().unwrap().take()
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Named voices as (name, voiceprint, source), for matching the voices of a whole recording afterwards.
    pub fn named_voiceprints(&self) -> Vec<NamedVoice> {
        let inner = self.inner.lock().unwrap();
        inner
            .speakers
            .iter()
            .filter(|s| s.named)
            .map(|s| NamedVoice { name: s.name.clone(), voiceprint: s.centroid.clone(), source: s.source })
            .collect()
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
        inner.last.retain(|l| l.id != id);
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

    /// A new call or transcript begins: unnamed voices ("Speaker N") belonged to the one before and are dropped,
    /// so they are never matched again in a later call (only named voices are kept, and only they are saved).
    /// Returns how many were dropped.
    pub fn forget_unnamed(&self) -> usize {
        let mut inner = self.inner.lock().unwrap();
        let gone: Vec<String> = inner.speakers.iter().filter(|s| !s.named).map(|s| s.id.clone()).collect();
        // Each call counts its unnamed voices from "Speaker 1" again.
        inner.next_number = 1;
        if gone.is_empty() {
            return 0;
        }
        inner.speakers.retain(|s| s.named);
        let ids: std::collections::HashSet<String> = inner.speakers.iter().map(|s| s.id.clone()).collect();
        // Merge links only matter while one of their ends is alive; a link into a dropped voice is useless.
        inner.merged.retain(|_, into| ids.contains(into.as_str()));
        inner.last.retain(|l| ids.contains(&l.id));
        log::info!("{} unnamed voice(s) of the previous call forgotten", gone.len());
        gone.len()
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

    fn save_locked(&self, inner: &Voices) -> Result<()> {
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
            inner.speakers.push(Speaker::new(id.into(), name.into(), c.to_vec(), Some(Source::Them)));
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

    #[test]
    fn short_sentences_share_a_voiceprint() {
        let p = |a: f32, b: f32| (a, b, String::new());
        // long, short, short (together 1.6 s), long, short at the end
        let parts = vec![p(0.0, 3.0), p(3.0, 3.8), p(3.8, 4.6), p(4.6, 8.0), p(8.0, 8.5)];
        let groups = voice_groups(&parts, 1.5);
        assert_eq!(groups, vec![0..1, 1..3, 3..4, 4..5]);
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
    fn a_paragraph_takes_only_its_own_voiceprints() {
        let p = |from, to| HeardPrint { from, to, source: Source::Them, print: vec![1.0] };
        // The paragraph 10.0–14.0: its own sentence, not the neighbours that end or start near it.
        assert!(p(10.1, 13.9).within(10.0, 14.0));
        assert!(!p(6.0, 10.2).within(10.0, 14.0));
        assert!(!p(13.8, 18.0).within(10.0, 14.0));
        // Two short sentences grouped into one voiceprint that is mostly this paragraph.
        assert!(p(9.5, 13.0).within(10.0, 14.0));
    }

    #[test]
    fn unnamed_voices_do_not_outlive_their_call() {
        let r = registry();
        r.rename("a", "Hanna");
        r.inner.lock().unwrap().set_last(Source::Them, "b".into(), 0.0);
        assert_eq!(r.forget_unnamed(), 1);
        assert_eq!(r.list().iter().map(|s| s.1.as_str()).collect::<Vec<_>>(), ["Hanna"]);
        assert_eq!(r.current("b"), None);
        assert!(r.last_recent(Source::Them, 1.0).is_none(), "the dropped voice doesn't keep the turn");
        assert_eq!(r.forget_unnamed(), 0);
        assert_eq!(r.inner.lock().unwrap().next_number, 1, "the next call starts at Speaker 1");
        let saved = std::fs::read_to_string(&r.path).unwrap();
        assert!(saved.contains("Hanna") && !saved.contains("Speaker 2"));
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
