//! `--voices <recording.mp3|wav>… [--threshold 0.84] [--sweep]  [--name-at 120] [--fresh]`
//! [--scores]: replays live voice
//! recognition over the call channel of a saved recording and compares it with speaker diarization of the whole
//! call (the final transcript's method) as the reference. Prints numbers and labels only, never text.
//!
//! - purity: share of speech whose live voice mostly covers one reference voice (low = names mixed up)
//! - coverage: share of speech whose reference voice mostly has one live voice (low = one person, many names)
//! - after naming: at `--name-at` seconds every live voice is renamed after its reference voice ("P0", "P1", …),
//!   as the user would. Afterwards, of the named people's speech: "right" has their name, "wrong name" another
//!   person's (names mixed up), "split" another label such as a new "Speaker N"; "others named" is the share
//!   of people not named yet who got one of the names.
//!
//! The Whisper sentence times and the diarization are cached in the temp folder (times only), so a sweep or a
//! changed rule replays in seconds. The real speakers.json is copied, never changed (`--fresh`: start empty).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::engine::Engine;
use crate::retranscribe::{SpeechParams, decode, speech_windows};
use crate::segmenter::{RATE, Source};
use crate::speakers::{Embedder, SpeakerRegistry};
use crate::whisper::{Part, Prompt};

/// What is cached per recording: chunks (sample range and sentence times within it) and reference clusters.
#[derive(Serialize, Deserialize)]
struct Cache {
    chunks: Vec<(usize, usize, Vec<(f32, f32)>)>,
    clusters: Vec<(f64, f64, usize)>,
}

fn arg<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// Live-sized chunks: the speech windows of the recording, cut to at most `max` samples.
fn chunks_of(audio: &[f32], speech: SpeechParams, max: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (a, b) in speech_windows(audio, speech) {
        let pieces = (b - a).div_ceil(max.max(RATE));
        let step = (b - a).div_ceil(pieces.max(1));
        let mut s = a;
        while s < b {
            out.push((s, (s + step).min(b)));
            s += step;
        }
    }
    out
}

fn build_cache(cfg: &Config, audio: &[f32], speech: SpeechParams) -> Result<Cache> {
    let max = (cfg.f64("segmenter", "max_chunk_seconds") * RATE as f64) as usize;
    let ranges = chunks_of(audio, speech, max);
    let model = cfg.str("whisper", "model");
    println!("transcribing {} chunks with '{model}' for the sentence times…", ranges.len());
    let (mut engine, info) = Engine::load(
        &model,
        &cfg.str("whisper", "backend"),
        cfg.i64("whisper", "cpu_threads") as i32,
        cfg.i64("whisper", "beam_size") as i32,
        cfg.bool("experimental", "int8_models"),
    )?;
    println!("  {}", info.detail);
    let language = cfg.str("whisper", "language");
    let language = (!language.is_empty()).then_some(language.as_str());
    let prompt = Prompt { vocabulary: cfg.str("whisper", "vocabulary"), previous: String::new() };
    let mut chunks = Vec::new();
    for (n, &(a, b)) in ranges.iter().enumerate() {
        if n % 50 == 0 {
            println!("  {n}/{}", ranges.len());
        }
        let (parts, _, _) = engine.transcribe(&audio[a..b], language, &prompt)?;
        let len = (b - a) as f32 / RATE as f32;
        let times: Vec<(f32, f32)> = parts
            .iter()
            .map(|p| {
                let s = if p.0.is_finite() { p.0.clamp(0.0, len) } else { 0.0 };
                (s, if p.1.is_finite() { p.1.clamp(s, len) } else { len })
            })
            .collect();
        if !times.is_empty() {
            chunks.push((a, b, times));
        }
    }
    println!("diarizing the whole call (reference)…");
    let clusters = crate::finalpass::diarize(audio, &cfg.str("speakers", "model"), cfg.f64("final", "cluster_threshold") as f32)?;
    Ok(Cache { chunks, clusters })
}

/// One replay's result: (start s, end s, label) per sentence, and when the voices were named (if they were).
struct Replay {
    labelled: Vec<(f64, f64, String)>,
    named_at: Option<f64>,
}

struct Setup<'a> {
    audio: &'a [f32],
    cache: &'a Cache,
    model: String,
    min_seconds: f64,
    named_file: Option<PathBuf>,
    name_at: Option<f64>,
}

fn replay(cx: &Setup, threshold: f64, embed: &mut dyn FnMut(usize, usize) -> Option<Vec<f32>>) -> Result<Replay> {
    let tmp = std::env::temp_dir().join(format!("verba-voiceeval-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    if let Some(f) = &cx.named_file {
        std::fs::copy(f, &tmp).context("copying speakers.json")?;
    }
    let registry = SpeakerRegistry::new(tmp.clone(), &cx.model, threshold, cx.min_seconds);
    let base = cx.audio.as_ptr() as usize;
    let mut out: Vec<(f64, f64, String)> = Vec::new();
    let mut named_at = None;
    for (a, b, times) in &cx.cache.chunks {
        let at = *a as f64 / RATE as f64;
        if let (Some(t), None) = (cx.name_at, named_at) {
            if at >= t {
                name_like_the_user(&registry, &mut out, &cx.cache.clusters);
                named_at = Some(at);
            }
        }
        let parts: Vec<Part> = times.iter().map(|(s, e)| (*s, *e, String::new())).collect();
        let chunk = &cx.audio[*a..*b];
        let mut by_range = |slice: &[f32]| {
            let start = (slice.as_ptr() as usize - base) / std::mem::size_of::<f32>();
            embed(start, start + slice.len())
        };
        let whos = registry.label_parts(chunk, &parts, Source::Them, at, cx.min_seconds as f32, &mut by_range);
        registry.take_merges();
        for ((s, e), (id, _)) in times.iter().zip(whos) {
            out.push((at + *s as f64, at + *e as f64, id));
        }
    }
    // Lines are shown with the voice's final name (renames and merges relabel earlier lines live too).
    let labelled = out.into_iter().map(|(s, e, id)| (s, e, registry.current(&id).map_or(id, |w| w.1))).collect();
    let _ = std::fs::remove_file(&tmp);
    Ok(Replay { labelled, named_at })
}

/// Renames every live voice heard so far after the reference voice most of its speech belongs to ("P<k>").
fn name_like_the_user(registry: &SpeakerRegistry, so_far: &mut [(f64, f64, String)], clusters: &[(f64, f64, usize)]) {
    let mut share: HashMap<String, HashMap<usize, f64>> = HashMap::new();
    for (s, e, id) in so_far.iter() {
        let id = registry.current(id).map_or(id.clone(), |w| w.0);
        if let Some(k) = crate::finalpass::cluster_at(clusters, *s, *e) {
            *share.entry(id).or_default().entry(k).or_default() += e - s;
        }
    }
    for (id, ks) in share {
        if let Some((k, _)) = ks.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            registry.rename(&id, &format!("P{k}"));
        }
    }
}

/// (purity, coverage, voices) of labelled sentences against the reference clusters, weighted by duration.
fn score(labelled: &[(f64, f64, String)], clusters: &[(f64, f64, usize)]) -> (f64, f64, usize) {
    let mut by_label: HashMap<&str, HashMap<usize, f64>> = HashMap::new();
    let mut by_cluster: HashMap<usize, HashMap<&str, f64>> = HashMap::new();
    let mut total = 0.0;
    for (s, e, label) in labelled {
        let Some(k) = crate::finalpass::cluster_at(clusters, *s, *e) else { continue };
        let d = e - s;
        *by_label.entry(label).or_default().entry(k).or_default() += d;
        *by_cluster.entry(k).or_default().entry(label).or_default() += d;
        total += d;
    }
    let purity = by_label.values().map(|m| m.values().cloned().fold(0.0, f64::max)).sum::<f64>() / total.max(1e-9);
    let coverage = by_cluster.values().map(|m| m.values().cloned().fold(0.0, f64::max)).sum::<f64>() / total.max(1e-9);
    (purity, coverage, by_label.len())
}

/// After the naming, as shares of speech: (named people with their name, named people with another person's
/// name, named people under another label, people not named yet who got a name).
fn after_naming(r: &Replay, clusters: &[(f64, f64, usize)]) -> Option<(f64, f64, f64, f64)> {
    let t = r.named_at?;
    let named: Vec<String> = r.labelled.iter().filter(|x| x.2.starts_with('P')).map(|x| x.2.clone()).collect();
    let (mut right, mut wrong, mut split, mut known) = (0.0, 0.0, 0.0, 0.0);
    let (mut stray, mut unknown) = (0.0, 0.0);
    for (s, e, label) in r.labelled.iter().filter(|x| x.0 >= t) {
        let Some(k) = crate::finalpass::cluster_at(clusters, *s, *e) else { continue };
        let d = e - s;
        let own = format!("P{k}");
        if named.contains(&own) {
            known += d;
            if *label == own {
                right += d;
            } else if label.starts_with('P') {
                wrong += d;
            } else {
                split += d;
            }
        } else {
            unknown += d;
            if label.starts_with('P') {
                stray += d;
            }
        }
    }
    let share = |x: f64, of: f64| x / of.max(1e-9);
    Some((share(right, known), share(wrong, known), share(split, known), share(stray, unknown)))
}

/// One recording's call channel with its cached sentence times, reference voices and voiceprints.
struct Recording {
    stem: String,
    audio: Vec<f32>,
    cache: Cache,
    prints: HashMap<(usize, usize), Option<Vec<f32>>>,
}

fn load(cfg: &Config, path: &str, speech: SpeechParams) -> Result<Recording> {
    let file = Path::new(path);
    let mut channels = decode(file)?;
    let audio = channels.swap_remove(if channels.len() >= 2 { 1 } else { 0 }); // right = the call
    let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let cache_path = std::env::temp_dir().join("verba-voiceeval").join(format!("{stem}-{}.json", audio.len()));
    let cache: Cache = match std::fs::read_to_string(&cache_path).ok().and_then(|t| serde_json::from_str(&t).ok()) {
        Some(c) => c,
        None => {
            let c = build_cache(cfg, &audio, speech)?;
            std::fs::create_dir_all(cache_path.parent().unwrap())?;
            std::fs::write(&cache_path, serde_json::to_string(&c)?)?;
            c
        }
    };
    let refs = cache.clusters.iter().map(|c| c.2).max().map_or(0, |m| m + 1);
    let speech_s: f64 = cache.chunks.iter().flat_map(|c| c.2.iter().map(|t| (t.1 - t.0) as f64)).sum();
    println!(
        "{stem}: {:.0} min, {:.0} min of sentences in {} chunks; reference: {refs} voice(s)",
        audio.len() as f64 / RATE as f64 / 60.0,
        speech_s / 60.0,
        cache.chunks.len()
    );
    Ok(Recording { stem, audio, cache, prints: HashMap::new() })
}

/// `--voices a.mp3 [b.mp3 …]`: each recording is replayed and scored; the last row per threshold is the mean.
pub fn run(args: &[String], _first: &str) -> Result<()> {
    let cfg = Config::load();
    let speech = SpeechParams {
        silence_seconds: cfg.f64("segmenter", "silence_seconds"),
        min_speech_seconds: cfg.f64("segmenter", "min_speech_seconds"),
        min_rms: cfg.f64("segmenter", "min_rms") as f32,
        noise_ratio: cfg.f64("segmenter", "noise_ratio") as f32,
    };
    let start = args.iter().position(|a| a == "--voices").map_or(args.len(), |i| i + 1);
    let mut paths: Vec<&String> = args[start..].iter().take_while(|a| !a.starts_with("--")).collect();
    paths.sort_by_key(|p| crate::file_name(Path::new(p.as_str())));
    let mut recordings = paths.iter().map(|p| load(&cfg, p, speech)).collect::<Result<Vec<_>>>()?;

    let model = cfg.str("speakers", "model");
    let embedder = Embedder::load(&model, cfg.i64("speakers", "threads") as i32)?;
    let min_seconds = cfg.f64("speakers", "min_seconds");
    if args.iter().any(|a| a == "--scores") {
        for r in &mut recordings {
            let (audio, prints) = (&r.audio, &mut r.prints);
            let mut embed = |a: usize, b: usize| prints.entry((a, b)).or_insert_with(|| (b - a >= RATE / 2).then(|| embedder.embed(&audio[a..b]).ok()).flatten()).clone();
            println!("{}", r.stem);
            scores(&r.cache, min_seconds, &mut embed);
        }
        return Ok(());
    }
    let thresholds: Vec<f64> = if args.iter().any(|a| a == "--sweep") {
        vec![0.75, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9]
    } else {
        vec![arg(args, "--threshold").and_then(|t| t.parse().ok()).unwrap_or(cfg.f64("speakers", "threshold"))]
    };
    let named_file = config_named_file(args);
    println!("threshold  call        voices  purity  coverage  | after naming (named people): right  wrong name  split | others named");
    for t in thresholds {
        let (mut purity_sum, mut coverage_sum) = (0.0, 0.0);
        for r in &mut recordings {
            let cx = Setup {
                audio: &r.audio,
                cache: &r.cache,
                model: model.clone(),
                min_seconds,
                named_file: named_file.clone(),
                name_at: Some(arg(args, "--name-at").and_then(|t| t.parse().ok()).unwrap_or(120.0)),
            };
            let (audio, prints) = (&r.audio, &mut r.prints);
            let mut embed = |a: usize, b: usize| prints.entry((a, b)).or_insert_with(|| (b - a >= RATE / 2).then(|| embedder.embed(&audio[a..b]).ok()).flatten()).clone();
            let rep = replay(&cx, t, &mut embed)?;
            let (purity, coverage, voices) = score(&rep.labelled, &r.cache.clusters);
            purity_sum += purity;
            coverage_sum += coverage;
            let pc = |x: f64| format!("{:5.1} %", x * 100.0);
            let after = after_naming(&rep, &r.cache.clusters)
                .map_or("-".to_string(), |(a, b, c, d)| format!("{}     {}   {} | {}", pc(a), pc(b), pc(c), pc(d)));
            let call: String = r.stem.chars().skip(20).take(10).collect();
            println!("{t:9.2}  {call:<10}  {voices:6}  {:5.1} %  {:6.1} %  | {after}", purity * 100.0, coverage * 100.0);
        }
        let n = recordings.len().max(1) as f64;
        println!("{t:9.2}  {:<10}          {:5.1} %  {:6.1} %", "MEAN", purity_sum / n * 100.0, coverage_sum / n * 100.0);
    }
    Ok(())
}

/// The speakers.json whose named voices the replay starts with (a copy of it), unless `--fresh`.
fn config_named_file(args: &[String]) -> Option<PathBuf> {
    if args.iter().any(|a| a == "--fresh") {
        return None;
    }
    let f = crate::config::root().join("speakers.json");
    f.exists().then_some(f)
}

/// `--scores`: how alike two long sentences are when the reference says it's the same person, and when not
/// (cosine percentiles). A threshold separates people only where the two ranges don't overlap.
fn scores(cache: &Cache, min_seconds: f64, embed: &mut dyn FnMut(usize, usize) -> Option<Vec<f32>>) {
    let mut prints: Vec<(usize, Vec<f32>)> = Vec::new();
    for (a, _, times) in &cache.chunks {
        for (s, e) in times {
            if ((e - s) as f64) < min_seconds {
                continue;
            }
            let (from, to) = (a + (*s as f64 * RATE as f64) as usize, a + (*e as f64 * RATE as f64) as usize);
            let at = *a as f64 / RATE as f64;
            let Some(k) = crate::finalpass::cluster_at(&cache.clusters, at + *s as f64, at + *e as f64) else { continue };
            if let Some(p) = embed(from, to) {
                prints.push((k, p));
            }
        }
    }
    let pct = |v: &mut Vec<f32>, q: f64| {
        v.sort_by(|a, b| a.total_cmp(b));
        v.get(((v.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f32::NAN)
    };
    println!("{} long sentences; cosine percentiles      5%    25%    50%    75%    95%", prints.len());
    let dim = prints.first().map_or(0, |p| p.1.len());
    let mean: Vec<f32> = (0..dim).map(|d| prints.iter().map(|p| p.1[d]).sum::<f32>() / prints.len().max(1) as f32).collect();
    let centred: Vec<(usize, Vec<f32>)> = prints
        .iter()
        .map(|(k, p)| (*k, crate::speakers::normalize(p.iter().zip(&mean).map(|(x, m)| x - m).collect())))
        .collect();
    for (title, set) in [("as is", &prints), ("call average removed", &centred)] {
        let (mut same, mut other) = (Vec::new(), Vec::new());
        for i in 0..set.len() {
            for j in i + 1..set.len() {
                let c: f32 = set[i].1.iter().zip(&set[j].1).map(|(x, y)| x * y).sum();
                if set[i].0 == set[j].0 { same.push(c) } else { other.push(c) }
            }
        }
        println!(" {title}");
        for (name, v) in [("same person", &mut same), ("different people", &mut other)] {
            let q: Vec<String> = [0.05, 0.25, 0.5, 0.75, 0.95].iter().map(|q| format!("{:5.2}", pct(v, *q))).collect();
            println!("  {name:<18} ({:6} pairs)  {}", v.len(), q.join("  "));
        }
    }
}
