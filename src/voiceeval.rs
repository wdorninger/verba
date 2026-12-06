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
    /// Diarization with the voice model of caches made before `references` (the default model).
    clusters: Vec<(f64, f64, usize)>,
    /// Diarization per voice model (file name), so the reference doesn't change with the model under test.
    #[serde(default)]
    references: HashMap<String, Vec<(f64, f64, usize)>>,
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
    Ok(Cache { chunks, clusters: Vec::new(), references: HashMap::new() })
}

/// The reference voices of a call: diarization with `models[0]`; with two models only the stretches both agree
/// on (after matching their voices by overlap), so neither model's own mistakes count as the truth.
fn reference(cfg: &Config, audio: &[f32], cache: &mut Cache, models: &[String]) -> Result<(Vec<(f64, f64, usize)>, bool)> {
    let mut changed = false;
    if !cache.clusters.is_empty() && !cache.references.contains_key(crate::speakers::DEFAULT_MODEL) {
        cache.references.insert(crate::speakers::DEFAULT_MODEL.to_string(), cache.clusters.clone());
        changed = true;
    }
    for m in models {
        if !cache.references.contains_key(m) {
            println!("  diarizing the whole call with {m} (reference)…");
            let c = crate::finalpass::diarize(audio, m, cfg.f64("final", "cluster_threshold") as f32, &mut |_| {})?;
            cache.references.insert(m.clone(), c);
            changed = true;
        }
    }
    let a = &cache.references[&models[0]];
    if models.len() < 2 {
        return Ok((a.clone(), changed));
    }
    Ok((agreement(a, &cache.references[&models[1]]), changed))
}

/// The stretches where two diarizations agree, labelled with the first one's voices.
fn agreement(a: &[(f64, f64, usize)], b: &[(f64, f64, usize)]) -> Vec<(f64, f64, usize)> {
    let mut overlap: HashMap<(usize, usize), f64> = HashMap::new();
    let mut pieces = Vec::new();
    for x in a {
        for y in b {
            let (s, e) = (x.0.max(y.0), x.1.min(y.1));
            if e > s {
                *overlap.entry((x.2, y.2)).or_default() += e - s;
                pieces.push((s, e, x.2, y.2));
            }
        }
    }
    let best = |key: &dyn Fn(&(usize, usize)) -> usize, val: &dyn Fn(&(usize, usize)) -> usize| {
        let mut m: HashMap<usize, (usize, f64)> = HashMap::new();
        for (k, d) in &overlap {
            let e = m.entry(key(k)).or_insert((val(k), 0.0));
            if *d > e.1 {
                *e = (val(k), *d);
            }
        }
        m
    };
    let a_to_b = best(&|k| k.0, &|k| k.1);
    let b_to_a = best(&|k| k.1, &|k| k.0);
    pieces
        .into_iter()
        .filter(|p| a_to_b.get(&p.2).map(|x| x.0) == Some(p.3) && b_to_a.get(&p.3).map(|x| x.0) == Some(p.2))
        .map(|p| (p.0, p.1, p.2))
        .collect()
}

/// One replay's result: (start s, end s, label) per sentence, and when the voices were named (if they were).
struct Replay {
    labelled: Vec<(f64, f64, String)>,
    named_at: Option<f64>,
}

struct Setup<'a> {
    audio: &'a [f32],
    cache: &'a Cache,
    reference: &'a [(f64, f64, usize)],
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
                name_like_the_user(&registry, &mut out, cx.reference);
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
    reference: Vec<(f64, f64, usize)>,
    prints: HashMap<(usize, usize), Option<Vec<f32>>>,
    /// Where `prints` are kept between runs (per voice model).
    prints_base: PathBuf,
}

fn load(cfg: &Config, path: &str, speech: SpeechParams, ref_models: &[String]) -> Result<Recording> {
    let file = Path::new(path);
    let mut channels = decode(file)?;
    let audio = channels.swap_remove(if channels.len() >= 2 { 1 } else { 0 }); // right = the call
    let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let cache_path = std::env::temp_dir().join("verba-voiceeval").join(format!("{stem}-{}.json", audio.len()));
    let mut cache: Cache = match std::fs::read_to_string(&cache_path).ok().and_then(|t| serde_json::from_str(&t).ok()) {
        Some(c) => c,
        None => build_cache(cfg, &audio, speech)?,
    };
    let (reference, changed) = reference(cfg, &audio, &mut cache, ref_models)?;
    if changed || !cache_path.exists() {
        std::fs::create_dir_all(cache_path.parent().unwrap())?;
        std::fs::write(&cache_path, serde_json::to_string(&cache)?)?;
    }
    let refs = reference.iter().map(|c| c.2).collect::<std::collections::HashSet<_>>().len();
    let covered: f64 = reference.iter().map(|c| c.1 - c.0).sum();
    let speech_s: f64 = cache.chunks.iter().flat_map(|c| c.2.iter().map(|t| (t.1 - t.0) as f64)).sum();
    println!(
        "{stem}: {:.0} min, {:.0} min of sentences in {} chunks; reference: {refs} voice(s) over {:.0} min",
        audio.len() as f64 / RATE as f64 / 60.0,
        speech_s / 60.0,
        cache.chunks.len(),
        covered / 60.0
    );
    let prints_base = cache_path.with_extension("");
    Ok(Recording { stem, audio, cache, reference, prints: HashMap::new(), prints_base })
}

/// `--voices a.mp3 [b.mp3 …]`: each recording is replayed and scored; the last row per threshold is the mean.
/// `--model X`: the voice model under test (default `[speakers] model`); `--ref-model A[,B]`: the model(s) of the
/// reference diarization (default the built-in default model; two = only where both agree).
/// `--lab`: compares ways to learn from earlier calls (`voicelab`), each call scored with the others only.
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
    let ref_models: Vec<String> = arg(args, "--ref-model")
        .unwrap_or(crate::speakers::DEFAULT_MODEL)
        .split(',')
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .collect();
    println!("reference: {}", ref_models.join(" + "));
    let mut recordings = paths.iter().map(|p| load(&cfg, p, speech, &ref_models)).collect::<Result<Vec<_>>>()?;

    if args.iter().any(|a| a == "--calibrate") {
        return calibrate(&cfg, args, &mut recordings);
    }
    let model = arg(args, "--model").map(str::to_string).unwrap_or_else(|| cfg.str("speakers", "model"));
    let model = if model.trim().is_empty() { crate::speakers::DEFAULT_MODEL.to_string() } else { model };
    println!("voice model under test: {model}");
    let embedder = Embedder::load(&model, cfg.i64("speakers", "threads") as i32)?;
    for r in &mut recordings {
        r.prints = load_prints(&r.prints_base, &model);
    }
    let min_seconds = cfg.f64("speakers", "min_seconds");
    let timing = std::cell::Cell::new((0.0f64, 0.0f64)); // (seconds computing, seconds of audio)
    let embed_with = |audio: &[f32], a: usize, b: usize| {
        let t = std::time::Instant::now();
        let p = (b - a >= RATE / 2).then(|| embedder.embed(&audio[a..b]).ok()).flatten();
        let (c, s) = timing.get();
        timing.set((c + t.elapsed().as_secs_f64(), s + (b - a) as f64 / RATE as f64));
        p
    };
    let lab = args.iter().any(|a| a == "--lab");
    if lab || args.iter().any(|a| a == "--scores") {
        let mut data = Vec::new();
        for (n, r) in recordings.iter_mut().enumerate() {
            let (audio, prints) = (&r.audio, &mut r.prints);
            let mut embed = |a: usize, b: usize| prints.entry((a, b)).or_insert_with(|| embed_with(audio, a, b)).clone();
            for (voice, print) in long_prints(&r.cache, &r.reference, min_seconds, &mut embed) {
                data.push(crate::voicelab::Labeled { call: n, voice, print });
            }
            save_prints(&r.prints_base, &model, &r.prints);
        }
        report_speed(&timing.get());
        let methods = if lab { crate::voicelab::methods() } else { vec![crate::voicelab::Method::Raw, crate::voicelab::Method::CallMean] };
        println!("{} long sentences in {} calls", data.len(), recordings.len());
        println!("{:<34} {:>6} {:>7} {:>6}  {:>6} {:>6}  per call EER", "method", "EER", "vs avg", "d'", "same", "other");
        for m in methods {
            let o = crate::voicelab::evaluate(&data, recordings.len(), m);
            let per: Vec<String> = o.per_call.iter().map(|e| format!("{:.0}", e * 100.0)).collect();
            println!(
                "{:<34} {:5.1}% {:6.1}% {:6.2}  {:6.3} {:6.3}  {}",
                m.name(),
                o.eer * 100.0,
                o.eer_avg * 100.0,
                o.d_prime,
                o.median_same,
                o.median_other,
                per.join(" ")
            );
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
                reference: &r.reference,
                model: model.clone(),
                min_seconds,
                named_file: named_file.clone(),
                name_at: Some(arg(args, "--name-at").and_then(|t| t.parse().ok()).unwrap_or(120.0)),
            };
            let (audio, prints) = (&r.audio, &mut r.prints);
            let mut embed = |a: usize, b: usize| prints.entry((a, b)).or_insert_with(|| embed_with(audio, a, b)).clone();
            let rep = replay(&cx, t, &mut embed)?;
            let (purity, coverage, voices) = score(&rep.labelled, &r.reference);
            purity_sum += purity;
            coverage_sum += coverage;
            let pc = |x: f64| format!("{:5.1} %", x * 100.0);
            let after = after_naming(&rep, &r.reference)
                .map_or("-".to_string(), |(a, b, c, d)| format!("{}     {}   {} | {}", pc(a), pc(b), pc(c), pc(d)));
            let call: String = r.stem.chars().skip(20).take(10).collect();
            println!("{t:9.2}  {call:<10}  {voices:6}  {:5.1} %  {:6.1} %  | {after}", purity * 100.0, coverage * 100.0);
        }
        let n = recordings.len().max(1) as f64;
        println!("{t:9.2}  {:<10}          {:5.1} %  {:6.1} %", "MEAN", purity_sum / n * 100.0, coverage_sum / n * 100.0);
    }
    for r in &recordings {
        save_prints(&r.prints_base, &model, &r.prints);
    }
    report_speed(&timing.get());
    Ok(())
}

/// `--calibrate --model A,B,…`: how each model's scores line up with the first model's (the scale the threshold
/// on screen is set in). Scores are those of live matching: sentences of a call's second half against each voice's
/// average of its first half. The map `first ≈ a + b · model` puts the medians of "same person" and "different
/// people" on top of each other; then error rates at a few thresholds show whether the map holds in between.
fn calibrate(cfg: &Config, args: &[String], recordings: &mut [Recording]) -> Result<()> {
    let models: Vec<String> = arg(args, "--model").unwrap_or(crate::speakers::DEFAULT_MODEL).split(',').map(|m| m.trim().to_string()).collect();
    let min_seconds = cfg.f64("speakers", "min_seconds");
    let mut scored: Vec<(String, Vec<f32>, Vec<f32>)> = Vec::new();
    for model in &models {
        let embedder = std::cell::OnceCell::new();
        let mut data = Vec::new();
        for (n, r) in recordings.iter_mut().enumerate() {
            r.prints = load_prints(&r.prints_base, model);
            let (audio, prints) = (&r.audio, &mut r.prints);
            let mut embed = |a: usize, b: usize| {
                prints
                    .entry((a, b))
                    .or_insert_with(|| {
                        let e = embedder.get_or_init(|| Embedder::load(model, cfg.i64("speakers", "threads") as i32).expect("voice model"));
                        (b - a >= RATE / 2).then(|| e.embed(&audio[a..b]).ok()).flatten()
                    })
                    .clone()
            };
            for (voice, print) in long_prints(&r.cache, &r.reference, min_seconds, &mut embed) {
                data.push(crate::voicelab::Labeled { call: n, voice, print });
            }
            save_prints(&r.prints_base, model, &r.prints);
        }
        let (same, other) = crate::voicelab::live_scores(&data, recordings.len());
        scored.push((model.clone(), same, other));
    }
    let median = |v: &[f32]| {
        let mut v = v.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        v.get(v.len() / 2).copied().unwrap_or(f32::NAN)
    };
    let rates = |same: &[f32], other: &[f32], t: f32| {
        let miss = same.iter().filter(|&&s| s < t).count() as f64 / same.len().max(1) as f64;
        let fa = other.iter().filter(|&&s| s >= t).count() as f64 / other.len().max(1) as f64;
        (miss * 100.0, fa * 100.0)
    };
    let (ref_same, ref_other) = (median(&scored[0].1), median(&scored[0].2));
    println!("{:<52} {:>6} {:>6} {:>7} {:>7}   at 0.80 / 0.84 / 0.88 on screen: missed % · wrongly same %", "model", "same", "other", "a", "b");
    for (model, same, other) in &scored {
        let (ms, mo) = (median(same), median(other));
        let b = (ref_same - ref_other) / (ms - mo);
        let a = ref_same - b * ms;
        let cells: Vec<String> = [0.80f32, 0.84, 0.88]
            .iter()
            .map(|&t| {
                let (miss, fa) = rates(same, other, (t - a) / b);
                format!("{miss:4.1} · {fa:4.1}")
            })
            .collect();
        println!("{model:<52} {ms:6.3} {mo:6.3} {a:7.3} {b:7.3}   {}   (n {} / {})", cells.join("  "), same.len(), other.len());
    }
    Ok(())
}

fn report_speed(&(computing, audio): &(f64, f64)) {
    if audio > 0.0 {
        println!("voiceprints: {audio:.0} s of audio in {computing:.1} s ({:.1}× faster than real time)", audio / computing.max(1e-9));
    }
}

/// The voiceprints of a recording kept from earlier runs with this model.
fn prints_path(base: &Path, model: &str) -> PathBuf {
    let stem = base.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    base.with_file_name(format!("{stem}.{}.prints", model.trim_end_matches(".onnx")))
}

/// Format: per entry a, b (u64), length (u32), then the floats; little endian. Length 0 = no voiceprint.
fn load_prints(base: &Path, model: &str) -> HashMap<(usize, usize), Option<Vec<f32>>> {
    let mut out = HashMap::new();
    let Ok(bytes) = std::fs::read(prints_path(base, model)) else { return out };
    let mut i = 0;
    let take = |i: &mut usize, n: usize| -> Option<&[u8]> {
        let s = bytes.get(*i..*i + n)?;
        *i += n;
        Some(s)
    };
    while i < bytes.len() {
        let Some(a) = take(&mut i, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize) else { break };
        let Some(b) = take(&mut i, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize) else { break };
        let Some(n) = take(&mut i, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else { break };
        let Some(f) = take(&mut i, n * 4) else { break };
        let v: Vec<f32> = f.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        out.insert((a, b), (n > 0).then_some(v));
    }
    out
}

fn save_prints(base: &Path, model: &str, prints: &HashMap<(usize, usize), Option<Vec<f32>>>) {
    let mut bytes = Vec::new();
    for ((a, b), v) in prints {
        bytes.extend((*a as u64).to_le_bytes());
        bytes.extend((*b as u64).to_le_bytes());
        let v = v.as_deref().unwrap_or(&[]);
        bytes.extend((v.len() as u32).to_le_bytes());
        for x in v {
            bytes.extend(x.to_le_bytes());
        }
    }
    if let Err(e) = std::fs::write(prints_path(base, model), bytes) {
        eprintln!("could not keep the voiceprints: {e}");
    }
}

/// The speakers.json whose named voices the replay starts with (a copy of it), unless `--fresh`.
fn config_named_file(args: &[String]) -> Option<PathBuf> {
    if args.iter().any(|a| a == "--fresh") {
        return None;
    }
    let f = crate::config::root().join("speakers.json");
    f.exists().then_some(f)
}

/// Voiceprints of the long sentences that the reference gives to one voice: (voice, voiceprint).
fn long_prints(
    cache: &Cache,
    reference: &[(f64, f64, usize)],
    min_seconds: f64,
    embed: &mut dyn FnMut(usize, usize) -> Option<Vec<f32>>,
) -> Vec<(usize, Vec<f32>)> {
    let mut prints = Vec::new();
    for (a, _, times) in &cache.chunks {
        for (s, e) in times {
            if ((e - s) as f64) < min_seconds {
                continue;
            }
            let (from, to) = (a + (*s as f64 * RATE as f64) as usize, a + (*e as f64 * RATE as f64) as usize);
            let at = *a as f64 / RATE as f64;
            let Some(k) = strict_voice(reference, at + *s as f64, at + *e as f64) else { continue };
            if let Some(p) = embed(from, to) {
                prints.push((k, p));
            }
        }
    }
    prints
}

/// The reference voice covering most (at least 80 %) of a sentence; None when the sentence is mixed or not covered.
fn strict_voice(reference: &[(f64, f64, usize)], a: f64, b: f64) -> Option<usize> {
    let mut by: HashMap<usize, f64> = HashMap::new();
    for c in reference {
        let o = (c.1.min(b) - c.0.max(a)).max(0.0);
        if o > 0.0 {
            *by.entry(c.2).or_default() += o;
        }
    }
    let (k, d) = by.into_iter().max_by(|x, y| x.1.total_cmp(&y.1))?;
    (d >= 0.8 * (b - a)).then_some(k)
}
