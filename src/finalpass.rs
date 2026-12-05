//! The final transcript of a recorded call (`<transcript>_final.txt`): after the call, the saved audio is
//! transcribed again with a bigger Whisper model, and the call participants are told apart by looking at the
//! whole recording at once (sherpa-onnx speaker diarization: pyannote segmentation, voiceprints, clustering).
//! Live, voices can only be decided sentence by sentence, without the later context.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, Local, NaiveDateTime, TimeDelta};
use std::ffi::{CString, c_void};

use sherpa_onnx_sys as sys;

use crate::retranscribe::{Job, Segment, SpeechParams, decode, timestamp};
use crate::writer::{Edit, read_edits};
use crate::segmenter::{RATE, Source};
use crate::speakers::{Embedder, NamedVoice};

const SEGMENTATION_FILE: &str = "pyannote-segmentation-3-0.onnx";
const SEGMENTATION_ARCHIVE: &str = "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2";
const SEGMENTATION_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2";
const SEGMENTATION_MEMBER: &str = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx";

/// A named voice may be this far below the live threshold and still give a cluster its name: a cluster's
/// voiceprint averages many sentences, so it is cleaner than a single sentence's.
const NAMED_MARGIN: f32 = 0.05;
/// Consecutive sentences of one voice are joined into one line while closer than this and not too long.
const JOIN_GAP_S: f64 = 2.0;
const JOIN_MAX_CHARS: usize = 400;

pub struct FinalJob {
    /// The recording (`<transcript>.mp3`); `<transcript>.txt` and `<transcript>.timeline` are next to it.
    pub audio: PathBuf,
    pub model: String,
    pub backend: String,
    pub language: String,
    pub vocabulary: String,
    pub voice_model: String,
    pub named: Vec<NamedVoice>,
    pub voice_threshold: f32,
    /// sherpa-onnx clustering threshold: larger = fewer speakers.
    pub cluster_threshold: f32,
    /// GPU: prefer OpenVINO's int8 Whisper model.
    pub int8: bool,
    /// Diarize (CPU) while Whisper runs (GPU) instead of afterwards; ignored with the CPU backend.
    pub parallel: bool,
    /// CPU threads for the voiceprints that name the clusters.
    pub voice_threads: i32,
}

/// Maps positions in the recording to wall-clock time, from `<audio>.timeline` (written by the recorder).
#[derive(Default, Debug)]
pub struct Timeline {
    pub channels: Vec<Source>,
    marks: Vec<(f64, NaiveDateTime)>,
}

impl Timeline {
    pub fn parse(text: &str) -> Timeline {
        let mut t = Timeline::default();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("# channels:") {
                t.channels = rest.split_whitespace().filter_map(Source::from_id).collect();
            } else if let Some((offset, time)) = line.split_once('\t') {
                if let (Ok(o), Ok(w)) = (offset.trim().parse::<f64>(), NaiveDateTime::parse_from_str(time.trim(), "%Y-%m-%dT%H:%M:%S%.f")) {
                    t.marks.push((o, w));
                }
            }
        }
        t
    }

    /// Wall-clock time of `offset` seconds into the recording.
    pub fn wall(&self, offset: f64) -> Option<NaiveDateTime> {
        let (o, w) = self.marks.iter().rev().find(|(o, _)| *o <= offset + 1e-6).or(self.marks.first())?;
        Some(*w + TimeDelta::microseconds(((offset - o) * 1e6) as i64))
    }

    /// Recording offset of a wall-clock time (inverse of `wall`), if it falls into a recorded stretch.
    pub fn offset(&self, wall: NaiveDateTime, duration: f64) -> Option<f64> {
        for (i, (o, w)) in self.marks.iter().enumerate() {
            let end = self.marks.get(i + 1).map_or(duration, |m| m.0);
            let off = o + (wall - *w).as_seconds_f64();
            if off >= *o - 0.5 && off <= end + 0.5 {
                return Some(off);
            }
        }
        None
    }
}

/// Lines of the live transcript as (time of day, label), to reuse its names for the clusters.
fn live_lines(transcript: &Path, date: Option<NaiveDateTime>) -> Vec<(NaiveDateTime, String)> {
    let Some(date) = date.map(|d| d.date()) else { return Vec::new() };
    let Ok(text) = std::fs::read_to_string(transcript) else { return Vec::new() };
    text.lines()
        .filter_map(|l| {
            let rest = l.strip_prefix('[')?;
            let (time, rest) = rest.split_once("] [")?;
            let (label, _) = rest.split_once("] ")?;
            let t = chrono::NaiveTime::parse_from_str(time, "%H:%M:%S").ok()?;
            // Screenshots and the user's notes are not voices.
            (label != "Screenshot" && label != crate::app::NOTE_LABEL).then(|| (date.and_time(t), label.to_string()))
        })
        .collect()
}

/// Silences the audio of paragraphs removed (redacted) from the live transcript, in every channel, so the
/// bigger model never hears them: from just before the line's time to just after its spoken length. Returns
/// how many stretches were silenced. (Dropping sentences afterwards is unreliable: the final model's sentences
/// can span several live lines.)
fn silence_removed(channels: &mut [Vec<f32>], edits: &[Edit], timeline: &Timeline) -> usize {
    let Some(date) = timeline.wall(0.0).map(|w| w.date()) else { return 0 };
    let duration = channels.first().map_or(0.0, |c| c.len() as f64 / RATE as f64);
    let mut count = 0;
    for e in edits {
        let Edit::Remove { time, seconds } = e else { continue };
        // Exact to the millisecond (older files: to the second, so a second more is silenced).
        let Ok(t) = chrono::NaiveTime::parse_from_str(time, "%H:%M:%S%.f") else { continue };
        let whole_second = !time.contains('.');
        let Some(off) = timeline.offset(date.and_time(t), duration) else { continue };
        let a = ((off - 0.2).max(0.0) * RATE as f64) as usize;
        let b = ((off + *seconds as f64 + 0.3 + if whole_second { 1.0 } else { 0.0 }) * RATE as f64) as usize;
        for c in channels.iter_mut() {
            let (a, b) = (a.min(c.len()), b.min(c.len()));
            c[a..b].fill(0.0);
        }
        count += 1;
    }
    if count > 0 {
        log::info!("Final transcript: {count} removed paragraph(s) silenced in the audio");
    }
    count
}

/// The label most live lines carry within the given stretches of the recording.
fn majority_label(stretches: &[(f64, f64)], live: &[(NaiveDateTime, String)], timeline: &Timeline, duration: f64) -> Option<String> {
    let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (time, label) in live {
        if let Some(off) = timeline.offset(*time, duration) {
            if stretches.iter().any(|(a, b)| off >= a - 0.5 && off <= b + 0.5) {
                *counts.entry(label.as_str()).or_default() += 1;
            }
        }
    }
    counts.into_iter().max_by_key(|(_, n)| *n).map(|(l, _)| l.to_string())
}

/// A voiceprint for some stretches of audio: the longest ones, up to 30 s together.
fn voiceprint(embedder: &Embedder, audio: &[f32], stretches: &[(f64, f64)]) -> Option<Vec<f32>> {
    let mut by_length: Vec<(f64, f64)> = stretches.to_vec();
    by_length.sort_by(|a, b| (b.1 - b.0).total_cmp(&(a.1 - a.0)));
    let mut samples = Vec::new();
    for (a, b) in by_length {
        let (a, b) = (((a * RATE as f64) as usize).min(audio.len()), ((b * RATE as f64) as usize).min(audio.len()));
        samples.extend_from_slice(&audio[a..b]);
        if samples.len() >= 30 * RATE {
            break;
        }
    }
    (samples.len() >= RATE).then(|| embedder.embed(&samples).ok()).flatten()
}

/// The named voice (of `source`) a voiceprint belongs to, if any.
pub fn named_match(emb: &[f32], named: &[NamedVoice], source: Source, threshold: f32) -> Option<String> {
    named_scores(emb, named, source, threshold).max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| named[i].name.clone())
}

/// (index, score) of the named voices of `source` close enough to a voiceprint.
fn named_scores<'a>(emb: &'a [f32], named: &'a [NamedVoice], source: Source, threshold: f32) -> impl Iterator<Item = (usize, f32)> + 'a {
    named
        .iter()
        .enumerate()
        .filter(move |(_, n)| n.source.is_none_or(|s| s == source))
        .map(move |(i, n)| (i, n.voiceprint.iter().zip(emb).map(|(x, y)| x * y).sum::<f32>()))
        .filter(move |(_, score)| *score >= threshold - NAMED_MARGIN)
}

/// Names for the clusters of one channel, in order of appearance: each named voice goes to at most one cluster
/// (the closest pairs first), then the name most live lines of a cluster had if no other cluster has it yet,
/// else "Voice A", "B", … So two different people never get the same name.
fn name_clusters(prints: &[Option<Vec<f32>>], majority: &[Option<String>], named: &[NamedVoice], source: Source, threshold: f32) -> Vec<String> {
    let mut names: Vec<Option<String>> = vec![None; prints.len()];
    let mut pairs: Vec<(usize, usize, f32)> = prints
        .iter()
        .enumerate()
        .filter_map(|(k, p)| p.as_ref().map(|p| (k, p)))
        .flat_map(|(k, p)| named_scores(p, named, source, threshold).map(move |(n, s)| (k, n, s)).collect::<Vec<_>>())
        .collect();
    pairs.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut used = vec![false; named.len()];
    for (k, n, _) in pairs {
        if names[k].is_none() && !used[n] {
            names[k] = Some(named[n].name.clone());
            used[n] = true;
        }
    }
    let mut letters = 0u8;
    for k in 0..names.len() {
        if names[k].is_some() {
            continue;
        }
        let taken = |l: &String| names.iter().flatten().any(|n| n.eq_ignore_ascii_case(l));
        names[k] = Some(match majority[k].clone().filter(|l| !taken(l)) {
            Some(l) => l,
            None => {
                letters += 1;
                format!("Voice {}", (b'A' + letters - 1) as char)
            }
        });
    }
    names.into_iter().flatten().collect()
}

/// The cluster covering most of `a..b`, else the nearest one.
pub(crate) fn cluster_at(clusters: &[(f64, f64, usize)], a: f64, b: f64) -> Option<usize> {
    let overlap = |c: &(f64, f64, usize)| (c.1.min(b) - c.0.max(a)).max(0.0);
    let best = clusters.iter().max_by(|x, y| overlap(x).total_cmp(&overlap(y)))?;
    if overlap(best) > 0.0 {
        return Some(best.2);
    }
    let dist = |c: &(f64, f64, usize)| if c.1 < a { a - c.1 } else { (c.0 - b).max(0.0) };
    clusters.iter().min_by(|x, y| dist(x).total_cmp(&dist(y))).map(|c| c.2)
}

/// Joins consecutive sentences of one voice into lines: (start, label, text).
pub fn join_lines(labelled: &[(f64, f64, String, String)]) -> Vec<(f64, String, String)> {
    let mut lines: Vec<(f64, f64, String, String)> = Vec::new();
    for (a, b, label, text) in labelled {
        match lines.last_mut() {
            Some(l) if l.2 == *label && a - l.1 <= JOIN_GAP_S && l.3.len() + text.len() < JOIN_MAX_CHARS => {
                l.1 = *b;
                l.3.push(' ');
                l.3.push_str(text);
            }
            _ => lines.push((*a, *b, label.clone(), text.clone())),
        }
    }
    lines.into_iter().map(|(a, _, l, t)| (a, l, t)).collect()
}

// In sherpa-onnx-c-api.dll, but not in the Rust wrappers: diarization reporting its progress (voiceprints of
// `done` of `total` chunks). The return value of the callback is ignored by sherpa-onnx.
type DiarizationProgress = unsafe extern "C" fn(done: i32, total: i32, arg: *mut c_void) -> i32;
unsafe extern "C" {
    fn SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
        sd: *const sys::offline_speaker_diarization::OfflineSpeakerDiarization,
        samples: *const f32,
        n: i32,
        callback: Option<DiarizationProgress>,
        arg: *mut c_void,
    ) -> *const sys::offline_speaker_diarization::OfflineSpeakerDiarizationResult;
}

unsafe extern "C" fn report_progress(done: i32, total: i32, arg: *mut c_void) -> i32 {
    // SAFETY: `arg` is the `&mut dyn FnMut(f32)` passed by `diarize`, alive for the whole (synchronous) call.
    let progress = unsafe { &mut *(arg as *mut &mut dyn FnMut(f32)) };
    progress(done as f32 / total.max(1) as f32);
    0
}

/// Speaker diarization of a whole recording: (start s, end s, cluster) per stretch of speech, by start time.
/// `progress` gets the share done (0..1); the voiceprints of all stretches take most of the time, minutes for
/// an hour-long call.
pub(crate) fn diarize(audio: &[f32], voice_model: &str, threshold: f32, progress: &mut dyn FnMut(f32)) -> Result<Vec<(f64, f64, usize)>> {
    use sys::offline_speaker_diarization as d;
    let segmentation = crate::models::ensure_from_archive(SEGMENTATION_FILE, SEGMENTATION_ARCHIVE, SEGMENTATION_URL, SEGMENTATION_MEMBER)?;
    let embedding = crate::speakers::model_path(voice_model)?;
    let threads = std::thread::available_parallelism().map(|n| (n.get() / 2).max(1) as i32).unwrap_or(2);
    let c = |s: &str| CString::new(s).context("path with a NUL character");
    let (segmentation, embedding, cpu) = (c(&segmentation.to_string_lossy())?, c(&embedding.to_string_lossy())?, c("cpu")?);
    // The sherpa-onnx defaults otherwise (as its Rust wrapper sets them).
    let config = d::OfflineSpeakerDiarizationConfig {
        segmentation: d::OfflineSpeakerSegmentationModelConfig {
            pyannote: d::OfflineSpeakerSegmentationPyannoteModelConfig { model: segmentation.as_ptr(), window_shift_ratio: 0.1 },
            num_threads: threads,
            debug: 0,
            provider: cpu.as_ptr(),
        },
        embedding: sys::speaker_embedding::SpeakerEmbeddingExtractorConfig { model: embedding.as_ptr(), num_threads: threads, debug: 0, provider: cpu.as_ptr() },
        clustering: d::FastClusteringConfig { num_clusters: -1, threshold, compute_confidence: 0 },
        min_duration_on: 0.3,
        min_duration_off: 0.5,
    };
    // SAFETY: the C strings outlive the calls; every object created here is destroyed here.
    unsafe {
        let sd = d::SherpaOnnxCreateOfflineSpeakerDiarization(&config);
        anyhow::ensure!(!sd.is_null(), "could not start speaker diarization");
        let mut progress = progress;
        let arg = &mut progress as *mut &mut dyn FnMut(f32) as *mut c_void;
        let result = SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(sd, audio.as_ptr(), audio.len() as i32, Some(report_progress), arg);
        d::SherpaOnnxDestroyOfflineSpeakerDiarization(sd);
        anyhow::ensure!(!result.is_null(), "speaker diarization failed");
        let n = d::SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result).max(0) as usize;
        let segments = d::SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result);
        let out = if segments.is_null() || n == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(segments, n).iter().map(|s| (s.start as f64, s.end as f64, s.speaker.max(0) as usize)).collect()
        };
        if !segments.is_null() {
            d::SherpaOnnxOfflineSpeakerDiarizationDestroySegment(segments);
        }
        d::SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result);
        Ok(out)
    }
}

/// Makes `<transcript>_final.txt`; returns its path and how many call voices were found. `wait` is called
/// often from every thread doing the work and blocks while the work has to pause (a live call has priority).
pub fn run(
    job: &FinalJob,
    speech: SpeechParams,
    threads: i32,
    beam: i32,
    progress: &mut dyn FnMut(&str, f32),
    wait: &(dyn Fn() + Sync),
) -> Result<(PathBuf, usize)> {
    progress("reading the recording", 0.0);
    let mut channels = decode(&job.audio)?;
    let duration = channels[0].len() as f64 / RATE as f64;
    let timeline = Timeline::parse(&std::fs::read_to_string(job.audio.with_extension("timeline")).unwrap_or_default());
    let sources: Vec<Source> = if timeline.channels.len() == channels.len() {
        timeline.channels.clone()
    } else if channels.len() >= 2 {
        vec![Source::Me, Source::Them]
    } else {
        vec![Source::Them]
    };
    let labels: Vec<&str> = sources.iter().map(|s| s.label()).collect();
    // Paragraphs removed from the live transcript stay out; the user's notes are added at their time.
    let edits = read_edits(&job.audio.with_extension("edits"));
    silence_removed(&mut channels, &edits, &timeline);

    // 1. Text, with the bigger model.
    let text_job = Job {
        file: job.audio.clone(),
        model: job.model.clone(),
        backend: job.backend.clone(),
        language: job.language.clone(),
        vocabulary: job.vocabulary.clone(),
        int8: job.int8,
        use_previous: true,
    };
    let mut text_progress = |t: &str, f: f32| {
        wait();
        progress(t, f * 0.85)
    };
    // Diarization only needs the audio: with Whisper on the GPU it can run on the CPU at the same time.
    let parallel = job.parallel && job.backend != "cpu";
    let started = std::time::Instant::now();
    let (t, mut diarized) = if parallel {
        let them: Vec<usize> = (0..channels.len()).filter(|&c| sources.get(c) == Some(&Source::Them)).collect();
        let channels = &channels;
        std::thread::scope(|scope| {
            let handles: Vec<_> = them
                .iter()
                .map(|&c| (c, scope.spawn(move || diarize(&channels[c], &job.voice_model, job.cluster_threshold, &mut |_| wait()))))
                .collect();
            let t = crate::retranscribe::transcribe_channels(channels, &labels, &text_job, speech, threads, beam, &mut text_progress);
            log::info!("Final transcript: text ready after {:.0} s", started.elapsed().as_secs_f64());
            let diarized: Vec<(usize, Result<Vec<(f64, f64, usize)>>)> = handles
                .into_iter()
                .map(|(c, h)| (c, h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("speaker diarization crashed")))))
                .collect();
            log::info!("Final transcript: voices ready after {:.0} s (in parallel)", started.elapsed().as_secs_f64());
            (t, diarized)
        })
    } else {
        (crate::retranscribe::transcribe_channels(&channels, &labels, &text_job, speech, threads, beam, &mut text_progress), Vec::new())
    };
    let t = t?;

    // 2. Voices.
    progress("telling voices apart", 0.86);
    let embedder = Embedder::load(&job.voice_model, job.voice_threads)?;
    let live = live_lines(&job.audio.with_extension("txt"), timeline.wall(0.0));
    let mut channel_labels: Vec<Vec<String>> = vec![Vec::new(); channels.len()]; // per channel: label per cluster
    let mut clusters_per_channel: Vec<Vec<(f64, f64, usize)>> = vec![Vec::new(); channels.len()];
    let mut call_voices = 0;
    for (c, source) in sources.iter().enumerate() {
        let speech_of = |c: usize| t.segments.iter().filter(|s| s.2 == c).map(|s| (s.0, s.1)).collect::<Vec<_>>();
        if *source == Source::Them {
            let clusters = match diarized.iter().position(|(x, _)| *x == c) {
                Some(i) => diarized.swap_remove(i).1?,
                None => diarize(&channels[c], &job.voice_model, job.cluster_threshold, &mut |f| {
                    wait();
                    progress("telling voices apart", 0.86 + f * 0.11)
                })?,
            };
            let count = clusters.iter().map(|c| c.2 + 1).max().unwrap_or(0);
            for k in 0..count {
                let spans: Vec<String> =
                    clusters.iter().filter(|x| x.2 == k).map(|x| format!("{:.1}-{:.1}", x.0, x.1)).collect();
                log::info!("Voice cluster {k}: {}", spans.join(", "));
            }
            // Name only the clusters that get sentences, in order of appearance (fragments get no letter).
            let mut order: Vec<usize> = Vec::new();
            for seg in t.segments.iter().filter(|s| s.2 == c) {
                if let Some(k) = cluster_at(&clusters, seg.0, seg.1) {
                    if !order.contains(&k) {
                        order.push(k);
                    }
                }
            }
            let stretches_of = |k: usize| clusters.iter().filter(|x| x.2 == k).map(|x| (x.0, x.1)).collect::<Vec<(f64, f64)>>();
            let prints: Vec<Option<Vec<f32>>> = order.iter().map(|&k| voiceprint(&embedder, &channels[c], &stretches_of(k))).collect();
            let majority: Vec<Option<String>> = order.iter().map(|&k| majority_label(&stretches_of(k), &live, &timeline, duration)).collect();
            let mut names = vec![String::new(); count];
            for (&k, name) in order.iter().zip(name_clusters(&prints, &majority, &job.named, *source, job.voice_threshold)) {
                names[k] = name;
            }
            let mut distinct: Vec<&String> = order.iter().map(|&k| &names[k]).collect();
            distinct.dedup();
            distinct.sort();
            distinct.dedup();
            call_voices = distinct.len();
            channel_labels[c] = names;
            clusters_per_channel[c] = clusters;
        } else {
            // The mic: one person (or the room); keep the live name.
            let stretches = speech_of(c);
            let name = voiceprint(&embedder, &channels[c], &stretches)
                .and_then(|e| named_match(&e, &job.named, *source, job.voice_threshold))
                .or_else(|| majority_label(&stretches, &live, &timeline, duration))
                .unwrap_or_else(|| source.label().to_string());
            channel_labels[c] = vec![name];
        }
    }

    log::info!("Final transcript: text and voices done after {:.0} s", started.elapsed().as_secs_f64());

    // 3. Label each sentence and write the file.
    progress("writing", 0.98);
    let labelled: Vec<(f64, f64, String, String)> = t
        .segments
        .iter()
        .map(|(a, b, c, text): &Segment| {
            let names = &channel_labels[*c];
            let label = if clusters_per_channel[*c].is_empty() {
                names.first().cloned().unwrap_or_else(|| labels[*c].to_string())
            } else {
                cluster_at(&clusters_per_channel[*c], *a, *b).and_then(|k| names.get(k).cloned()).unwrap_or_else(|| labels[*c].to_string())
            };
            (*a, *b, label, text.clone())
        })
        .collect();
    let stem = job.audio.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let out = job.audio.with_file_name(format!("{stem}_final.txt"));
    let started: Option<DateTime<Local>> = timeline.wall(0.0).and_then(|w| w.and_local_timezone(Local).single());
    let mut text = format!(
        "# Final transcript of {stem}{}\n# {}; {} call voice(s) found; transcribed in {:.0} s\n",
        started.map_or(String::new(), |s| format!(" (recording started {})", s.format("%Y-%m-%d %H:%M:%S"))),
        t.info.detail,
        call_voices,
        t.seconds_taken,
    );
    if !edits.is_empty() {
        text.push_str("# Removed paragraphs and notes from the live transcript are applied; text edits are not\n");
    }
    let mut lines: Vec<(String, String)> = join_lines(&labelled)
        .into_iter()
        .map(|(at, label, line)| {
            let time = timeline.wall(at).map_or_else(|| timestamp(at), |w| w.format("%H:%M:%S").to_string());
            (time.clone(), format!("[{time}] [{label}] {line}\n"))
        })
        .collect();
    let notes = edits.iter().filter_map(|e| match e {
        Edit::Note { time, text } => Some((time.clone(), format!("[{time}] [{}] {text}\n", crate::app::NOTE_LABEL))),
        _ => None,
    });
    lines.extend(notes);
    if started.is_some() {
        lines.sort_by(|a, b| a.0.cmp(&b.0)); // times of day (stable: a note stays after a line of the same second)
    }
    for (_, line) in lines {
        text.push_str(&line);
    }
    std::fs::write(&out, text).with_context(|| format!("writing {}", out.display()))?;
    log::info!("Final transcript ({call_voices} call voices, {:.0} s): {}", t.seconds_taken, out.display());
    progress("done", 1.0);
    Ok((out, call_voices))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(name: &str, print: &[f32], source: Option<Source>) -> NamedVoice {
        NamedVoice { name: name.into(), voiceprint: print.to_vec(), source }
    }

    #[test]
    fn a_name_goes_to_one_cluster_only() {
        let named = vec![voice("Hanna", &[1.0, 0.0, 0.0], Some(Source::Them))];
        // Both clusters are close to Hanna; the closer one gets the name, the other its live label or a letter.
        let prints = vec![Some(vec![0.75, 0.66, 0.0]), Some(vec![0.9, 0.0, 0.44])];
        let majority = vec![Some("Hanna".to_string()), Some("Speaker 3".to_string())];
        assert_eq!(name_clusters(&prints, &majority, &named, Source::Them, 0.75), ["Voice A", "Hanna"]);
        let majority = vec![Some("Speaker 3".to_string()), None];
        assert_eq!(name_clusters(&prints, &majority, &named, Source::Them, 0.75), ["Speaker 3", "Hanna"]);
    }

    #[test]
    fn timeline_maps_both_ways_across_a_pause() {
        let t = Timeline::parse("# channels: me them\n0.000\t2026-11-17T10:00:00.000\n60.000\t2026-11-17T10:05:00.000\n");
        assert_eq!(t.channels, vec![Source::Me, Source::Them]);
        let fmt = |o: f64| t.wall(o).unwrap().format("%H:%M:%S").to_string();
        assert_eq!(fmt(30.0), "10:00:30");
        assert_eq!(fmt(61.0), "10:05:01", "after the pause the clock jumps");
        let at = |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S").unwrap();
        assert_eq!(t.offset(at("2026-11-17T10:05:10"), 120.0), Some(70.0));
        assert_eq!(t.offset(at("2026-11-17T10:03:00"), 120.0), None, "during the pause");
    }

    #[test]
    fn clusters_get_named_voices_and_lines_are_joined() {
        let named = vec![voice("Hanna", &[1.0, 0.0], Some(Source::Them)), voice("Me-voice", &[0.0, 1.0], Some(Source::Me))];
        assert_eq!(named_match(&[0.72, 0.69], &named, Source::Them, 0.75).as_deref(), Some("Hanna"));
        assert_eq!(named_match(&[0.0, 1.0], &named, Source::Them, 0.75), None, "mic voices are not call voices");
        let clusters = vec![(0.0, 5.0, 0), (5.0, 9.0, 1)];
        assert_eq!(cluster_at(&clusters, 4.0, 8.5), Some(1));
        assert_eq!(cluster_at(&clusters, 9.5, 10.0), Some(1));
        let lines = join_lines(&[
            (0.0, 2.0, "A".into(), "Hello.".into()),
            (2.5, 4.0, "A".into(), "How are you?".into()),
            (4.2, 5.0, "B".into(), "Fine.".into()),
        ]);
        assert_eq!(lines, vec![(0.0, "A".into(), "Hello. How are you?".into()), (4.2, "B".into(), "Fine.".into())]);
    }

    #[test]
    fn live_labels_are_read_with_their_times() {
        let dir = std::env::temp_dir().join(format!("verba-final-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t.txt");
        std::fs::write(&f, "# Transcript started\n[10:00:05] [Rakesh] Hello\n[10:00:09] [Screenshot] s.png\n[10:00:10] [Note] Ask Rakesh\n[10:00:12] [Speaker 3] Yes\n").unwrap();
        let date = NaiveDateTime::parse_from_str("2026-11-17T10:00:00", "%Y-%m-%dT%H:%M:%S").ok();
        let lines = live_lines(&f, date);
        assert_eq!(lines.iter().map(|l| l.1.as_str()).collect::<Vec<_>>(), ["Rakesh", "Speaker 3"]);
        let t = Timeline::parse("0.000\t2026-11-17T10:00:00.000\n");
        assert_eq!(majority_label(&[(4.0, 8.0)], &lines, &t, 60.0).as_deref(), Some("Rakesh"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn removed_paragraphs_are_silenced() {
        let t = Timeline::parse("0.000\t2026-11-17T10:00:00.000\n");
        let mut channels = vec![vec![1.0f32; 20 * RATE], vec![1.0f32; 20 * RATE]];
        let edits = vec![Edit::Remove { time: "10:00:05.400".into(), seconds: 3.0 }, Edit::Note { time: "10:00:06".into(), text: "x".into() }];
        assert_eq!(silence_removed(&mut channels, &edits, &t), 1);
        let at = |s: f64| channels[1][(s * RATE as f64) as usize];
        assert_eq!((at(5.1), at(5.3), at(7.0), at(8.6), at(8.8)), (1.0, 0.0, 0.0, 0.0, 1.0));
        assert_eq!(channels[0][(7.0 * RATE as f64) as usize], 0.0, "every channel");
    }
}
