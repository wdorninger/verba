//! Tray app: transcribes the microphone ([Me]) and the speaker output ([Them]) in the background.
//! Start with `--console` to see the log live.
#![windows_subsystem = "windows"]

mod answers;
mod app;
mod callwatch;
mod capture;
mod claude;
mod config;
mod engine;
mod finalpass;
mod hotkeys;
mod logger;
mod markdown;
mod models;
mod docx;
mod obsidian;
mod tags;
mod openvino;
mod playback;
mod profiles;
mod recorder;
mod retranscribe;
mod screenshots;
mod segmenter;
mod speakers;
mod textfilter;
mod theme;
mod toast;
mod transcriber;
mod tray;
mod ui;
mod voiceeval;
mod voicelab;
mod whisper;
mod writer;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use eframe::egui;

use crate::app::Core;
use crate::config::Config;

/// Opens a file or folder like a double click in Explorer.
/// A path's file name as text (empty if it has none).
pub fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

pub fn shell_open(path: &Path) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    let wide = |s: &std::ffi::OsStr| s.encode_wide().chain([0]).collect::<Vec<u16>>();
    let (verb, file) = (wide("open".as_ref()), wide(path.as_os_str()));
    unsafe {
        ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), file.as_ptr(), std::ptr::null(), std::ptr::null(), SW_SHOWNORMAL);
    }
}

fn attach_console() {
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AllocConsole, AttachConsole};
    unsafe {
        if AttachConsole(ATTACH_PARENT_PROCESS) == 0 {
            AllocConsole();
        }
    }
}

/// Only one instance at a time.
fn already_running() -> bool {
    use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    let name: Vec<u16> = "Local\\transcribe-tray-app".encode_utf16().chain([0]).collect();
    unsafe {
        let handle = CreateMutexW(std::ptr::null(), 0, name.as_ptr());
        let _ = handle; // never closed: held until the process exits
        GetLastError() == ERROR_ALREADY_EXISTS
    }
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> JoinHandle<()> {
    std::thread::Builder::new().name(name.into()).spawn(f).expect("spawn thread")
}

/// Mono 16 kHz samples of an audio file (channels mixed), for `--feed`.
fn read_audio(path: &str) -> anyhow::Result<Vec<f32>> {
    let channels = retranscribe::decode(Path::new(path))?;
    let n = channels.len() as f32;
    Ok((0..channels[0].len()).map(|i| channels.iter().map(|c| c[i]).sum::<f32>() / n).collect())
}

fn arg<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// `--int8` / `--fp16` override `[experimental] int8_models` (to compare both on the same file).
fn int8_flag(args: &[String], cfg: &Config) -> bool {
    if args.iter().any(|a| a == "--fp16") {
        return false;
    }
    args.iter().any(|a| a == "--int8") || cfg.bool("experimental", "int8_models")
}

/// `--transcribe <file.mp3|wav> [--model small] [--backend gpu|cpu] [--language en] [--vocabulary "A, B"] [--int8|--fp16]`: transcribes a recording
/// like Settings → Audio does, writes `<file>_<model>-<engine>.txt` next to it and prints it (also to check the
/// installation without a call). Model, engine and language default to config.toml.
fn transcribe_file(args: &[String], path: &str) -> anyhow::Result<()> {
    let cfg = Config::load();
    let job = retranscribe::Job {
        file: std::path::PathBuf::from(path),
        model: arg(args, "--model").map_or_else(|| cfg.str("whisper", "model"), str::to_string),
        backend: arg(args, "--backend").map_or_else(|| cfg.str("whisper", "backend"), str::to_string),
        language: arg(args, "--language").map_or_else(|| cfg.str("whisper", "language"), str::to_string),
        vocabulary: arg(args, "--vocabulary").map_or_else(|| cfg.str("whisper", "vocabulary"), str::to_string),
        int8: int8_flag(args, &cfg),
        // --no-previous: without the previous text as context (to compare).
        use_previous: !args.iter().any(|a| a == "--no-previous") && cfg.bool("whisper", "use_previous_text"),
    };
    let speech = retranscribe::SpeechParams {
        silence_seconds: cfg.f64("segmenter", "silence_seconds"),
        min_speech_seconds: cfg.f64("segmenter", "min_speech_seconds"),
        min_rms: cfg.f64("segmenter", "min_rms") as f32,
        noise_ratio: cfg.f64("segmenter", "noise_ratio") as f32,
    };
    let started = Instant::now();
    let mut last = String::new();
    let mut progress = |text: &str, done: f32| {
        let line = format!("{text} {:.0} %", done * 100.0);
        if line != last {
            println!("[{:6.1} s] {line}", started.elapsed().as_secs_f32());
            last = line;
        }
    };
    let threads = cfg.i64("whisper", "cpu_threads") as i32;
    let out = retranscribe::run(&job, speech, threads, cfg.i64("whisper", "beam_size") as i32, &mut progress)?;
    println!("written to {}
", out.display());
    print!("{}", std::fs::read_to_string(&out)?);
    Ok(())
}

/// `--final <file.mp3> [--model large-v3-turbo] [--backend gpu] [--int8|--fp16] [--parallel|--sequential]`: makes the final transcript of a recording
/// (as after a call) and prints it. Names come from `speakers.json` and the transcript next to the recording.
fn final_file(args: &[String], path: &str) -> anyhow::Result<()> {
    let cfg = Config::load();
    let registry = speakers::SpeakerRegistry::new(
        config::root().join("speakers.json"),
        &cfg.str("speakers", "model"),
        cfg.f64("speakers", "threshold"),
        cfg.f64("speakers", "min_seconds"),
    );
    let job = finalpass::FinalJob {
        audio: std::path::PathBuf::from(path),
        model: arg(args, "--model").map_or_else(|| cfg.str("final", "model"), str::to_string),
        backend: arg(args, "--backend").map_or_else(|| cfg.str("final", "backend"), str::to_string),
        language: cfg.str("whisper", "language"),
        vocabulary: cfg.str("whisper", "vocabulary"),
        voice_model: registry.model().to_string(),
        named: registry.named_voiceprints(),
        voice_threshold: registry.threshold(),
        cluster_threshold: arg(args, "--cluster-threshold").and_then(|t| t.parse().ok()).unwrap_or(cfg.f64("final", "cluster_threshold") as f32),
        int8: int8_flag(args, &cfg),
        // --parallel / --sequential override [experimental] parallel_diarization.
        parallel: !args.iter().any(|a| a == "--sequential")
            && (args.iter().any(|a| a == "--parallel") || cfg.bool("experimental", "parallel_diarization")),
        voice_threads: cfg.i64("speakers", "threads") as i32,
    };
    let speech = retranscribe::SpeechParams {
        silence_seconds: cfg.f64("segmenter", "silence_seconds"),
        min_speech_seconds: cfg.f64("segmenter", "min_speech_seconds"),
        min_rms: cfg.f64("segmenter", "min_rms") as f32,
        noise_ratio: cfg.f64("segmenter", "noise_ratio") as f32,
    };
    let started = Instant::now();
    let mut last = String::new();
    let mut progress = |text: &str, done: f32| {
        let line = format!("{text} {:.0} %", done * 100.0);
        if line != last {
            println!("[{:6.1} s] {line}", started.elapsed().as_secs_f32());
            last = line;
        }
    };
    let (out, _) = finalpass::run(&job, speech, cfg.i64("whisper", "cpu_threads") as i32, cfg.i64("whisper", "beam_size") as i32, &mut progress, &|| {})?;
    println!("written to {}
", out.display());
    print!("{}", std::fs::read_to_string(&out)?);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let console = args.iter().any(|a| a == "--console" || a == "--transcribe" || a == "--final" || a == "--voices");
    if console {
        attach_console();
    }
    logger::init(console);
    if let Some(i) = args.iter().position(|a| a == "--transcribe") {
        if let Err(e) = transcribe_file(&args, args.get(i + 1).map(String::as_str).unwrap_or("")) {
            println!("error: {e:#}");
        }
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--final") {
        if let Err(e) = final_file(&args, args.get(i + 1).map(String::as_str).unwrap_or("")) {
            println!("error: {e:#}");
        }
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--voices") {
        if let Err(e) = voiceeval::run(&args, args.get(i + 1).map(String::as_str).unwrap_or("")) {
            println!("error: {e:#}");
        }
        return;
    }
    if already_running() {
        log::warn!("Already running");
        return;
    }
    std::panic::set_hook(Box::new(|info| log::error!("Fatal error: {info}")));

    let mut cfg = Config::load();
    let claude_found = claude::first_search(&mut cfg);
    let show_on_start = cfg.bool("ui", "show_window_on_start");
    let sources = Core::capture_sources(&cfg);
    let (capture, capture_commands) = capture::channel();
    let (chunk_tx, chunk_rx) = crossbeam_channel::unbounded();
    let (core, ui_events) = Core::new(cfg, capture.clone(), chunk_rx.clone());
    let core = Arc::new(core);
    core.start_obsidian_mirror();
    if let Some(line) = claude_found {
        core.ui.send(app::UiEvent::Note(line));
    }

    // Threads joined on shutdown, in this order, each with how long it may take to finish.
    let mut senders = HashMap::new();
    let mut segmenters = Vec::new();
    let (record_tx, record_rx) = crossbeam_channel::unbounded();
    for &source in &sources {
        let (tx, rx) = crossbeam_channel::unbounded();
        senders.insert(source, tx);
        let (core, out, record) = (core.clone(), chunk_tx.clone(), record_tx.clone());
        segmenters.push(spawn(&format!("segmenter-{}", source.id()), move || segmenter::run(core, source, rx, out, record)));
    }
    drop(record_tx); // the recorder ends when the segmenters are gone
    let recorder = {
        let core = core.clone();
        // Left = mic, right = speakers.
        let order: Vec<segmenter::Source> =
            [segmenter::Source::Me, segmenter::Source::Them].into_iter().filter(|s| sources.contains(s)).collect();
        spawn("recorder", move || recorder::run(core, order, record_rx))
    };
    // `--feed a.wav b.wav …`: once the model is loaded, push WAV files (16 kHz mono) through the pipeline as if they
    // came from the speakers, to test transcription, voices and the window without a call.
    if let Some(i) = args.iter().position(|a| a == "--feed") {
        let files: Vec<String> = args[i + 1..].iter().take_while(|a| !a.starts_with("--")).cloned().collect();
        let (core, tx) = (core.clone(), chunk_tx.clone());
        spawn("feed", move || {
            while core.state() == app::State::Loading {
                std::thread::sleep(Duration::from_millis(200));
            }
            // Laid out back to back with a 1 s pause, ending now, like a real conversation.
            let clips: Vec<Vec<f32>> = files
                .iter()
                .filter_map(|f| read_audio(f).map_err(|e| log::error!("--feed {f}: {e:#}")).ok())
                .collect();
            let total_ms: i64 = clips.iter().map(|a| a.len() as i64 / 16 + 1000).sum();
            let mut start = chrono::Local::now() - chrono::TimeDelta::milliseconds(total_ms);
            for (n, audio) in clips.into_iter().enumerate() {
                let len_ms = audio.len() as i64 / 16;
                let _ = tx.send(segmenter::Chunk { source: segmenter::Source::Them, start, audio, chunk_id: 1_000_000 + n as u64 });
                start += chrono::TimeDelta::milliseconds(len_ms + 1000);
            }
        });
    }
    drop(chunk_tx);
    let transcriber = {
        let core = core.clone();
        spawn("transcriber", move || transcriber::run(core, chunk_rx))
    };
    let audio = {
        let core = core.clone();
        spawn("audio", move || capture::run(core, senders, capture_commands))
    };
    core.add_thread(audio, Duration::from_secs(2));
    for s in segmenters {
        core.add_thread(s, Duration::from_secs(2));
    }
    core.add_thread(recorder, Duration::from_secs(5));
    // Give the model a chance to finish what was already captured.
    core.add_thread(transcriber, Duration::from_secs(60));
    {
        let core = core.clone();
        spawn("call-watcher", move || callwatch::run(core));
    }
    {
        let core = core.clone();
        spawn("answers", move || answers::Answerer::run(core));
    }
    {
        let core = core.clone();
        spawn("screenshots", move || screenshots::run_auto(core));
    }

    let icon = egui::IconData { rgba: theme::mic_icon(64, theme::APP_BLUE), width: 64, height: 64 };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(concat!("Verba ", env!("CARGO_PKG_VERSION"), " - Transcribe"))
            .with_inner_size([780.0, 560.0])
            .with_min_inner_size([560.0, 360.0])
            .with_icon(Arc::new(icon))
            .with_visible(show_on_start),
        ..Default::default()
    };
    let ui_core = core.clone();
    let result = eframe::run_native(
        "Transcribe",
        options,
        Box::new(move |cc| Ok(Box::new(ui::LiveApp::new(cc, ui_core, ui_events)))),
    );
    if let Err(e) = result {
        log::error!("Window failed: {e}");
    }

    core.shutdown();
}
