//! Global hotkeys (`[hotkeys]` in config.toml): bookmark, note, screenshot and pause work while the call app
//! has the focus. Registered with `RegisterHotKey` on a thread of their own, which turns `WM_HOTKEY` into
//! tray actions for the window.

use crossbeam_channel::Sender;
use eframe::egui;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN, RegisterHotKey};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetMessageW, MSG, WM_HOTKEY};

use crate::tray::TrayAction;

/// The configurable hotkeys: (config key, action, description).
pub const HOTKEYS: [(&str, TrayAction, &str); 4] = [
    ("bookmark", TrayAction::Bookmark, "Bookmark this moment"),
    ("note", TrayAction::Note, "Write a note"),
    ("screenshot", TrayAction::Screenshot, "Take a screenshot"),
    ("pause", TrayAction::Pause, "Pause / resume"),
];

/// Parses "Ctrl+Alt+B" into (modifiers, virtual key). Keys: A–Z, 0–9, F1–F24. Needs at least one modifier
/// (a single key would be taken from every app).
pub fn parse(text: &str) -> Option<(u32, u32)> {
    let mut mods = 0u32;
    let mut key = None;
    for part in text.split('+').map(str::trim).filter(|p| !p.is_empty()) {
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => mods |= MOD_CONTROL,
            "alt" => mods |= MOD_ALT,
            "shift" => mods |= MOD_SHIFT,
            "win" | "windows" => mods |= MOD_WIN,
            k => {
                if key.is_some() {
                    return None;
                }
                key = Some(match k.as_bytes() {
                    [c] if c.is_ascii_alphanumeric() => c.to_ascii_uppercase() as u32, // 'A'..'Z', '0'..'9' are the VK codes
                    [b'f', rest @ ..] => {
                        let n: u32 = std::str::from_utf8(rest).ok()?.parse().ok()?;
                        if !(1..=24).contains(&n) {
                            return None;
                        }
                        0x70 + n - 1 // VK_F1..VK_F24
                    }
                    _ => return None,
                });
            }
        }
    }
    (mods != 0).then_some(())?;
    Some((mods, key?))
}

/// Registers the hotkeys on their own thread. `bindings`: (key text, action) from the config; empty ones are
/// skipped. Returns at once; problems (a key taken by another app) are reported through `on_problem`.
pub fn start(bindings: Vec<(String, TrayAction)>, tx: Sender<TrayAction>, ctx: egui::Context, on_problem: impl Fn(String) + Send + 'static) {
    std::thread::Builder::new()
        .name("hotkeys".into())
        .spawn(move || {
            let mut actions: Vec<TrayAction> = Vec::new();
            for (text, action) in bindings {
                if text.trim().is_empty() {
                    continue;
                }
                let Some((mods, vk)) = parse(&text) else {
                    on_problem(format!("Hotkey \"{text}\" not understood (example: Ctrl+Alt+B)"));
                    continue;
                };
                let id = actions.len() as i32 + 1;
                // Registered for this thread (no window): WM_HOTKEY arrives in its message queue.
                if unsafe { RegisterHotKey(std::ptr::null_mut(), id, mods | MOD_NOREPEAT, vk) } == 0 {
                    on_problem(format!("Hotkey {text} is already used by another app"));
                    continue;
                }
                log::info!("Hotkey {text}: {action:?}");
                actions.push(action);
            }
            if actions.is_empty() {
                return;
            }
            let mut msg: MSG = unsafe { std::mem::zeroed() };
            while unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) } > 0 {
                if msg.message == WM_HOTKEY {
                    if let Some(a) = actions.get((msg.wParam as usize).wrapping_sub(1)) {
                        let _ = tx.send(*a);
                        ctx.request_repaint();
                    }
                }
            }
        })
        .expect("spawn hotkey thread");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotkeys_are_parsed() {
        assert_eq!(parse("Ctrl+Alt+B"), Some((MOD_CONTROL | MOD_ALT, b'B' as u32)));
        assert_eq!(parse("shift + win + 5"), Some((MOD_SHIFT | MOD_WIN, b'5' as u32)));
        assert_eq!(parse("Ctrl+F9"), Some((MOD_CONTROL, 0x78)));
        assert_eq!(parse("B"), None, "needs a modifier");
        assert_eq!(parse("Ctrl+Alt"), None, "needs a key");
        assert_eq!(parse("Ctrl+Space"), None);
        assert_eq!(parse("Ctrl+F25"), None);
        assert_eq!(parse("Ctrl+A+B"), None);
    }
}
