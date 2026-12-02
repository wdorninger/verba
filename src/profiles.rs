//! Performance profiles (Settings → Performance): named sets of settings that trade speed against quality.
//! The profile shown is worked out from the current values, so it is never stored and can't go stale; values
//! that match no profile are "Custom".

use std::collections::BTreeMap;

use toml::Value;

/// A setting's value in a profile.
#[derive(Clone, Copy, Debug)]
pub enum V {
    B(bool),
    N(f64),
    S(&'static str),
    L(&'static [&'static str]),
}

impl V {
    fn value(self) -> Value {
        match self {
            V::B(b) => Value::Boolean(b),
            // Whole numbers as integers, as config.toml writes them (beam_size = 1, not 1.0).
            V::N(n) if n.fract() == 0.0 => Value::Integer(n as i64),
            V::N(n) => Value::Float(n),
            V::S(s) => Value::String(s.into()),
            V::L(l) => Value::Array(l.iter().map(|s| Value::String((*s).into())).collect()),
        }
    }

    fn matches(self, v: Option<&Value>) -> bool {
        match (self, v) {
            (V::B(b), Some(Value::Boolean(x))) => b == *x,
            (V::N(n), Some(Value::Integer(x))) => (n - *x as f64).abs() < 1e-9,
            (V::N(n), Some(Value::Float(x))) => (n - x).abs() < 1e-9,
            (V::S(s), Some(Value::String(x))) => s == x,
            (V::L(l), Some(Value::Array(a))) => {
                l.len() == a.len() && l.iter().zip(a).all(|(s, x)| x.as_str() == Some(*s))
            }
            _ => false,
        }
    }
}

/// Keys whose numbers are kept as floats in config.toml (so a profile writes `8.0`, not `8`).
const FLOAT_KEYS: &[&str] = &["segmenter.max_chunk_seconds", "segmenter.silence_seconds"];

pub struct Profile {
    pub name: &'static str,
    pub description: &'static str,
    pub values: &'static [(&'static str, V)],
}

pub const PROFILES: &[Profile] = &[
    Profile {
        name: "Fastest",
        description: "Small model, short chunks, no voice recognition, no context: lowest delay and load.",
        values: &[
            ("whisper.model", V::S("base")),
            ("whisper.beam_size", V::N(1.0)),
            ("whisper.use_previous_text", V::B(false)),
            ("segmenter.max_chunk_seconds", V::N(8.0)),
            ("segmenter.silence_seconds", V::N(0.6)),
            ("ui.live_preview", V::B(false)),
            ("speakers.enabled", V::B(false)),
            ("speakers.sources", V::L(&["them"])),
            ("final.model", V::S("small")),
            ("experimental.int8_models", V::B(true)),
            ("experimental.parallel_diarization", V::B(true)),
            ("experimental.background_voices", V::B(false)),
        ],
    },
    Profile {
        name: "Balanced",
        description: "The defaults: 'small' live, voices on, final transcript with large-v3-turbo.",
        values: &[
            ("whisper.model", V::S("small")),
            ("whisper.beam_size", V::N(1.0)),
            ("whisper.use_previous_text", V::B(true)),
            ("segmenter.max_chunk_seconds", V::N(15.0)),
            ("segmenter.silence_seconds", V::N(0.8)),
            ("ui.live_preview", V::B(false)),
            ("speakers.enabled", V::B(true)),
            ("speakers.sources", V::L(&["them", "me"])),
            ("final.model", V::S("large-v3-turbo")),
            ("experimental.int8_models", V::B(false)),
            ("experimental.parallel_diarization", V::B(false)),
            ("experimental.background_voices", V::B(false)),
        ],
    },
    Profile {
        name: "Best quality",
        description: "'medium' with beam search and longer chunks: better text, more delay and GPU load.",
        values: &[
            ("whisper.model", V::S("medium")),
            ("whisper.beam_size", V::N(5.0)),
            ("whisper.use_previous_text", V::B(true)),
            ("segmenter.max_chunk_seconds", V::N(20.0)),
            ("segmenter.silence_seconds", V::N(1.0)),
            ("ui.live_preview", V::B(false)),
            ("speakers.enabled", V::B(true)),
            ("speakers.sources", V::L(&["them", "me"])),
            ("final.model", V::S("large-v3-turbo")),
            ("experimental.int8_models", V::B(false)),
            ("experimental.parallel_diarization", V::B(true)),
            ("experimental.background_voices", V::B(true)),
        ],
    },
];

/// Writes a profile's values into the settings dialog's values.
pub fn apply(name: &str, values: &mut BTreeMap<String, Value>) {
    let Some(p) = PROFILES.iter().find(|p| p.name == name) else { return };
    for (key, v) in p.values {
        let value = match (v, FLOAT_KEYS.contains(key)) {
            (V::N(n), true) => Value::Float(*n),
            _ => v.value(),
        };
        values.insert((*key).into(), value);
    }
}

/// The profile the values match exactly, or None (custom).
pub fn detect(values: &BTreeMap<String, Value>) -> Option<&'static Profile> {
    PROFILES.iter().find(|p| p.values.iter().all(|(k, v)| v.matches(values.get(*k))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> BTreeMap<String, Value> {
        let table: toml::Table = crate::config::DEFAULT_CONFIG.parse().unwrap();
        let mut out = BTreeMap::new();
        for (section, keys) in table {
            if let Value::Table(keys) = keys {
                for (k, v) in keys {
                    out.insert(format!("{section}.{k}"), v);
                }
            }
        }
        out
    }

    #[test]
    fn the_defaults_are_balanced() {
        assert_eq!(detect(&defaults()).map(|p| p.name), Some("Balanced"));
    }

    #[test]
    fn each_profile_is_recognised_after_applying_it() {
        for p in PROFILES {
            let mut v = defaults();
            apply(p.name, &mut v);
            assert_eq!(detect(&v).map(|p| p.name), Some(p.name));
            // Every key a profile sets exists in the defaults (so the settings dialog has it).
            for (k, _) in p.values {
                assert!(defaults().contains_key(*k), "{k} missing in default_config.toml");
            }
        }
    }

    #[test]
    fn a_changed_value_is_custom() {
        let mut v = defaults();
        v.insert("whisper.beam_size".into(), Value::Integer(3));
        assert!(detect(&v).is_none());
    }

    #[test]
    fn numbers_match_as_integer_or_float() {
        let mut v = defaults();
        v.insert("segmenter.max_chunk_seconds".into(), Value::Integer(15));
        assert_eq!(detect(&v).map(|p| p.name), Some("Balanced"));
    }
}
