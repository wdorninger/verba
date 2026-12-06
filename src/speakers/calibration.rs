//! Puts every voice model's scores on one scale, so the match threshold on screen (and every margin in the
//! matching rules) means the same whichever model is chosen.
//!
//! Models score very differently: on call audio different people score about 0.75 with the wespeaker
//! ResNet34-LM (the default, whose scale the threshold was tuned in) but about 0.1–0.25 with TitaNet or
//! 3D-Speaker models. Each model's cosine score `s` is mapped to `a + b · s`, with `a` and `b` chosen so that
//! the median "same person" and "different people" scores of live matching land on the default model's.
//! Measured with `--voices … --calibrate` on 12 real calls (agreement of two diarizations as reference;
//! 221 same / 351 different scores per model, the same sentences for every model).

use std::sync::atomic::{AtomicU64, Ordering};

/// (model file, a, b): default-model score ≈ a + b · this model's score.
const MAPS: &[(&str, f32, f32)] = &[
    ("wespeaker_en_voxceleb_resnet34_LM.onnx", 0.0, 1.0),
    ("nemo_en_titanet_small.onnx", 0.698, 0.308),
    ("nemo_en_titanet_large.onnx", 0.706, 0.296),
    ("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", 0.677, 0.324),
    ("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", 0.725, 0.285),
    ("3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx", 0.729, 0.283),
    ("3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx", 0.653, 0.348),
    ("wespeaker_en_voxceleb_CAM++_LM.onnx", 0.533, 0.471),
    ("wespeaker_en_voxceleb_resnet152_LM.onnx", 0.243, 0.753),
];

/// The map of a model, if it was measured.
pub fn of(model: &str) -> Option<(f32, f32)> {
    MAPS.iter().find(|m| m.0.eq_ignore_ascii_case(model.trim())).map(|m| (m.1, m.2))
}

/// The map in use: the model loaded last (one voice model per process). Two f32 in one atomic.
static ACTIVE: AtomicU64 = AtomicU64::new(pack(0.0, 1.0));

const fn pack(a: f32, b: f32) -> u64 {
    ((a.to_bits() as u64) << 32) | b.to_bits() as u64
}

/// Uses the map of `model` from now on (unmeasured models are used as they are, with a warning).
pub fn activate(model: &str) {
    let (a, b) = of(model).unwrap_or_else(|| {
        log::warn!("Voice model {model} is not calibrated: the match threshold applies to its raw scores");
        (0.0, 1.0)
    });
    ACTIVE.store(pack(a, b), Ordering::Relaxed);
}

/// A raw cosine score on the common scale.
pub fn apply(score: f32) -> f32 {
    let v = ACTIVE.load(Ordering::Relaxed);
    let (a, b) = (f32::from_bits((v >> 32) as u32), f32::from_bits(v as u32));
    a + b * score
}

/// How alike two voiceprints are, on the common scale.
pub fn similarity(x: &[f32], y: &[f32]) -> f32 {
    apply(x.iter().zip(y).map(|(p, q)| p * q).sum())
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_listed_model_maps_its_medians_near_the_defaults() {
        // Default model: same ≈ 0.952, different ≈ 0.745 in the calibration run.
        for (model, same, other) in [("nemo_en_titanet_small.onnx", 0.825, 0.150), ("wespeaker_en_voxceleb_CAM++_LM.onnx", 0.890, 0.449)] {
            let (a, b) = super::of(model).unwrap();
            assert!((a + b * same - 0.952).abs() < 0.01 && (a + b * other - 0.745).abs() < 0.01, "{model}");
        }
        assert_eq!(super::of("wespeaker_en_voxceleb_resnet34_LM.onnx"), Some((0.0, 1.0)));
        assert_eq!(super::of("unknown.onnx"), None);
    }
}
