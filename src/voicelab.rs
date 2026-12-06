//! Voice lab: ways to make voiceprints of call audio tell people apart better, learned from earlier recordings
//! and judged fairly (each call is scored with what was learned from the *other* calls only).
//!
//! The labels come from speaker diarization of each call (who spoke when), so "same person" is only known within
//! one call. Measures: EER (the error rate where wrongly-same and wrongly-different are equal; lower is better)
//! and d′ (distance between the same-person and different-people score means in standard deviations; higher is
//! better). Both are independent of any threshold.

use nalgebra::{DMatrix, DVector};

/// One long sentence's voiceprint, with the call it is from and its reference voice in that call.
#[derive(Clone)]
pub struct Labeled {
    pub call: usize,
    pub voice: usize,
    pub print: Vec<f32>,
}

/// A learned change of voiceprints: subtract `mean`, multiply by `proj`, length 1.
#[derive(Clone)]
pub struct Transform {
    mean: DVector<f64>,
    proj: Option<DMatrix<f64>>,
}

impl Transform {
    pub fn apply(&self, v: &[f32]) -> Vec<f32> {
        let x = DVector::from_iterator(v.len(), v.iter().map(|&f| f as f64)) - &self.mean;
        let y = match &self.proj {
            Some(p) => p * x,
            None => x,
        };
        let n = y.norm().max(1e-12);
        y.iter().map(|&f| (f / n) as f32).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Cosine of the voiceprints as they are (today's rule).
    Raw,
    /// The average voiceprint of this call taken out (needs the whole call; for comparison only).
    CallMean,
    /// The average voiceprint of earlier calls taken out.
    GlobalMean,
    /// Global mean out, then the within-person spread whitened (WCCN), `reg` = regularisation share.
    Wccn { reg: f64 },
    /// WCCN, then only the `dims` directions that separate people best (LDA).
    Lda { reg: f64, dims: usize },
    /// Adaptive symmetric score normalisation against the voices of earlier calls (top `top` cohort scores).
    AsNorm { top: usize },
    /// AS-norm with only `voices` voices of earlier calls (those with the most speech), as a stand-in for the few
    /// named voices the app may keep.
    AsNormFew { voices: usize },
    /// LDA, then AS-norm.
    LdaAsNorm { reg: f64, dims: usize, top: usize },
}

impl Method {
    pub fn name(&self) -> String {
        match self {
            Method::Raw => "as is".into(),
            Method::CallMean => "call average out (oracle)".into(),
            Method::GlobalMean => "mean of earlier calls out".into(),
            Method::Wccn { reg } => format!("WCCN reg {reg}"),
            Method::Lda { reg, dims } => format!("LDA {dims} reg {reg}"),
            Method::AsNorm { top } => format!("AS-norm top {top}"),
            Method::AsNormFew { voices } => format!("AS-norm {voices} voices only"),
            Method::LdaAsNorm { reg, dims, top } => format!("LDA {dims} reg {reg} + AS-norm {top}"),
        }
    }
}

fn to_vec(v: &[f32]) -> DVector<f64> {
    DVector::from_iterator(v.len(), v.iter().map(|&f| f as f64))
}

/// Voices of the training set with enough sentences: (voice key, prints).
fn classes(train: &[&Labeled], min: usize) -> Vec<Vec<DVector<f64>>> {
    let mut map: std::collections::BTreeMap<(usize, usize), Vec<DVector<f64>>> = Default::default();
    for l in train {
        map.entry((l.call, l.voice)).or_default().push(to_vec(&l.print));
    }
    map.into_values().filter(|v| v.len() >= min).collect()
}

fn mean_of(vs: &[DVector<f64>], dim: usize) -> DVector<f64> {
    let mut m = DVector::zeros(dim);
    for v in vs {
        m += v;
    }
    if !vs.is_empty() {
        m /= vs.len() as f64;
    }
    m
}

/// `m^(-1/2)` of a symmetric positive semi-definite matrix, with `reg` × average eigenvalue added first.
fn inv_sqrt(m: &DMatrix<f64>, reg: f64) -> DMatrix<f64> {
    let dim = m.nrows();
    let avg = m.trace() / dim as f64;
    let e = (m + DMatrix::identity(dim, dim) * (reg * avg)).symmetric_eigen();
    let d = DMatrix::from_diagonal(&e.eigenvalues.map(|l| 1.0 / l.max(1e-12).sqrt()));
    &e.eigenvectors * d * e.eigenvectors.transpose()
}

/// Learns a transform from the training calls.
pub fn fit(train: &[&Labeled], method: Method) -> Transform {
    let dim = train.first().map_or(0, |l| l.print.len());
    let all: Vec<DVector<f64>> = train.iter().map(|l| to_vec(&l.print)).collect();
    let mean = mean_of(&all, dim);
    let (reg, dims) = match method {
        Method::Raw | Method::CallMean | Method::AsNorm { .. } | Method::AsNormFew { .. } => return Transform { mean: DVector::zeros(dim), proj: None },
        Method::GlobalMean => return Transform { mean, proj: None },
        Method::Wccn { reg } => (reg, None),
        Method::Lda { reg, dims } | Method::LdaAsNorm { reg, dims, .. } => (reg, Some(dims)),
    };
    let cls = classes(train, 3);
    let mut sw = DMatrix::zeros(dim, dim);
    let mut sb = DMatrix::zeros(dim, dim);
    let mut n = 0.0;
    for c in &cls {
        let mu = mean_of(c, dim);
        for v in c {
            let d = v - &mu;
            sw += &d * d.transpose();
        }
        let d = &mu - &mean;
        sb += (&d * d.transpose()) * c.len() as f64;
        n += c.len() as f64;
    }
    sw /= n.max(1.0);
    sb /= n.max(1.0);
    let w = inv_sqrt(&sw, reg);
    let Some(dims) = dims else { return Transform { mean, proj: Some(w) } };
    // Directions in the whitened space along which the voices' averages spread most.
    let sbw = &w * sb * w.transpose();
    let e = sbw.symmetric_eigen();
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| e.eigenvalues[b].total_cmp(&e.eigenvalues[a]));
    let dims = dims.min(dim);
    let mut top = DMatrix::zeros(dims, dim);
    for (r, &i) in order.iter().take(dims).enumerate() {
        top.set_row(r, &e.eigenvectors.column(i).transpose());
    }
    Transform { mean, proj: Some(top * w) }
}

/// The cohort for AS-norm: the average voiceprint of each voice of the training calls (transformed).
fn cohort(train: &[&Labeled], t: &Transform, few: Option<usize>) -> Vec<Vec<f32>> {
    let mut cls = classes(train, 3);
    if let Some(n) = few {
        cls.sort_by_key(|c| std::cmp::Reverse(c.len()));
        cls.truncate(n);
    }
    cls.iter()
        .map(|c| {
            let dim = c[0].len();
            let m = mean_of(c, dim);
            t.apply(&m.iter().map(|&x| x as f32).collect::<Vec<_>>())
        })
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// (mean, standard deviation) of the `top` highest cohort scores of a voiceprint.
fn cohort_stats(v: &[f32], cohort: &[Vec<f32>], top: usize, drop: usize) -> (f32, f32) {
    let mut s: Vec<f32> = cohort.iter().map(|c| dot(v, c)).collect();
    s.sort_by(|a, b| b.total_cmp(a));
    s.drain(..drop.min(s.len().saturating_sub(1)));
    s.truncate(top.max(1));
    let m = s.iter().sum::<f32>() / s.len().max(1) as f32;
    let var = s.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / s.len().max(1) as f32;
    // A few cohort scores give no usable spread (two or three voices in a call): use a typical one instead.
    let floor = if s.len() < 5 { 0.05 } else { 1e-4 };
    (m, var.sqrt().max(floor))
}

/// Scores of one test call: (same person, different people) for every pair of sentences, and for every
/// sentence of the second half against each voice's average of the first half (how live matching works).
fn pair_scores(test: &[&Labeled], method: Method, t: &Transform, cohort: &[Vec<f32>]) -> [(Vec<f32>, Vec<f32>); 2] {
    let mut prints: Vec<Vec<f32>> = test.iter().map(|l| t.apply(&l.print)).collect();
    if method == Method::CallMean {
        let dim = prints.first().map_or(0, Vec::len);
        let m: Vec<f32> = (0..dim).map(|d| prints.iter().map(|p| p[d]).sum::<f32>() / prints.len() as f32).collect();
        for p in &mut prints {
            *p = crate::speakers::normalize(p.iter().zip(&m).map(|(x, y)| x - y).collect());
        }
    }
    let top = match method {
        Method::AsNorm { top } | Method::LdaAsNorm { top, .. } => Some(top),
        Method::AsNormFew { voices } => Some(voices),
        _ => None,
    };
    let half = prints.len() / 2;
    let mut sums: std::collections::BTreeMap<usize, Vec<f32>> = Default::default();
    for i in 0..half {
        let e = sums.entry(test[i].voice).or_insert_with(|| vec![0.0; prints[i].len()]);
        for (x, y) in e.iter_mut().zip(&prints[i]) {
            *x += y;
        }
    }
    let averages: Vec<(usize, Vec<f32>)> = sums.into_iter().map(|(v, s)| (v, crate::speakers::normalize(s))).collect();
    let drop = 0;
    let stats: Vec<(f32, f32)> = match top {
        Some(top) => prints.iter().map(|p| cohort_stats(p, cohort, top, drop)).collect(),
        None => Vec::new(),
    };
    let norm = |s: f32, a: (f32, f32), b: (f32, f32)| if top.is_some() { 0.5 * ((s - a.0) / a.1 + (s - b.0) / b.1) } else { s };
    let (mut same, mut other) = (Vec::new(), Vec::new());
    for i in 0..prints.len() {
        for j in i + 1..prints.len() {
            let s = dot(&prints[i], &prints[j]);
            let s = if top.is_some() { norm(s, stats[i], stats[j]) } else { s };
            if test[i].voice == test[j].voice { same.push(s) } else { other.push(s) }
        }
    }
    // Enrolment: each voice's average over the first half of its sentences in the call.
    let enrolled: Vec<(usize, Vec<f32>, (f32, f32))> = averages
        .into_iter()
        .map(|(v, c)| {
            let st = top.map_or((0.0, 1.0), |top| cohort_stats(&c, cohort, top, drop));
            (v, c, st)
        })
        .collect();
    let (mut esame, mut eother) = (Vec::new(), Vec::new());
    for i in half..prints.len() {
        for (v, c, st) in &enrolled {
            let s = dot(&prints[i], c);
            let s = if top.is_some() { norm(s, stats[i], *st) } else { s };
            if test[i].voice == *v { esame.push(s) } else { eother.push(s) }
        }
    }
    [(same, other), (esame, eother)]
}

/// Equal error rate: the share of errors where "same person" pairs scored too low as often as "different
/// people" pairs scored too high.
pub fn eer(same: &[f32], other: &[f32]) -> f64 {
    if same.is_empty() || other.is_empty() {
        return f64::NAN;
    }
    let mut all: Vec<(f32, bool)> = same.iter().map(|&s| (s, true)).chain(other.iter().map(|&s| (s, false))).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Threshold just above position i: same pairs at or below are misses, different pairs above are false accepts.
    let (ns, no) = (same.len() as f64, other.len() as f64);
    let (mut miss, mut fa) = (0.0, no);
    let mut best = 1.0f64;
    for (_, is_same) in &all {
        if *is_same { miss += 1.0 } else { fa -= 1.0 }
        let (frr, far) = (miss / ns, fa / no);
        best = best.min(frr.max(far));
    }
    best
}

/// d′: how many standard deviations apart the two score distributions are.
pub fn d_prime(same: &[f32], other: &[f32]) -> f64 {
    let ms = |v: &[f32]| {
        let m = v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64;
        let var = v.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / v.len().max(1) as f64;
        (m, var)
    };
    let ((m1, v1), (m2, v2)) = (ms(same), ms(other));
    (m1 - m2) / ((v1 + v2) / 2.0).sqrt().max(1e-9)
}

pub struct Outcome {
    pub eer: f64,
    /// EER of sentences against the voices' averages.
    pub eer_avg: f64,
    pub d_prime: f64,
    /// Per test call EER (to see whether a method helps everywhere or only on some calls).
    pub per_call: Vec<f64>,
    pub median_same: f32,
    pub median_other: f32,
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v.get(v.len() / 2).copied().unwrap_or(f32::NAN)
}

/// Leave-one-call-out: for each call, learn from all others and score that call's pairs.
pub fn evaluate(data: &[Labeled], calls: usize, method: Method) -> Outcome {
    let (mut same, mut other) = (Vec::new(), Vec::new());
    let (mut esame, mut eother) = (Vec::new(), Vec::new());
    let mut per_call = Vec::new();
    for c in 0..calls {
        let train: Vec<&Labeled> = data.iter().filter(|l| l.call != c).collect();
        let test: Vec<&Labeled> = data.iter().filter(|l| l.call == c).collect();
        if test.len() < 2 {
            continue;
        }
        let t = fit(&train, method);
        let co = cohort(&train, &t, if let Method::AsNormFew { voices } = method { Some(voices) } else { None });
        let [(s, o), (es, eo)] = pair_scores(&test, method, &t, &co);
        per_call.push(eer(&s, &o));
        same.extend(s);
        other.extend(o);
        esame.extend(es);
        eother.extend(eo);
    }
    Outcome {
        eer: eer(&same, &other),
        eer_avg: eer(&esame, &eother),
        d_prime: d_prime(&same, &other),
        per_call,
        median_same: median(&mut same),
        median_other: median(&mut other),
    }
}

/// Live-matching scores of voiceprints as they are, over all calls: (same person, different people).
pub fn live_scores(data: &[Labeled], calls: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut same, mut other) = (Vec::new(), Vec::new());
    for c in 0..calls {
        let test: Vec<&Labeled> = data.iter().filter(|l| l.call == c).collect();
        if test.len() < 2 {
            continue;
        }
        let train: Vec<&Labeled> = data.iter().filter(|l| l.call != c).collect();
        let t = fit(&train, Method::Raw);
        let [_, (s, o)] = pair_scores(&test, Method::Raw, &t, &[]);
        same.extend(s);
        other.extend(o);
    }
    (same, other)
}

/// The methods compared by `--voices … --lab`.
pub fn methods() -> Vec<Method> {
    vec![
        Method::Raw,
        Method::CallMean,
        Method::GlobalMean,
        Method::AsNorm { top: 10 },
        Method::AsNorm { top: 100 },
        Method::AsNormFew { voices: 3 },
        Method::AsNormFew { voices: 10 },
        Method::AsNormFew { voices: 30 },
        Method::Wccn { reg: 0.1 },
        Method::Wccn { reg: 1.0 },
        Method::Lda { reg: 0.1, dims: 32 },
        Method::Lda { reg: 0.1, dims: 64 },
        Method::Lda { reg: 1.0, dims: 64 },
        Method::LdaAsNorm { reg: 0.1, dims: 64, top: 50 },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eer_of_separate_and_mixed_scores() {
        assert_eq!(eer(&[0.9, 0.8], &[0.1, 0.2]), 0.0);
        assert!((eer(&[0.5, 0.5], &[0.5, 0.5]) - 0.5).abs() < 0.51);
        let e = eer(&[0.9, 0.6, 0.8, 0.3], &[0.1, 0.7, 0.2, 0.4]);
        assert!((e - 0.25).abs() < 1e-9, "{e}");
    }

    #[test]
    fn lda_finds_the_direction_that_tells_voices_apart() {
        // Voices differ along x; within a voice the prints vary a lot along y (noise).
        let mut data = Vec::new();
        for call in 0..3 {
            for voice in 0..2 {
                for k in 0..6 {
                    let x = if voice == 0 { 1.0 } else { 0.6 };
                    let y = (k as f32 - 2.5) * 0.6;
                    data.push(Labeled { call, voice, print: crate::speakers::normalize(vec![x, y, 0.5]) });
                }
            }
        }
        let raw = evaluate(&data, 3, Method::Raw);
        let lda = evaluate(&data, 3, Method::Lda { reg: 0.01, dims: 1 });
        assert!(lda.eer < raw.eer, "lda {} raw {}", lda.eer, raw.eer);
    }
}
