//! What the attention kernels share: a softmax, and one row's attention over places whose keys and values are at hand.

/// The sizes of an attention.
pub(super) struct Heads {
    /// Query heads.
    pub(super) heads: usize,
    /// Query heads that share one key head.
    pub(super) share: usize,
    /// Numbers a head.
    pub(super) dim: usize,
    /// A score is the dot product over the root of this number: `dim`, unless the model's config names another.
    pub(super) divisor: u64,
}

pub(super) fn dot(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).map(|(p, q)| p * q).sum()
}

/// The weights of `scores`: the softmax, computed from the largest score down, so that no exponential overflows.
pub(super) fn softmax(scores: &[f64]) -> Vec<f64> {
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|x| (x - top).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.into_iter().map(|w| w / total).collect()
}

/// The result row of query row `q` over `places`, each the keys and the values of one place. Query head `h` uses key head
/// `h / share`.
pub(super) fn attend(s: &Heads, q: &[f64], places: &[(Vec<f64>, Vec<f64>)]) -> Vec<f64> {
    let mut seen = vec![0.0; s.heads * s.dim];
    for (h, query) in q.chunks_exact(s.dim.max(1)).enumerate() {
        let head = h / s.share * s.dim..(h / s.share + 1) * s.dim;
        let scores: Vec<f64> = places
            .iter()
            .map(|(k, _)| dot(query, &k[head.clone()]) / (s.divisor as f64).sqrt())
            .collect();
        for (w, (_, v)) in softmax(&scores).iter().zip(places) {
            for (x, v) in seen[h * s.dim..(h + 1) * s.dim]
                .iter_mut()
                .zip(&v[head.clone()])
            {
                *x += w * v;
            }
        }
    }
    seen
}
