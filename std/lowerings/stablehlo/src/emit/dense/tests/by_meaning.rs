//! Operators of a Llama layer by their meaning, each number with how far an f32 computation of it
//! may be ([`NearNumber`]): for units of several operators, whose limits add up from one to the
//! next.
use crate::tests::near::{exact, sum, times, NearNumber, F32_, FUNCTION};

/// The products of a row with the weight's rows.
pub fn product(row: &[NearNumber], w: &[f64]) -> Vec<NearNumber> {
    times(&exact(w), row)
}

/// `f` of a number, for an `f` that falls or grows all the way: its result is farthest off at an
/// end. `f` itself is right to `unit`.
pub fn at_the_ends(x: NearNumber, unit: f64, f: impl Fn(f64) -> f64) -> NearNumber {
    let v = f(x.v);
    let off = (f(x.v - x.off) - v).abs().max((f(x.v + x.off) - v).abs());
    NearNumber { v, off }.rounded(unit)
}

/// `x / sqrt(mean(x^2) + 1/100000) * w`.
pub fn norm(x: &[NearNumber], w: &[f64]) -> Vec<NearNumber> {
    let n = x.len();
    let squares: Vec<NearNumber> = x.iter().map(|v| v.times(*v)).collect();
    let mean = at_the_ends(sum(&squares, &[(n, F32_)]), F32_, |s| s / n as f64);
    // No f32 is the epsilon.
    let epsilon = exact(&[1e-5])[0].rounded(F32_);
    let under_root = sum(&[mean, epsilon], &[(1, F32_)]);
    let factor = at_the_ends(under_root, FUNCTION, |m| 1.0 / m.sqrt());
    let one =
        |(v, w): (&NearNumber, &NearNumber)| v.times(factor).rounded(F32_).times(*w).rounded(F32_);
    x.iter().zip(&exact(w)).map(one).collect()
}

/// `a + b`, element by element.
pub fn added(a: &[NearNumber], b: &[NearNumber]) -> Vec<NearNumber> {
    let one = |(a, b): (&NearNumber, &NearNumber)| sum(&[*a, *b], &[(1, F32_)]);
    a.iter().zip(b).map(one).collect()
}

/// `gate / (1 + exp(-gate)) * up`.
pub fn gated(gate: &[NearNumber], up: &[NearNumber]) -> Vec<NearNumber> {
    let one = |(g, u): (&NearNumber, &NearNumber)| {
        g.times(g.logistic()).rounded(F32_).times(*u).rounded(F32_)
    };
    gate.iter().zip(up).map(one).collect()
}

/// Each head `[front, back]` of `x`, as long as `cos`, times it, plus `[-back, front]` times `sin`.
pub fn turned(x: &[NearNumber], cos: &[f64], sin: &[f64]) -> Vec<NearNumber> {
    let (dim, half) = (cos.len(), cos.len() / 2);
    let (cos, sin) = (exact(cos), exact(sin));
    let one = |i: usize| {
        let k = i % dim;
        let mut across = if k < half { x[i + half] } else { x[i - half] };
        if k < half {
            across.v = -across.v;
        }
        // Each product is rounded, and their sum.
        sum(&[x[i].times(cos[k]), across.times(sin[k])], &[(2, F32_)])
    };
    (0..x.len()).map(one).collect()
}

/// The values, `[key, value]` a position, weighed by the softmax of the products of `q` with the
/// keys over the root of their length.
pub fn attended(q: &[f64], seen: &[[&[f64]; 2]]) -> Vec<NearNumber> {
    let root = (q.len() as f64).sqrt();
    // The root is a function of the library or a constant, and the division is one rounding more.
    let score =
        |s: &[&[f64]; 2]| at_the_ends(product(&exact(q), s[0])[0], FUNCTION + F32_, |s| s / root);
    let scores: Vec<NearNumber> = seen.iter().map(score).collect();
    let values: Vec<Vec<NearNumber>> = seen.iter().map(|s| exact(s[1])).collect();
    weighed(&scores, &values)
}

/// The sum of `of`, a row a score, weighed by the softmax of `scores`.
pub fn weighed(scores: &[NearNumber], of: &[Vec<NearNumber>]) -> Vec<NearNumber> {
    let most = |a: NearNumber, b: &NearNumber| NearNumber {
        v: a.v.max(b.v),
        off: a.off.max(b.off),
    };
    let most = scores.iter().fold(scores[0], most);
    let less = |s: &NearNumber| {
        let below = sum(&[*s, NearNumber { v: -most.v, ..most }], &[(1, F32_)]);
        at_the_ends(below, FUNCTION, f64::exp)
    };
    let weights: Vec<NearNumber> = scores.iter().map(less).collect();
    let all = sum(&weights, &[(weights.len(), F32_)]);
    let share = at_the_ends(all, F32_, |t| 1.0 / t);
    let one = |d: usize| {
        let term = |(w, x): (&NearNumber, &Vec<NearNumber>)| w.times(share).times(x[d]);
        let terms: Vec<NearNumber> = weights.iter().zip(of).map(term).collect();
        sum(&terms, &[(terms.len() + 1, F32_)])
    };
    (0..of[0].len()).map(one).collect()
}

/// The first largest of `logits`, which has to be so whatever the numbers are off.
pub fn sure_choice(logits: &[NearNumber]) -> usize {
    let first = |best: usize, i: usize| {
        if logits[i].v > logits[best].v {
            i
        } else {
            best
        }
    };
    let largest = (0..logits.len()).fold(0, first);
    let low = logits[largest].v - logits[largest].off;
    let sure = |i: usize| i == largest || low > logits[i].v + logits[i].off;
    assert!(
        (0..logits.len()).all(sure),
        "two logits are too close to choose"
    );
    largest
}
