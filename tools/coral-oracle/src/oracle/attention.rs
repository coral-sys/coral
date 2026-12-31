//! **Attention's exact value** (`coral/attention`: the split-KV, uattn and pfx kernels all compute
//! it; `coral/attention-scaled`, the same with another number under the root), and beside each
//! result what the rule adds for it, by the sizes of its terms ([`crate::policy`]).
//!
//! The K and V operands are lists of members, one a step of the window, each
//! `places x kv_heads x dim`. The key places are the places of all members in window order,
//! `T = members x places` of them, and the queries are the last `places`: query row `r` sits at key
//! place `(members - 1) places + r`. Which key places a query sees is the mask's choice:
//! - full: every key place;
//! - causal: key places up to the query's own;
//! - sliding with window `w`: the last `w` of those.
//!
//! With `skip`, a key place whose mark is 0 is left out (the window counts it first). If any query
//! sees no key place, the op has no value at all (a causal mask over left padding would do that; no
//! served graph does), so the oracle refuses the case. Query head `h` reads KV head
//! `h / (heads / kv_heads)`, and the score scale is `1 / sqrt(dim)`:
//!
//! `out[r][h] = sum_t softmax_t(q[r][h] . k[t] / sqrt(dim)) v[t]`, or over `sqrt(divisor)`
//!
//! **How exact.** Every score is a dot product of decoded values, so its products are exact. A
//! head's sums are plain `f64` ones first, with a bound on what they round (`plain.rs`). Where that
//! bound is not far enough below what the rule allows, as with scores near 2^120, the head goes the
//! exact way: each score is held exactly, and every sum is correctly rounded, by [`exact`]'s tests
//! where they hold, which give [`fsum`]'s bits, else by [`fsum`]. There the row's largest score is
//! found by exact comparisons, and each score's distance below it is correctly rounded.
//! [`Value::summed_exactly`] counts such heads. In both ways the largest score's weight is exactly
//! 1, so the weights' sum is at least 1, and nothing overflows however large the scores are
//! (queries and keys of 2^60 give scores near 2^120).
use super::exact::{self, Columns, BitGrid};
use super::sum::{exact_operands, exact_products, fsum, TINY, U};
use super::{par_map, plain, Value};
use std::collections::HashSet;

/// **Which key places a query sees** (the `mask` and `window` words).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mask {
    /// Every key place (mask 0, window 0).
    Full,
    /// Key places up to the query's own (mask 1, window 0).
    Causal,
    /// The last `window` key places up to the query's own (mask 2).
    Sliding(usize),
}

impl Mask {
    /// The mask the `mask` and `window` words name, `None` for any other pair.
    pub fn from_attributes(mask: u64, window: usize) -> Option<Mask> {
        match (mask, window) {
            (0, 0) => Some(Mask::Full),
            (1, 0) => Some(Mask::Causal),
            (2, w) if w >= 1 => Some(Mask::Sliding(w)),
            _ => None,
        }
    }

    /// The key places `[lo, hi)` a query at key place `at` of `total` sees.
    fn range(self, at: usize, total: usize) -> (usize, usize) {
        match self {
            Mask::Full => (0, total),
            Mask::Causal => (0, at + 1),
            Mask::Sliding(w) => ((at + 1).saturating_sub(w), at + 1),
        }
    }
}

/// Op `id` is attention, whichever scale it has.
pub fn attends(id: &str) -> bool {
    matches!(id, "coral/attention" | "coral/attention-scaled")
}

/// **In op `id` the rows of a request see each other**: a row's result rightly follows the rows of
/// its request before it, whichever attention it is. No row of another request is ever seen.
pub fn rows_see_each_other(id: &str) -> bool {
    attends(id) || id == "coral/mla-attend-latent"
}

/// **The attention op's words** (`places, heads, kv_heads, dim, mask, window, skip`; the format
/// word is the judge's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attention {
    /// Query rows.
    pub places: usize,
    /// Query heads.
    pub heads: usize,
    /// KV heads, a divisor of `heads`.
    pub kv_heads: usize,
    /// The head width.
    pub dim: usize,
    /// Which key places a query sees.
    pub mask: Mask,
    /// Whether marks leave key places out.
    pub skip: bool,
    /// The number whose root divides the scores: `dim` in `coral/attention`, another in
    /// `coral/attention-scaled`.
    pub divisor: usize,
}

/// **Attention's exact value**, `[places][heads][dim]`, over query `q` (the same layout), K and V
/// members `k` and `v` (window order, each `places x kv_heads x dim`), and with `skip` one mark
/// member a step (`places` marks each).
///
/// Bound per element on the exact way (`d_t` the rounded distance of score `t` below the largest,
/// `x_t = d_t / sqrt(divisor)`, `w_t = e^x_t`): each `x_t` is within `4 U |x_t|` (the rounding of
/// `d_t`, of the scale and of the product), so `w_t` is within `rho_t = expm1(4 U |x_t|) + 2.1 U`
/// relatively, plus 2 smallest subnormals (a weight that underflows to 0 is below one in the reals
/// too). The weights' sum `Z >= 1` and each output's weighted sum `N` are correctly rounded; with
/// `dZ` and `dN` their accumulated errors, the quotient is within `(dN + |out| dZ) / Z + U |out|`,
/// taken with room.
///
/// # Errors
/// Heads that do not group, no member or a member not of `places` places, marks that do not match
/// the members, a query that sees no key place, or a query or key past 26 significant bits (a
/// score's products would round).
pub fn attention(
    a: &Attention,
    q: &[f64],
    k: &[&[f64]],
    v: &[&[f64]],
    marks: Option<&[&[f64]]>,
) -> Result<Value, String> {
    let mut one = attention_items(a, &[AttentionItem { q, k, v, marks }]).map_err(|(_, e)| e)?;
    one.pop().ok_or_else(|| "no item".to_string())
}

/// **One item's operands**, as [`attention`] takes them.
#[derive(Clone, Copy, Debug)]
pub struct AttentionItem<'a> {
    /// The query.
    pub q: &'a [f64],
    /// The K members, in window order.
    pub k: &'a [&'a [f64]],
    /// The V members.
    pub v: &'a [&'a [f64]],
    /// With `skip`, the marks of each member.
    pub marks: Option<&'a [&'a [f64]]>,
}

/// **[`attention`] of every item**, in order. The items' heads share the threads, and what is asked
/// of a K member alone (its significant bits) is found once for each member, however many items see
/// it: the rows of a request read the same pages.
///
/// # Errors
/// The first item [`attention`] refuses, and why.
pub fn attention_items(
    a: &Attention,
    items: &[AttentionItem<'_>],
) -> Result<Vec<Value>, (usize, String)> {
    let mut found = HashSet::new();
    let mut read = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        read.push(Reads::of(a, item, &mut found).map_err(|e| (i, e))?);
    }
    let parts = a.places * a.kv_heads * (a.heads / a.kv_heads).div_ceil(TOGETHER);
    let keys: usize = read.iter().map(|r| r.total).sum();
    let cost = (keys / items.len().max(1)).max(1) * a.dim * TOGETHER;
    let per = par_map(items.len() * parts, cost, &|n: usize| {
        read[n / parts].heads(a, n % parts)
    });
    let mut per = per.into_iter();
    Ok((0..items.len())
        .map(|_| {
            let mut value = Value::of(Vec::new(), Vec::new());
            for head in per.by_ref().take(parts).flatten() {
                value.values.extend(head.values);
                value.bounds.extend(head.bounds);
                value.also.extend(head.also);
                value.summed_exactly += head.summed_exactly;
            }
            value
        })
        .collect())
}

/// How many query heads of one key head a thread takes at once: they read the same keys and values.
const TOGETHER: usize = 4;

/// The K members whose values were found to have few enough significant bits, each known by where
/// it lies.
type Short = HashSet<(*const f64, usize)>;

/// Whether each value of `km` has at most 26 significant bits, so that every product of two is
/// exact; asked once a member.
fn short(km: &[f64], found: &mut Short) -> bool {
    let at = (km.as_ptr(), km.len());
    found.contains(&at) || (exact_operands(km) || exact_products(km, km)) && found.insert(at)
}

/// One item's operands, checked.
struct Reads<'a> {
    item: &'a AttentionItem<'a>,
    /// The key places.
    total: usize,
}

impl<'a> Reads<'a> {
    fn of(
        a: &Attention,
        item: &'a AttentionItem<'a>,
        found: &mut Short,
    ) -> Result<Reads<'a>, String> {
        let (d, hq, hk) = (a.dim, a.heads, a.kv_heads);
        let AttentionItem { q, k, v, marks } = *item;
        if d == 0 || hk == 0 || !hq.is_multiple_of(hk) || q.len() != a.places * hq * d {
            return Err(format!(
                "{} query elements, {} places of {hq} heads of {d} ({hk} KV heads)",
                q.len(),
                a.places
            ));
        }
        if k.len() != v.len()
            || marks.is_some_and(|m| m.len() != k.len())
            || a.skip != marks.is_some()
        {
            return Err(format!(
                "{} K members, {} V members, marks {:?}",
                k.len(),
                v.len(),
                marks.map(<[_]>::len)
            ));
        }
        let member = a.places * hk * d;
        for (m, (km, vm)) in k.iter().zip(v).enumerate() {
            if km.len() != member || vm.len() != member {
                return Err(format!(
                    "member {m}: K of {} and V of {} elements, the words fix {member}",
                    km.len(),
                    vm.len()
                ));
            }
            if marks.is_some_and(|mk| mk[m].len() != a.places) {
                return Err(format!(
                    "member {m}: {} places, marks for a different count",
                    a.places
                ));
            }
        }
        if k.is_empty() {
            return Err("no K member: no key place".into());
        }
        if !k.iter().all(|km| short(km, found)) || !exact_products(q, q) {
            return Err(
                "a query or key value past 26 significant bits (score products would round)".into(),
            );
        }
        let read = Reads {
            item,
            total: k.len() * a.places,
        };
        // The op has no value at all when any query sees no key place (a causal mask over left
        // padding would).
        match (0..a.places).find(|&r| read.keys_of(a, r).next().is_none()) {
            Some(r) => Err(format!("query {r} sees no key place: the op has no value")),
            None => Ok(read),
        }
    }

    /// The key places query `r` sees, in window order; place `t` is row `t % places` of member
    /// `t / places`.
    fn keys_of(&self, a: &Attention, r: usize) -> impl Iterator<Item = usize> + '_ {
        let (lo, hi) = a.mask.range(self.total - a.places + r, self.total);
        let places = a.places;
        (lo..hi).filter(move |&t| {
            self.item
                .marks
                .is_none_or(|mk| mk[t / places][t % places] != 0.0)
        })
    }

    /// The key places that row `r` sees, and what they hold of key head `kh`: the keys and the
    /// values.
    fn rows(&self, a: &Attention, r: usize, kh: usize) -> (Vec<&'a [f64]>, Vec<&'a [f64]>) {
        let row = |of: &'a [&'a [f64]], t: usize| {
            let at = (t % a.places * a.kv_heads + kh) * a.dim;
            &of[t / a.places][at..at + a.dim]
        };
        self.keys_of(a, r)
            .map(|t| (row(self.item.k, t), row(self.item.v, t)))
            .unzip()
    }

    /// Part `n` of the item, up to [`TOGETHER`] query heads of one row and one key head: each one's
    /// output, bounds and what the rule adds for its terms.
    fn heads(&self, a: &Attention, n: usize) -> Vec<Value> {
        let group = a.heads / a.kv_heads;
        let parts = group.div_ceil(TOGETHER);
        let (r, kh, from) = (
            n / parts / a.kv_heads,
            n / parts % a.kv_heads,
            n % parts * TOGETHER,
        );
        let first = r * a.heads + kh * group;
        let heads = first + from..first + group.min(from + TOGETHER);
        let (keys, values) = self.rows(a, r, kh);
        let queries: Vec<&[f64]> = heads
            .clone()
            .map(|h| &self.item.q[h * a.dim..][..a.dim])
            .collect();
        let by_plain = plain::attention(
            &queries,
            &keys,
            &values,
            1.0 / (a.divisor as f64).sqrt(),
            terms_rate(a),
        );
        let exactly = |h: usize| Value {
            summed_exactly: 1,
            ..self.head(a, h, (&keys, &values))
        };
        heads
            .zip(by_plain)
            .map(|(h, value)| value.unwrap_or_else(|| exactly(h)))
            .collect()
    }

    /// Query head `n % heads` of row `n / heads`, over the keys and values that it sees, with every
    /// sum rounded once: its output, each element's bound and what the rule adds for its terms.
    fn head(&self, a: &Attention, n: usize, (kv, vv): (&[&[f64]], &[&[f64]])) -> Value {
        let d = a.dim;
        let qv = &self.item.q[n * d..(n + 1) * d];
        let grid = BitGrid::of(qv);
        // Each score as two numbers whose sum it is exactly, the second 0 where plain additions are
        // exact; `None` where two do not hold it.
        let score = |k: &&[f64]| match grid.zip(BitGrid::of(k))? {
            (x, y) if x.plain_dot_is_exact(y, d) => Some((exact::dot(qv, k), 0.0)),
            on => exact::dot_in_two(qv, k, on),
        };
        let scores: Vec<Option<(f64, f64)>> = kv.iter().map(score).collect();
        // The exact difference of two scores' dot products, correctly rounded: from the exact
        // scores, else the sum of both rows' products.
        let diff = |i: usize, m: usize| match (scores[i], scores[m]) {
            (Some((x, 0.0)), Some((y, 0.0))) => x - y,
            (Some((x, x2)), Some((y, y2))) => fsum([x, x2, -y, -y2]).0,
            _ => {
                let pos = qv.iter().zip(kv[i]).map(|(x, y)| x * y);
                fsum(pos.chain(qv.iter().zip(kv[m]).map(|(x, y)| -(x * y)))).0
            }
        };
        let best = (1..kv.len()).fold(0, |m, i| if diff(i, m) > 0.0 { i } else { m });
        // Each weight and its absolute error: `w rho` plus 2 smallest subnormals; a weight that
        // underflowed to 0 is below one subnormal in the reals too (its exponent stays below -745
        // within its 4 U).
        let scale = 1.0 / (a.divisor as f64).sqrt();
        let (mut w, mut ew) = (Vec::with_capacity(kv.len()), Vec::with_capacity(kv.len()));
        for i in 0..kv.len() {
            let x = scale * diff(i, best);
            let wt = x.exp();
            let rho = (4.0 * U * x.abs()).exp_m1() + 2.1 * U;
            w.push(wt);
            ew.push(if wt == 0.0 {
                2.0 * TINY
            } else {
                wt * rho + 2.0 * TINY
            });
        }
        let rounded = |xs: &[f64]| exact::sum(xs).unwrap_or_else(|| fsum(xs.iter().copied()).0);
        let z = rounded(&w);
        let dz = rounded(&ew) * (1.0 + 4.0 * U) + U * z;
        // The weighted values and their error's terms, every column at once.
        let of: Vec<f64> = w.iter().zip(&ew).map(|(w, ew)| ew + U * w).collect();
        let sums = Columns::sums(d, vv, &w, |x, w| w * x);
        let errors = Columns::sums(d, vv, &of, |x, of| x.abs() * of + TINY);
        // The same sum over the values' sizes. `errors` counts each term by its size already, so it
        // bounds this sum's error too.
        let sizes = Columns::sums(d, vv, &w, |x, w| w * x.abs());
        let rate = terms_rate(a);
        let (mut out, mut bound, mut also) = (
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
        );
        for c in 0..d {
            let n = sums
                .rounded(c)
                .unwrap_or_else(|| fsum(vv.iter().zip(&w).map(|(v, wt)| wt * v[c])).0);
            let all = || fsum(vv.iter().zip(&of).map(|(v, of)| v[c].abs() * of + TINY)).0;
            let terms = errors.rounded(c).unwrap_or_else(all) * (1.0 + 4.0 * U);
            let off = |n: f64| {
                (((terms + U * n) + n / z * dz) / z + U * (n / z)) * (1.0 + 2f64.powi(-20))
            };
            let o = n / z;
            out.push(o);
            bound.push(off(n.abs()));
            let s = sizes
                .rounded(c)
                .unwrap_or_else(|| fsum(vv.iter().zip(&w).map(|(v, wt)| wt * v[c].abs())).0);
            also.push(rate * (s / z - off(s)).max(0.0));
        }
        Value {
            also,
            ..Value::of(out, bound)
        }
    }
}

/// What `a`'s rule allows of its terms' sizes, from below: the judge's share is never more than the
/// rule's.
fn terms_rate(a: &Attention) -> f64 {
    let id = if a.divisor == a.dim {
        "coral/attention"
    } else {
        "coral/attention-scaled"
    };
    crate::judge::ops::rate(id, crate::policy::Size::Terms) * (1.0 - 4.0 * U)
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
