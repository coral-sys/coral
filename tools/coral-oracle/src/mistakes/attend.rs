//! **The plain mistakes of attention** (`coral/attention`; one query place an item, or a step of
//! many without an order, asked place by place (`attend_places`); those that touch no scale serve
//! `coral/attention-scaled` too, whose ninth word divides in the place of `dim`):
//! `out[h] = sum_t softmax_t(q[h] . k[t] / sqrt(dim)) v[t]`.
//!
//! A kernel reads the window in tiles of 16 or 32 keys and keeps a running maximum over them. A
//! split pair cuts the window into parts of whole tiles, one program a part, and a second launch
//! joins them by each part's maximum and its sum of weights. The compiler made two copies of the
//! arithmetic of a tile: one for each tile but a loop's last, one for the last. So a mistake may
//! stand in the first copy alone, in a later tile, in the running maximum or in the parts' weights.
//!
//! Left out, since another entry is the same: a mask one position short is `own-position-left-out`
//! (the query's own key is the last one it sees). A key past the request's end is no operand of any
//! item, so no list can hold it: a case whose length word is one larger reads it.
use super::attend_places::each_place;
use super::{Items, Mistake};
use crate::oracle::attention::Mask;
use crate::oracle::plain::{self, softmax};
use crate::oracle::{Members, Op};

/// Positions a page.
const PAGE: usize = 16;

/// The kinds of kernel, as the second number of a path: the parts it cuts a window into, or one of
/// these two.
pub const UNIFIED: usize = 1;
/// A prompt's own kernel: the keys before this piece of the prompt in groups of four tiles, by a
/// copy of its own; then up to three tiles, then the piece's own keys.
pub const PREFIX: usize = 0;

/// The list. Each is a mistake in a window of any size, so a test can ask it in every size range of
/// a kernel.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "scale-a-sixteenth-larger",
        wrong: |w, i| each_place(w, i, |w, i| scaled(w, i, |d| 1.0625 / d.sqrt())),
    },
    Mistake {
        name: "scale-a-sixteenth-larger-in-the-first-tiles",
        wrong: |w, i| {
            each_place(w, i, |w, i| {
                scaled_in_the_first::<32, UNIFIED>(w, i, |d| 1.0625 / d.sqrt())
            })
        },
    },
    OWN_POSITION_LEFT_OUT,
    NEXT_ROWS_KEY_SEEN,
    MIDDLE_PAGE_EXCHANGED,
    TWO_HEADS_EXCHANGED,
    LOUDEST_HEAD_LARGER,
    QUIETEST_HEAD_LARGER,
];

/// **What a kernel does wrong with places that are computed together**, such as a picture's: each
/// row of a group reads up to the group's last place. Asked where two rows of a step end at one
/// place ([`crate::fused::in_groups`]), beside [`MISTAKES`]; [`crate::policy::unit_text`] names it
/// for the contracts whose rows may.
pub const GROUP: &[Mistake] = &[Mistake {
    name: "groups-last-place-left-out",
    wrong: groups_last_place_left_out,
}];

pub(super) const OWN_POSITION_LEFT_OUT: Mistake = Mistake {
    name: "own-position-left-out",
    wrong: |w, i| each_place(w, i, |w, i| without(w, i, |n| n - 1..n)),
};
pub(super) const NEXT_ROWS_KEY_SEEN: Mistake = Mistake {
    name: "next-rows-key-seen",
    wrong: next_rows_key,
};
pub(super) const MIDDLE_PAGE_EXCHANGED: Mistake = Mistake {
    name: "middle-page-exchanged",
    wrong: |w, i| each_place(w, i, |w, i| page_exchanged(w, i, (1, 2))),
};
pub(super) const TWO_HEADS_EXCHANGED: Mistake = Mistake {
    name: "two-heads-exchanged",
    wrong: |w, i| each_place(w, i, heads_exchanged),
};
/// **One head's numbers a twentieth too large**, that of the row's largest number and that of its
/// smallest: a bound that goes with the whole row lets a fault of a quiet head pass beside a loud
/// one.
pub(super) const LOUDEST_HEAD_LARGER: Mistake = Mistake {
    name: "loudest-head-a-twentieth-larger",
    wrong: |w, i| {
        each_place(w, i, |w, i| {
            head_larger(w, i, |one, other| one > other, 1.05)
        })
    },
};
pub(super) const QUIETEST_HEAD_LARGER: Mistake = Mistake {
    name: "quietest-head-a-twentieth-larger",
    wrong: |w, i| {
        each_place(w, i, |w, i| {
            head_larger(w, i, |one, other| one < other, 1.05)
        })
    },
};

/// **Every mistake that the table of mistakes asks of a kernel** with tiles of `TILE_KEYS` keys
/// that is `SPLIT`: [`UNIFIED`], [`PREFIX`], or a split pair of `SPLIT` parts.
pub const fn every<const TILE_KEYS: usize, const SPLIT: usize>() -> [Mistake; 21] {
    [
        Mistake {
            name: "no-scale",
            wrong: |w, i| scaled(w, i, |_| 1.0),
        },
        Mistake {
            name: "scaled-by-the-width",
            wrong: |w, i| scaled(w, i, |d| 1.0 / d),
        },
        MISTAKES[0],
        Mistake {
            name: "no-scale-in-the-first-tiles",
            wrong: |w, i| scaled_in_the_first::<TILE_KEYS, SPLIT>(w, i, |_| 1.0),
        },
        Mistake {
            name: "scaled-by-the-width-in-the-first-tiles",
            wrong: |w, i| scaled_in_the_first::<TILE_KEYS, SPLIT>(w, i, |d| 1.0 / d),
        },
        Mistake {
            name: "scale-a-sixteenth-larger-in-the-first-tiles",
            wrong: |w, i| scaled_in_the_first::<TILE_KEYS, SPLIT>(w, i, |d| 1.0625 / d.sqrt()),
        },
        Mistake {
            name: "scale-a-sixteenth-smaller",
            wrong: |w, i| scaled(w, i, |d| 0.9375 / d.sqrt()),
        },
        Mistake {
            name: "scale-a-sixteenth-smaller-in-the-first-tiles",
            wrong: |w, i| scaled_in_the_first::<TILE_KEYS, SPLIT>(w, i, |d| 0.9375 / d.sqrt()),
        },
        Mistake {
            name: "first-key-left-out",
            wrong: |w, i| without(w, i, |_| 0..1),
        },
        MISTAKES[2],
        Mistake {
            name: "middle-tile-left-out",
            wrong: |w, i| without(w, i, |n| run_at(n, TILE_KEYS, (1, 2))),
        },
        Mistake {
            name: "tile-a-third-along-left-out",
            wrong: |w, i| without(w, i, |n| run_at(n, TILE_KEYS, (1, 3))),
        },
        Mistake {
            name: "last-tile-left-out",
            wrong: |w, i| without(w, i, |n| (n - 1) / TILE_KEYS * TILE_KEYS..n),
        },
        Mistake {
            name: "later-tiles-of-a-part-left-out",
            wrong: first_tiles::<TILE_KEYS, SPLIT>,
        },
        Mistake {
            name: "tiles-joined-without-rescaling",
            wrong: not_rescaled::<TILE_KEYS, SPLIT>,
        },
        Mistake {
            name: "parts-joined-without-weights",
            wrong: parts_not_weighted::<TILE_KEYS, SPLIT>,
        },
        MISTAKES[3],
        MISTAKES[4],
        Mistake {
            name: "page-a-third-along-exchanged",
            wrong: |w, i| page_exchanged(w, i, (1, 3)),
        },
        MISTAKES[5],
        Mistake {
            name: "key-heads-not-shared-in-groups",
            wrong: heads_not_grouped,
        },
    ]
}

/// One item's window: its query and the members of the keys it sees, in order.
#[derive(Clone)]
struct Window<'a> {
    heads: usize,
    kv_heads: usize,
    dim: usize,
    /// The number whose root divides the scores.
    divisor: usize,
    q: &'a [f64],
    k: Vec<&'a [f64]>,
    v: Vec<&'a [f64]>,
}

fn own<'a>(words: &[u64], items: &Items<'a>) -> Result<Window<'a>, String> {
    Window::of(words, items.own())
}

impl<'a> Window<'a> {
    fn of(words: &[u64], operands: &'a [Members<'a>]) -> Result<Window<'a>, String> {
        let id = if words.len() == 9 {
            "coral/attention-scaled"
        } else {
            "coral/attention"
        };
        let (Op::Attention(a), _) = Op::from_attributes(id, words)? else {
            return Err("no attention".into());
        };
        let one = |m: &'a Members<'a>| m.0.iter().map(|t| t.values).collect::<Vec<&'a [f64]>>();
        let (Some(q), Some(k), Some(v)) = (operands.first(), operands.get(1), operands.get(2))
        else {
            return Err("an attention of fewer than three operands".into());
        };
        let (q, k, v, marks) = (one(q), one(k), one(v), operands.get(3).map(one));
        let member = a.kv_heads * a.dim;
        let whole = |m: &[&[f64]]| m.len() == k.len() && m.iter().all(|x| x.len() == member);
        if a.places != 1
            || q.len() != 1
            || q[0].len() != a.heads * a.dim
            || !whole(&k)
            || !whole(&v)
        {
            return Err(
                "the list reads one query place an item, with a key and a value a step".into(),
            );
        }
        let first = if let Mask::Sliding(w) = a.mask {
            k.len().saturating_sub(w)
        } else {
            0
        };
        let seen = |t: &usize| {
            marks
                .as_ref()
                .is_none_or(|m| m.get(*t).and_then(|m| m.first()).is_some_and(|x| *x != 0.0))
        };
        let at: Vec<usize> = (first..k.len()).filter(seen).collect();
        Ok(Window {
            heads: a.heads,
            kv_heads: a.kv_heads,
            dim: a.dim,
            divisor: a.divisor,
            q: q[0],
            k: at.iter().map(|&t| k[t]).collect(),
            v: at.iter().map(|&t| v[t]).collect(),
        })
    }

    /// The KV head that query head `h` reads.
    fn group(&self, h: usize) -> usize {
        h / (self.heads / self.kv_heads)
    }

    /// The attention with output head `h` made of query head `query(h, heads)` and, for query head
    /// `x`, KV head `kv(self, x)`.
    fn attend_with_heads(
        &self,
        query: fn(usize, usize) -> usize,
        kv: fn(&Window<'_>, usize) -> usize,
    ) -> Result<Vec<f64>, String> {
        self.attend(&|_| self.scale(), query, kv, &softmax)
    }

    fn scale(&self) -> f64 {
        1.0 / (self.divisor as f64).sqrt()
    }

    /// The attention whose keys weigh what `weights` makes of a head's scaled scores.
    fn weighed(&self, weights: &dyn Fn(&[f64]) -> Vec<f64>) -> Result<Vec<f64>, String> {
        self.attend(&|_| self.scale(), |h, _| h, |a, h| a.group(h), weights)
    }

    /// `out[h] = sum_t w_t v[t] / sum_t w_t`, `w` what `weights` makes of `scale(t) q . k[t]`. A
    /// head whose weights are all 0 gives 0, as a kernel does that divides by no sum.
    fn attend(
        &self,
        scale: &dyn Fn(usize) -> f64,
        query: fn(usize, usize) -> usize,
        kv: fn(&Window<'_>, usize) -> usize,
        weights: &dyn Fn(&[f64]) -> Vec<f64>,
    ) -> Result<Vec<f64>, String> {
        if self.k.is_empty() {
            return Err("a window of no key".into());
        }
        let d = self.dim;
        let reads = |h: &usize| kv(self, query(*h, self.heads));
        let heads: Vec<usize> = (0..self.heads).collect();
        let mut out = Vec::with_capacity(self.q.len());
        // The same sums in the same order as the right value's: a mistake that changes nothing
        // gives its bits.
        for together in heads.chunk_by(|a, b| reads(a) == reads(b)) {
            let part = |of: &'a [f64], x: usize| &of[x * d..(x + 1) * d];
            let queries: Vec<&[f64]> = together
                .iter()
                .map(|h| part(self.q, query(*h, self.heads)))
                .collect();
            let at = reads(&together[0]);
            let keys: Vec<&[f64]> = self.k.iter().map(|k| part(k, at)).collect();
            let values: Vec<&[f64]> = self.v.iter().map(|v| part(v, at)).collect();
            let by: Vec<Vec<f64>> = plain::scores(&queries, &keys, scale)
                .chunks(keys.len())
                .map(weights)
                .collect();
            let by: Vec<&[f64]> = by.iter().map(Vec::as_slice).collect();
            for (sums, w) in plain::weighted(&values, &by, d).iter().zip(&by) {
                let z = plain::total(w);
                out.extend(sums.of.iter().map(|s| if z == 0.0 { 0.0 } else { s / z }));
            }
        }
        Ok(out)
    }
}

/// **The attention whose keys weigh what `weights` makes of a head's scores**, rightly scaled, one
/// a key that the row sees. The weights are divided by their sum. For a kernel's own form of a
/// mistake ([`super::SizePath::own`]): its copies of the arithmetic are not known here.
///
/// # Errors
/// Operands that are no attention's with one query place an item, or a row that sees no key.
pub fn weighed(
    words: &[u64],
    items: &Items<'_>,
    weights: &dyn Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<f64>, String> {
    own(words, items)?.weighed(weights)
}

fn largest(s: &[f64]) -> f64 {
    s.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn scaled(words: &[u64], items: &Items<'_>, scale: fn(f64) -> f64) -> Result<Vec<f64>, String> {
    let w = own(words, items)?;
    let scale = scale(w.dim as f64);
    w.attend(&|_| scale, |h, _| h, |a, h| a.group(h), &softmax)
}

/// **Another scale in every tile but a part's last** (a prompt's kernel: in the groups of four
/// tiles before its own keys); in the only tile where a loop has one. The compiler made two copies
/// of the arithmetic, so a fault can stand in the one that takes those tiles.
fn scaled_in_the_first<const TILE_KEYS: usize, const SPLIT: usize>(
    words: &[u64],
    items: &Items<'_>,
    scale: fn(f64) -> f64,
) -> Result<Vec<f64>, String> {
    let w = own(words, items)?;
    let first =
        first_copy::<TILE_KEYS, SPLIT>(words, items).unwrap_or_else(|_| vec![true; w.k.len()]);
    let (wrong, right) = (scale(w.dim as f64), w.scale());
    w.attend(
        &|t| if first[t] { wrong } else { right },
        |h, _| h,
        |a, h| a.group(h),
        &softmax,
    )
}

/// Each query head reads the key head of its own number, counted around, and not the one of its
/// group.
///
/// # Errors
/// One key head, or one for each query head: then both are the same.
fn heads_not_grouped(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let w = own(words, items)?;
    if w.kv_heads == 1 || w.kv_heads == w.heads {
        return Err(format!(
            "{} heads over {} key heads have no other way",
            w.heads, w.kv_heads
        ));
    }
    w.attend_with_heads(|h, _| h, |a, h| h % a.kv_heads)
}

fn heads_exchanged(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    own(words, items)?.attend_with_heads(
        |h, _| [1, 0].get(h).copied().unwrap_or(h),
        |a, h| a.group(h),
    )
}

/// The right result with one head `by` times as large: the head whose largest number is `before`
/// every other head's, among those that have a number other than 0. The second word of every
/// attention is its heads.
///
/// # Errors
/// A result that is no whole number for each head, or 0 in every head.
pub(super) fn head_larger(
    words: &[u64],
    items: &Items<'_>,
    before: fn(f64, f64) -> bool,
    by: f64,
) -> Result<Vec<f64>, String> {
    let mut out = items.right().to_vec();
    let heads = words
        .get(1)
        .and_then(|h| usize::try_from(*h).ok())
        .filter(|h| *h > 0 && out.len().is_multiple_of(*h));
    let each = out.len()
        / heads.ok_or_else(|| format!("{} numbers of heads {:?}", out.len(), words.get(1)))?;
    let loud = |head: &[f64]| head.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
    let mut found: Option<(usize, f64)> = None;
    for (h, head) in out.chunks_exact(each.max(1)).enumerate() {
        let own = loud(head);
        if own > 0.0 && found.is_none_or(|(_, other)| before(own, other)) {
            found = Some((h, own));
        }
    }
    let (h, _) = found.ok_or("every head's result is 0")?;
    out[h * each..(h + 1) * each]
        .iter_mut()
        .for_each(|x| *x *= by);
    Ok(out)
}

/// The attention without the keys that `out` names of a window's keys.
fn without(
    words: &[u64],
    items: &Items<'_>,
    out: fn(usize) -> std::ops::Range<usize>,
) -> Result<Vec<f64>, String> {
    let mut w = own(words, items)?;
    if w.k.is_empty() {
        return Err("a window of no key".into());
    }
    let out = out(w.k.len());
    if out.len() >= w.k.len() {
        return Err(format!("a window of {} keys keeps none", w.k.len()));
    }
    w.k.drain(out.clone());
    w.v.drain(out);
    w.weighed(&softmax)
}

/// **A row whose next row ends with it leaves that last place out**: a group read one row short.
/// The group's last row reads it as its own, and so does a row of a text, so there nothing is
/// wrong.
fn groups_last_place_left_out(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let (own, next) = (own(words, items)?, Window::of(words, items.next()?)?);
    if own.k.last() != next.k.last() {
        return Ok(items.right().to_vec());
    }
    without(words, items, |n| n - 1..n)
}

/// The keys of the run of `run` keys that lies `num / den` along a window of `n` keys.
fn run_at(n: usize, run: usize, (num, den): (usize, usize)) -> std::ops::Range<usize> {
    let t = n.div_ceil(run) * num / den * run;
    t..(t + run).min(n)
}

/// The keys a part has in a window of `n` keys: whole tiles; the whole window where there are no
/// parts.
fn part_keys(n: usize, tile: usize, parts: usize) -> usize {
    n.div_ceil(parts.max(1) * tile).max(1) * tile
}

/// Which keys the first copy of the arithmetic takes ([`scaled_in_the_first`]).
///
/// # Errors
/// A window in which it takes none.
fn first_copy<const TILE_KEYS: usize, const SPLIT: usize>(
    words: &[u64],
    items: &Items<'_>,
) -> Result<Vec<bool>, String> {
    let n = own(words, items)?.k.len();
    let first: Vec<bool> = if SPLIT == PREFIX {
        // Row `i` of a prompt sees the keys before the piece and the piece's first `i + 1`.
        let before = n.saturating_sub(items.number() + 1);
        let grouped = before.div_ceil(TILE_KEYS) / 4 * 4 * TILE_KEYS;
        (0..n).map(|t| t < grouped.min(before)).collect()
    } else {
        let part = part_keys(n, TILE_KEYS, SPLIT);
        let end = |t: usize| ((t / part + 1) * part).min(n);
        (0..n)
            .map(|t| t / TILE_KEYS != (end(t) - 1) / TILE_KEYS)
            .collect()
    };
    if first.contains(&true) {
        Ok(first)
    } else {
        Err(format!(
            "a window of {n} keys: every tile is the last one of its loop"
        ))
    }
}

/// **Every loop over tiles ends after its first turn.**
///
/// # Errors
/// A window in which no loop has a second turn.
fn first_tiles<const TILE_KEYS: usize, const SPLIT: usize>(
    words: &[u64],
    items: &Items<'_>,
) -> Result<Vec<f64>, String> {
    let (mut w, first) = (
        own(words, items)?,
        first_copy::<TILE_KEYS, SPLIT>(words, items)?,
    );
    let n = w.k.len();
    let kept = |t: usize| {
        if SPLIT == PREFIX {
            t < 4 * TILE_KEYS || !first[t]
        } else {
            t % part_keys(n, TILE_KEYS, SPLIT) < TILE_KEYS
        }
    };
    if (0..n).all(kept) {
        return Err(format!("a window of {n} keys: no loop has a second turn"));
    }
    w.k = (0..n).filter(|t| kept(*t)).map(|t| w.k[t]).collect();
    w.v = (0..n).filter(|t| kept(*t)).map(|t| w.v[t]).collect();
    w.weighed(&softmax)
}

/// **A sum is not scaled down when a later tile raises the running maximum**: each key weighs
/// `e^(s - m)` by the maximum `m` up to its own tile. The parts themselves are joined rightly, by
/// their last maximum.
///
/// # Errors
/// A window in which no part has a second tile.
fn not_rescaled<const TILE_KEYS: usize, const SPLIT: usize>(
    words: &[u64],
    items: &Items<'_>,
) -> Result<Vec<f64>, String> {
    let w = own(words, items)?;
    let part = part_keys(w.k.len(), TILE_KEYS, SPLIT);
    if part == TILE_KEYS {
        return Err(format!(
            "a window of {} keys: no part has a second tile",
            w.k.len()
        ));
    }
    w.weighed(&|s| {
        let m = largest(s);
        let of_part = |s: &[f64]| -> Vec<f64> {
            let (mut run, joined) = (f64::NEG_INFINITY, (largest(s) - m).exp());
            let of_tile = |s: &[f64]| -> Vec<f64> {
                run = run.max(largest(s));
                s.iter().map(|s| joined * (s - run).exp()).collect()
            };
            s.chunks(TILE_KEYS).flat_map(of_tile).collect()
        };
        s.chunks(part).flat_map(of_part).collect()
    })
}

/// **The parts are added as they are**, each by its own maximum: what a part's largest score is
/// beside the others' is lost.
///
/// # Errors
/// A window of one part, as every one is where the kernel cuts none.
fn parts_not_weighted<const TILE_KEYS: usize, const SPLIT: usize>(
    words: &[u64],
    items: &Items<'_>,
) -> Result<Vec<f64>, String> {
    let w = own(words, items)?;
    let part = part_keys(w.k.len(), TILE_KEYS, SPLIT);
    if w.k.len() <= part {
        return Err(format!("a window of {} keys has one part", w.k.len()));
    }
    w.weighed(&|s| s.chunks(part).flat_map(softmax).collect())
}

/// **The query sees the newest key of the next row too**: in a prompt the position after its own,
/// in a decode step a key of another request.
fn next_rows_key(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let (mut w, next) = (own(words, items)?, Window::of(words, items.next()?)?);
    let (Some(k), Some(v)) = (next.k.last(), next.v.last()) else {
        return Err("the next row has no key".into());
    };
    w.k.push(k);
    w.v.push(v);
    w.weighed(&softmax)
}

/// **The page `place` along the window (a fraction) is read at another page's place**: the page
/// before it, or in a window of one page the next item's first.
///
/// # Errors
/// A window of one page in a case of one item.
fn page_exchanged(
    words: &[u64],
    items: &Items<'_>,
    place: (usize, usize),
) -> Result<Vec<f64>, String> {
    let mut w = own(words, items)?;
    let at = run_at(w.k.len(), PAGE, place);
    let (k, v) = if w.k.len() > PAGE {
        // The first page has none before it: it takes the one after.
        let from = if at.start == 0 { PAGE } else { at.start - PAGE };
        (w.k[from..].to_vec(), w.v[from..].to_vec())
    } else {
        let next = Window::of(words, items.next()?)?;
        (next.k, next.v)
    };
    for (i, t) in at.enumerate().filter(|(i, _)| *i < k.len()) {
        (w.k[t], w.v[t]) = (k[i], v[i]);
    }
    w.weighed(&softmax)
}

#[cfg(test)]
#[path = "attend_tests.rs"]
mod tests;
