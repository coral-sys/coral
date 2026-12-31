//! **Attention's inputs**: a query, keys and values in which a wrong scale, a wrong head, a key too
//! many or too few and a head a twentieth too large each show.
//!
//! The rule allows a share of the sizes of the terms that a result sums (`sum_j p_j |v_j|`). With
//! random numbers the terms cancel, so the result is small beside that share and a small mistake is
//! lost in it. So here a value has one sign over all the keys of a request: the result is as large
//! as its terms. The rest follows from what a mistake does:
//! - a wrong scale moves weight between a high score and a low one: so the values follow the
//!   scores, large where a score is high;
//! - a key left out, the first, the newest or a tile of them, takes its own share: so the first and
//!   the newest get one that shows however many keys there are, and the values of each tile have a
//!   size of their own;
//! - another request's key, or another head's, has to get weight and to bring another value: so
//!   every request has the same directions of its keys, and signs of its values of its own.
//!
//! Neither kind of numbers is enough alone: with thousands of keys a random first key has no weight
//! that shows, and over two keys the orderly ones hide a scale. So there are two sets.
//!
//! In both one wrong page of a long window has too little weight to show. A third set gives each
//! head of each row two places of its own (`super::looks`).
//!
//! In all three the numbers are small. A fourth has the largest that a served model may have
//! inside, so a kernel that keeps a step in an f16 overflows there. A bf16 has the range of 32
//! bits, and a sum of the values that is kept in one shows here no more than in the other rows; a
//! score that is kept in one does, since beside 16,000 its numbers lie 64 and more apart.

use super::looks::{heard, named, spread, PEAK};
use super::windows::{asking, number, requests, cases, EvenRows, Request};
use super::{InputCase, Set, Unit, LARGE};
use crate::oracle::attend_rows::RowsOp;
use crate::oracle::attention::{Attention, Mask};
use crate::oracle::Op;
use crate::unit::NOT_ASKED;

/// How far the scores of a head's keys lie apart, from the least to the largest.
const SPREAD: f64 = 6.0;
/// The share of the weight that the first key gets, and the newest, however many there are.
const SHOWN: f64 = 0.06;
/// How much higher the newest key stands than the first, in the scores' spread. A kernel that goes
/// on from one tile to the next with a larger maximum has to make the sums so far smaller by the
/// difference; where the newest key's tile brings none, that it does not is hidden.
const NEWER: f64 = 0.1;
/// How low a key stands that has no weight ([`heard`]): a score of ten and more under the least of
/// the others, so 131,072 of them have less than a thousandth of the weight.
const HUSHED: f64 = -2.0;
/// The keys whose values have one size: the smallest tile of the kernels that we have.
const TILE: u64 = 16;

/// **One request's operands.** `q` holds a query a live row, each `heads x dim`; `k` and `v` hold a
/// key and a value a position, each `kv_heads x dim`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct AttentionNumbers {
    /// The queries of the request's last rows, in order. The last is the one of its last position.
    pub(super) q: EvenRows,
    /// The keys, in order.
    pub(super) k: EvenRows,
    /// The values.
    pub(super) v: EvenRows,
}

/// The direction of head `h`'s keys at `e`: 1 or -1, one for all requests.
fn direction(seed: u64, h: u64, e: u64) -> f64 {
    number(&[seed, 0, h, e]).signum()
}

/// **How high position `j` of `keys` scores in request `request`**, from 0 for the least to about
/// 1; the first that the last row sees and the newest as high as [`SHOWN`] asks, and so the one
/// before a window of as many positions as `heard` has, which a window one too long takes in.
fn height(seed: u64, request: u64, j: usize, keys: usize, heard: &[bool]) -> f64 {
    // The other keys' weights sum to about `n e^SPREAD / SPREAD` for `n` that are heard, so this
    // height gives one key its share of them.
    let others = heard.iter().filter(|heard| **heard).count();
    let shown = 1.0 + (SHOWN * others as f64 / SPREAD).max(1.0).ln() / SPREAD;
    let first = keys - heard.len();
    if j + 1 == keys {
        shown + NEWER
    } else if j == first || j + 1 == first {
        shown
    } else if j > first && !heard[j - first] {
        HUSHED
    } else {
        0.5 + 0.5 * number(&[seed, 1, request, j as u64])
    }
}

/// **The numbers of request `request`** over `keys` positions, the last `asks` of which are live
/// rows. They are made for the last one. `seed` gives another draw.
fn followed(a: &Attention, request: u64, keys: usize, asks: usize, seed: u64) -> AttentionNumbers {
    let (dim, root) = (a.dim, (a.divisor as f64).sqrt());
    // A score is `sum_e q_e k_e / root`: `SPREAD` for a key of height 1.
    let size = SPREAD * root / dim as f64;
    let group = (a.heads / a.kv_heads.max(1)).max(1);
    let sees = if let Mask::Sliding(window) = a.mask {
        keys.min(window)
    } else {
        keys
    };
    let query = |row: usize| -> Vec<f64> {
        let asking = asking(request, asks - 1 - row);
        let one = |i: usize| {
            let (h, e) = (i / dim, (i % dim) as u64);
            // The query heads that share a key head differ by their size and by a number of their
            // own.
            let own = 1.0 + 0.2 * number(&[seed, 2, asking, h as u64]);
            size * (own * direction(seed, (h / group) as u64, e)
                + 0.3 * number(&[seed, 3, asking, i as u64]))
        };
        (0..a.heads * dim).map(one).collect()
    };
    let part = |f: &dyn Fn(u64, u64) -> f64| -> Vec<f64> {
        (0..a.kv_heads * dim)
            .map(|i| f((i / dim) as u64, (i % dim) as u64))
            .collect()
    };
    let heard = heard(sees);
    let high = |j: usize| height(seed, request, j, keys, &heard);
    let key = |j: usize| {
        let (at, high) = (j as u64, high(j));
        part(&|h, e| high * direction(seed, h, e) + 0.2 * number(&[seed, 4, request, at, h, e]))
    };
    let value = |j: usize| {
        let (at, high) = (j as u64, high(j));
        // How large a value is: with its key's score, and by its tile.
        let follows = 0.15 + 0.85 * (SPREAD * (high - 1.0)).exp().min(1.0);
        part(&|h, e| {
            let tile = 1.0 + 0.6 * number(&[seed, 5, request, at / TILE, h, e]);
            number(&[seed, 6, request, h, e]).signum()
                * follows
                * tile
                * (1.0 + 0.2 * number(&[seed, 7, request, at, h, e]))
        })
    };
    let member = a.kv_heads * dim;
    AttentionNumbers {
        q: EvenRows::made(asks, a.heads * dim, query),
        k: EvenRows::made(keys, member, key),
        v: EvenRows::made(keys, member, value),
    }
}

/// The score that every key has beside its own in the largest numbers. No prompt gives a served
/// model one as large, and no kernel that we have is taken to be right above 16,256
/// (`docs/guarantee/50b-what-k-says.md`); the rest of a score, about [`SPREAD`], comes on top.
const LARGE_SCORE: f64 = 16_000.0;

/// **The orderly numbers at the largest sizes**: the values [`LARGE`] times as large, and every
/// score by [`LARGE_SCORE`] larger, from the last number of the query and of each key. The weights
/// are what they were, since a softmax does not see what all scores have, and the result is a mean
/// of the values: so nothing passes 32 bits, and what shows in the orderly numbers shows here.
fn largest(a: &Attention, request: u64, keys: usize, asks: usize, seed: u64) -> AttentionNumbers {
    let AttentionNumbers { q, k, v } = followed(a, request, keys, asks, seed);
    let own = (LARGE_SCORE * (a.divisor as f64).sqrt()).sqrt();
    let with_own = |x: &mut [f64]| {
        x.iter_mut()
            .skip(a.dim - 1)
            .step_by(a.dim)
            .for_each(|x| *x = own)
    };
    AttentionNumbers {
        q: q.each(with_own),
        k: k.each(with_own),
        v: v.each(|v| v.iter_mut().for_each(|x| *x *= LARGE)),
    }
}

/// How far under the others a key without weight scores in the random numbers.
const UNDER: f64 = 20.0;

/// **Every number random and of either sign.** A mistake that the orderly numbers hide, such as an
/// operand read by columns, shows here. In a window longer than what is [`heard`] a query has some
/// of its key head's direction, and a key without weight points the other way.
fn random(a: &Attention, request: u64, keys: usize, asks: usize, seed: u64) -> AttentionNumbers {
    let sees = if let Mask::Sliding(window) = a.mask {
        keys.min(window)
    } else {
        keys
    };
    let (heard, first, group) = (
        heard(sees),
        keys - sees,
        (a.heads / a.kv_heads.max(1)).max(1),
    );
    let toward = if heard.contains(&false) {
        UNDER * (a.divisor as f64).sqrt() / a.dim as f64
    } else {
        0.0
    };
    let pointed = |mut x: Vec<f64>, by: f64, group: usize| {
        for (i, x) in x.iter_mut().enumerate().filter(|_| by != 0.0) {
            *x += by * direction(seed, (i / a.dim / group) as u64, (i % a.dim) as u64);
        }
        x
    };
    let of = |what: u64, at: u64, n: usize, size: f64| -> Vec<f64> {
        (0..n)
            .map(|i| size * number(&[seed, what, request, at, i as u64]))
            .collect()
    };
    let (query, member) = (a.heads * a.dim, a.kv_heads * a.dim);
    let q = EvenRows::made(asks, query, |row| {
        pointed(of(8, (asks - 1 - row) as u64, query, 4.0), toward, group)
    });
    let away = |j: usize| {
        if j >= first && !heard[j - first] {
            -1.0
        } else {
            0.0
        }
    };
    let k = EvenRows::made(keys, member, |j| {
        pointed(of(9, j as u64, member, 1.0), away(j), 1)
    });
    AttentionNumbers {
        q,
        k,
        v: EvenRows::made(keys, member, |j| of(10, j as u64, member, 1.0)),
    }
}

/// The draw that the rows have.
const SEED: u64 = 7;

/// What the orderly numbers show, whatever the window's length: in the last row of each request,
/// where the step has the row of another request and the window what the mistake moves. What a
/// longer window alone shows is not named.
const ORDERLY: &[&str] = &[
    "own-position-left-out",
    "next-rows-key-seen",
    "no-scale",
    "loudest-head-a-twentieth-larger",
    "quietest-head-a-twentieth-larger",
];
/// What the random ones show so.
const RANDOM: &[&str] = &[
    "scale-a-sixteenth-larger",
    "scale-a-sixteenth-larger-in-the-first-tiles",
    "scaled-by-the-heads-size",
    "no-scale",
    "middle-page-exchanged",
    "two-heads-exchanged",
];

/// What the row shows whose places lean to two keys each: every mistake of one place, since each
/// place is asked with its own key the last ([`crate::mistakes`]).
const LEANING: &[&str] = &[
    "own-position-left-out",
    "scale-a-sixteenth-larger",
    "scale-a-sixteenth-larger-in-the-first-tiles",
    "middle-page-exchanged",
    "two-heads-exchanged",
    "loudest-head-a-twentieth-larger",
    "quietest-head-a-twentieth-larger",
];

/// And what the row shows whose heads look at two keys each.
const LOOKED_AT: &[&str] = &[
    "own-position-left-out",
    "middle-page-exchanged",
    "two-heads-exchanged",
];

/// The same two of `coral/attention-rows`, whose names say what they are where a row has no place
/// of its own.
const SOME_ROWS: [&[&str]; 2] = [
    &[
        "one-key-left-out",
        "scale-a-sixteenth-larger",
        "scale-a-sixteenth-larger-in-the-first-tiles",
        "middle-page-exchanged",
        "two-heads-exchanged",
        "loudest-head-a-twentieth-larger",
        "quietest-head-a-twentieth-larger",
        "only-as-many-keys-as-rows",
    ],
    &[
        "one-key-left-out",
        "middle-page-exchanged",
        "two-heads-exchanged",
        "only-as-many-keys-as-rows",
    ],
];

/// **The rows of `coral/attention-rows`**: those of a step of all places, with the queries of the
/// first ones. Of 2,048 rows of 16 heads the second still looks at each of 4,096 keys.
///
/// # Errors
/// Words that are not the operator's, or more rows than key places: no kernel has them, and a row's
/// own key would come again.
pub fn of_some_rows(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (of, _) = RowsOp::read(words)?;
    if of.rows > of.places {
        return Err(format!("{NOT_ASKED}: rows are made for as many queries as key places at most, not for {words:?}"));
    }
    Ok(of_many_places(&of.whole(of.places), of.rows, SOME_ROWS))
}

/// **The rows of a step of many places in which each sees them all**, such as the patches of a
/// picture: an item is the whole step, so each row gives every query, key and value.
///
/// In the first a place's query leans to its own key and to that of the page half way round, by so
/// much that beside all the others the two have about a third of the weight each. So a key that is
/// lost, another scale and an exchanged page show, however many places there are. In the second
/// each head looks at two keys alone, its own place's and one that lies as far on for each place,
/// so each head looks at each key of the step: a key that a kernel reads elsewhere, or not at all,
/// is seen wherever it stands.
///
/// `rows`: how many queries there are, those of the first places; what the first row and the second
/// show is `shows`.
fn of_many_places(a: &Attention, rows: usize, shows: [&'static [&'static str]; 2]) -> Vec<Set> {
    let (n, dim, group) = (a.places, a.dim, (a.heads / a.kv_heads.max(1)).max(1));
    let (row, member, root) = (a.heads * dim, a.kv_heads * dim, (a.divisor as f64).sqrt());
    let made = |rows: usize, width: usize, one: &(dyn Fn(usize, usize) -> f64 + Sync)| {
        EvenRows::made(rows, width, |p| (0..width).map(|i| one(p, i)).collect()).part(0, rows)
    };
    // The place of a key's number that number `i` of a query is multiplied with.
    let of_key = |i: usize| i / dim / group * dim + i % dim;
    // Keys lie evenly in [-2, 2), whose squares are 4 / 3 in the mean: a key that a query leans to
    // by `by` scores `own * by`, and another one 0, with a variance of `2 * wide * by^2`.
    let (own, wide) = (
        4.0 / 3.0 * dim as f64 / root,
        16.0 / 9.0 * dim as f64 / a.divisor as f64,
    );
    let wanted = (n as f64).ln() - 0.8;
    let by = (own - (own * own - 4.0 * wide * wanted).max(0.0).sqrt()) / (2.0 * wide);
    let key = |p: usize, i: usize| 2.0 * number(&[SEED, 13, p as u64, i as u64]);
    // Heads that share a key head lean to places beside each other, so that no two of them are
    // alike.
    let far = |p: usize, i: usize| (p + n / 2 + 8 + i / dim % group) % n;
    let leaning =
        |p: usize, i: usize| by.max(0.0) * (key(p, of_key(i)) + key(far(p, i), of_key(i)));
    let value = |p: usize, i: usize| number(&[SEED, 14, p as u64, i as u64]);
    let first = vec![
        made(rows, row, &leaning),
        made(n, member, &key),
        made(n, member, &value),
    ];
    // Signs alone, so that no two keys are alike.
    let sign = |p: usize, i: usize| number(&[SEED, 15, p as u64, i as u64]).signum();
    let on = |h: usize| 1 + h * (n - 1) / a.heads;
    let looks = |p: usize, i: usize| {
        PEAK * root / dim as f64 * (sign(p, of_key(i)) + sign((p + on(i / dim)) % n, of_key(i)))
    };
    let sized = |p: usize, i: usize| {
        let x = number(&[SEED, 16, p as u64, i as u64]);
        x.signum() * (0.5 + x.abs())
    };
    let second = vec![
        made(rows, row, &looks),
        made(n, member, &sign),
        made(n, member, &sized),
    ];
    let one = |name, shows, ports| Set::of(vec![InputCase::one(name, shows, ports)]);
    vec![
        one("leaning", shows[0], first),
        one("each-key-looked-at", shows[1], second),
    ]
}

/// The rows of an attention: a set a kind of numbers, and in each a row a live item.
///
/// # Errors
/// Words that are not an attention's with one query place an item and without marks, or an item
/// that sees no key.
pub fn attention(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    // The two operators differ in the word that names another divisor.
    let id = if words.len() == 9 {
        "coral/attention-scaled"
    } else {
        "coral/attention"
    };
    let (Op::Attention(a), _) = Op::from_attributes(id, words)? else {
        return Err(format!("{id}: no attention"));
    };
    if a.places > 1 && !a.skip && a.mask == Mask::Full {
        return Ok(of_many_places(&a, a.places, [LEANING, LOOKED_AT]));
    }
    if a.places != 1 || a.skip {
        return Err(format!(
            "{NOT_ASKED}: {id}: rows are made for one query place an item and no marks, not for {words:?}"
        ));
    }
    let requests = requests(unit, 1, &[2])?;
    type Make = fn(&Attention, &Request, u64) -> AttentionNumbers;
    let set = |kind: &str, shows, make: Make| {
        let of = |r: &Request| {
            let x = make(&a, r, SEED);
            let windows = x.k.windows(r).into_iter().zip(x.v.windows(r)).enumerate();
            windows
                .map(|(i, (k, v))| vec![x.q.part(i, i + 1), k, v])
                .collect()
        };
        Set::of(cases(&requests, kind, shows, of))
    };
    let looks = named(&a, &requests)?;
    Ok(vec![
        set("orderly", ORDERLY, |a, r, seed| {
            followed(a, r.id, r.places, r.rows.len(), seed)
        }),
        set("random", RANDOM, |a, r, seed| {
            random(a, r.id, r.places, r.rows.len(), seed)
        }),
        set(&looks, &[], spread),
        set("large", &[], |a, r, seed| {
            largest(a, r.id, r.places, r.rows.len(), seed)
        }),
    ])
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
