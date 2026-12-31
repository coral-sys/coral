//! **Latent attention's inputs** (`coral/mla-attend-latent`): a query in two parts, the weight that
//! makes keys and values of a latent, and a latent and a key with position a cached place.
//!
//! The rule allows a share of the sizes of a result's terms down to the latent's own numbers. With
//! random numbers a value is a sum of hundreds of terms that cancel, so a small mistake is lost. So
//! a value reads four numbers of its latent here. Half of a latent's numbers have one sign at every
//! place: where the weight gives those that a value reads one sign too, the result is as large as
//! its terms, and a head's size shows. The other half change their sign from place to place, all
//! together: there the result is what the places' weights leave of values that pull against each
//! other, and a wrong scale shows. The part of the query without position adds little to a score,
//! so that the rounding of the product with the weight stays small; the part with position spreads
//! the scores.
//!
//! The orderly numbers alone hide the weight read by columns, random ones what moves a little
//! weight. So there are two sets, each with a weight of its own.
//!
//! In those the newest place has some 80 times the weight of another one, and a place more, or a
//! page, moves a result by less than the rule allows. So a third set has heads that look at two
//! places each (`spread`): in each row one at the newest place and at the one behind it, one at the
//! oldest, and the others at a page of their own.

use super::looks::{heard, named as looks_named, Looks, PEAK};
use super::windows::{asking, number, requests, cases, EvenRows, Request};
use super::{PortNumbers, Set, Unit, LARGE};
use crate::oracle::attention::{Attention, Mask};
use crate::oracle::mla::LatentAttention;
use crate::oracle::Op;
use crate::unit::NOT_ASKED;

/// What the part without position adds to the score of the strongest place.
const WITHOUT_POSITION: f64 = 1.4;
/// How far the part with position moves the scores of a head's places, one standard deviation.
const WITH_POSITION: f64 = 1.2;
/// How much more the newest place scores by it, at the most. Among few places it is less, the
/// logarithm of their number, so that the others keep weight and a wrong scale has some to move.
const NEWEST: f64 = 4.4;
/// Each number of the key with position of a place that has no weight ([`heard`]): the newest one's
/// are about 3/4, so such a place scores four times as far under the others as that one lies over
/// them, 17 in a long window.
const HUSHED: f64 = -3.0;
/// The numbers of a latent that a value row of the weight reads; the others are times 0.
const READ: usize = 4;
/// The size of the weight's numbers.
const WEIGHT: f64 = 1.0 / 16.0;

/// **One request's operands**, but for the weight, which every row reads.
#[derive(Clone, Debug, PartialEq)]
struct LatentNumbers {
    /// The query's part without position, `heads x nope`, a live row; the last is the one of the
    /// newest place.
    without: EvenRows,
    /// Its part with position, `heads x rope`.
    with: EvenRows,
    /// A latent a cached place, in order.
    latents: EvenRows,
    /// The key with position of each.
    keys: EvenRows,
}

/// `x` in `[-1, 1)`, moved into `[1/2, 1)`.
fn upper(x: f64) -> f64 {
    0.75 + 0.25 * x
}

/// **The numbers of request `request`** over `places` cached places, the last `asks` of which are
/// live rows. They are made for the last one. `seed` gives another draw.
fn followed(
    a: &LatentAttention,
    request: u64,
    places: usize,
    asks: usize,
    seed: u64,
) -> LatentNumbers {
    let gain = a.gain_num as f64 / a.gain_den as f64;
    let scale = gain * gain / ((a.nope + a.rope) as f64).sqrt();
    // The mean of `upper` is 3/4, of a key row's numbers that times the weight's size, of the
    // strongest latent's 3/4.
    let faint =
        WITHOUT_POSITION / (scale * (a.nope * a.latent) as f64 * 0.75 * 0.75 * WEIGHT * 0.75);
    let turning = WITH_POSITION * 3.0 / (scale * (a.rope as f64).sqrt());
    let shift = (places.max(1) as f64).ln().min(NEWEST) / (scale * a.rope as f64 * 0.75 * turning);
    let query = |part: u64, width: usize, f: &(dyn Fn(u64, f64) -> f64 + Sync)| -> EvenRows {
        let one = |row: usize| {
            let asking = asking(request, asks - 1 - row);
            (0..a.heads * width)
                .map(|i| f((i / width) as u64, number(&[seed, part, asking, i as u64])))
                .collect()
        };
        EvenRows::made(asks, a.heads * width, one)
    };
    let (last, heard) = (places.saturating_sub(1), heard(places));
    let latent = |j: usize| -> Vec<f64> {
        let strong = if j == last {
            1.0
        } else {
            0.55 + 0.45 * number(&[seed, 4, request, j as u64])
        };
        // Counted from the newest one, which so has its strength whatever the number of places.
        let turns = |l: usize| {
            if turning_half(a, l) && (last - j) % 2 == 1 {
                -1.0
            } else {
                1.0
            }
        };
        (0..a.latent)
            .map(|l| turns(l) * strong * upper(number(&[seed, 5, request, j as u64, l as u64])))
            .collect()
    };
    let key = |j: usize| -> Vec<f64> {
        let of = |e: usize| number(&[seed, 6, request, j as u64, e as u64]);
        let own = |e: usize| match (j == last, heard[j]) {
            (true, _) => upper(of(e)),
            (_, true) => of(e),
            _ => HUSHED,
        };
        (0..a.rope).map(own).collect()
    };
    // A head's numbers add up to `shift` each on the mean, and to nothing of their own: else a
    // head's draw alone would move the newest place, and those without weight, by a few.
    let with = |row: usize| {
        let mut x: Vec<f64> = (0..a.heads * a.rope)
            .map(|i| number(&[seed, 3, asking(request, asks - 1 - row), i as u64]))
            .collect();
        for head in x.chunks_mut(a.rope) {
            let mean = head.iter().sum::<f64>() / a.rope as f64;
            head.iter_mut()
                .for_each(|x| *x = turning * (*x - mean + shift));
        }
        x
    };
    LatentNumbers {
        without: query(1, a.nope, &|h, x| {
            faint * upper(number(&[seed, 2, request, h])) * (1.0 + 0.5 * x)
        }),
        with: EvenRows::made(asks, a.heads * a.rope, with),
        latents: EvenRows::made(places, a.latent, latent),
        keys: EvenRows::made(places, a.rope, key),
    }
}

/// Whether number `l` of a latent changes its sign from place to place: the later half of each of
/// the [`READ`] parts, from each of which a value reads one.
fn turning_half(a: &LatentAttention, l: usize) -> bool {
    let apart = (a.latent / READ).max(1);
    l % apart >= apart / 2
}

/// The weight of [`followed`], a row of `latent` numbers for each of a head's `nope` keys and
/// `value` values: a head's key rows have one sign and a size of the head's own, a value row has
/// [`READ`] numbers of either sign, evenly spaced from a place of its own on.
fn weight(a: &LatentAttention, seed: u64) -> Vec<f64> {
    let (rows, apart) = (a.nope + a.value, (a.latent / READ).max(1));
    let one = |i: usize| {
        let (row, l) = (i / a.latent, i % a.latent);
        let (head, x) = ((row / rows) as u64, number(&[seed, 7, i as u64]));
        if row % rows < a.nope {
            return upper(number(&[seed, 8, head])) * (1.0 + 0.5 * x) * WEIGHT;
        }
        let first = ((number(&[seed, 9, row as u64]) + 1.0) / 2.0 * apart as f64) as usize % apart;
        if l % apart == first {
            x.signum() * (0.5 + 0.5 * x.abs()) * WEIGHT
        } else {
            0.0
        }
    };
    (0..a.heads * rows * a.latent).map(one).collect()
}

/// The weight of [`random`].
fn random_weight(a: &LatentAttention, seed: u64) -> Vec<f64> {
    (0..a.heads * (a.nope + a.value) * a.latent)
        .map(|i| WEIGHT * number(&[seed, 12, i as u64]))
        .collect()
}

/// The score that every place has beside its own in the largest numbers: more than a prompt gives
/// the served model (7,068), and with the rest below what the kernels that we have are taken to be
/// right for (7,256, `docs/guarantee/05k-target-h100-deepseek-v2.md`).
const LARGE_SCORE: f64 = 7_160.0;
/// The number by which each key gives it, one of 16 bits.
const OWN_KEY: f64 = 64.0;

/// **The orderly numbers at the largest sizes**: the latents [`LARGE`] times as large and the part
/// of the query that reads them as much smaller, and every score by [`LARGE_SCORE`] larger, from
/// the last number with position. The weights are what they were, and a result is a sum of few
/// latents: nothing passes 32 bits, and what shows in the orderly numbers shows here.
fn largest(
    a: &LatentAttention,
    request: u64,
    places: usize,
    asks: usize,
    seed: u64,
) -> LatentNumbers {
    let LatentNumbers {
        without,
        with,
        latents,
        keys,
    } = followed(a, request, places, asks, seed);
    let gain = a.gain_num as f64 / a.gain_den as f64;
    let scale = gain * gain / ((a.nope + a.rope) as f64).sqrt();
    let last = |x: &mut [f64], to: f64| {
        x.iter_mut()
            .skip(a.rope - 1)
            .step_by(a.rope)
            .for_each(|x| *x = to)
    };
    LatentNumbers {
        without: without.each(|x| x.iter_mut().for_each(|x| *x /= LARGE)),
        with: with.each(|x| last(x, LARGE_SCORE / (scale * OWN_KEY))),
        latents: latents.each(|x| x.iter_mut().for_each(|x| *x *= LARGE)),
        keys: keys.each(|x| last(x, OWN_KEY)),
    }
}

/// How far under the others a place without weight scores in the random numbers.
const UNDER: f64 = 20.0;

/// **Every number random and of either sign.** The weight read by columns shows here: in
/// [`followed`] its columns are as alike as its rows. In a window longer than what is [`heard`] a
/// query's part with position has some of one direction, and the key of a place without weight
/// points the other way.
fn random(
    a: &LatentAttention,
    request: u64,
    places: usize,
    asks: usize,
    seed: u64,
) -> LatentNumbers {
    let of = |at: &[u64], n: usize, size: f64| -> Vec<f64> {
        (0..n)
            .map(|i| size * number(&[&[seed], at, &[i as u64]].concat()))
            .collect()
    };
    let rows =
        |what: u64, n: usize| EvenRows::made(places, n, |j| of(&[what, request, j as u64], n, 1.0));
    let query = |what: u64, n: usize| {
        EvenRows::made(asks, n, |r| {
            of(&[what, asking(request, asks - 1 - r)], n, 4.0)
        })
    };
    let heard = heard(places);
    let gain = a.gain_num as f64 / a.gain_den as f64;
    let scale = gain * gain / ((a.nope + a.rope) as f64).sqrt();
    let toward = if heard.contains(&false) {
        UNDER / (scale * a.rope as f64)
    } else {
        0.0
    };
    let pointed = |mut x: Vec<f64>, by: f64| {
        for (i, x) in x.iter_mut().enumerate().filter(|_| by != 0.0) {
            *x += by * number(&[seed, 15, (i % a.rope) as u64]).signum();
        }
        x
    };
    let with = |r: usize| {
        pointed(
            of(&[11, asking(request, asks - 1 - r)], a.heads * a.rope, 4.0),
            toward,
        )
    };
    let key = |j: usize| {
        pointed(
            of(&[14, request, j as u64], a.rope, 1.0),
            if heard[j] { 0.0 } else { -1.0 },
        )
    };
    LatentNumbers {
        without: query(10, a.heads * a.nope),
        with: EvenRows::made(asks, a.heads * a.rope, with),
        latents: rows(13, a.latent),
        keys: EvenRows::made(places, a.rope, key),
    }
}

/// As many heads over the same places as `a` has, for [`Looks`], which asks nothing else.
fn heads_of(a: &LatentAttention) -> Attention {
    Attention {
        places: 1,
        heads: a.heads,
        kv_heads: a.heads,
        dim: a.rope,
        mask: Mask::Causal,
        skip: false,
        divisor: 1,
    }
}

/// How many numbers of a latent, its first ones, are signs that a key is made of in [`spread`]; its
/// values are made of the others.
fn signs(a: &LatentAttention) -> usize {
    a.nope.min(a.latent / 2).max(1)
}

/// Which sign of a latent number `i` of head `h`'s key without position is: each head has them in
/// another order.
fn sign_of(a: &LatentAttention, h: usize, i: usize) -> usize {
    (i + 8 * h) % signs(a)
}

/// **The weight of [`spread`]**: a key row takes one sign of the latent as it is, or nothing where
/// there are none left, and a value row one other number, of its own.
fn looking_weight(a: &LatentAttention, seed: u64) -> Vec<f64> {
    let (rows, signs) = (a.nope + a.value, signs(a));
    let one = |n: usize| {
        let (row, l) = (n / a.latent, n % a.latent);
        let (h, i) = (row / rows, row % rows);
        if i < a.nope {
            return f64::from(u8::from(i < signs && l == sign_of(a, h, i)));
        }
        let x = number(&[seed, 21, row as u64]);
        let own = signs + ((x + 1.0) / 2.0 * (a.latent - signs) as f64) as usize;
        if l == own.min(a.latent - 1) {
            x.signum()
        } else {
            0.0
        }
    };
    (0..a.heads * rows * a.latent).map(one).collect()
}

/// **Each head looks at two places** ([`Looks`]). A key is a sign at each element, those with
/// position and the first numbers of a latent, so that no two places are alike, and a query is the
/// sum of the two keys that it looks at. Where the two differ the sum is 0, so what a kernel rounds
/// on the way is the same for both, and each has half of the weight. The other numbers of a latent
/// have signs and sizes of their own, so another place gives another result.
fn spread(a: &LatentAttention, request: &Request, seed: u64) -> LatentNumbers {
    let (heads, signs) = (heads_of(a), signs(a));
    let sign = |what: u64, j: usize, i: usize| {
        number(&[seed, what, request.id, j as u64, i as u64]).signum()
    };
    let gain = a.gain_num as f64 / a.gain_den as f64;
    let scale = gain * gain / ((a.nope + a.rope) as f64).sqrt();
    let size = PEAK / (scale * (signs + a.rope) as f64);
    let looks = Looks::of(&heads, request);
    let query = |width: usize, key: &(dyn Fn(usize, usize, usize) -> f64 + Sync)| {
        EvenRows::made(request.rows.len(), a.heads * width, |row| {
            let head = |h: usize| {
                let at = looks.places(&heads, request, row, h);
                (0..width).map(move |i| size * at.iter().map(|j| key(*j, h, i)).sum::<f64>())
            };
            (0..a.heads).flat_map(head).collect()
        })
    };
    LatentNumbers {
        without: query(a.nope, &|j, h, i| {
            if i < signs {
                sign(22, j, sign_of(a, h, i))
            } else {
                0.0
            }
        }),
        with: query(a.rope, &|j, _, i| sign(23, j, i)),
        latents: EvenRows::made(request.places, a.latent, |j| {
            let one = |l: usize| {
                let x = number(&[seed, 22, request.id, j as u64, l as u64]);
                if l < signs {
                    x.signum()
                } else {
                    x.signum() * (0.5 + x.abs())
                }
            };
            (0..a.latent).map(one).collect()
        }),
        keys: EvenRows::made(request.places, a.rope, |j| {
            (0..a.rope).map(|i| sign(23, j, i)).collect()
        }),
    }
}

/// What [`spread`] shows in a long text: in a row before its last one, and in every row.
const LOOKED_AT: &[&str] = &[
    "own-position-left-out-before-the-last-row-of-a-long-text",
    "next-place-seen-before-the-last-row-of-a-long-text",
    "oldest-place-left-out-of-a-long-window",
    "middle-page-exchanged-in-a-long-window",
];

/// The draw that the rows have.
const SEED: u64 = 7;

/// What the orderly numbers show, whatever the window's length: in the last row of each request,
/// where the step has the row of another request and the window what the mistake moves. What a
/// longer window alone shows is not named.
const ORDERLY: &[&str] = &[
    "scaled-by-the-part-without-position",
    "gain-left-out",
    "latents-turned",
    "two-heads-exchanged",
    "next-rows-key-seen",
    "own-position-left-out",
    "loudest-head-a-twentieth-larger",
    "quietest-head-a-twentieth-larger",
];
/// What the random ones show so. Turned latents and exchanged heads lie outside of the rule there
/// too, over 2,000 places by less than the margin: the orderly numbers show those.
const RANDOM: &[&str] = &["key-weight-by-columns"];

/// The rows of a latent attention: a set a kind of numbers, each with the weight that is written
/// for it, and in each a row a live item.
///
/// # Errors
/// Words that are not a latent attention's with one query place an item, or an item that sees no
/// place.
pub fn attention(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let (Op::AttendLatent(a), _) = Op::from_attributes("coral/mla-attend-latent", words)? else {
        return Err("no latent attention".into());
    };
    if a.places != 1 {
        return Err(format!(
            "{NOT_ASKED}: rows are made for one query place an item, not for {words:?}"
        ));
    }
    let requests = requests(unit, 3, &[4])?;
    type Make = fn(&LatentAttention, &Request, u64) -> LatentNumbers;
    let set = |kind: &str, shows, weight: Vec<f64>, make: Make| {
        let of = |r: &Request| {
            let x = make(&a, r, SEED);
            let windows = x
                .latents
                .windows(r)
                .into_iter()
                .zip(x.keys.windows(r))
                .enumerate();
            let row = |(i, (latents, keys))| {
                let [without, with] = [&x.without, &x.with].map(|q| q.part(i, i + 1));
                vec![without, with, PortNumbers::Held, latents, keys]
            };
            windows.map(row).collect()
        };
        Set {
            put: vec![(2, PortNumbers::Of(weight))],
            cases: cases(&requests, kind, shows, of),
            ..Set::default()
        }
    };
    // No row of the orderly, the random and the large numbers looks at a page of its own, so their
    // names say how much of the longest window counts at all.
    let places = requests
        .iter()
        .map(|r| r.places)
        .max()
        .ok_or("no request")?;
    let loud = heard(places).iter().filter(|heard| **heard).count();
    let named =
        |kind: &str| format!("{kind}, {loud} of {places} places have weight in the longest window");
    Ok(vec![
        set(
            &named("orderly"),
            ORDERLY,
            weight(&a, SEED),
            |a, r, seed| followed(a, r.id, r.places, r.rows.len(), seed),
        ),
        set(
            &named("random"),
            RANDOM,
            random_weight(&a, SEED),
            |a, r, seed| random(a, r.id, r.places, r.rows.len(), seed),
        ),
        set(
            &looks_named(&heads_of(&a), &requests)?,
            LOOKED_AT,
            looking_weight(&a, SEED),
            spread,
        ),
        set(&named("large"), &[], weight(&a, SEED), |a, r, seed| {
            largest(a, r.id, r.places, r.rows.len(), seed)
        }),
    ])
}

#[cfg(test)]
#[path = "latent_tests.rs"]
mod tests;
