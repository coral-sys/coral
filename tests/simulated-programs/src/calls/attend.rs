//! `attend_paged_read`: attention over the pages that a step's rows were stored in before.
//!
//! Operands: `q [R, H, D]`, the pool `[P, C, G, 2, D']` (page, position in the page, head, key or
//! value), and the i32 tables `pages [Q, M]`, `lens [Q]` and `starts [Q + 1]`. The rows of request
//! `r` are `starts[r] .. starts[r + 1]`, and row `t` stands at position
//! `lens[r] - starts[r + 1] + t`. Result: `[R, H, D]`. The pool is borrowed, and may be of `ui16`,
//! which are then the bits of `bf16`.
//!
//! `attend_paged` takes the keys and the values of the step's rows too, `[R, G, D]` each behind
//! `q`. It stores them at the rows' places first, and gives the pool back behind the rows.
use std::sync::Arc;

use coral_backend_compiled_driver::arrays::{ArrayType, Element};

use super::ChipValue;
use crate::numbers::{bits, real, round, ChipNumbers};

/// The sizes of a call.
struct Sizes {
    rows: usize,
    heads: usize,
    width: usize,
    pages: usize,
    page: usize,
    groups: usize,
    stored: usize,
    requests: usize,
    most: usize,
}

fn sizes(q: &ChipValue, pool: &ChipValue, pages: &ChipValue) -> Option<Sizes> {
    let n = |x: &ChipValue| x.of.dims.iter().map(|d| *d as usize).collect::<Vec<_>>();
    match (&n(q)[..], &n(pool)[..], &n(pages)[..]) {
        ([rows, heads, width], [all, page, groups, 2, stored], [requests, most])
            if stored >= width && *groups > 0 && heads.is_multiple_of(*groups) && *page > 0 =>
        {
            Some(Sizes {
                rows: *rows,
                heads: *heads,
                width: *width,
                pages: *all,
                page: *page,
                groups: *groups,
                stored: *stored,
                requests: *requests,
                most: *most,
            })
        }
        _ => None,
    }
}

/// Element `at` as a real number; the bits of a `bf16` where the array holds bits.
fn number(x: &ChipValue, at: usize) -> f64 {
    f64::from(match &x.numbers {
        ChipNumbers::Real(n) => n[at],
        ChipNumbers::Whole(n) => real(n[at] as u32, Element::Bf16),
    })
}

/// A live row: its request, its number in the step, and its position.
type Row = (usize, usize, usize);

/// The live rows of the step.
fn live(s: &Sizes, lens: &ChipValue, starts: &ChipValue) -> Result<Vec<Row>, String> {
    let mut out = vec![];
    let mut before = 0;
    for r in 0..s.requests {
        let (from, to, len) = (starts.whole(r), starts.whole(r + 1), lens.whole(r));
        if from != before || to < from || to > s.rows as i64 {
            return Err(format!("the rows of request {r} are {from} .. {to}"));
        }
        if from < to && len < to - from {
            return Err(format!(
                "request {r} has {} rows and {len} positions",
                to - from
            ));
        }
        before = to;
        out.extend((from..to).map(|t| (r, t as usize, (len - to + t) as usize)));
    }
    Ok(out)
}

/// The first element of the pool for a position of request `r`, whose page has to be one of its
/// own.
fn place(s: &Sizes, pages: &ChipValue, r: usize, position: usize) -> Result<usize, String> {
    let at = position / s.page;
    if at >= s.most {
        return Err(format!(
            "request {r} has position {position}, past its table"
        ));
    }
    match usize::try_from(pages.whole(r * s.most + at)) {
        Ok(p) if p < s.pages => Ok((p * s.page + position % s.page) * s.groups * 2 * s.stored),
        _ => Err(format!("request {r} has a page that the pool lacks")),
    }
}

/// What each live row draws from the positions up to its own.
fn attend(
    s: &Sizes,
    q: &ChipValue,
    pool: &ChipValue,
    pages: &ChipValue,
    rows: &[Row],
    to: &ArrayType,
) -> Result<ChipValue, String> {
    let n = s.rows * s.heads * s.width;
    let mut out = vec![0f32; n];
    // Of the rows past the live ones nothing is promised.
    let mut marks = vec![true; n];
    for &(r, t, own) in rows {
        let places: Result<Vec<usize>, String> = (0..=own).map(|p| place(s, pages, r, p)).collect();
        let places = places?;
        for h in 0..s.heads {
            let group = h * s.groups / s.heads;
            let asks = (t * s.heads + h) * s.width;
            let mut open = (asks..asks + s.width).any(|i| q.is_marked(i));
            let key = |at: usize| at + group * 2 * s.stored;
            let scores: Vec<f64> = places
                .iter()
                .map(|at| {
                    let products =
                        (0..s.width).map(|d| number(q, asks + d) * number(pool, key(*at) + d));
                    products.sum::<f64>() / (s.width as f64).sqrt()
                })
                .collect();
            let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|x| (x - most).exp()).collect();
            let all: f64 = weights.iter().sum();
            for at in &places {
                let own = key(*at)..key(*at) + s.width;
                open |= own
                    .into_iter()
                    .any(|i| pool.is_marked(i) || pool.is_marked(i + s.stored));
            }
            for d in 0..s.width {
                let drawn = places.iter().zip(&weights);
                let sum: f64 = drawn
                    .map(|(at, w)| w * number(pool, key(*at) + s.stored + d))
                    .sum();
                out[asks + d] = round(sum / all, to.element);
                marks[asks + d] = open;
            }
        }
    }
    Ok(ChipValue::new(to.clone(), ChipNumbers::Real(out)).marked(Some(marks)))
}

fn shapes() -> String {
    "its operands do not have the shapes of attention over pages".into()
}

/// Whether the tables of requests and the pool are what [`number`] and [`live`] read.
fn tables_fit(
    s: &Sizes,
    pool: &ChipValue,
    lens: &ChipValue,
    starts: &ChipValue,
    q: &ChipValue,
) -> bool {
    let is_pool = matches!(pool.of.element, Element::U16 | Element::Bf16 | Element::F32);
    is_pool
        && matches!(q.numbers, ChipNumbers::Real(_))
        && lens.of.dims == [s.requests as u64]
        && starts.of.dims == [s.requests as u64 + 1]
}

/// Attends over what the pool has.
pub fn attend_paged_read(
    x: &[Arc<ChipValue>],
    results: &[ArrayType],
) -> Result<Vec<ChipValue>, String> {
    let [q, pool, pages, lens, starts] = x else {
        return Err(shapes());
    };
    let s = sizes(q, pool, pages).ok_or_else(shapes)?;
    if !tables_fit(&s, pool, lens, starts, q) || results != [q.of.clone()] {
        return Err(shapes());
    }
    let rows = live(&s, lens, starts)?;
    Ok(vec![attend(&s, q, pool, pages, &rows, &results[0])?])
}

/// Stores each live row's key and value at the place of its position, and attends over what the
/// pool has then. Rows past the live ones and requests without a row store nothing, whatever their
/// lengths and pages say.
pub fn attend_paged(x: &[Arc<ChipValue>], results: &[ArrayType]) -> Result<Vec<ChipValue>, String> {
    let [q, keys, values, pool, pages, lens, starts] = x else {
        return Err(shapes());
    };
    let s = sizes(q, pool, pages).ok_or_else(shapes)?;
    let new = [s.rows as u64, s.groups as u64, s.width as u64];
    if !tables_fit(&s, pool, lens, starts, q)
        || keys.of.dims != new
        || values.of.dims != new
        || results != [q.of.clone(), pool.of.clone()]
    {
        return Err(shapes());
    }
    let rows = live(&s, lens, starts)?;
    let mut numbers = pool.numbers.clone();
    let mut marks: Vec<bool> = (0..numbers.len()).map(|i| pool.is_marked(i)).collect();
    for &(r, t, own) in &rows {
        let at = place(&s, pages, r, own)?;
        for (half, new) in [keys, values].into_iter().enumerate() {
            for i in 0..s.groups * s.width {
                let (group, d) = (i / s.width, i % s.width);
                let to = at + (2 * group + half) * s.stored + d;
                let from = t * s.groups * s.width + i;
                let x = number(new, from) as f32;
                match &mut numbers {
                    ChipNumbers::Real(n) => n[to] = x,
                    ChipNumbers::Whole(n) => n[to] = i64::from(bits(x, Element::Bf16)),
                }
                marks[to] = new.is_marked(from);
            }
        }
    }
    let mut kept = ChipValue::clone(pool);
    (kept.numbers, kept.marks) = (numbers, Some(marks));
    let kept = kept.settled();
    let out = attend(&s, q, &kept, pages, &rows, &results[0])?;
    Ok(vec![out, kept])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real(dims: &[u64], n: &[f32]) -> Arc<ChipValue> {
        let of = ArrayType {
            element: Element::F32,
            dims: dims.to_vec(),
        };
        Arc::new(ChipValue::new(of, ChipNumbers::Real(n.to_vec())))
    }

    fn table(dims: &[u64], n: &[i64]) -> Arc<ChipValue> {
        let of = ArrayType {
            element: Element::I32,
            dims: dims.to_vec(),
        };
        Arc::new(ChipValue::new(of, ChipNumbers::Whole(n.to_vec())))
    }

    /// Two requests, one head of width 1, pages of 2 positions, 4 pages. Request 0 has two rows at
    /// positions 0 and 1 on page 2; request 1 has one row at position 2, on its second page 3, and
    /// page 1 holds its first two. One row is padding.
    fn step(pages: [i64; 4]) -> Vec<Arc<ChipValue>> {
        // A key and its value at each position, page after page.
        let third = 3f32.ln();
        let pool = [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 8.0],
            [0.0, 4.0, third, 8.0],
            [5.0, 10.0, 0.0, 0.0],
        ];
        let pool = real(&[4, 2, 1, 2, 1], &pool.concat());
        vec![
            real(&[4, 1, 1], &[0.0, 1.0, 0.0, 9.0]),
            pool,
            table(&[2, 2], &pages),
            table(&[2], &[2, 3]),
            table(&[3], &[0, 2, 3]),
        ]
    }

    #[test]
    fn each_live_row_draws_from_its_own_request_up_to_itself() {
        let x = step([2, 0, 1, 3]);
        let to = [x[0].of.clone(), x[1].of.clone()];
        let made = attend_paged_read(&x, &to[..1]).expect("runs");
        let ChipNumbers::Real(out) = &made[0].numbers else {
            panic!("reals")
        };
        // Row 0: its own value. Row 1: weights 1 and 3 of 4 on 4 and 8. Row 2: keys count alike,
        // (6 + 8 + 10) / 3.
        for (got, want) in out.iter().zip([4.0, 7.0, 8.0]) {
            assert!((got - want).abs() < 1e-5, "{out:?}");
        }
        assert_eq!(made[0].marks, Some(vec![false, false, false, true]));
        assert!(attend_paged_read(&x, &to).is_err(), "it gives no pool");
    }

    /// **Page 0 is a page like any other**: with the pool's pages 0 and 2 exchanged, and their
    /// numbers in the table too, each row draws the same.
    #[test]
    fn a_request_may_have_page_0() {
        let run = |x: &[Arc<ChipValue>]| attend_paged_read(x, &[x[0].of.clone()]).expect("runs");
        let x = step([2, 0, 1, 3]);
        let mut moved = step([0, 0, 1, 3]);
        let ChipNumbers::Real(pool) = &x[1].numbers else {
            panic!("reals")
        };
        let pages: Vec<&[f32]> = pool.chunks(4).collect();
        let pages = [pages[2], pages[1], pages[0], pages[3]].concat();
        moved[1] = real(&[4, 2, 1, 2, 1], &pages);
        assert_eq!(run(&moved), run(&x));
        // Without the numbers it is another page.
        assert_ne!(run(&step([0, 0, 1, 3])), run(&x));
    }

    /// The step of [`step`] with a third request that has no row, a length, and a live request's
    /// page in its list; the pool lacks what the step stores.
    fn storing(idle: [i64; 2]) -> (Vec<Arc<ChipValue>>, Vec<f32>) {
        let x = step([2, 0, 1, 3]);
        let ChipNumbers::Real(after) = &x[1].numbers else {
            panic!("reals")
        };
        // The places of the three rows: page 2, positions 0 and 1, and page 3, position 0.
        let (places, mut before) = ([4, 5, 6], after.clone());
        let (mut keys, mut values) = (vec![], vec![]);
        for at in places {
            keys.push(after[2 * at]);
            values.push(after[2 * at + 1]);
            (before[2 * at], before[2 * at + 1]) = (f32::NAN, f32::NAN);
        }
        // The row past the live ones has numbers too.
        keys.push(77.0);
        values.push(78.0);
        let new = [4, 1, 1];
        let given = vec![
            x[0].clone(),
            real(&new, &keys),
            real(&new, &values),
            real(&[4, 2, 1, 2, 1], &before),
            table(&[3, 2], &[2, 0, 1, 3, idle[0], idle[1]]),
            table(&[3], &[2, 3, 2]),
            table(&[4], &[0, 2, 3, 3]),
        ];
        (given, after.clone())
    }

    #[test]
    fn a_step_that_stores_too_gives_the_pool_and_the_rows_over_it() {
        for idle in [[0, 0], [2, 3]] {
            let (x, after) = storing(idle);
            let to = [x[0].of.clone(), x[3].of.clone()];
            let made = attend_paged(&x, &to).expect("runs");
            assert_eq!(made[1].numbers, ChipNumbers::Real(after), "{idle:?}");
            let old = step([2, 0, 1, 3]);
            let read = attend_paged_read(&old, &to[..1]).expect("runs");
            assert_eq!(made[0], read[0], "{idle:?}");
        }
        // One place further, by a length that is one more, it is another pool.
        let (mut x, after) = storing([0, 0]);
        x[5] = table(&[3], &[2, 4, 2]);
        let to = [x[0].of.clone(), x[3].of.clone()];
        let made = attend_paged(&x, &to).expect("runs");
        assert_ne!(made[1].numbers, ChipNumbers::Real(after));
        assert!(attend_paged(&x, &to[..1]).is_err(), "it gives the pool too");
    }

    #[test]
    fn a_page_that_the_pool_lacks_is_refused() {
        let x = step([2, 0, 1, 7]);
        let said = attend_paged_read(&x, &[x[0].of.clone()]).expect_err("a refusal");
        assert!(said.contains("the pool lacks"), "{said}");
    }
}
