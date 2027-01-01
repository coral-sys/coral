//! Attention over the pages of a request, by the contract's view of them.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE, REQUESTS};
use super::rows::ONCE;
use super::stores::split;
use super::{bf16_bits, case, numbers, row};
use crate::ir::Element::{Bf16, I32, U16};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// Pages, positions a page, key heads, numbers a head, query heads, pages of a request's row.
pub(super) const P: usize = 4;
pub(super) const C: usize = 4;
pub(super) const G: usize = 2;
pub(super) const D: usize = 3;
pub(super) const H: usize = 4;
pub(super) const M: usize = 2;

/// The port of half `half` of a pool of `heads` heads of `numbers` numbers: the positions of row
/// `t`'s request up to its own.
pub(super) fn port(
    pool: BufferIxWire,
    tables: [BufferIxWire; 3],
    [heads, numbers]: [usize; 2],
    half: i64,
    by_head: bool,
) -> PortWire {
    let [table, lens, starts] = tables;
    let (c, g, d, m) = (C as i64, heads as i64, numbers as i64, M as i64);
    let own = |of, more| word(of, WordKindWire::I32, more, &[(1, dim(3))]);
    let begun = vec![
        sum(0, &[(1, dim(0))], &[(-1, own(starts, 0))]),
        sum(-1, &[(-1, dim(0))], &[(1, own(starts, 1))]),
    ];
    let last = [(-1, own(starts, 1)), (1, own(lens, 0))];
    let mut guards = begun.clone();
    guards.push(sum(0, &[(1, dim(0)), (-1, dim(1))], &last));
    guards.extend(split(1, c, 4, 5));
    let bounds = [0, c * m, g * d, 0, m, c];
    let mut bounds = bounds.map(|n| linear(n, &[])).to_vec();
    bounds[0] = linear(0, &[(1, LIVE)]);
    bounds[3] = linear(0, &[(1, REQUESTS)]);
    let position = 4 * g * d;
    let mut place = vec![(position, dim(5))];
    if by_head {
        bounds.extend([linear(g, &[]), linear(d, &[])]);
        guards.extend(split(2, d, 6, 7));
        place.extend([(2 * d, dim(6)), (2, dim(7))]);
    } else {
        place.push((2, dim(2)));
    }
    let page = word(table, WordKindWire::I32, 0, &[(m, dim(3)), (1, dim(4))]);
    let offset = sum(half * 2 * g * d, &place, &[(position * c, page)]);
    PortWire {
        view: Hand::view(pool, Bf16, bounds, guards, offset),
        members: sum(1, &[(1, dim(0))], &last),
        zero: vec![],
        mirror: None,
        pin: Some(PinWire {
            guards: begun,
            count: linear(0, &[(1, REQUESTS)]),
        }),
    }
}

/// The attention of a step of 4 rows and up to 2 requests.
pub(super) fn attend(by_head: bool) -> Hand {
    let mut h = Hand::new(4, 0);
    let size = |n: usize| n as u64;
    let q = h.array(Bf16, &[4, size(H * D)]);
    let pool = h.array(U16, &[size(P), size(C), 2, size(G), size(D)]);
    let tables = [
        h.array(I32, &[3, size(M)]),
        h.array(I32, &[2]),
        h.array(I32, &[3]),
    ];
    let out = h.array(Bf16, &[4, size(H * D)]);
    let query = h.row(q, Bf16, (H * D) as i64);
    for half in 0..2 {
        (h.contract.inputs).push(port(pool, tables, [G, D], half, by_head));
    }
    let words = [1, size(H), size(G), size(D), 0, 0, 0, 0];
    let args = [query, OperandWire::Input(1), OperandWire::Input(2)];
    let made = h.node("coral/attention", &words, &args, (H * D) as i64);
    h.store(out, Bf16, (H * D) as i64, made);
    h
}

/// What row `t` of request `r` gets, by the meaning: for each query head the values of its key
/// head, weighed by the softmax of the scores over the root of `D`.
pub(super) fn attended(q: &[f64], pool: &[f64], pages: &[usize], last: usize) -> Vec<f64> {
    let mut out = vec![];
    for (h, q) in q.chunks(D).enumerate() {
        let at = |j: usize, half: usize| {
            let position = pages[j / C] * C + j % C;
            let from = position * 2 * G * D + half * G * D + h * G / H * D;
            &pool[from..from + D]
        };
        let score = |j| at(j, 0).iter().zip(q).map(|(k, q)| k * q).sum::<f64>() / (D as f64).sqrt();
        let scores: Vec<f64> = (0..=last).map(score).collect();
        let most = scores.iter().copied().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
        let all: f64 = weights.iter().sum();
        for d in 0..D {
            let sum: f64 = (weights.iter().enumerate())
                .map(|(j, w)| w * at(j, 1)[d])
                .sum();
            out.push(sum / all);
        }
    }
    out
}

/// The arguments of [`attend`] and what comes out.
pub(super) fn attended_step() -> (Vec<Vec<f64>>, Vec<f64>) {
    let small = |x: Vec<f64>| x.iter().map(|v| v / 8.0).collect::<Vec<f64>>();
    let q = small(numbers(4 * H * D, 16));
    let pool = small(numbers(P * C * 2 * G * D, 17));
    // Request 0 has rows 0 to 2 and 6 positions, request 1 row 3 and 3 positions. The third row of
    // the table is no request of the step.
    let (table, lens, starts) = ([3, 1, 2, 0, 0, 0], [6, 3], [0, 3, 4]);
    let words = |x: &[usize]| x.iter().map(|v| *v as f64).collect::<Vec<f64>>();
    let inputs = [
        q.clone(),
        bf16_bits(&pool),
        words(&table),
        words(&lens),
        words(&starts),
    ];
    let out = attended_rows(&inputs);
    (inputs.to_vec(), out)
}

/// What the four rows of that step get, from the numbers of its arrays in the order of
/// [`attend`]'s.
pub(super) fn attended_rows(given: &[Vec<f64>]) -> Vec<f64> {
    let [q, pool, table, ..] = given else {
        panic!("the arrays of a step");
    };
    let number = |bits: &f64| f64::from(f32::from_bits((*bits as u32) << 16));
    let pool: Vec<f64> = pool.iter().map(number).collect();
    let table: Vec<usize> = table.iter().map(|p| *p as usize).collect();
    let rows = [(0, 3), (0, 4), (0, 5), (1, 2)];
    let of = |(t, (r, last)): (usize, (usize, usize))| {
        attended(row(q, H * D, t), &pool, &table[r * M..(r + 1) * M], last)
    };
    rows.into_iter().enumerate().flat_map(of).collect()
}

#[test]
fn a_row_attends_to_its_requests_positions_up_to_its_own() {
    let modules = [false, true].map(|by_head| attend(by_head).module().expect("an attention"));
    assert_eq!(
        modules[0].text(),
        modules[1].text(),
        "one program, written in two ways"
    );
    let (inputs, out) = attended_step();
    // Its inputs are numbers that bf16 has, and all is computed in f32 but the last rounding.
    case("unit-attend", &modules[0], &inputs, &[out], ONCE);
}

#[test]
fn another_view_of_the_pool_is_refused() {
    let refused = |change: fn(&mut PortWire)| {
        let mut h = attend(false);
        change(&mut h.contract.inputs[1]);
        match h.module() {
            Err(EmitError::View { buffer: 1, why, .. }) => {
                assert!(why.contains("no view"), "{why}")
            }
            other => panic!("{other:?}"),
        }
    };
    // It would see its own request's later rows, or another member count, or the page of another
    // request.
    refused(|p| drop(p.view.guards.remove(2)));
    refused(|p| p.members.linear.constant = 2);
    refused(|p| p.view.cells[0].offset.words[0].1.index.terms[0].0 = 1);
    refused(|p| p.pin.as_mut().expect("a pin").guards.truncate(1));
    refused(|p| p.view.guards.push(plain(-3, &[(1, dim(1))])));
    // Keys and values may not change places.
    let mut h = attend(false);
    h.contract.inputs.swap(1, 2);
    assert!(
        matches!(h.module(), Err(EmitError::Unit { why, .. }) if why.contains("an attention over"))
    );
    // Nor may something else read the pool.
    let mut h = attend(false);
    h.contract.outputs[0].source = OperandWire::Input(1);
    h.arrays.arrays[5].array.element = U16;
    assert!(
        matches!(h.module(), Err(EmitError::Unit { why, .. }) if why.contains("a view of a pool"))
    );
}
