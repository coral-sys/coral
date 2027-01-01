//! The store of keys and values into a pool, and the views of a pool.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE, PAGES};
use super::{any_bits, case};
use crate::calls::{plain_on, Generation};
use crate::cases::shown;
use crate::ir::Element::{Bf16, I64, U16};
use crate::ir::Module;
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramResultWire;

/// Pages, positions a page, heads, numbers a head.
const POOL: [i64; 4] = [4, 4, 2, 3];

/// How a contract writes the place of a number in its position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Order {
    /// All heads' keys, then all heads' values; an element by its number in the row.
    Runs,
    /// The same; an element by its head and its number there.
    ByHead,
    /// Head by head its key and its value.
    HeadByHead,
}

/// `x = by * high + low`.
pub(super) fn split(x: u64, by: i64, high: u64, low: u64) -> [AffineWire; 2] {
    let one = |s: i64| plain(0, &[(s, dim(x)), (-s * by, dim(high)), (-s, dim(low))]);
    [one(1), one(-1)]
}

/// Half `half` of a pool of so many key heads of so many numbers at the slot of each item.
fn at_slots(
    pool: BufferIxWire,
    slots: BufferIxWire,
    half: i64,
    order: Order,
    [heads, numbers]: [i64; 2],
) -> ViewWire {
    let positions = POOL[1];
    let own = word(slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    let row = heads * numbers;
    let mut bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(1, &[]),
        linear(row, &[]),
        linear(0, &[(1, PAGES)]),
        linear(positions, &[]),
    ];
    let mut guards = vec![
        sum(0, &[], &[(1, own.clone())]),
        sum(0, &[(positions, dim(3)), (1, dim(4))], &[(-1, own.clone())]),
        sum(0, &[(-positions, dim(3)), (-1, dim(4))], &[(1, own)]),
    ];
    let mut place = vec![(4 * row * positions, dim(3)), (4 * row, dim(4))];
    if order == Order::Runs {
        place.push((2, dim(2)));
    } else {
        bounds.extend([linear(heads, &[]), linear(numbers, &[])]);
        guards.extend(split(2, numbers, 5, 6));
        let of_head = if order == Order::ByHead { 1 } else { 2 };
        place.extend([(2 * of_head * numbers, dim(5)), (2, dim(6))]);
    }
    let first = 2
        * half
        * if order == Order::HeadByHead {
            numbers
        } else {
            row
        };
    let mut view = Hand::view(pool, Bf16, bounds, guards, plain(first, &place));
    view.write_units.clone_from(&view.cells);
    view
}

/// The two outputs of a store: `sources` are each item's key row and value row. With them the
/// launch's writes, and what it may rely on: the rows past the live ones store nothing, no two live
/// rows have one slot, and each slot is a place of the pool.
pub(super) fn store_pairs(
    h: &mut Hand,
    pool: BufferIxWire,
    slots: BufferIxWire,
    sources: [OperandWire; 2],
    order: Order,
) {
    store_pairs_of(h, pool, slots, sources, order, [POOL[2], POOL[3]]);
    let own = sum(
        0,
        &[],
        &[(1, word(slots, WordKindWire::I64, 0, &[(1, dim(0))]))],
    );
    h.event().int_pre.push(AssertWire::Distinct {
        rank: 1,
        bounds: vec![linear(0, &[(1, LIVE)])],
        guards: vec![own.clone()],
        value: own.clone(),
    });
    let slot = word(slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    h.event().int_pre.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(0, &[(1, LIVE)])],
        guards: vec![own],
        conclusion: sum(-1, &[(POOL[1], PAGES)], &[(-1, slot)]),
    });
}

/// The same into a pool of so many key heads of so many numbers, whose launch says no more than
/// that the rows past the live ones store nothing.
pub(super) fn store_pairs_of(
    h: &mut Hand,
    pool: BufferIxWire,
    slots: BufferIxWire,
    sources: [OperandWire; 2],
    order: Order,
    heads: [i64; 2],
) {
    for (half, source) in (0..).zip(sources) {
        let view = at_slots(pool, slots, half, order, heads);
        h.event().writes.push(view.clone());
        let own = word(slots, WordKindWire::I64, 0, &[(1, dim(0))]);
        h.contract.outputs.push(OutputWire {
            view,
            source,
            live: vec![sum(0, &[], &[(1, own)])],
            pin: None,
        });
    }
    let past = word(slots, WordKindWire::I64, 0, &[(1, dim(0)), (1, LIVE)]);
    let rows = h.rows;
    h.event().int_pre.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(rows, &[(-1, LIVE)])],
        guards: vec![],
        conclusion: sum(-1, &[], &[(-1, past)]),
    });
}

/// The store of a step of 5 rows.
pub(super) fn keep(order: Order) -> Hand {
    let [pages, positions, heads, numbers] = POOL.map(|n| n as u64);
    let row = (heads * numbers) as i64;
    let mut h = Hand::new(5, 0);
    let (k, v) = (
        h.array(U16, &[5, heads * numbers]),
        h.array(U16, &[5, heads * numbers]),
    );
    let pool = h.array(U16, &[pages, positions, 2, heads, numbers]);
    let slots = h.array(I64, &[5]);
    let sources = [h.row(k, Bf16, row), h.row(v, Bf16, row)];
    store_pairs(&mut h, pool, slots, sources, order);
    h
}

fn refused(h: &Hand) -> &'static str {
    match h.module() {
        Err(EmitError::View { why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// The arguments of [`keep`] and the pool that comes out.
pub(super) fn kept_step() -> (Vec<Vec<f64>>, Vec<f64>) {
    let (k, v) = (any_bits(30), any_bits(60)[30..].to_vec());
    let slots = [9.0, 2.0, 15.0, -1.0, -5_000_000_000.0];
    let old: Vec<f64> = (0..4 * 4 * 12)
        .map(|i| f64::from((i as u16).wrapping_mul(40_503)))
        .collect();
    let mut new = old.clone();
    for (t, slot) in slots.iter().enumerate().filter(|s| *s.1 >= 0.0) {
        let at = *slot as usize * 12;
        new[at..at + 6].copy_from_slice(&k[t * 6..t * 6 + 6]);
        new[at + 6..at + 12].copy_from_slice(&v[t * 6..t * 6 + 6]);
    }
    (vec![k, v, old, slots.to_vec()], new)
}

/// Row `t`'s key and value go to position `slots[t]`, and every other bit of the pool stays.
#[test]
fn keys_and_values_go_to_their_slots() {
    let modules = [Order::Runs, Order::ByHead].map(|o| keep(o).module().expect("a store"));
    assert_eq!(
        modules[0].text(),
        modules[1].text(),
        "one program, written in two ways"
    );
    let module = &modules[0];
    assert_eq!(module.gives[0].into, ProgramResultWire::InPlace(2));
    // No float in it, whatever the contract calls the numbers.
    assert!(module
        .inputs
        .iter()
        .all(|t| [U16, I64].contains(&t.element)));
    let (inputs, new) = kept_step();
    case("unit-keep", module, &inputs, &[new], 0.0);
}

/// The planted fault of the pool's order: a contract that has the value of a head behind its key
/// does not speak of this array.
#[test]
fn a_pool_in_another_order_is_refused() {
    assert!(refused(&keep(Order::HeadByHead)).contains("pool"));
}

/// The planted fault of the rule on copies: keys as floats, whose denormals a chip would make 0.
#[test]
fn keys_that_are_floats_are_refused() {
    let mut h = keep(Order::Runs);
    h.arrays.arrays[0].array.element = Bf16;
    assert!(refused(&h).contains("a copy of an array of floats"));
}

#[test]
fn a_store_that_does_not_say_enough_is_refused() {
    let mut h = keep(Order::Runs);
    h.event().int_pre.clear();
    assert!(refused(&h).contains("past the live ones stores nothing"));
    let mut h = keep(Order::Runs);
    h.contract.outputs.pop();
    assert!(refused(&h).contains("key and value"));
    let mut h = keep(Order::Runs);
    h.event().writes.pop();
    assert!(refused(&h).contains("does not say that it writes there"));
    let mut h = keep(Order::Runs);
    h.params[2] = (1, 5);
    assert!(refused(&h).contains("a page that the pool has not"));
}

/// Whether a store of the text promises the compiler that no place comes twice.
pub(super) fn promises(module: &Module) -> bool {
    shown(module).contains("unique_indices = true")
}

/// The unit's text for a chip of `generation`.
fn text_for(h: &Hand, generation: Generation) -> Module {
    let calls = plain_on(generation);
    let mesh = MeshShape { chips: 1 };
    crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, &calls).expect("a store")
}

/// **The promise that all places differ stands in a text for v6e alone, and there where the launch
/// asks that no two live rows have one slot and that each slot is a place of the pool**; every
/// other text is the one without the promise, to the byte. What is stored is the same. Without the
/// second fact the slots 5 and `2^32 + 5` would differ and be one place.
#[test]
fn a_store_promises_that_all_places_differ_where_the_launch_asks_it() {
    let (inputs, new) = kept_step();
    let asked = keep(Order::Runs);
    let plain = text_for(&asked, Generation::V5e);
    case(
        "unit-keep-plain",
        &plain,
        &inputs,
        std::slice::from_ref(&new),
        0.0,
    );
    let plain = shown(&plain);
    let count = |t: &str| t.matches("unique_indices = true").count();
    assert_eq!(count(&plain), 0);
    let once = text_for(&asked, Generation::V6e);
    assert_eq!(count(&shown(&once)), 1);
    case("unit-keep-once", &once, &inputs, &[new], 0.0);

    let is = |f: &AssertWire| matches!(f, AssertWire::Distinct { .. });
    let mut unasked = keep(Order::Runs);
    unasked.event().int_pre.retain(|f| !is(f));
    let mut fewer = keep(Order::Runs);
    for f in &mut fewer.event().int_pre {
        if let AssertWire::Distinct { bounds, .. } = f {
            bounds[0].constant = -1;
        }
    }
    let placed =
        |f: &AssertWire| matches!(f, AssertWire::AllHold { guards, .. } if !guards.is_empty());
    let mut anywhere = keep(Order::Runs);
    anywhere.event().int_pre.retain(|f| !placed(f));
    // The slot may be the place behind the pool's last.
    let mut one_more = keep(Order::Runs);
    let mut changed = 0;
    for f in one_more.event().int_pre.iter_mut().filter(|f| placed(f)) {
        if let AssertWire::AllHold { conclusion, .. } = f {
            conclusion.linear.constant = 0;
            changed += 1;
        }
    }
    assert_eq!(changed, 1);
    for h in [unasked, fewer, anywhere, one_more] {
        assert_eq!(shown(&text_for(&h, Generation::V6e)), plain);
    }
}
