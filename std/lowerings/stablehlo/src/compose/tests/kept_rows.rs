//! The store of some numbers of each row at the row's slot of an array of rows, from a contract
//! written by hand: what DeepSeek-V4 keeps until a block closes, values and gates side by side.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE, PAGES, PLAIN_CODES};
use super::{any_bits, bf16_bits, case};
use crate::ir::Element::{self, Bf16, F8E4M3Fn, F32, I64, U16, U32, U8};
use crate::ir::Module;
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramResultWire;

/// Pages, positions a page, numbers a position.
const KEPT: [i64; 3] = [4, 4, 10];
const ROWS: usize = 5;

/// The slot of the item, `more` rows on.
fn slot(slots: BufferIxWire, more: &[(i64, VarWire)]) -> WordWire {
    let mut at = vec![(1, dim(0))];
    at.extend_from_slice(more);
    word(slots, WordKindWire::I64, 0, &at)
}

/// Numbers `first..first + count` of the position that each item's slot names, in an array of
/// `wide` numbers of `format` a position.
pub(super) fn numbers_at(
    to: BufferIxWire,
    slots: BufferIxWire,
    (wide, format): (i64, Element),
    (first, count): (i64, i64),
) -> ViewWire {
    let (positions, bytes) = (KEPT[1], format.bytes() as i64);
    let own = slot(slots, &[]);
    let at = |s: i64| {
        let place = [(s * positions, dim(3)), (s, dim(4))];
        sum(0, &place, &[(-s, own.clone())])
    };
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(1, &[]),
        linear(count, &[]),
        linear(0, &[(1, PAGES)]),
        linear(positions, &[]),
    ];
    let place = [
        (bytes * wide * positions, dim(3)),
        (bytes * wide, dim(4)),
        (bytes, dim(2)),
    ];
    let there = sum(0, &[], &[(1, own.clone())]);
    let guards = vec![there, at(1), at(-1)];
    let offset = plain(bytes * first, &place);
    let mut view = Hand::view(to, format, bounds, guards, offset);
    if format == F8E4M3Fn {
        view.codec = PLAIN_CODES;
    }
    view.write_units.clone_from(&view.cells);
    view
}

/// The same in the array of [`KEPT`].
fn at_slots(to: BufferIxWire, slots: BufferIxWire, first: i64, count: i64) -> ViewWire {
    numbers_at(to, slots, (KEPT[2], F32), (first, count))
}

/// `source` as an output that `view` stores by these slots; the launch writes it.
pub(super) fn store(h: &mut Hand, view: ViewWire, slots: BufferIxWire, source: OperandWire) {
    h.event().writes.push(view.clone());
    h.contract.outputs.push(OutputWire {
        view,
        source,
        live: vec![sum(0, &[], &[(1, slot(slots, &[]))])],
        pin: None,
    });
}

/// The launch may rely on it that rows past the live ones store nothing, that no two rows have one
/// slot, and that each slot is one of the `positions` that a page of the array stands for.
pub(super) fn ask(h: &mut Hand, slots: BufferIxWire, positions: i64) {
    let own = sum(0, &[], &[(1, slot(slots, &[]))]);
    let live = vec![linear(0, &[(1, LIVE)])];
    let past = sum(-1, &[], &[(-1, slot(slots, &[(1, LIVE)]))]);
    let below = sum(-1, &[(positions, PAGES)], &[(-1, slot(slots, &[]))]);
    h.event().int_pre.extend([
        AssertWire::AllHold {
            rank: 1,
            bounds: vec![linear(ROWS as i64, &[(-1, LIVE)])],
            guards: vec![],
            conclusion: past,
        },
        AssertWire::Distinct {
            rank: 1,
            bounds: live.clone(),
            guards: vec![own.clone()],
            value: own.clone(),
        },
        AssertWire::AllHold {
            rank: 1,
            bounds: live,
            guards: vec![own],
            conclusion: below,
        },
    ]);
}

/// A step of [`ROWS`] rows that stores a port of `count` numbers from number `first` on, for each
/// of `pieces`.
fn keep(pieces: &[(i64, i64)]) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let new: Vec<_> = pieces
        .iter()
        .map(|p| h.array(U32, &[ROWS as u64, p.1 as u64]))
        .collect();
    let to = h.array(U32, &KEPT.map(|n| n as u64));
    let slots = h.array(I64, &[ROWS as u64]);
    for ((first, count), from) in pieces.iter().zip(new) {
        let source = h.row(from, F32, *count);
        let view = at_slots(to, slots, *first, *count);
        store(&mut h, view, slots, source);
    }
    ask(&mut h, slots, KEPT[1]);
    h
}

/// Numbers of a row that are rounded, how many share a power of two, and numbers behind them.
pub(super) const CODES: i64 = 8;
pub(super) const GROUP: i64 = 4;
pub(super) const REST: i64 = 4;
/// Bytes from a row in codes to the next: 8 codes, 2 powers, and 4 that nobody reads.
const CODED: i64 = 14;

/// A step that keeps its rows in codes: buffer 0 is the rows, 1 the codes, 2 the numbers behind
/// them, 3 the slots. `fills` is where the launch says it writes bytes beside its outputs.
pub(super) fn keep_in_codes(fills: Option<(i64, i64)>) -> Hand {
    keep_in_codes_and(fills, false)
}

/// The same; where the numbers behind the codes are `turned` first, by the cosines in buffer 4 and
/// the sines in 5.
fn keep_in_codes_and(fills: Option<(i64, i64)>, turned: bool) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let wide = CODES + REST;
    let row = h.array(U16, &[ROWS as u64, wide as u64]);
    let coded = h.array(U8, &[4, 4, CODED as u64]);
    let rest = h.array(U16, &[4, 4, REST as u64]);
    let slots = h.array(I64, &[ROWS as u64]);
    let row = h.row(row, Bf16, wide);
    let cut = |first: i64, n: i64| [1, wide as u64, first as u64, n as u64];
    let own = h.node(
        "coral/slice",
        &cut(0, CODES),
        std::slice::from_ref(&row),
        CODES,
    );
    let words = [CODES as u64, GROUP as u64, 8, 22];
    let codes = h.node("coral/mx-codes", &words, std::slice::from_ref(&own), CODES);
    let powers = CODES / GROUP;
    let scales = h.node("coral/mx-scales", &words, &[own], powers);
    let mut behind = h.node("coral/slice", &cut(CODES, REST), &[row], REST);
    if turned {
        let [cos, sin] = [0, 1].map(|_| {
            let buffer = h.array(F32, &[ROWS as u64, REST as u64 / 2]);
            h.row(buffer, F32, REST / 2)
        });
        let words = [1, 1, REST as u64, 0];
        behind = h.node("coral/rotate-pairs", &words, &[behind, cos, sin], REST);
    }
    let in_codes = |format, first, n| numbers_at(coded, slots, (CODED, format), (first, n));
    store(&mut h, in_codes(F8E4M3Fn, 0, CODES), slots, codes);
    store(&mut h, in_codes(U8, CODES, powers), slots, scales);
    let view = numbers_at(rest, slots, (REST, Bf16), (0, REST));
    store(&mut h, view, slots, behind);
    if let Some((at, count)) = fills {
        h.event().writes.push(in_codes(U8, at, count));
    }
    ask(&mut h, slots, KEPT[1]);
    h
}

fn refused(h: &Hand) -> &'static str {
    match h.module() {
        Err(EmitError::View { why, .. } | EmitError::Shape { why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// Two compressors' values and gates go to position `slots[t]`, whatever order the contract names
/// them in, and every other bit of the array stays; so do the numbers of a position that no piece
/// brings, of the first compressor alone.
#[test]
fn each_rows_numbers_go_to_its_slot() {
    let both = [(0, 3), (6, 2), (3, 3), (8, 2)];
    for (name, pieces) in [
        ("unit-kept-rows", &both[..]),
        ("unit-kept-one", &both[1..2]),
    ] {
        let module = keep(pieces).module().expect("a store");
        let place = pieces.len() as u32;
        assert_eq!(module.gives[0].into, ProgramResultWire::InPlace(place));
        let wide = KEPT[2] as usize;
        // Any bits of two halves, among them numbers that are none and denormal ones.
        let words = |n: usize, by: usize| -> Vec<f64> {
            let halves = any_bits(2 * n + 2 * by);
            let two = |h: &[f64]| h[0] + 65_536.0 * h[1];
            halves[2 * by..].chunks(2).map(two).collect()
        };
        let slots = [9.0, 2.0, 15.0, -1.0, -5_000_000_000.0];
        let old = words(16 * wide, 7);
        let (mut new, mut inputs) = (old.clone(), vec![]);
        for (k, (first, count)) in pieces.iter().enumerate() {
            let (first, count) = (*first as usize, *count as usize);
            let x = words(ROWS * count, 40 * k + 1);
            for (t, slot) in slots.iter().enumerate().filter(|s| *s.1 >= 0.0) {
                let at = *slot as usize * wide + first;
                new[at..at + count].copy_from_slice(&x[t * count..(t + 1) * count]);
            }
            inputs.push(x);
        }
        inputs.extend([old, slots.to_vec()]);
        case(name, &module, &inputs, &[new], 0.0);
    }
}

/// What the contract does not say, and an array that is another one.
#[test]
fn a_store_of_rows_that_does_not_say_enough_is_refused() {
    let whole = [(0, 3), (3, 3)];
    assert!(
        refused(&keep(&[(0, 3), (4, 3)])).contains("side by side"),
        "a gap"
    );
    assert!(
        refused(&keep(&[(0, 3), (2, 3)])).contains("side by side"),
        "over each other"
    );
    assert!(
        refused(&keep(&[(8, 3)])).contains("no room"),
        "past the end"
    );
    let mut h = keep(&whole);
    h.event().int_pre.remove(0);
    assert!(refused(&h).contains("past the live ones stores nothing"));
    for fact in [1, 2] {
        let mut h = keep(&whole);
        h.event().int_pre.remove(fact);
        assert!(refused(&h).contains("no two rows have one slot"));
    }
    let mut h = keep(&whole);
    h.event().writes.pop();
    assert!(refused(&h).contains("does not say that it writes there"));
    let mut h = keep(&whole);
    h.params[2] = (1, 5);
    assert!(refused(&h).contains("a page that the pool has not"));
    let mut h = keep(&whole);
    h.arrays.arrays[2].array.shape = vec![4, 8, 10];
    assert!(refused(&h).contains("at its slot"), "larger pages");
    let mut h = keep(&whole);
    h.arrays.arrays[2].array.shape = vec![4, 5, 9];
    assert!(refused(&h).contains("no whole number of positions"));
    let mut h = keep(&whole);
    h.arrays.arrays[2].array.element = F32;
    assert!(
        h.module().is_err(),
        "an array of floats, whose bits a chip may change"
    );
    // Another table for the second piece.
    let mut h = keep(&whole);
    let other = h.array(I64, &[ROWS as u64]);
    let to = h.contract.outputs[0].view.cells[0].buffer;
    let view = at_slots(to, other, 3, 3);
    h.event().writes.push(view.clone());
    h.contract.outputs[1].view = view;
    h.contract.outputs[1].live = vec![sum(0, &[], &[(1, slot(other, &[]))])];
    assert!(refused(&h).contains("one slot"));
}

/// The rows go in by one store, which promises the compiler that no place comes twice.
#[test]
fn the_rows_go_in_by_one_store() {
    let h = keep(&[(0, 3), (3, 3)]);
    let calls = crate::calls::plain_on(crate::calls::Generation::V6e);
    let mesh = MeshShape { chips: 1 };
    let made = crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, &calls).expect("a store");
    let text = crate::cases::shown(&made);
    assert_eq!(text.matches("\"stablehlo.scatter\"").count(), 1);
    assert!(text.contains("unique_indices = true"));
}

/// **A row in codes: its codes and the power of two of each group**, and its other numbers in the
/// second array. Each group has 448 times its power, the largest number of the format, so the power
/// is known without the rounding. Row 1 has a number that is none among those that are not rounded:
/// its codes are 0 and both its powers are the byte of none. The bytes that nobody names stay.
#[test]
fn a_row_in_codes_has_no_power_where_a_number_is_none() {
    for (name, fills) in [("bare", 0), ("one-byte", 1), ("filled", 4)] {
        in_codes(&format!("unit-kept-in-codes-{name}"), fills, false);
    }
}

/// **A row of numbers of which a turn leaves an infinity is stored as a row of numbers**, and the
/// infinity as it is: an overflow of the chip's floats. Row 2, of another request, has the next
/// smaller numbers there, of which the turn makes the greatest number that there is; its bytes are
/// its own, and so are all others'.
#[test]
fn a_row_that_a_turn_makes_endless_is_kept_as_it_is() {
    in_codes("unit-kept-in-codes-turned", 4, true);
}

/// The launch writes `fills` bytes behind the powers: zeros, up to the place's end.
fn in_codes(name: &str, fills: usize, turned: bool) {
    let at = (fills > 0).then_some((CODES + 2, fills as i64));
    let module = keep_in_codes_and(at, turned);
    let module = module.module().expect("a store");
    // 448, -3.5, 0 and 0.25, and the bytes of these four.
    let (four, bytes) = ([448.0, -3.5, 0.0, 0.25], [126.0, 198.0, 0.0, 40.0]);
    let powers = |t: usize| [t as i32 - 10, 3 - t as i32];
    let mut rows = vec![];
    for t in 0..ROWS {
        rows.extend(
            powers(t)
                .iter()
                .flat_map(|p| four.map(|x| x * 2f64.powi(*p))),
        );
        rows.extend([1.5, -2.0, t as f64, 0.0]);
    }
    let wide = (CODES + REST) as usize;
    let sick = 1;
    if turned {
        let near = |digits: f64| (1.0 + digits / 128.0) * 2f64.powi(127);
        rows[sick * wide + 8..][..2].fill(near(43.0));
        rows[(sick + 1) * wide + 8..][..2].fill(near(42.0));
    }
    let mut row = bf16_bits(&rows);
    if !turned {
        row[sick * wide + 9] = f64::from(0x7FC1_u16);
    }
    let slots = [9.0, 2.0, 15.0, -1.0, -5_000_000_000.0];
    let old = |n: usize| -> Vec<f64> { (0..16 * n).map(|i| ((i * 7 + 3) % 251) as f64).collect() };
    let (coded, rest) = (old(CODED as usize), old(REST as usize));
    let (mut codes, mut behind) = (coded.clone(), rest.clone());
    for (t, slot) in slots.iter().enumerate().filter(|s| *s.1 >= 0.0) {
        let at = *slot as usize * CODED as usize;
        let mut own: Vec<f64> = bytes.iter().chain(&bytes).copied().collect();
        own.extend(powers(t).map(|p| f64::from(p + 127)));
        if t == sick && !turned {
            own[..CODES as usize].fill(0.0);
            own[CODES as usize..].fill(255.0);
        }
        own.resize(own.len() + fills, 0.0);
        codes[at..at + own.len()].copy_from_slice(&own);
        let (at, from) = (*slot as usize * REST as usize, t * wide + CODES as usize);
        let mut other = row[from..from + REST as usize].to_vec();
        if turned {
            // By 3/4 and 3/4: of a pair the difference and the sum, times that.
            let x = &rows[from..];
            let pair = |i: usize| [0.75 * (x[i] - x[i + 1]), 0.75 * (x[i] + x[i + 1])];
            other = bf16_bits(&[pair(0), pair(2)].concat());
            if t == sick {
                other[..2].copy_from_slice(&[0.0, f64::from(0x7F80_u16)]);
            }
        }
        behind[at..at + REST as usize].copy_from_slice(&other);
    }
    let mut inputs = vec![row, coded, rest, slots.to_vec()];
    if turned {
        inputs.extend([0, 1].map(|_| vec![0.75; ROWS * REST as usize / 2]));
    }
    case(name, &module, &inputs, &[codes, behind], 0.0);
}

/// Bytes that fill a place up elsewhere, or twice; codes and powers of two roundings; codes alone;
/// and bytes that the program did not round.
#[test]
fn a_row_in_codes_that_is_not_whole_is_refused() {
    assert!(refused(&keep_in_codes(Some((CODES + 3, 1)))).contains("side by side"));
    let mut h = keep_in_codes(Some((CODES + 2, 1)));
    let again = h.event().writes.last().expect("the filling").clone();
    h.event().writes.push(again);
    assert!(refused(&h).contains("more bytes than fill"), "filled twice");
    let mut h = keep_in_codes(Some((CODES + 2, 1)));
    let scales = h.contract.body[2].op as usize;
    h.ops[scales].attributes[3] = 21;
    assert!(refused(&h).contains("one rounding of one row"));
    let mut h = keep_in_codes(Some((CODES + 2, 1)));
    h.contract.outputs.remove(1);
    assert!(refused(&h).contains("codes without their powers"));
    let mut h = keep_in_codes(Some((CODES + 2, 1)));
    h.contract.outputs[0].source = OperandWire::Input(0);
    assert!(refused(&h).contains("does not round itself"));
    // Beside numbers that are kept as they are nothing may be written but up to the place's end.
    let mut h = keep(&[(0, 3), (3, 3)]);
    let view = h.event().writes[0].clone();
    let mut beside = view;
    beside.cells[0].offset.linear.constant += 24;
    beside.write_units.clone_from(&beside.cells);
    h.event().writes.push(beside);
    assert!(refused(&h).contains("no output is"));
}

/// Two halves of 3 numbers and behind them, in `writes` alone, 4 more up to the place's end: zeros,
/// and nothing of the store is fetched.
#[test]
fn a_row_is_filled_up_to_its_places_end() {
    let pieces = [(0, 3), (3, 3)];
    let mut h = keep(&pieces);
    let (to, slots) = (BufferIxWire(2), BufferIxWire(3));
    h.event().writes.push(at_slots(to, slots, 6, 4));
    let module = h.module().expect("a store");
    let fetches = |m: &Module| crate::cases::shown(m).contains("\"stablehlo.gather\"");
    assert!(!fetches(&module) && fetches(&keep(&pieces).module().expect("a store")));
    let wide = KEPT[2] as usize;
    let slots = [9.0, 2.0, 15.0, -1.0, -5_000_000_000.0];
    let old: Vec<f64> = (0..16 * wide).map(|i| (i * 7_919 + 3) as f64).collect();
    let halves = [0, 1].map(|k| -> Vec<f64> {
        (0..ROWS * 3)
            .map(|i| (i * 104_729 + k * 31 + 5) as f64)
            .collect()
    });
    let mut new = old.clone();
    for (t, slot) in slots.iter().enumerate().filter(|s| *s.1 >= 0.0) {
        let mut own: Vec<f64> = (halves.iter().flat_map(|h| &h[t * 3..][..3]))
            .copied()
            .collect();
        own.resize(wide, 0.0);
        new[*slot as usize * wide..][..wide].copy_from_slice(&own);
    }
    let [first, second] = halves;
    let inputs = [first, second, old, slots.to_vec()];
    case("unit-kept-rows-filled", &module, &inputs, &[new], 0.0);
}

/// How an array lies in the text is not the contract's: two positions side by side in one row of a
/// page are the same bytes.
#[test]
fn a_page_may_be_cut_another_way() {
    let module = |shape: [u64; 3]| {
        let mut h = keep(&[(0, 3), (3, 3)]);
        h.arrays.arrays[2].array.shape = shape.to_vec();
        h.module().expect("a store")
    };
    let words = |n: usize, by: usize| -> Vec<f64> {
        (0..n).map(|i| ((i * 97 + by) % 4_093) as f64).collect()
    };
    // Rows 0 and 1 share a line of the second, and row 2 has one alone.
    let slots = [9.0, 8.0, 15.0, -1.0, -5_000_000_000.0];
    let (one, other, old) = (words(15, 5), words(15, 77), words(160, 900));
    let mut new = old.clone();
    for (t, slot) in slots.iter().enumerate().filter(|s| *s.1 >= 0.0) {
        let at = *slot as usize * 10;
        new[at..at + 3].copy_from_slice(&one[3 * t..3 * t + 3]);
        new[at + 3..at + 6].copy_from_slice(&other[3 * t..3 * t + 3]);
    }
    let inputs = [one, other, old, slots.to_vec()];
    for (name, shape) in [("as-rows", [4, 4, 10]), ("two-a-row", [4, 2, 20])] {
        let name = format!("unit-kept-{name}");
        case(
            &name,
            &module(shape),
            &inputs,
            std::slice::from_ref(&new),
            0.0,
        );
    }
}

/// Positions that an entry stands for.
const BLOCK: i64 = 4;

/// Numbers `first..first + count` of the entry that each item ends: entry `z - 1`, where
/// `block * z` is one more than the item's slot, a place among positions.
pub(super) fn entry_at(
    block: i64,
    (to, slots): (BufferIxWire, BufferIxWire),
    (wide, format): (i64, Element),
    (first, count): (i64, i64),
) -> OutputWire {
    let (each, bytes) = (KEPT[1], format.bytes() as i64);
    let own = slot(slots, &[]);
    let of_slot = |s: i64, more: i64| sum(more, &[(-s * block, dim(3))], &[(s, own.clone())]);
    let of_page = |s: i64| plain(s, &[(s * each, dim(4)), (s, dim(5)), (-s, dim(3))]);
    let live = vec![sum(0, &[], &[(1, own.clone())]), of_slot(1, 1)];
    let decides = vec![of_slot(1, block), of_slot(-1, -1)];
    let entries = linear(1, &[(each, PAGES)]);
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(1, &[]),
        linear(count, &[]),
        entries.clone(),
        linear(0, &[(1, PAGES)]),
        linear(each, &[]),
    ];
    let mut guards = live.clone();
    guards.extend(decides.clone());
    guards.extend([of_page(1), of_page(-1)]);
    let place = [
        (bytes * wide * each, dim(4)),
        (bytes * wide, dim(5)),
        (bytes, dim(2)),
    ];
    let mut view = Hand::view(to, format, bounds, guards, plain(bytes * first, &place));
    if format == F8E4M3Fn {
        view.codec = PLAIN_CODES;
    }
    view.write_units.clone_from(&view.cells);
    let pin = Some(PinWire {
        guards: decides,
        count: entries,
    });
    let source = OperandWire::Input(0);
    OutputWire {
        view,
        source,
        live,
        pin,
    }
}

/// A step that rounds its rows of 8 numbers with one power of two a group and keeps the entry that
/// each row ends: the codes alone in buffer 1, the powers as f32 in buffer 2, by the slots, 3.
pub(super) fn keep_entries() -> Hand {
    keep_entries_by(GROUP, &[4, 4, (CODES / GROUP) as u64])
}

/// The same with so many codes a power, and the powers in an array of this shape.
fn keep_entries_by(group: i64, lie: &[u64]) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let row = h.array(U16, &[ROWS as u64, CODES as u64]);
    let coded = h.array(U8, &[4, 4, CODES as u64]);
    let powers = CODES / group;
    let scaled = h.array(U32, lie);
    let slots = h.array(I64, &[ROWS as u64]);
    let row = h.row(row, Bf16, CODES);
    let words = [CODES as u64, group as u64, 8, 22];
    let codes = h.node("coral/mx-codes", &words, std::slice::from_ref(&row), CODES);
    let scales = h.node("coral/mx-scales", &words, &[row], powers);
    for (to, sizes, count, source) in [
        (coded, (CODES, F8E4M3Fn), CODES, codes),
        (scaled, (powers, F32), powers, scales),
    ] {
        let mut o = entry_at(BLOCK, (to, slots), sizes, (0, count));
        o.source = source;
        h.event().writes.push(o.view.clone());
        h.contract.outputs.push(o);
    }
    ask(&mut h, slots, KEPT[1] * BLOCK);
    h
}

/// The index's entry has one power of two for all its codes, and its array no dimension for it.
#[test]
fn an_entrys_one_number_may_lie_without_a_dimension() {
    let entries = [(0, 0), (2, 15), (3, 7)];
    one_power_an_entry("unit-kept-one-power", [3, 6, 63, 31, -1], &entries, None);
}

/// **An entry of no number leaves those beside it on its page as they are**, codes and power: the
/// entries 0 and 2 have their own, and the sick one between them has the code of none at each
/// number and the least power there is, which says nothing. Entry 3 stays as it was.
#[test]
fn an_entry_of_no_number_moves_none_beside_it() {
    let entries = [(0, 0), (3, 1), (2, 2)];
    let name = "unit-kept-one-power-beside-none";
    one_power_an_entry(name, [3, 6, 11, 7, -1], &entries, Some(3));
}

/// The step's rows end `entries`, each given with its row; row `sick` is all none.
fn one_power_an_entry(
    name: &str,
    slots: [i64; ROWS],
    entries: &[(usize, usize)],
    sick: Option<usize>,
) {
    let four = [448.0, -3.5, 0.0, 0.25];
    let power = |t: usize| 2f64.powi(t as i32 - 2);
    let rows: Vec<f64> = (0..ROWS)
        .flat_map(|t| [four, four].concat().into_iter().map(move |x| x * power(t)))
        .collect();
    let mut rows = bf16_bits(&rows);
    let old = |n: usize| -> Vec<f64> { (0..n).map(|i| ((i * 7 + 3) % 251) as f64).collect() };
    let (coded, scaled) = (old(16 * CODES as usize), old(16));
    let (mut codes, mut scales) = (coded.clone(), scaled.clone());
    for (t, entry) in entries {
        let (mut own, mut by) = ([126.0, 198.0, 0.0, 40.0].repeat(2), power(*t));
        if sick == Some(*t) {
            rows[t * 8..][..8].fill(f64::from(0x7FC0_u16));
            own.fill(127.0);
            by = 2f64.powi(-22);
        }
        codes[entry * 8..][..8].copy_from_slice(&own);
        scales[*entry] = f64::from((by as f32).to_bits());
    }
    let slots = slots.map(|s| s as f64).to_vec();
    let inputs = [rows, coded, scaled, slots];
    let module = keep_entries_by(CODES, &[4, 4]).module().expect("a store");
    case(name, &module, &inputs, &[codes, scales], 0.0);
}

/// **An entry goes to the place of its block, by the row that ends it**: places 3 and 63 end the
/// first block and the last, 6 ends none. **Where an array has codes alone, a number that is none
/// has the code of none**, and that is all that says so: its power of two is a number.
#[test]
fn the_row_that_ends_a_block_keeps_its_entry() {
    let module = keep_entries().module().expect("a store");
    let (four, bytes) = ([448.0, -3.5, 0.0, 0.25], [126.0, 198.0, 0.0, 40.0]);
    let powers = |t: usize| [t as i32 - 10, 3 - t as i32];
    let of_row = |t: usize| powers(t).map(|p| four.map(|x| x * 2f64.powi(p))).concat();
    let mut row = bf16_bits(&(0..ROWS).flat_map(of_row).collect::<Vec<f64>>());
    // Row 2 is all none, and row 3 has one number that is.
    let (all, one) = (2, 3);
    let wide = CODES as usize;
    row[all * wide..][..wide].fill(f64::from(0x7FC0_u16));
    row[one * wide + 1] = f64::from(0x7FC0_u16);
    let slots = [3.0, 6.0, 63.0, 31.0, -1.0];
    let entries = [Some(0), None, Some(15), Some(7), None];
    let old = |n: usize| -> Vec<f64> { (0..16 * n).map(|i| ((i * 7 + 3) % 251) as f64).collect() };
    let (coded, scaled) = (old(CODES as usize), old(2));
    let (mut codes, mut scales) = (coded.clone(), scaled.clone());
    for (t, entry) in entries.iter().enumerate() {
        let Some(entry) = entry else { continue };
        let mut own = [bytes, bytes].concat();
        let mut by = powers(t).map(|p| f64::from((2f32).powi(p).to_bits()));
        // The scale of a group with such a number is the least one, a number that says nothing.
        let least = f64::from((2f32).powi(-22).to_bits());
        if t == all {
            own.fill(127.0);
            by.fill(least);
        }
        if t == one {
            // Beside it a 0 stays one; the others are far past the format's numbers by that scale.
            own[..4].copy_from_slice(&[127.0, 127.0, 0.0, 127.0]);
            by[0] = least;
        }
        codes[entry * 8..entry * 8 + 8].copy_from_slice(&own);
        scales[entry * 2..entry * 2 + 2].copy_from_slice(&by);
    }
    let inputs = [row, coded, scaled, slots.to_vec()];
    case("unit-kept-entries", &module, &inputs, &[codes, scales], 0.0);
}

/// An entry that another condition decides, a block of another size than the live one's, and a pin
/// that is not the slot's.
#[test]
fn an_entry_that_the_slot_does_not_decide_is_refused() {
    let changed = |change: &dyn Fn(&mut OutputWire)| {
        let mut h = keep_entries();
        change(&mut h.contract.outputs[0]);
        let view = h.contract.outputs[0].view.clone();
        h.event().writes[0] = view;
        refused(&h)
    };
    let why = changed(&|o| o.view.guards[2].linear.constant += 1);
    assert!(why.contains("at its slot"), "{why}");
    let why = changed(&|o| o.live[1].linear.constant += 1);
    assert!(why.contains("at its slot"), "{why}");
    let why = changed(&|o| o.pin.as_mut().expect("a pin").guards[0].linear.constant += 1);
    assert!(why.contains("something else"), "{why}");
}
