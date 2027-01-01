//! **Kept rows of one byte a number, made the numbers that they stand for** (`window_rows`), and
//! the entries that a choice has taken, out of whole pages: by their list for rows that stand alone
//! (`taken`), by their truths for rows that read together (`by_truths`).
//!
//! A row lies in two arrays. In the bytes stand its codes, then a power of two for each `group` of
//! them, then bytes that nobody names. In 16 bits stand the numbers behind the codes' ones, those
//! that the row's position has turned.
//!
//! **A row of which a number was none has the byte `OF_NONE` for a power** (`is_sick`). Each
//! such byte is taken out before a number is made of it (`powers_there`): its power would be an
//! infinity, and 0 times that is no number, in every row of the group that the place is read with.
//!
//! A code is a number of FP8 (`E4M3`): a sign, four bits `e` and three bits `m`, which stand for
//! `m 2^-9` where `e` is 0 and for `(8 + m) 2^(e - 10)` elsewhere. The chip's own conversion makes
//! a code its number: that it does so for each of the 256 codes is believed, in the same words as
//! for the weights. A code's number and its product with a power of two have four bits, so a bf16
//! has both exactly.
use super::kept::{kept_rows, KeptForm};
#[cfg(verus_keep_ghost)]
use super::kept::{gives_kept_rows, value_of};
use super::{refuse, BlockPiece};
use crate::builder::numbers::{is, with};
use crate::builder::ModuleBuilder;
use crate::emit::{chosen::opened, reads::whole_pages};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    block_truths::*, block_rounds::PieceAt, block_taken::*, kept_bytes::*, rows::typed_as,
};
use crate::proofs::block_taken::{TakenSizes, TakenValues};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

/// The byte that stands for no power of two: a row of which a number was none has it at each group.
const OF_NONE: i64 = 255;

/// The numbers of the codes `coded`, `[n, wide]` in u8, in bf16. Of a code that stands for no
/// number (all of `e` and `m` set) nothing is said: nobody writes one.
fn numbers_of(b: &mut ModuleBuilder, coded: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(coded) && old(b).type_of(coded).element is U8 ==> (r matches Ok(v)
            ==> {
            let shape = old(b).type_of(coded).shape;
            &&& final(b).has(v) && final(b).type_of(v) == (Ty { element: Element::Bf16, shape })
            &&& are_codes(final(b).m(v), old(b).m(coded))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        if b.wf() && b.has(coded) && b.type_of(coded).element is U8 {
            b.lemma_typed_as(coded);
            let shape = b.type_of(coded).shape;
            assert(b.type_of(coded) == (Ty { element: Element::U8, shape }));
            lemma_codes(b.m(coded), shape);
        }
    }
    let code = b.bits_as(coded, Element::F8E4M3Fn)?;
    b.convert(code, Element::Bf16)
}

/// Of each `n = 32 h + l` up to 255 the whole numbers `2^l` and `2^(4 h)`, in u32.
fn whole_powers(b: &mut ModuleBuilder, n: Val) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(n) && old(b).type_of(n).element is U32 ==> (r matches Ok(made)
            ==> {
            let to = old(b).type_of(n);
            &&& final(b).has_as(made.0, to, low_by(old(b).m(n), to.shape))
            &&& final(b).has_as(made.1, to, high_by(old(b).m(n), to.shape))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(n));
    // 2^l = 2^31 / 2^(31 - l), and 2^(4 h) = 2^28 / 2^(28 - 4 h).
    let low = with(b, BinaryOperation::And, n, 31)?;
    let last = b.constant(Number::Int(31), Element::U32, &shape)?;
    let down = b.binary(BinaryOperation::Subtract, last, low)?;
    let highest = b.constant(Number::Int(0x8000_0000), Element::U32, &shape)?;
    let low = b.binary(BinaryOperation::ShiftRightLogical, highest, down)?;
    let high = with(b, BinaryOperation::ShiftRightLogical, n, 5)?;
    let high = with(b, BinaryOperation::Multiply, high, 4)?;
    let last = b.constant(Number::Int(28), Element::U32, &shape)?;
    let down = b.binary(BinaryOperation::Subtract, last, high)?;
    let highest = b.constant(Number::Int(0x1000_0000), Element::U32, &shape)?;
    let high = b.binary(BinaryOperation::ShiftRightLogical, highest, down)?;
    Ok((low, high))
}

/// `2^(n - 127)` for each byte `n` of `bytes`, in bf16: by whole numbers, and exact wherever a bf16
/// has it, which is for each `n` from 1 to 254.
///
/// With `n = 32 h + l` it is `2 * 2^l` times the eighth power of `2^(4 h - 16)`. That one is
/// multiplied on in two halves, so that no product on the way is smaller than the least number, or
/// greater than the largest, unless the result is.
fn powers_of(b: &mut ModuleBuilder, bytes: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(bytes) && old(b).type_of(bytes).element is U8 ==> (r matches Ok(v)
            ==> {
            let shape = old(b).type_of(bytes).shape;
            &&& final(b).has(v) && final(b).type_of(v) == (Ty { element: Element::Bf16, shape })
            &&& are_powers(final(b).m(v), old(b).m(bytes))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let n = b.convert(bytes, Element::U32)?;
    let shape = slice_to_vec(b.shape(n));
    let (low, high) = whole_powers(b, n)?;

    let low = b.convert(low, Element::Bf16)?;
    let two = b.constant(Number::Int(2), Element::Bf16, &shape)?;
    let low = b.binary(BinaryOperation::Multiply, low, two)?;
    let high = b.convert(high, Element::Bf16)?;
    let middle = b.constant(Number::Ratio(1, 0x1_0000), Element::Bf16, &shape)?;
    let high = b.binary(BinaryOperation::Multiply, high, middle)?;
    let twice = b.binary(BinaryOperation::Multiply, high, high)?;
    let half = b.binary(BinaryOperation::Multiply, twice, twice)?;
    let made = b.binary(BinaryOperation::Multiply, low, half)?;
    let made = b.binary(BinaryOperation::Multiply, made, half)?;
    proof {
        if old(b).wf() && old(b).has(bytes) && old(b).type_of(bytes).element is U8 {
            lemma_powers(old(b).m(bytes), shape@);
            assert(b.m(made) == powers_by(old(b).m(bytes), shape@));
        }
    }
    Ok(made)
}

/// The bytes `powers` with the byte of 1 wherever one is of no power, so that each is of a number.
fn powers_there(b: &mut ModuleBuilder, powers: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(powers) && old(b).type_of(powers).element is U8 ==> (r matches Ok(
            v,
        ) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(powers)
            &&& are_there(final(b).m(v), old(b).m(powers))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(powers));
    let is_none = is(b, powers, Order::Eq, OF_NONE)?;
    let one = b.constant(Number::Int(127), Element::U8, &shape)?;
    let made = b.select(is_none, one, powers)?;
    proof {
        if old(b).wf() && old(b).has(powers) && old(b).type_of(powers).element is U8 {
            let to = Ty { element: Element::U8, shape: shape@ };
            assert(old(b).type_of(powers) == to);
            lemma_there(old(b).m(powers), shape@);
            assert(b.m(made) == there_by(old(b).m(powers), shape@));
        }
    }
    Ok(made)
}

/// Whether any of the `groups` powers of two behind the `codes` of each row `coded`, `[n, wide]`,
/// is none: `[n]`, truth values.
fn is_sick(b: &mut ModuleBuilder, coded: Val, (codes, groups): (u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(coded) && old(b).type_of(coded).element is U8 && old(b).type_of(
            coded,
        ).shape.len() == 2 ==> (r matches Ok(v) ==> {
            let rows = old(b).type_of(coded).shape[0];
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::Bool,
                shape: seq![rows],
            })
            &&& tells_none(final(b).m(v), old(b).m(coded), (rows, codes, groups))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if groups > u64::MAX - codes {
        return refuse("more powers of two than there are numbers");
    }
    let powers = b.slice(coded, 1, codes, codes + groups)?;
    let is_none = is(b, powers, Order::Eq, OF_NONE)?;
    let made = b.reduce(Fold::Maximum, is_none, &[1])?;
    proof {
        if old(b).wf() && old(b).has(coded) && old(b).type_of(coded).element is U8 && old(
            b,
        ).type_of(coded).shape.len() == 2 {
            let was = old(b).type_of(coded).shape;
            assert(was.update(1, groups) =~= seq![was[0], groups]);
            assert([1usize]@ =~= seq![1usize]);
            lemma_row_left(was[0], groups);
            lemma_tells_none(old(b).m(coded), (was[0], codes, groups));
            assert(b.m(made) == none_by(old(b).m(coded), (was[0], codes, groups)));
        }
    }
    Ok(made)
}

/// `[groups, wide]` in bf16: 1 where the number is of the group, which none behind the codes is,
/// and 0 elsewhere.
fn whose_of(b: &mut ModuleBuilder, (groups, wide): (u64, u64), group: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            Ty { element: Element::Bf16, shape: seq![groups, wide] },
            whose_by((groups, wide), group),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let whose = [groups, wide];
    let own = b.iota(Element::I32, &whose, 0)?;
    let place = b.iota(Element::I32, &whose, 1)?;
    let its = with(b, BinaryOperation::Divide, place, group as i64)?;
    let is_its = b.compare(Order::Eq, its, own)?;
    let spread = b.convert(is_its, Element::Bf16)?;
    proof {
        assert(whose@ =~= seq![groups, wide]);
        if old(b).wf() {
            assert(b.m(spread) == whose_by((groups, wide), group));
        }
    }
    Ok(spread)
}

/// `lemma_scales` in the words of `scales_of`: `row` are the rows, `there` and `powers` their bytes
/// of powers with none left out and the powers themselves.
proof fn lemma_scales_of_shape(
    row: HloMeaning,
    (there, powers): (HloMeaning, HloMeaning),
    made: HloMeaning,
    shape: Seq<u64>,
    (codes, group, groups): (u64, u64, u64),
    z: KeptSizes,
)
    requires
        shape.len() == 2 && 0 < group && groups == codes / group,
        typed_as(powers, Ty { element: Element::Bf16, shape: seq![shape[0], groups] }),
        are_powers(powers, there),
        are_there(there, power_bytes(row, (shape[0], codes, groups))),
        made == spread_by(powers, whose_by((groups, shape[1]), group), shape),
        z.right() && z.codes == codes && z.group == group,
        shape == seq![(z.many * z.places) as u64, z.wide],
    ensures
        are_scales(made, row, z),
{
    let rows = shape[0];
    assert(rows == (z.many * z.places) as u64 && shape[1] == z.wide);
    assert(rows == z.many * z.places && groups == z.groups());
    assert(shape =~= seq![rows, z.wide]);
    lemma_scales((row, there, powers), z, rows);
    assert(made == spread_by(
        powers,
        whose_by((z.groups() as u64, z.wide), z.group),
        seq![rows, z.wide],
    ));
}

/// The power of two of each number of the rows `coded`, `[n, wide]`: that of its group, and 0
/// behind the codes. In bf16.
///
/// They are spread over their groups by a product with zeros and ones, all rows at once: a
/// broadcast of them makes the compiler turn the bytes.
fn scales_of(b: &mut ModuleBuilder, coded: Val, (codes, group): (u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(coded) && old(b).type_of(coded).element is U8 ==> (r matches Ok(v)
            ==> {
            let shape = old(b).type_of(coded).shape;
            &&& shape.len() == 2 && final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::Bf16,
                shape,
            })
            &&& forall|z: KeptSizes|
                z.right() && z.codes == codes && z.group == group && shape == seq![
                    (z.many * z.places) as u64,
                    z.wide,
                ] ==> #[trigger] are_scales(final(b).m(v), old(b).m(coded), z)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(coded));
    if shape.len() != 2 || group == 0 || group > i32::MAX as u64 || codes > shape[1] {
        return refuse("no rows of codes in groups");
    }
    let (wide, groups) = (shape[1], codes / group);
    if groups > shape[1] - codes {
        return refuse("no power of two for each group of codes");
    }
    let power = b.slice(coded, 1, codes, codes + groups)?;
    let ghost bytes = b.m(power);
    let power = powers_there(b, power)?;
    let ghost there = b.m(power);
    let power = powers_of(b, power)?;

    let spread = whose_of(b, (groups, wide), group)?;
    let none: [usize; 0] = [];
    let scales = b.dot(power, spread, (&none, &none), (&[1], &[0]), Element::F32)?;
    let made = b.convert(scales, Element::Bf16)?;
    proof {
        if old(b).wf() && old(b).has(coded) && old(b).type_of(coded).element is U8 {
            let row = old(b).m(coded);
            let (rows, line) = (shape@[0], seq![shape@[0], wide]);
            assert(shape@ =~= line);
            assert(shape@.update(1, groups) =~= seq![rows, groups]);
            assert(bytes == power_bytes(row, (rows, codes, groups)));
            assert([1usize]@ =~= seq![1usize] && [0usize]@ =~= seq![0usize]);
            assert(none@ =~= Seq::<usize>::empty());
            lemma_dot_shape(rows, groups, wide);
            assert(b.type_of(made).shape == line);
            b.lemma_typed_as(power);
            assert(b.m(made) == spread_by(b.m(power), b.m(spread), line));
            // The promise in its own words.
            let to = Ty { element: Element::Bf16, shape: shape@ };
            assert(old(b).type_of(coded).shape == shape@);
            assert(b.has(made) && b.type_of(made) == to);
            assert forall|z: KeptSizes|
                z.right() && z.codes == codes && z.group == group && shape@ == seq![
                    (z.many * z.places) as u64,
                    z.wide,
                ] implies #[trigger] are_scales(b.m(made), row, z) by {
                let sizes = (codes, group, groups);
                lemma_scales_of_shape(row, (there, b.m(power)), b.m(made), shape@, sizes, z);
            }
        }
    }
    Ok(made)
}

/// The `codes` first numbers of each row of `first`, `[rows, wide]`, and behind them those of
/// `lines`, `[rows, wide - codes]`, all in bf16.
fn joined_of(
    b: &mut ModuleBuilder,
    (first, lines): (Val, Val),
    (rows, codes, wide): (u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(first) && old(b).has(lines) && old(b).type_of(first) == (Ty {
            element: Element::Bf16,
            shape: seq![rows, wide],
        }) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            Ty { element: Element::Bf16, shape: seq![rows, wide] },
            joined_lines((old(b).m(first), old(b).m(lines)), (rows, codes, wide)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let nothing = b.constant(Number::Int(0), Element::Bf16, &[rows, codes])?;
    let ghost mid = *b;
    let last = b.concatenate(&[nothing, lines], 1)?;
    let place = b.iota(Element::I32, &[rows, wide], 1)?;
    let is_coded = is(b, place, Order::Lt, codes as i64)?;
    let keys = b.select(is_coded, first, last)?;
    proof {
        let line = Ty { element: Element::Bf16, shape: seq![rows, wide] };
        if old(b).wf() && old(b).has(first) && old(b).has(lines) && old(b).type_of(first) == line {
            assert([rows, wide]@ =~= seq![rows, wide] && [rows, codes]@ =~= seq![rows, codes]);
            assert([nothing, lines]@.map_values(|p: Val| mid.m(p)) =~= seq![
                mid.m(nothing),
                mid.m(lines),
            ]);
            assert(b.type_of(last) == line);
            assert(b.m(last) == means::concatenate(1, seq![b.m(nothing), b.m(lines)], line));
            assert(b.m(keys) == joined_lines((b.m(first), b.m(lines)), (rows, codes, wide)));
        }
    }
    Ok(keys)
}

/// The kept rows `coded`, `[M, K, wide]` in u8, and `turned`, `[M, K, wide - codes]`, the bits of
/// bf16 numbers: each row's numbers, `[M, K, wide]` in bf16, and `[M, K]`, whether it is a row of
/// which a number was none. Of such a one the numbers say nothing. In the bytes stand `codes` codes
/// and a power of two for each `group` of them.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn window_rows(
    b: &mut ModuleBuilder,
    coded: Val,
    turned: Val,
    (codes, group): (u64, u64),
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(made) ==> rows_made(
            (*old(b), *final(b)),
            (coded, turned),
            (codes, group),
            made,
        )),
{
    let ghost (was, given) = (*b, (coded, turned));
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(coded) || !b.knows(turned) {
        return refuse("no value of the module");
    }
    let (shape, behind) = (slice_to_vec(b.shape(coded)), slice_to_vec(b.shape(turned)));
    if shape.len() != 3 || behind.len() != 3 || behind[0] != shape[0] || behind[1] != shape[1] {
        return refuse("no bytes and turned numbers for each kept row");
    }
    if !matches!(b.element(coded), Element::U8) || !matches!(b.element(turned), Element::U16) {
        return refuse("codes that are no bytes, or turned numbers that are no bits");
    }
    let wide = shape[2];
    if wide > i32::MAX as u64 || codes == 0 || codes > wide || behind[2] != wide - codes || group
        == 0 || codes % group != 0 || codes / group > wide - codes {
        return refuse("a row without its codes, their powers of two or its turned numbers");
    }
    let rows = match shape[0].checked_mul(shape[1]) {
        Some(rows) => rows,
        None => return refuse("more rows than there are numbers"),
    };

    // One list of rows, as the memory has them: else the compiler turns the bytes.
    let row = b.reshape(coded, &[rows, wide])?;
    let sick = is_sick(b, row, (codes, codes / group))?;
    let numbers = numbers_of(b, row)?;
    let scales = scales_of(b, row, (codes, group))?;
    let ghost z = KeptSizes { many: shape@[0], places: shape@[1], wide, codes, group };
    proof {
        if was.wf() {
            assert([rows, wide]@ =~= seq![rows, wide]);
            assert(rows == z.many * z.places && (z.many * z.places) as u64 == rows);
            assert(b.type_of(row).shape == seq![(z.many * z.places) as u64, z.wide]);
            // The codes are whole groups, so a group is no longer than they.
            if group > codes {
                vstd::arithmetic::div_mod::lemma_small_mod(codes as nat, group as nat);
            }
            assert(group <= codes);
            assert(z.groups() == codes / group);
            assert(z.right());
            assert(are_scales(b.m(scales), b.m(row), z));
            assert(are_codes(b.m(numbers), b.m(row)));
        }
    }
    let first = b.binary(BinaryOperation::Multiply, numbers, scales)?;

    let turned = b.bits_as(turned, Element::Bf16)?;
    let turned = b.reshape(turned, &[rows, wide - codes])?;
    let ghost lines = turned;
    let keys = joined_of(b, (first, turned), (rows, codes, wide))?;
    let ghost all = keys;
    let keys = b.reshape(keys, &shape)?;

    let ghost by_row = sick;
    let sick = b.reshape(sick, &[shape[0], shape[1]])?;
    proof {
        if was.wf() {
            let behind_codes = (wide - codes) as u64;
            assert(shape@ =~= seq![z.many, z.places, wide]);
            assert(behind@ =~= seq![z.many, z.places, behind_codes]);
            assert([rows, wide]@ =~= seq![rows, wide]);
            assert([rows, behind_codes]@ =~= seq![rows, behind_codes]);
            assert([rows, codes]@ =~= seq![rows, codes]);
            assert([shape@[0], shape@[1]]@ =~= seq![z.many, z.places]);
            assert(seq![rows, wide].len() != shape@.len() && seq![rows, behind_codes].len()
                != shape@.len() && seq![rows].len() != seq![z.many, z.places].len());
            let line = Ty { element: Element::Bf16, shape: seq![rows, wide] };
            assert(b.type_of(first) == line);
            assert(b.m(first) == means::binary(
                BinaryOperation::Multiply,
                b.m(numbers),
                b.m(scales),
                line,
            ));
            was.lemma_typed_as(given.0);
            was.lemma_typed_as(given.1);
            b.lemma_typed_as(by_row);
            let v = KeptValues {
                coded: was.m(given.0),
                turned: was.m(given.1),
                row: b.m(row),
                numbers: b.m(numbers),
                scales: b.m(scales),
                lines: b.m(lines),
                all: b.m(all),
                keys: b.m(keys),
            };
            assert(v.all == joined_by((v.numbers, v.scales, v.lines), (rows, codes, wide)));
            let (whole, tail) = (
                Ty { element: Element::U8, shape: seq![z.many, z.places, wide] },
                Ty { element: Element::U16, shape: seq![z.many, z.places, behind_codes] },
            );
            assert(was.type_of(given.0) == whole && was.type_of(given.1) == tail);
            assert(v.row == means::reshape(
                v.coded,
                Ty { element: Element::U8, shape: seq![rows, wide] },
            ));
            assert(are_codes(v.numbers, v.row) && are_scales(v.scales, v.row, z));
            assert(v.lines == means::reshape(
                means::bits_as(v.turned, Ty { element: Element::Bf16, shape: tail.shape }),
                Ty { element: Element::Bf16, shape: seq![rows, behind_codes] },
            ));
            assert(v.keys == means::reshape(
                v.all,
                Ty { element: Element::Bf16, shape: whole.shape },
            ));
            assert(v.come_so(z, rows));
            v.lemma_kept(z, rows, (b.m(by_row), b.m(sick)));
        }
    }
    Ok((keys, sick))
}

/// The entries of closed blocks, a row of the kept form each, in pages.
#[derive(Clone, Copy, Debug)]
pub struct Entries {
    /// The bytes, `wide` an entry, in u8.
    pub coded: Val,
    /// The bits of the turned numbers, `wide - codes` an entry, in u16.
    pub turned: Val,
    /// So many entries a page.
    pub page: u64,
    /// So many bytes an entry.
    pub wide: u64,
    /// So many of them are codes.
    pub codes: u64,
    /// So many codes share a power of two.
    pub group: u64,
}

/// The values of a piece, run by run.
pub(crate) open spec fn in_runs(p: BlockPiece, b: ModuleBuilder) -> spec_fn(RunStart) -> PieceAt {
    |w: RunStart| p.at(b, w)
}

impl Entries {
    /// The sizes of what is taken by the lists `at` out of these `pages`.
    pub(crate) open spec fn taken_sizes(self, b: ModuleBuilder, pages: Val, at: Val) -> TakenSizes {
        TakenSizes {
            rows: b.type_of(at).shape[0],
            most: b.type_of(at).shape[1],
            pages: b.type_of(pages).shape[1],
            page: self.page,
            wide: self.wide,
            codes: self.codes,
            group: self.group,
        }
    }

    /// What is given for it, of a pool of so many lines.
    pub(crate) open spec fn taken_of(
        self,
        b: ModuleBuilder,
        pages: Val,
        (at, counts): (Val, Val),
        lines: int,
    ) -> TakenValues {
        TakenValues {
            pools: (b.m(self.coded), b.m(self.turned)),
            lines,
            pages: b.m(pages),
            at: b.m(at),
            counts: b.m(counts),
        }
    }

    /// Both arrays have so many lines.
    pub(crate) open spec fn has_lines(self, b: ModuleBuilder, lines: int) -> bool {
        lines <= b.type_of(self.coded).shape[0] * self.page && lines <= b.type_of(
            self.turned,
        ).shape[0] * self.page
    }
}

/// Of the places `at`, `[rows, most]` in i32: whether there is an entry, and its line among the
/// entries of all rows' pages, `own` a row. Where there is none its first entry is named, and not
/// read.
fn lines_of_places(
    b: &mut ModuleBuilder,
    at: Val,
    (rows, most, own): (u64, u64, u64),
    Ghost(s): Ghost<TakenSizes>,
) -> (r: Result<(Val, Val), EmitError>)
    requires
        s.rows == rows && s.most == most && s.own() == own,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(at) && old(b).type_of(at).shape == seq![rows, most] ==> (
        r matches Ok((there, line)) ==> {
            &&& old(b).type_of(at) == s.listed(Element::I32)
            &&& final(b).has_as(there, s.listed(Element::Bool), places_there(s, old(b).m(at)))
            &&& final(b).has_as(line, s.listed(Element::I32), line_of_places(s, old(b).m(at)))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = [rows, most];
    proof {
        assert(shape@ =~= seq![rows, most]);
    }
    let there = is(b, at, Order::Ge, 0)?;
    let entry = with(b, BinaryOperation::Maximum, at, 0)?;
    let row = b.iota(Element::I32, &shape, 0)?;
    let before = with(b, BinaryOperation::Multiply, row, own as i64)?;
    let line = b.binary(BinaryOperation::Add, before, entry)?;
    Ok((there, line))
}

/// Which places each row sees, `[rows, 1, most]`: those with an entry, `there`, of a row that
/// asks, which `counts`, `[rows, 1]`, says.
fn places_seen(
    b: &mut ModuleBuilder,
    (counts, there): (Val, Val),
    (rows, most): (u64, u64),
    Ghost(s): Ghost<TakenSizes>,
    Ghost(x): Ghost<TakenValues>,
) -> (r: Result<Val, EmitError>)
    requires
        s.rows == rows && s.most == most,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(counts) && old(b).type_of(counts).shape == seq![rows, 1u64]
            && old(b).m(counts) == x.counts && old(b).has_as(
            there,
            s.listed(Element::Bool),
            places_there(s, x.at),
        ) ==> (r matches Ok(v) ==> {
            &&& old(b).type_of(counts).element is Bool
            &&& final(b).has_as(
                v,
                Ty { element: Element::Bool, shape: seq![rows, 1, most] },
                seen_places(s, x),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = [rows, most];
    proof {
        assert(shape@ =~= seq![rows, most]);
        assert([rows]@ =~= seq![rows] && [0usize]@ =~= seq![0usize]);
        assert([rows, 1, most]@ =~= seq![rows, 1u64, most]);
        assert(seq![rows, 1u64].len() != seq![rows].len());
        assert(seq![rows, most].len() != seq![rows, 1u64, most].len());
    }
    let asks = b.reshape(counts, &[rows])?;
    let asks = b.broadcast(asks, &shape, &[0])?;
    let no = b.constant(Number::Int(0), Element::Bool, &shape)?;
    let sees = b.select(asks, there, no)?;
    b.reshape(sees, &[rows, 1, most])
}

/// The entries that single rows have taken: `at`, `[M, K]` in i32, has the place of each among the
/// entries of the row's own `pages`, `[M, P]`, and -1 where there is none. `counts`, `[M, 1]`, says
/// which rows ask at all.
///
/// The pages come whole and the entries are taken out of them: a chip fetches a page from its large
/// memory in the time of one entry, and has the pages in the fast one.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn taken(b: &mut ModuleBuilder, of: Entries, pages: Val, (at, counts): (Val, Val)) -> (r:
    Result<BlockPiece, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(p) ==> {
            let s = of.taken_sizes(*old(b), pages, at);
            &&& p.there(*final(b)) && s.fit() && 0 < s.page && p.marked is Some
            &&& final(b).type_of(p.keys) == (Ty {
                element: Element::Bf16,
                shape: seq![s.rows, s.most, s.wide],
            })
            &&& final(b).type_of(p.sees) == (Ty {
                element: Element::Bool,
                shape: seq![s.rows, 1, s.most],
            })
            &&& forall|lines: int| #[trigger]
                of.has_lines(*old(b), lines) ==> takes_listed(
                    s,
                    of.taken_of(*old(b), pages, (at, counts), lines),
                    in_runs(p, *final(b)),
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost (was, s) = (*b, of.taken_sizes(*b, pages, at));
    if !b.knows(at) || !b.knows(pages) || !b.knows(counts) || !b.knows(of.coded) || !b.knows(
        of.turned,
    ) {
        return refuse("no value of the module");
    }
    let (shape, held) = (slice_to_vec(b.shape(at)), slice_to_vec(b.shape(pages)));
    if shape.len() != 2 || held.len() != 2 || held[0] != shape[0] || of.codes > of.wide {
        return refuse("no pages for each row that has taken entries");
    }
    if !crate::builder::same_shape(b.shape(counts), &[shape[0], 1]) {
        return refuse("no word for each row whether it asks");
    }
    let (rows, most, behind) = (shape[0], shape[1], of.wide - of.codes);
    let own = match held[1].checked_mul(of.page) {
        Some(own) => own,
        None => return refuse("more entries than there are numbers"),
    };
    let all = match rows.checked_mul(own) {
        Some(all) if all <= i32::MAX as u64 => all,
        _ => return refuse("more entries than an i32 counts"),
    };
    proof {
        if was.wf() {
            assert(shape@ =~= seq![rows, most] && was.type_of(at).shape =~= seq![rows, most]);
            assert([all, of.wide]@ =~= seq![all, of.wide] && [all, behind]@ =~= seq![all, behind]);
            assert(was.type_of(counts).shape =~= seq![rows, 1u64]);
            assert(seq![rows, own, of.wide].len() != seq![all, of.wide].len());
            assert(shape@ + seq![all, of.wide].skip(1) =~= seq![rows, most, of.wide]);
            assert(shape@ + seq![all, behind].skip(1) =~= seq![rows, most, behind]);
        }
    }
    let coded = whole_pages(b, of.coded, pages, (of.page, of.wide))?;
    let ghost in_bytes = coded;
    let coded = b.reshape(coded, &[all, of.wide])?;
    let turned = whole_pages(b, of.turned, pages, (of.page, behind))?;
    let ghost in_bits = turned;
    let turned = b.reshape(turned, &[all, behind])?;

    let (there, line) = lines_of_places(b, at, (rows, most, own), Ghost(s))?;
    let coded = b.take_rows(coded, line)?;
    let turned = b.take_rows(turned, line)?;
    let ghost out = (b.m(coded), b.m(turned));
    let (keys, marked) = window_rows(b, coded, turned, (of.codes, of.group))?;

    let ghost given = of.taken_of(was, pages, (at, counts), 0);
    let sees = places_seen(b, (counts, there), (rows, most), Ghost(s), Ghost(given))?;
    let made = BlockPiece { keys, sees, marked: Some(marked) };
    proof {
        if was.wf() {
            was.lemma_typed_as(counts);
            b.lemma_typed_as(in_bytes);
            b.lemma_typed_as(in_bits);
            b.lemma_typed_as(keys);
            let y = TakenWay {
                fetched: (b.m(in_bytes), b.m(in_bits)),
                keys: b.m(keys),
                marked: b.m(marked),
            };
            assert forall|lines: int| #[trigger] of.has_lines(was, lines) implies takes_listed(
                s,
                of.taken_of(was, pages, (at, counts), lines),
                in_runs(made, *b),
            ) by {
                let x = of.taken_of(was, pages, (at, counts), lines);
                let (one, two) = (
                    was.type_of(of.coded).shape[0] * of.page,
                    was.type_of(of.turned).shape[0] * of.page,
                );
                let read = (x.pages, y.fetched.0);
                lemma_fewer_lines(s.read(), (x.pools.0, s.wide as int, one), read, lines);
                let read = (x.pages, y.fetched.1);
                lemma_fewer_lines(s.read(), (x.pools.1, s.behind() as int, two), read, lines);
                assert(out.0 == y.coded(s, x) && out.1 == y.turned(s, x));
                assert(y.comes_so(s, x));
                lemma_takes_listed(s, x, y);
                assert(b.m(sees) == seen_places(s, x) && seen_places(s, x) == seen_places(
                    s,
                    given,
                ));
                assert(in_runs(made, *b) =~= y.piece(s, x));
            }
        }
    }
    Ok(made)
}

/// The entries of the `pages`, `[M, P]`, that the rows of each group have taken: bit `i` of
/// `words[g, r, p]`, `[M, B, P]` in u32, says of row `r` whether it reads entry `i` of page `p`.
/// `counts`, `[M, B]`, says which rows are of the group. Each entry is made numbers once, for all
/// rows of its group.
///
/// # Errors
/// Shapes that do not fit, or pages of another size than a word has bits.
pub(crate) fn by_truths(
    b: &mut ModuleBuilder,
    of: Entries,
    pages: Val,
    (words, counts): (Val, Val),
) -> (r: Result<BlockPiece, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && KeptForm::of_entries(of).there(*old(b), of.wide) ==> (r matches Ok(p) ==> {
            let (at, pages_of) = (old(b).type_of(words).shape, old(b).type_of(pages).shape);
            let all = old(b).type_of(of.coded).shape[0] as int;
            let entries = (at[2] * 32) as u64;
            &&& of.page == 32 && at.len() == 3 && at[0] * at[1] <= u64::MAX && at[2] * 32
                <= u64::MAX && pages_of == seq![at[0], at[2]] && old(b).has(pages)
            &&& old(b).has(words) && old(b).type_of(words) == (Ty {
                element: Element::U32,
                shape: seq![at[0], at[1], at[2]],
            })
            &&& old(b).has(counts)
            &&& p.there(*final(b)) && final(b).type_of(p.keys) == (Ty {
                element: Element::Bf16,
                shape: seq![at[0], entries, of.wide],
            })
            &&& final(b).type_of(p.sees) == (Ty {
                element: Element::Bool,
                shape: seq![at[0], at[1], entries],
            })
            &&& p.marked matches Some(v) ==> final(b).type_of(v) == (Ty {
                element: Element::Bool,
                shape: seq![at[0], entries],
            })
            &&& gives_kept_rows(
                (old(b).m(pages), final(b).m(p.keys), value_of(*final(b), p.marked)),
                (KeptForm::of_entries(of).lines(*old(b), of.wide), all * of.page),
                (at[0], at[2], of.page, of.wide),
            )
            &&& sees_by_truths(
                (old(b).m(words), old(b).m(counts)),
                final(b).m(p.sees),
                (at[0], at[1], at[2]),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (shape, held) = (slice_to_vec(b.shape(words)), slice_to_vec(b.shape(pages)));
    if of.page != 32 || shape.len() != 3 || of.codes > of.wide {
        return refuse("no word of 32 truths for each page and row");
    }
    if held.len() != 2 || held[0] != shape[0] || held[1] != shape[2] {
        return refuse("no pages for each group of rows");
    }
    let (rows, own) = match (shape[0].checked_mul(shape[1]), shape[2].checked_mul(of.page)) {
        (Some(rows), Some(own)) => (rows, own),
        _ => return refuse("more entries than there are numbers"),
    };
    if !b.knows(words) || !b.knows(counts) || !matches!(b.element(words), Element::U32) {
        return refuse("no words of truths, or no word for each row whether it asks");
    }
    let ghost was = *b;
    let (keys, marked) = kept_rows(b, KeptForm::entries(of), pages, (of.page, of.wide))?;
    let ghost read = *b;

    let ghost given = counts;
    let lines = b.reshape(words, &[rows, shape[2]])?;
    let on = opened(b, lines)?;
    let all = [shape[0], shape[1], own];
    let on = b.reshape(on, &all)?;
    let counts = b.broadcast(counts, &all, &[0, 1])?;
    let no = b.constant(Number::Int(0), Element::Bool, &all)?;
    let sees = b.select(counts, on, no)?;
    proof {
        if was.wf() && KeptForm::of_entries(of).there(was, of.wide) {
            let sizes = (shape@[0], shape@[1], shape@[2]);
            assert([rows, shape@[2]]@ =~= seq![rows, shape@[2]]);
            assert(all@ =~= seq![shape@[0], shape@[1], own]);
            assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
            assert(was.type_of(words).shape =~= seq![shape@[0], shape@[1], shape@[2]]);
            assert(held@ =~= seq![shape@[0], shape@[2]]);
            was.lemma_typed_as(words);
            lemma_sees_by_truths((was.m(words), was.m(given)), sizes);
            assert(b.m(sees) == sees_by((was.m(words), was.m(given)), sizes));
            assert(value_of(read, marked) == value_of(*b, marked));
        }
    }
    Ok(BlockPiece { keys, sees, marked })
}

} // verus!
