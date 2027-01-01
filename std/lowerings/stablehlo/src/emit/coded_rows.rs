//! **The bytes of a row that is kept in codes** (`coded`): DeepSeek-V4 keeps the numbers that do
//! not turn as an 8-bit float each and a power of two for every group of them. [`super::rounding`]
//! makes the two as numbers; here they become the bytes that a store has.
//!
//! No float is rounded here: each number is one of the format already, or the row is sick. **Of a
//! sick row, one that was made of a number that is none, every scale's byte is 255,** which names
//! no power of two, and the codes are 0. The numbers that the position turns are kept beside the
//! bytes as they are, and say for themselves where they are none. What is shown of the bytes is of
//! the other rows (`crate::proofs::coded_rows`), and the note that each packing leaves says it.
use crate::builder::ModuleBuilder;
use crate::checked::{
    coded::{CodedNote, CodesNote},
    note::LoweringNote,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{coded_rows::*, norm::lemma_one_line_left, rounding::text::behind};
use super::rounding::{doubling, moved, power};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

/// A row's bytes, each `[rows, ..]` in u8.
#[derive(Clone, Copy, Debug)]
pub struct Coded {
    /// A byte a number.
    pub codes: Val,
    /// A byte a group: `n` for `2^(n - 127)`, and 255 in a sick row.
    pub scales: Val,
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "coded-rows", why })
}

/// The bytes of rows whose rounded numbers are `codes` times the group's of `scales`, `[rows, n]`
/// and `[rows, groups]` in bf16 or f32: every code a number of the format, every scale a power of
/// two from `2^-126` to `2^127`. `row`, `[rows, any]`, is all that a row was made of.
///
/// **A row with a number in `row` that is none is sick**: each of its scales has the byte 255, and
/// its codes are 0. A code or a scale is none only there.
///
/// # Errors
/// Values that are no such rows.
pub(crate) fn coded(b: &mut ModuleBuilder, codes: Val, scales: Val, row: Val) -> (r: Result<
    Coded,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(made) ==> {
            &&& final(b).has(made.codes) && final(b).has(made.scales)
            &&& final(b).type_of(made.codes) == (Ty {
                element: Element::U8,
                shape: old(b).type_of(codes).shape,
            })
            &&& final(b).type_of(made.scales) == (Ty {
                element: Element::U8,
                shape: old(b).type_of(scales).shape,
            })
            &&& packs(
                PackedRows {
                    codes: old(b).m(codes),
                    scales: old(b).m(scales),
                    row: old(b).m(row),
                    code_bytes: final(b).m(made.codes),
                    scale_bytes: final(b).m(made.scales),
                },
                old(b).type_of(codes).shape[0] as int,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    if !b.knows(codes) || !b.knows(scales) || !b.knows(row) {
        return refuse("a value that the module does not have");
    }
    let (n, groups) = (slice_to_vec(b.shape(codes)), slice_to_vec(b.shape(scales)));
    if n.len() != 2 || groups.len() != 2 || n[0] != groups[0] || groups[1] == 0 {
        return refuse("not so many codes and scales for each row");
    }
    let ghost was = *b;
    let rows = n[0];
    let any = none_in(b, row, rows)?;
    let ghost m_any = b.m(any);
    let nothing = b.constant(Number::Int(0), Element::I32, &[rows])?;
    let sick = b.compare(Order::Gt, any, nothing)?;
    let ghost m_sick = b.m(sick);
    proof {
        assert([rows]@ =~= seq![rows]);
    }

    let none = b.constant(Number::Int(0), b.element(codes), n.as_slice())?;
    let well = where_sick(b, sick, none, codes)?;
    let ghost m_well = b.m(well);
    let code_bytes = bytes_of(b, well)?;
    let names = powers(b, scales)?;
    let ghost m_names = b.m(names);
    let mark = b.constant(Number::Int(255), Element::U8, groups.as_slice())?;
    let scale_bytes = where_sick(b, sick, mark, names)?;
    let note = CodedNote { codes, scales, row, code_bytes, scale_bytes };
    proof {
        if was.wf() {
            let v = PackedRows {
                codes: was.m(codes),
                scales: was.m(scales),
                row: was.m(row),
                code_bytes: b.m(code_bytes),
                scale_bytes: b.m(scale_bytes),
            };
            lemma_is_well(m_any, v, rows);
            assert(groups@ =~= seq![rows, groups@[1]]);
            assert(was.type_of(scales).shape == groups@);
            assert forall|w: RunStart|
                (#[trigger] (v.scales)(w)).ty.shape == seq![rows, groups@[1]] by {
                was.lemma_typed(scales, w);
            }
            lemma_packs(v, (m_sick, m_well, m_names), (rows, n@[1], groups@[1]));
            assert(LoweringNote::Coded(note).holds(b.values())) by {
                assert(note.rows(b.values()) == v);
                reveal(CodedNote::holds);
                reveal(LoweringNote::holds);
            }
        }
    }
    b.note(LoweringNote::Coded(note));
    Ok(Coded { codes: code_bytes, scales: scale_bytes })
}

/// The byte of each of `codes`, in bf16 or f32, every one a number of the format or none: the code
/// of none is the byte of that. It leaves the note of them ([`CodesNote`]).
///
/// # Errors
/// Values that are no such numbers.
pub(crate) fn codes_alone(b: &mut ModuleBuilder, codes: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(codes) && final(b).has(v)
            &&& final(b).type_of(v) == (Ty {
                element: Element::U8,
                shape: old(b).type_of(codes).shape,
            })
            &&& are_codes_of(final(b).m(v), old(b).m(codes))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let code_bytes = bytes_of(b, codes)?;
    let note = CodesNote { codes, code_bytes };
    proof {
        reveal(CodesNote::holds);
        reveal(LoweringNote::holds);
    }
    b.note(LoweringNote::Codes(note));
    Ok(code_bytes)
}

/// [`codes_alone`] without its note.
fn bytes_of(b: &mut ModuleBuilder, codes: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(codes) && final(b).has(v)
            &&& final(b).type_of(v) == (Ty {
                element: Element::U8,
                shape: old(b).type_of(codes).shape,
            })
            &&& are_codes_of(final(b).m(v), old(b).m(codes))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(codes) || !matches!(b.element(codes), Element::Bf16 | Element::F32) {
        return refuse("codes that are no numbers of bf16 or f32");
    }
    proof {
        lemma_codes(b.m(codes), b.type_of(codes).shape);
    }
    let codes = b.convert(codes, Element::F8E4M3Fn)?;
    b.bits_as(codes, Element::U8)
}

/// Which entry each row ends, `[rows]` in the type of `slots`: the rows' places among positions,
/// below 0 for one that has none. Entry `e` is of the `block` positions from `block * e` on, so a
/// row at the last of them ends it, and every other row ends none, -1.
///
/// # Errors
/// Places that are no list of integers, or blocks of nothing.
pub fn entries_ended(b: &mut ModuleBuilder, slots: Val, block: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(slots) || !matches!(b.element(slots), Element::I32 | Element::I64) || b.shape(
        slots,
    ).len() != 1 || block == 0 || block > i32::MAX as u64 {
        return refuse("no list of places, or no blocks");
    }
    let (element, rows) = (b.element(slots), slice_to_vec(b.shape(slots)));
    let one = b.constant(Number::Int(1), element, &rows)?;
    let by = b.constant(Number::Int(block as i64), element, &rows)?;
    let behind = b.binary(BinaryOperation::Add, slots, one)?;
    let ended = b.binary(BinaryOperation::Divide, behind, by)?;
    let back = b.binary(BinaryOperation::Multiply, ended, by)?;
    let ends = b.compare(Order::Eq, back, behind)?;
    // A place below 0 comes to 0 or less here, and no entry's number and one does.
    let nothing = b.constant(Number::Int(0), element, &rows)?;
    let there = b.compare(Order::Gt, ended, nothing)?;
    let ends = b.binary(BinaryOperation::And, ends, there)?;
    let entry = b.binary(BinaryOperation::Subtract, ended, one)?;
    let nowhere = b.constant(Number::Int(-1), element, &rows)?;
    b.select(ends, entry, nowhere)
}

/// For each row more than 0 if one of its numbers `x` is none, `[rows]` in i32.
fn none_in(b: &mut ModuleBuilder, x: Val, rows: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I32,
                shape: seq![rows],
            })
            &&& finds_none(final(b).m(v), old(b).m(x), rows)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let bits = match b.element(x) {
        Element::Bf16 => Element::U16,
        Element::F32 => Element::U32,
        _ => return refuse("numbers of neither bf16 nor f32"),
    };
    let shape = slice_to_vec(b.shape(x));
    if shape.len() != 2 || shape[0] != rows || shape[1] == 0 {
        return refuse("not so many numbers for each row");
    }
    let ghost was = *b;
    let ghost n = was.type_of(x).shape[1];
    let own = b.bits_as(x, bits)?;
    let ghost m_own = b.m(own);
    let none = b.is_none(own)?;
    let ghost m_none = b.m(none);
    let ints = b.convert(none, Element::I32)?;
    let ghost m_ints = b.m(ints);
    proof {
        assert([1usize]@ =~= seq![1usize]);
        lemma_one_line_left(rows, n);
        if was.wf() && was.has(x) {
            was.lemma_typed_as(x);
            assert(was.type_of(x).shape =~= seq![rows, n]);
            lemma_finds_none(
                was.m(x),
                (m_own, m_none, m_ints),
                (was.type_of(x).element, bits),
                (rows, n),
            );
        }
    }
    b.reduce(Fold::Maximum, ints, &[1usize])
}

/// `x`, `[rows, n]`, with `instead` in the rows that are `sick`.
fn where_sick(b: &mut ModuleBuilder, sick: Val, instead: Val, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).has(sick) && old(b).has(instead) && old(b).type_of(
            sick,
        ).element is Bool ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(x)
            &&& keeps_the_well(final(b).m(v), old(b).m(x), old(b).m(sick))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let shape = slice_to_vec(b.shape(x));
    let on = b.broadcast(sick, shape.as_slice(), &[0usize])?;
    proof {
        assert([0usize]@ =~= seq![0usize]);
        if was.type_of(sick).element is Bool {
            lemma_keeps_the_well(
                was.m(x),
                was.m(sick),
                was.m(instead),
                (was.type_of(x), Ty { element: was.type_of(sick).element, shape: shape@ }),
            );
        }
    }
    b.select(on, instead, x)
}

/// Part `k` of the 253 halvings from `2^127` down to `2^-126`: each is at most one more than the
/// sum of those behind it.
fn halving(k: usize) -> (r: i64)
    requires
        k < 10,
    ensures
        0 < r <= 60 && halvings(k as int) == halvings(k + 1) + r && r <= halvings(k + 1) + 1,
{
    match k {
        0 => 10,
        1 => 60,
        _ => doubling(k - 2),
    }
}

/// How many halvings the parts from `k` on make.
pub(crate) open spec fn halvings(k: int) -> nat {
    if k <= 0 {
        253
    } else if k == 1 {
        243
    } else {
        behind(k - 2)
    }
}

/// The byte of each power of two of `scales`, `[rows, groups]`: `n` for `2^(n - 127)`, where `n` is
/// from 1 to 254. It is counted how often the scale can be halved down to `2^-126`, so no bits of
/// a float are taken apart; each product is exact, and none is smaller than that.
fn powers(b: &mut ModuleBuilder, scales: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(scales) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::U8,
                shape: old(b).type_of(scales).shape,
            })
            &&& are_names_of(final(b).m(v), old(b).m(scales))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = was.wf() && was.has(scales);
    let shape = slice_to_vec(b.shape(scales));
    let ghost (of, to) = (
        Ty { element: Element::F32, shape: shape@ },
        Ty { element: Element::I32, shape: shape@ },
    );
    let own = b.convert(scales, Element::F32)?;
    let mut now = own;
    let none = b.constant(Number::Int(0), Element::I32, shape.as_slice())?;
    let mut count = none;
    let mut rest: i64 = 253;
    let mut k: usize = 0;
    proof {
        if right {
            lemma_halvings_begin(was.m(scales), b.m(now), to);
        }
    }
    while k < 10
        invariant
            k <= 10 && rest == halvings(k as int),
            was == *old(b) && right == (was.wf() && was.has(scales)),
            of == (Ty { element: Element::F32, shape: shape@ }),
            to == (Ty { element: Element::I32, shape: shape@ }),
            was.wf() ==> b.grows(was),
            right ==> shape@ == was.type_of(scales).shape,
            right ==> {
                &&& b.has(now) && b.has(count) && b.has(none)
                &&& b.type_of(now) == of && b.type_of(count) == to && b.type_of(none) == to
                &&& b.m(none) == means::constant(Number::Int(0), to)
                &&& are_halved(was.m(scales), (b.m(now), b.m(count)), halvings(k as int))
            },
        decreases 10 - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let by = halving(k);
        rest -= by;
        let ghost at = (b.m(now), b.m(count));
        let bound = power(b, (1, rest - 126), Element::F32, shape.as_slice())?;
        let ghost m_bound = b.m(bound);
        let far = b.compare(Order::Gt, now, bound)?;
        let ghost m_far = b.m(far);
        now = moved(b, now, far, -by, Element::F32, shape.as_slice())?;
        let ghost m_now = b.m(now);
        let some = b.constant(Number::Int(by), Element::I32, shape.as_slice())?;
        let more = b.select(far, some, none)?;
        count = b.binary(BinaryOperation::Add, count, more)?;
        proof {
            if right {
                lemma_halvings_step(
                    was.m(scales),
                    at,
                    m_now,
                    (m_bound, m_far),
                    to,
                    (by as nat, rest as nat),
                );
            }
        }
        k += 1;
    }
    let one = b.constant(Number::Int(1), Element::I32, shape.as_slice())?;
    let ghost at = (b.m(now), b.m(count));
    let number = b.binary(BinaryOperation::Add, count, one)?;
    proof {
        if right {
            lemma_scales_named(was.m(scales), at, to);
        }
    }
    b.convert(number, Element::U8)
}

} // verus!
