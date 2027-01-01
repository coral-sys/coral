//! `coral/lookup-in-block` and `coral/lookup-back`: a table's row that the program finds by the
//! position itself. Nothing is asked of a position, live or dead (`proofs::block_rows`).
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::{flat_value, refuse, row_value};
use crate::builder::ModuleBuilder;
use crate::ir::{BinaryOperation, Element, Number, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_rows::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::entry::{LookupBack, LookupInBlock};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2_unfold, pow2};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// Which power of two `n` is, below 2^31; `None` for a number that is none.
fn power_of_two(n: u64) -> (r: Option<Ghost<nat>>)
    ensures
        r matches Some(k) ==> k@ < 31 && n == pow2(k@) && 0 < n <= i32::MAX,
{
    let mut at: u64 = 1;
    let mut k: u32 = 0;
    proof {
        lemma2_to64();
    }
    while k < 30 && at < n
        invariant
            k <= 30 && at == pow2(k as nat) && 0 < at <= 0x4000_0000,
            k < 30 ==> at <= 0x2000_0000,
            pow2(29) == 0x2000_0000 && pow2(30) == 0x4000_0000,
        decreases 30 - k,
    {
        proof {
            lemma_pow2_unfold((k + 1) as nat);
            if k + 1 < 30 {
                vstd::arithmetic::power2::lemma_pow2_strictly_increases((k + 1) as nat, 30);
                if k + 1 < 29 {
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases((k + 1) as nat, 29);
                }
            }
        }
        at *= 2;
        k += 1;
    }
    if at == n {
        Some(Ghost(k as nat))
    } else {
        None
    }
}

/// An integer type that a position has.
fn counts_positions(e: Element) -> (r: bool)
    ensures
        r == (e is I32 || e is I64),
{
    matches!(e, Element::I32 | Element::I64)
}

/// The place in its block of each number of `x`: its lowest bits.
fn place_in_block(b: &mut ModuleBuilder, x: Val, (block, power): (u64, Ghost<nat>)) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        power@ < 31 && block == pow2(power@) && 0 < block <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && (old(b).type_of(x).element is I32 || old(b).type_of(
            x,
        ).element is I64) ==> (r matches Ok(v) ==> final(b).has(v) && final(b).type_of(v) == old(
            b,
        ).type_of(x) && names(final(b).m(v), old(b).m(x), place_in(block))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let element = b.element(x);
    let shape = slice_to_vec(b.shape(x));
    let lowest = b.constant(Number::Int((block - 1) as i64), element, &shape)?;
    let r = b.binary(BinaryOperation::And, x, lowest);
    proof {
        if r is Ok && old(b).wf() && old(b).has(x) && (old(b).type_of(x).element is I32 || old(
            b,
        ).type_of(x).element is I64) {
            lemma_place_named(old(b).m(x), old(b).type_of(x), block, power@);
        }
    }
    r
}

/// The number of the table's row so many places before each number of `x`. It is held from both
/// sides before the places are taken away: no number on the way is too large.
fn row_further_back(b: &mut ModuleBuilder, x: Val, (entries, width, back): (u64, u64, u64)) -> (r:
    Result<Val, EmitError>)
    requires
        0 < entries && back + entries - 1 <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && (old(b).type_of(x).element is I32 || old(b).type_of(
            x,
        ).element is I64) ==> (r matches Ok(v) ==> final(b).has(v) && final(b).type_of(v) == old(
            b,
        ).type_of(x) && names(
            final(b).m(v),
            old(b).m(x),
            places_back(seq![entries as nat, width as nat, back as nat]),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let element = b.element(x);
    let shape = slice_to_vec(b.shape(x));
    let first = b.constant(Number::Int(back as i64), element, &shape)?;
    let last = b.constant(Number::Int((back + (entries - 1)) as i64), element, &shape)?;
    let from = b.binary(BinaryOperation::Maximum, x, first)?;
    let held = b.binary(BinaryOperation::Minimum, from, last)?;
    let r = b.binary(BinaryOperation::Subtract, held, first);
    proof {
        if r is Ok && old(b).wf() && old(b).has(x) && (old(b).type_of(x).element is I32 || old(
            b,
        ).type_of(x).element is I64) {
            lemma_back_named(old(b).m(x), old(b).type_of(x), (entries, width, back));
        }
    }
    r
}

/// `coral/lookup-in-block`, words block, width: the table's row at the place that each position has
/// in its block.
///
/// # Errors
/// By its name: a block that is no power of two, positions of another type, inputs that do not fit.
pub(crate) fn lookup_in_block(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& words@.len() == 2 && inputs@.len() == 2
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: old(b).type_of(inputs@[1].val()).element,
                shape: seq![rows, words@[1]],
            })
            &&& lowers::<ShapedOp<LookupInBlock>>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let name = "lookup-in-block";
    if words.len() != 2 || inputs.len() != 2 {
        return refuse(name, "not two words and two inputs");
    }
    let (block, width) = (words[0], words[1]);
    let Some(power) = power_of_two(block) else {
        return refuse(name, "a block whose length is no power of two that an i32 counts");
    };
    let ghost was = *b;
    let pos = row_value(b, name, inputs[0], rows, 1)?;
    let table = flat_value(b, name, inputs[1], &[block, width])?;
    let element = b.element(pos);
    if !counts_positions(element) {
        return refuse(name, "positions that are no i32 or i64");
    }
    let each = b.reshape(pos, &[rows])?;
    let ghost m_each = b.m(each);
    let named = place_in_block(b, each, (block, power))?;
    let ghost m_named = b.m(named);
    let at = b.convert(named, Element::I32)?;
    let ghost m_at = b.m(at);
    let found = b.take_rows(table, at)?;
    proof {
        if was.wf() {
            let to = (was.type_of(pos), was.type_of(table));
            let s = NamedRows { rows, entries: block, width };
            assert([rows]@ =~= seq![rows] && [block, width]@ =~= seq![block, width]);
            assert(seq![rows] + seq![block, width].skip(1) =~= seq![rows, width]);
            assert(to.0.shape.len() != seq![rows].len());
            was.lemma_typed_as(pos);
            was.lemma_typed_as(table);
            b.lemma_typed_as(at);
            b.lemma_typed_as(found);
            let v = NamedValues {
                pos: was.m(pos),
                table: was.m(table),
                each: m_each,
                named: m_named,
                at: m_at,
                out: b.m(found),
            };
            assert forall|p: int| 0 <= #[trigger] place_in(block)(p) < block by {
                vstd::arithmetic::div_mod::lemma_mod_bound(p, block as int);
            }
            lemma_rows_found(v, s, to, place_in(block));
            lemma_in_block((v.pos, v.table, v.out), s, to);
            assert(attr_words(words@) =~= seq![block as nat, width as nat]);
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(v.pos),
                OperandMeaning::Flat(v.table),
            ]);
        }
    }
    Ok(found)
}

/// `coral/lookup-back`, words entries, width, back: the table's row `back` places before each
/// position, and the first or the last row where that is none of the table's.
///
/// # Errors
/// By its name: a table without a row, or with more than an i32 counts so many places further on;
/// positions of another type, inputs that do not fit.
pub(crate) fn lookup_back(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& words@.len() == 3 && inputs@.len() == 2
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: old(b).type_of(inputs@[1].val()).element,
                shape: seq![rows, words@[1]],
            })
            &&& lowers::<ShapedOp<LookupBack>>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let name = "lookup-back";
    if words.len() != 3 || inputs.len() != 2 {
        return refuse(name, "not three words and two inputs");
    }
    let (entries, width, back) = (words[0], words[1], words[2]);
    if entries == 0 {
        return refuse(name, "a table without a row");
    }
    let most = i32::MAX as u64;
    if back > most || entries > most || back + (entries - 1) > most {
        return refuse(name, "a table of more rows than an i32 counts");
    }
    let ghost was = *b;
    let pos = row_value(b, name, inputs[0], rows, 1)?;
    let table = flat_value(b, name, inputs[1], &[entries, width])?;
    let element = b.element(pos);
    if !counts_positions(element) {
        return refuse(name, "positions that are no i32 or i64");
    }
    let each = b.reshape(pos, &[rows])?;
    let ghost m_each = b.m(each);
    let named = row_further_back(b, each, (entries, width, back))?;
    let ghost m_named = b.m(named);
    let at = b.convert(named, Element::I32)?;
    let ghost m_at = b.m(at);
    let found = b.take_rows(table, at)?;
    proof {
        if was.wf() {
            let to = (was.type_of(pos), was.type_of(table));
            let s = NamedRows { rows, entries, width };
            assert([rows]@ =~= seq![rows] && [entries, width]@ =~= seq![entries, width]);
            assert(seq![rows] + seq![entries, width].skip(1) =~= seq![rows, width]);
            assert(to.0.shape.len() != seq![rows].len());
            was.lemma_typed_as(pos);
            was.lemma_typed_as(table);
            b.lemma_typed_as(at);
            b.lemma_typed_as(found);
            let v = NamedValues {
                pos: was.m(pos),
                table: was.m(table),
                each: m_each,
                named: m_named,
                at: m_at,
                out: b.m(found),
            };
            let ws = seq![entries as nat, width as nat, back as nat];
            assert forall|p: int| 0 <= #[trigger] places_back(ws)(p) < entries by {}
            lemma_rows_found(v, s, to, places_back(ws));
            lemma_back((v.pos, v.table, v.out), s, to, back);
            assert(attr_words(words@) =~= ws);
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(v.pos),
                OperandMeaning::Flat(v.table),
            ]);
        }
    }
    Ok(found)
}

} // verus!
