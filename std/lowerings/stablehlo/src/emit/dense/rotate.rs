//! Rotary position in the form that pairs the two halves of a head.
use super::super::{have_all, OperatorInput};
#[cfg(verus_keep_ghost)]
use super::super::{all_had, meanings};
use super::{exact_enough, format, in_format, refuse, row_value, times};
use crate::builder::ModuleBuilder;
use crate::ir::{BinaryOperation, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::proofs::{moves::as_rows, norm::*, rotate::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::rotate::Rotate;
use vstd::prelude::*;

verus! {

/// The heads `side`, an array of `shape`, each number times the row's factor for it. `sizes`: the
/// rows, the places and the factors of all places of a row.
fn by_angles(
    b: &mut ModuleBuilder,
    side: Val,
    factors: OperatorInput,
    shape: &[u64; 3],
    sizes: (u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let s = HeadRows { rows: sizes.0, places: sizes.1, heads: shape@[1], dim: shape@[2] };
            old(b).wf() && old(b).has(side) && old(b).type_of(side) == heads_ty(s) && heads_count(s)
                && shape@[0] == sizes.0 * sizes.1 && sizes.2 == s.places * s.dim ==> (r matches Ok(
                v,
            ) ==> {
                &&& factors is Rows && old(b).has(factors.val())
                &&& old(b).type_of(factors.val()).shape == rows_of(s.rows, s.places, s.dim)
                &&& final(b).has(v) && final(b).type_of(v) == heads_ty(s)
                &&& times_angles(final(b).m(v), old(b).m(side), old(b).m(factors.val()), s)
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let given = row_value(b, "rotate", factors, sizes.0, sizes.2)?;
    let same = exact_enough(b, given)?;
    let ghost m_same = b.m(same);
    let lines = b.reshape(same, &[shape[0], shape[2]])?;
    let ghost m_lines = b.m(lines);
    let all = b.broadcast(lines, shape, &[0, 2])?;
    let made = b.binary(BinaryOperation::Multiply, side, all)?;
    proof {
        let s = HeadRows { rows: sizes.0, places: sizes.1, heads: shape@[1], dim: shape@[2] };
        if was.wf() && was.has(side) && was.type_of(side) == heads_ty(s) && heads_count(s)
            && shape@[0] == sizes.0 * sizes.1 && sizes.2 == s.places * s.dim {
            assert([shape@[0], shape@[2]]@ =~= seq![shape@[0], shape@[2]]);
            assert([0usize, 2usize]@ =~= seq![0usize, 2usize]);
            assert(shape@ =~= heads_ty(s).shape);
            assert(rows_of(s.rows, s.places, s.dim) =~= seq![sizes.0, sizes.2]);
            was.lemma_typed_as(given);
            b.lemma_typed_as(same);
            b.lemma_typed_as(lines);
            lemma_times_angles(
                SideValues {
                    side: was.m(side),
                    factors: was.m(given),
                    same: m_same,
                    lines: m_lines,
                    out: b.m(made),
                },
                s,
                was.type_of(given),
            );
        }
    }
    Ok(made)
}

/// The heads `x`, an array of `shape`, with the halves of each changed over, the one that comes to
/// the front negated.
fn halves_across(b: &mut ModuleBuilder, x: Val, dim: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        forall|s: HeadRows|
            old(b).wf() && old(b).has(x) && old(b).type_of(x) == #[trigger] heads_ty(s) && s.dim
                == dim && dim as int % 2 == 0 ==> (r matches Ok(v) ==> {
                &&& final(b).has(v) && final(b).type_of(v) == heads_ty(s)
                &&& crossed(final(b).m(v), old(b).m(x), s)
            }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let front = b.slice(x, 2, 0, dim / 2)?;
    let back = b.slice(x, 2, dim / 2, dim)?;
    let back = b.unary(UnaryOperation::Negate, back)?;
    let ghost before = *b;
    let made = b.concatenate(&[back, front], 2)?;
    proof {
        assert forall|s: HeadRows|
            was.wf() && was.has(x) && was.type_of(x) == #[trigger] heads_ty(s) && s.dim == dim
                && dim as int % 2 == 0 implies {
            &&& b.has(made) && b.type_of(made) == heads_ty(s)
            &&& crossed(b.m(made), was.m(x), s)
        } by {
            lemma_crossed(was.m(x), s);
            let shape = heads_ty(s).shape;
            let half = (dim as int / 2) as u64;
            assert(shape.update(2, half) =~= halves_ty(s).shape);
            let vals = [back, front]@;
            assert(vals =~= seq![back, front]);
            let tys = vals.map_values(|p: Val| before.type_of(p));
            assert(tys =~= seq![halves_ty(s), halves_ty(s)]);
            assert(crate::builder::together(tys, 2) == dim) by {
                reveal_with_fuel(crate::builder::together, 3);
                assert(tys.drop_last() =~= seq![halves_ty(s)]);
                assert(seq![halves_ty(s)].drop_last() =~= Seq::<Ty>::empty());
            }
            assert(halves_ty(s).shape.update(2, dim) =~= shape);
            assert(vals.map_values(|p: Val| before.m(p)) =~= seq![before.m(back), before.m(front)]);
        }
    }
    Ok(made)
}

/// `coral/rotate`, words places, heads, dim, format: each head times the row's cosines, plus the
/// head with its halves changed over, the one that comes to the front negated, times the row's
/// sines.
pub fn rotate(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![
                rows,
                (words@[0] * (words@[1] * words@[2])) as u64,
            ]
            &&& lowers::<Rotate>(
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

    if words.len() != 4 || inputs.len() != 3 {
        return refuse("rotate", "not four words and three inputs");
    }
    if !have_all(b, inputs) {
        return refuse("rotate", "the module has no such value");
    }
    let (places, heads, dim, stored) = (words[0], words[1], words[2], words[3]);
    if dim % 2 != 0 {
        return refuse("rotate", "a head without two halves");
    }
    let ghost was = *b;
    let ghost s = HeadRows { rows, places, heads, dim };
    let length = times("rotate", &[places, heads, dim])?;
    let angles = times("rotate", &[places, dim])?;
    let lines = times("rotate", &[rows, places])?;
    proof {
        lemma_head_sizes(places, heads, dim);
        lemma_sizes(places, dim);
        lemma_sizes(rows, places);
        reveal(all_had);
        assert(was.has(inputs@[0].val()) && was.has(inputs@[1].val()) && was.has(inputs@[2].val()));
        assert([lines, heads, dim]@ =~= heads_ty(s).shape);
        assert([rows, length]@ =~= head_rows_shape(s));
    }
    let shape = [lines, heads, dim];
    let x = row_value(b, "rotate", inputs[0], rows, length)?;
    let same = exact_enough(b, x)?;
    let ghost m_same = b.m(same);
    let in_heads = b.reshape(same, &shape)?;
    let ghost m_heads = b.m(in_heads);
    let across = halves_across(b, in_heads, dim)?;
    let ghost m_across = b.m(across);
    let first = by_angles(b, in_heads, inputs[1], &shape, (rows, places, angles))?;
    let ghost m_first = b.m(first);
    let second = by_angles(b, across, inputs[2], &shape, (rows, places, angles))?;
    let ghost m_second = b.m(second);
    let sum = b.binary(BinaryOperation::Add, first, second)?;
    let element = format("rotate", stored)?;
    let result = in_format(b, sum, element)?;
    let ghost m_stored = b.m(result);
    let made = b.reshape(result, &[rows, length])?;
    proof {
        if was.wf() {
            let (in_x, in_c, in_s) = (inputs@[0].val(), inputs@[1].val(), inputs@[2].val());
            was.lemma_typed_as(in_x);
            was.lemma_typed_as(in_c);
            was.lemma_typed_as(in_s);
            b.lemma_typed_as(same);
            b.lemma_typed_as(in_heads);
            b.lemma_typed_as(result);
            b.lemma_typed_as(made);
            let v = RotateValues {
                x: was.m(in_x),
                cosines: was.m(in_c),
                sines: was.m(in_s),
                same: m_same,
                heads: m_heads,
                across: m_across,
                first: m_first,
                second: m_second,
                stored: m_stored,
                out: b.m(made),
            };
            let given = (was.type_of(in_x), was.type_of(in_c), was.type_of(in_s));
            assert(heads_ty(s).shape.len() != head_rows_shape(s).len());
            assert(rotates(v, s, given, element)) by {
                reveal(rotates);
            }
            lemma_rotated(attr_words(words@), s, v, given, element);
            assert(meanings(was, inputs@) =~= as_rows(seq![v.x, v.cosines, v.sines]));
        }
    }
    Ok(made)
}

} // verus!
