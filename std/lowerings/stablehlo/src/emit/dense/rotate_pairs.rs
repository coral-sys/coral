//! Rotary position in the form that pairs neighbours.
use super::super::{have_all, OperatorInput};
#[cfg(verus_keep_ghost)]
use super::super::{all_had, meanings};
use super::{exact_enough, format, in_format, refuse, row_value, times};
use crate::builder::ModuleBuilder;
use crate::ir::{BinaryOperation, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::proofs::{moves::as_rows, norm::*, rotate::*, rotate_pairs::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::rotate::RotatePairs;
use vstd::prelude::*;

verus! {

/// The pairs `side`, an array of `shape`, both numbers of each times the row's factor for the
/// pair. `sizes`: the rows, the places and the factors of all places of a row.
fn by_pair_angles(
    b: &mut ModuleBuilder,
    side: Val,
    factors: OperatorInput,
    shape: &[u64; 4],
    sizes: (u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        forall|s: HeadRows|
            old(b).wf() && old(b).has(side) && old(b).type_of(side) == #[trigger] pairs_ty(s)
                && heads_count(s) && shape@ == pairs_ty(s).shape && sizes == (
                s.rows,
                s.places,
                (s.places * (s.dim as int / 2)) as u64,
            ) ==> (r matches Ok(v) ==> {
                &&& factors is Rows && old(b).has(factors.val())
                &&& old(b).type_of(factors.val()).shape == rows_of(
                    s.rows,
                    s.places,
                    (s.dim as int / 2) as u64,
                )
                &&& final(b).has(v) && final(b).type_of(v) == pairs_ty(s)
                &&& times_pair_angles(final(b).m(v), old(b).m(side), old(b).m(factors.val()), s)
            }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let given = row_value(b, "rotate-pairs", factors, sizes.0, sizes.2)?;
    let same = exact_enough(b, given)?;
    let ghost m_same = b.m(same);
    let lines = b.reshape(same, &[shape[0], shape[2]])?;
    let ghost m_lines = b.m(lines);
    let all = b.broadcast(lines, shape, &[0, 2])?;
    let made = b.binary(BinaryOperation::Multiply, side, all)?;
    proof {
        assert forall|s: HeadRows|
            was.wf() && was.has(side) && was.type_of(side) == #[trigger] pairs_ty(s) && heads_count(
                s,
            ) && shape@ == pairs_ty(s).shape && sizes == (
                s.rows,
                s.places,
                (s.places * (s.dim as int / 2)) as u64,
            ) implies {
            &&& was.type_of(given).shape == rows_of(s.rows, s.places, (s.dim as int / 2) as u64)
            &&& b.has(made) && b.type_of(made) == pairs_ty(s)
            &&& times_pair_angles(b.m(made), was.m(side), was.m(given), s)
        } by {
            let half = (s.dim as int / 2) as u64;
            assert([shape@[0], shape@[2]]@ =~= seq![shape@[0], shape@[2]]);
            assert([0usize, 2usize]@ =~= seq![0usize, 2usize]);
            assert(rows_of(s.rows, s.places, half) =~= seq![sizes.0, sizes.2]);
            was.lemma_typed_as(given);
            b.lemma_typed_as(same);
            b.lemma_typed_as(lines);
            lemma_times_pair_angles(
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

/// The pairs `x` with the two of each changed over, the one that comes to the front negated.
fn pairs_across(b: &mut ModuleBuilder, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        forall|s: HeadRows|
            old(b).wf() && old(b).has(x) && old(b).type_of(x) == #[trigger] pairs_ty(s)
                && s.dim as int % 2 == 0 ==> (r matches Ok(v) ==> {
                &&& final(b).has(v) && final(b).type_of(v) == pairs_ty(s)
                &&& pairs_crossed(final(b).m(v), old(b).m(x), s)
            }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let first = b.slice(x, 3, 0, 1)?;
    let second = b.slice(x, 3, 1, 2)?;
    let second = b.unary(UnaryOperation::Negate, second)?;
    let ghost before = *b;
    let made = b.concatenate(&[second, first], 3)?;
    proof {
        assert forall|s: HeadRows|
            was.wf() && was.has(x) && was.type_of(x) == #[trigger] pairs_ty(s) && s.dim as int % 2
                == 0 implies {
            &&& b.has(made) && b.type_of(made) == pairs_ty(s)
            &&& pairs_crossed(b.m(made), was.m(x), s)
        } by {
            lemma_pairs_crossed(was.m(x), s);
            let shape = pairs_ty(s).shape;
            assert(shape.update(3, 1) =~= sides_ty(s).shape);
            let vals = [second, first]@;
            assert(vals =~= seq![second, first]);
            let tys = vals.map_values(|p: Val| before.type_of(p));
            assert(tys =~= seq![sides_ty(s), sides_ty(s)]);
            assert(crate::builder::together(tys, 3) == 2) by {
                reveal_with_fuel(crate::builder::together, 3);
                assert(tys.drop_last() =~= seq![sides_ty(s)]);
                assert(seq![sides_ty(s)].drop_last() =~= Seq::<Ty>::empty());
            }
            assert(sides_ty(s).shape.update(3, 2) =~= shape);
            assert(vals.map_values(|p: Val| before.m(p)) =~= seq![
                before.m(second),
                before.m(first),
            ]);
        }
    }
    Ok(made)
}

/// `coral/rotate-pairs`, words places, heads, dim, format: numbers `2 i` and `2 i + 1` of a head
/// are a pair, turned by angle `i` of the row, of which it has `dim / 2`. They become
/// `x cos - y sin` and `y cos + x sin`, and keep their places.
pub fn rotate_pairs(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![
                rows,
                (words@[0] * (words@[1] * words@[2])) as u64,
            ]
            &&& lowers::<RotatePairs>(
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
        return refuse("rotate-pairs", "not four words and three inputs");
    }
    if !have_all(b, inputs) {
        return refuse("rotate-pairs", "the module has no such value");
    }
    let (places, heads, dim, stored) = (words[0], words[1], words[2], words[3]);
    if dim % 2 != 0 {
        return refuse("rotate-pairs", "a head without pairs");
    }
    let ghost was = *b;
    let ghost s = HeadRows { rows, places, heads, dim };
    let half = dim / 2;
    let length = times("rotate-pairs", &[places, heads, dim])?;
    let angles = times("rotate-pairs", &[places, half])?;
    // The proof's words count a place's numbers, not its angles alone.
    times("rotate-pairs", &[places, dim])?;
    let all = times("rotate-pairs", &[rows, places])?;
    let shape = [all, heads, half, 2];
    proof {
        lemma_head_sizes(places, heads, dim);
        lemma_sizes(places, dim);
        lemma_sizes(places, half);
        lemma_sizes(rows, places);
        reveal(all_had);
        assert(was.has(inputs@[0].val()) && was.has(inputs@[1].val()) && was.has(inputs@[2].val()));
        assert(shape@ =~= pairs_ty(s).shape);
        assert([rows, length]@ =~= head_rows_shape(s));
    }
    let x = row_value(b, "rotate-pairs", inputs[0], rows, length)?;
    let same = exact_enough(b, x)?;
    let ghost m_same = b.m(same);
    let pairs = b.reshape(same, &shape)?;
    let ghost m_pairs = b.m(pairs);
    let across = pairs_across(b, pairs)?;
    let ghost m_across = b.m(across);
    let first = by_pair_angles(b, pairs, inputs[1], &shape, (rows, places, angles))?;
    let ghost m_first = b.m(first);
    let second = by_pair_angles(b, across, inputs[2], &shape, (rows, places, angles))?;
    let ghost m_second = b.m(second);
    let sum = b.binary(BinaryOperation::Add, first, second)?;
    let element = format("rotate-pairs", stored)?;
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
            b.lemma_typed_as(pairs);
            b.lemma_typed_as(result);
            b.lemma_typed_as(made);
            let v = RotateValues {
                x: was.m(in_x),
                cosines: was.m(in_c),
                sines: was.m(in_s),
                same: m_same,
                heads: m_pairs,
                across: m_across,
                first: m_first,
                second: m_second,
                stored: m_stored,
                out: b.m(made),
            };
            let given = (was.type_of(in_x), was.type_of(in_c), was.type_of(in_s));
            assert(pairs_ty(s).shape.len() != head_rows_shape(s).len());
            assert(rotates_pairs(v, s, given, element)) by {
                reveal(rotates_pairs);
            }
            lemma_pairs_rotated(attr_words(words@), s, v, given, element);
            assert(meanings(was, inputs@) =~= as_rows(seq![v.x, v.cosines, v.sines]));
        }
    }
    Ok(made)
}

} // verus!
