//! **The copies of the hidden row** (hyper-connections), as `coral/std/ops/hyper-connections` says
//! them: the weighted sum that a layer's half works on, and the copies behind it. All of it is
//! computed in f32 and rounded once, to the format that the words name.
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::{
    arithmetic::root_factor, exact_enough, flat_value, format, in_format, refuse, row_value,
    sigmoid, times,
};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::builder::together;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::lengths};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::same_numbers,
    experts::places::{lemma_last_of_three, lemma_middle_of_three},
    gated::is_sigmoid,
    hyper::*,
    hyper_levels::*,
    hyper_weights::*,
    moves::copies_shape,
    norm::*,
    rows::*,
};
use crate::proofs::hyper_weights::MatrixSizes;
use crate::meaning::HloMeaning;
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
use vstd::prelude::*;

verus! {

/// `coral/hyper-in`, words copies, width, format: the sum of the copies, each times its weight.
pub fn hyper_in(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[1]]
            &&& lowers::<ShapedOp<HyperIn>>(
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

    const AT: &str = "hyper-in";
    if words.len() != 3 || inputs.len() != 2 {
        return refuse(AT, "not three words and two inputs");
    }
    let (copies, width, stored) = (words[0], words[1], words[2]);
    let all = times(AT, &[copies, width])?;
    let ghost was = *b;
    let ghost z = CopySizes { rows, copies, width };
    let given = row_value(b, AT, inputs[0], rows, all)?;
    let given_weights = row_value(b, AT, inputs[1], rows, copies)?;
    let x = exact_enough(b, given)?;
    let weights = exact_enough(b, given_weights)?;
    let ghost (m_x, m_weights) = (b.m(x), b.m(weights));
    let cube = [rows, copies, width];
    let (each, over): ([usize; 2], [usize; 1]) = ([0, 1], [1]);
    proof {
        lemma_sizes(copies, width);
        lemma_middle_of_three(0, 0, 0);
        assert(cube@ =~= copies_shape(rows, copies, width));
        assert(each@ =~= seq![0usize, 1usize] && over@ =~= seq![1usize]);
        assert(crate::builder::lengths_left(cube@, over@) =~= seq![rows, width]);
        assert(rows_of(rows, copies, width).len() == 2 && cube@.len() == 3);
    }
    let lines = b.reshape(x, &cube)?;
    let open = b.broadcast(weights, &cube, &each)?;
    let weighed_lines = b.binary(BinaryOperation::Multiply, open, lines)?;
    let sum = b.reduce(Fold::Add, weighed_lines, &over)?;
    let element = format(AT, stored)?;
    let made = in_format(b, sum, element)?;
    proof {
        if was.wf() {
            was.lemma_typed_as(given);
            was.lemma_typed_as(given_weights);
            b.lemma_typed_as(x);
            b.lemma_typed_as(made);
            let v = InValues {
                given: (was.m(given), was.m(given_weights)),
                x: m_x,
                weights: m_weights,
                out: b.m(made),
            };
            lemma_hyper_in(
                attr_words(words@),
                v,
                z,
                (was.type_of(given), was.type_of(given_weights), b.type_of(made)),
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(v.given.0),
                OperandMeaning::Rows(v.given.1),
            ]);
        }
    }
    Ok(made)
}

/// Old copy `j` of `x`, for each new copy times its number in row `j` of the matrix `m`.
fn share(
    b: &mut ModuleBuilder,
    (m, x): (Val, Val),
    (rows, copies, width): (u64, u64, u64),
    j: u64,
) -> (r: Result<Val, EmitError>)
    requires
        j < copies && copies * copies <= u64::MAX && copies * width <= u64::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = CopySizes { rows, copies, width };
            old(b).wf() && old(b).has(m) && old(b).has(x) && old(b).type_of(x) == z.all() && old(
                b,
            ).type_of(m) == (Ty { element: Element::F32, shape: rows_of(rows, copies, copies) })
                ==> (r matches Ok(v) ==> final(b).has_as(
                v,
                z.cube(),
                share_of(old(b).m(m), old(b).m(x), z, j as int),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost z = CopySizes { rows, copies, width };
    let cube = [rows, copies, width];
    let (each, along): ([usize; 2], [usize; 2]) = ([0, 1], [0, 2]);
    proof {
        coral_math::index::lemma_block(j as nat, copies as nat, copies as nat);
        coral_math::index::lemma_block(j as nat, copies as nat, width as nat);
        assert(cube@ =~= copies_shape(rows, copies, width));
        assert(each@ =~= seq![0usize, 1usize] && along@ =~= seq![0usize, 2usize]);
        assert(rows_of(rows, copies, copies).update(1, copies) =~= seq![rows, copies]);
        assert(rows_of(rows, copies, width).update(1, width) =~= seq![rows, width]);
    }
    let (first, own) = (j * copies, j * width);
    let numbers = b.slice(m, 1, first, first + copies)?;
    let numbers = b.broadcast(numbers, &cube, &each)?;
    let copy = b.slice(x, 1, own, own + width)?;
    let copy = b.broadcast(copy, &cube, &along)?;
    b.binary(BinaryOperation::Multiply, numbers, copy)
}

/// What all old copies of `x` add to each new copy, by its column of the matrix `m`: one share
/// after the other.
fn old_copies(
    b: &mut ModuleBuilder,
    (m, x): (Val, Val),
    (rows, copies, width): (u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    requires
        1 <= copies && copies * copies <= u64::MAX && copies * width <= u64::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = CopySizes { rows, copies, width };
            old(b).wf() && old(b).has(m) && old(b).has(x) && old(b).type_of(x) == z.all() && old(
                b,
            ).type_of(m) == (Ty { element: Element::F32, shape: rows_of(rows, copies, copies) })
                ==> (r matches Ok(v) ==> {
                &&& final(b).has(v) && final(b).type_of(v) == z.cube()
                &&& mixed_to(final(b).m(v), old(b).m(m), old(b).m(x), z, copies as int)
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost z = CopySizes { rows, copies, width };
    let ghost fits = was.wf() && was.has(m) && was.has(x) && was.type_of(x) == z.all()
        && was.type_of(m) == (Ty { element: Element::F32, shape: rows_of(rows, copies, copies) });
    let ghost (m_m, m_x) = (was.m(m), was.m(x));
    let mut total = share(b, (m, x), (rows, copies, width), 0)?;
    proof {
        lemma_first_share(m_m, m_x, z);
    }
    let mut j: u64 = 1;
    while j < copies
        invariant
            1 <= j <= copies && copies * copies <= u64::MAX && copies * width <= u64::MAX,
            z == (CopySizes { rows, copies, width }) && was == *old(b),
            was.wf() ==> b.grows(was),
            fits ==> was.wf() && b.has_as(x, z.all(), m_x) && b.has_as(
                m,
                Ty { element: Element::F32, shape: rows_of(rows, copies, copies) },
                m_m,
            ),
            fits ==> b.has(total) && b.type_of(total) == z.cube() && mixed_to(
                b.m(total),
                m_m,
                m_x,
                z,
                j as int,
            ),
        decreases copies - j,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let ghost m_total = b.m(total);
        let next = share(b, (m, x), (rows, copies, width), j)?;
        total = b.binary(BinaryOperation::Add, total, next)?;
        proof {
            if fits {
                lemma_next_share(m_total, m_m, m_x, z, j as int);
            }
        }
        j += 1;
    }
    Ok(total)
}

/// `coral/hyper-out`, words copies, width, format: the half's result times each copy's weight, and
/// to each new copy the old ones by its column of the matrix.
pub fn hyper_out(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![
                rows,
                (words@[0] * words@[1]) as u64,
            ]
            &&& lowers::<ShapedOp<HyperOut>>(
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

    const AT: &str = "hyper-out";
    if words.len() != 3 || inputs.len() != 4 {
        return refuse(AT, "not three words and four inputs");
    }
    let (copies, width, stored) = (words[0], words[1], words[2]);
    if copies == 0 {
        return refuse(AT, "no copy");
    }
    let all = times(AT, &[copies, width])?;
    let square = times(AT, &[copies, copies])?;
    let ghost was = *b;
    let ghost z = CopySizes { rows, copies, width };
    let given = (
        row_value(b, AT, inputs[0], rows, width)?,
        row_value(b, AT, inputs[1], rows, all)?,
        row_value(b, AT, inputs[2], rows, copies)?,
        row_value(b, AT, inputs[3], rows, square)?,
    );
    proof {
        lemma_sizes(copies, width);
        lemma_sizes(copies, copies);
    }
    let y = exact_enough(b, given.0)?;
    let x = exact_enough(b, given.1)?;
    let weights = exact_enough(b, given.2)?;
    let matrix = exact_enough(b, given.3)?;
    let ghost (m_y, m_x, m_weights, m_matrix) = (b.m(y), b.m(x), b.m(weights), b.m(matrix));
    let total = old_copies(b, (matrix, x), (rows, copies, width))?;
    let ghost m_total = b.m(total);
    let cube = [rows, copies, width];
    let (each, along): ([usize; 2], [usize; 2]) = ([0, 1], [0, 2]);
    proof {
        assert(cube@ =~= copies_shape(rows, copies, width));
        assert(each@ =~= seq![0usize, 1usize] && along@ =~= seq![0usize, 2usize]);
        assert([rows, all]@ =~= rows_of(rows, copies, width) && cube@.len() == 3);
    }
    let open = b.broadcast(weights, &cube, &each)?;
    let result = b.broadcast(y, &cube, &along)?;
    let own = b.binary(BinaryOperation::Multiply, open, result)?;
    let sum = b.binary(BinaryOperation::Add, own, total)?;
    let lines = b.reshape(sum, &[rows, all])?;
    let element = format(AT, stored)?;
    let made = in_format(b, lines, element)?;
    proof {
        if was.wf() {
            was.lemma_typed_as(given.0);
            was.lemma_typed_as(given.1);
            was.lemma_typed_as(given.2);
            was.lemma_typed_as(given.3);
            b.lemma_typed_as(made);
            let v = OutValues {
                given: (was.m(given.0), was.m(given.1), was.m(given.2), was.m(given.3)),
                f32s: (m_y, m_x, m_weights, m_matrix),
                total: m_total,
                out: b.m(made),
            };
            lemma_hyper_out(
                attr_words(words@),
                v,
                z,
                (
                    was.type_of(given.0),
                    was.type_of(given.1),
                    was.type_of(given.2),
                    was.type_of(given.3),
                ),
                b.type_of(made),
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(v.given.0),
                OperandMeaning::Rows(v.given.1),
                OperandMeaning::Rows(v.given.2),
                OperandMeaning::Rows(v.given.3),
            ]);
        }
    }
    Ok(made)
}

/// `x` in f32, where the products are made: bf16 is widened, which changes no number, f32 stays as
/// it is, and any other format is refused. A model's copies are in bf16 and its matrix in f32, and
/// a product asks for one format.
fn widened(b: &mut ModuleBuilder, at: &'static str, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(x) && (old(b).type_of(x).element is Bf16 || old(b).type_of(
                x,
            ).element is F32)
            &&& final(b).has(v) && same_numbers(final(b).m(v), old(b).m(x))
            &&& final(b).type_of(v) == (Ty {
                element: Element::F32,
                shape: old(b).type_of(x).shape,
            })
        }),
{
    broadcast use ModuleBuilder::lemma_keeps_itself;

    if !matches!(b.element(x), Element::Bf16 | Element::F32) {
        return refuse(at, "copies or a matrix that are neither in bf16 nor in f32");
    }
    exact_enough(b, x)
}

/// The products of the rows `x` with the rows of `f`, over the root of the mean square of `x`. With
/// it what both are in f32.
fn over_the_root(
    b: &mut ModuleBuilder,
    at: &'static str,
    (x, f): (Val, Val),
    (rows, many, all): (u64, u64, u64),
    (over, under): (i64, u64),
) -> (r: Result<(Val, Ghost<(HloMeaning, HloMeaning)>), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).has(f) && old(b).type_of(x).shape == seq![rows, all]
            && old(b).type_of(f).shape == seq![many, all] ==> (r matches Ok(v) ==> {
            let z = LevelSizes { rows, many, all, over, under };
            let (same, wide) = v.1@;
            &&& final(b).has_as(v.0, lines_of(rows, many), inputs_of(z, same, wide))
            &&& typed_as(same, lines_of(rows, all)) && same_numbers(same, old(b).m(x))
            &&& typed_as(wide, lines_of(many, all)) && same_numbers(wide, old(b).m(f))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let (none, along): ([usize; 0], [usize; 1]) = ([], [1]);
    proof {
        lemma_one_line_left(rows, all);
        lemma_one_line_left(many, all);
        assert(none@ =~= Seq::empty() && along@ =~= seq![1usize]);
        assert(none@ + along@ =~= seq![1usize]);
        assert([rows, many]@ =~= seq![rows, many] && [0usize]@ =~= seq![0usize]);
        assert(lengths(seq![rows, all], none@) + seq![rows] + seq![many] =~= seq![rows, many]);
    }
    let same = widened(b, at, x)?;
    let wide = widened(b, at, f)?;
    let ghost (m_same, m_wide) = (b.m(same), b.m(wide));
    proof {
        if was.wf() {
            b.lemma_typed_as(same);
            b.lemma_typed_as(wide);
        }
    }
    let sums = b.dot(same, wide, (&none, &none), (&along, &along), Element::F32)?;
    let factor = root_factor(b, same, rows, all, over, under)?;
    let factor = b.broadcast(factor, &[rows, many], &[0])?;
    let by = b.binary(BinaryOperation::Multiply, sums, factor)?;
    Ok((by, Ghost((m_same, m_wide))))
}

/// The products of the copies with the weight's `many` rows, over the root of the copies' mean
/// square, and the scales and the offsets in f32: what `hyper-weights` and `hyper-last` begin with.
/// `all` is how many numbers the copies of one item have together.
fn read_levels(
    b: &mut ModuleBuilder,
    at: &'static str,
    inputs: &[OperatorInput],
    (rows, many, all): (u64, u64, u64),
    scales: u64,
    (over, under): (i64, u64),
) -> (r: Result<(Val, Val, Val), EmitError>)
    requires
        inputs@.len() == 4,
        (LevelSizes { rows, many, all, over, under }).fit(),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v.0) && final(b).type_of(v.0) == lines_of(rows, many)
            &&& final(b).has(v.1) && final(b).type_of(v.1) == (Ty {
                element: Element::F32,
                shape: seq![scales],
            })
            &&& final(b).has(v.2) && final(b).type_of(v.2) == (Ty {
                element: Element::F32,
                shape: seq![many],
            })
            &&& reads(
                (final(b).m(v.0), final(b).m(v.1), final(b).m(v.2)),
                meanings(*old(b), inputs@),
                LevelSizes { rows, many, all, over, under },
                scales,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost z = LevelSizes { rows, many, all, over, under };
    let x = row_value(b, at, inputs[0], rows, all)?;
    let f = flat_value(b, at, inputs[1], &[many, all])?;
    let given_scale = flat_value(b, at, inputs[2], &[scales])?;
    let given_base = flat_value(b, at, inputs[3], &[many])?;
    proof {
        assert([many, all]@ =~= seq![many, all]);
        assert([scales]@ =~= seq![scales] && [many]@ =~= seq![many]);
    }
    let (by, in_f32) = over_the_root(b, at, (x, f), (rows, many, all), (over, under))?;
    let scale = exact_enough(b, given_scale)?;
    let base = exact_enough(b, given_base)?;
    proof {
        if was.wf() {
            was.lemma_typed_as(x);
            was.lemma_typed_as(f);
            was.lemma_typed_as(given_scale);
            was.lemma_typed_as(given_base);
            let v = LevelValues {
                given: (was.m(x), was.m(f), was.m(given_scale), was.m(given_base)),
                same: in_f32@.0,
                wide: in_f32@.1,
                scale: b.m(scale),
                base: b.m(base),
            };
            assert(b.m(by) == inputs_of(z, in_f32@.0, in_f32@.1));
            v.lemma_reads(
                z,
                scales,
                (was.type_of(x), was.type_of(f), was.type_of(given_scale), was.type_of(given_base)),
            );
            assert(meanings(was, inputs@) =~= v.operands());
        }
    }
    Ok((by, scale, base))
}

/// The three values that [`read_levels`] gives stand in the module, with their types.
spec fn are_read(
    b: ModuleBuilder,
    (by, scale, base): (Val, Val, Val),
    (rows, many, scales): (u64, u64, u64),
) -> bool {
    &&& b.has(by) && b.type_of(by) == lines_of(rows, many)
    &&& b.has(scale) && b.type_of(scale) == (Ty { element: Element::F32, shape: seq![scales] })
    &&& b.has(base) && b.type_of(base) == (Ty { element: Element::F32, shape: seq![many] })
}

/// `n` of these numbers from `from` on, times scale `part`, plus their offsets.
fn level(
    b: &mut ModuleBuilder,
    (by, scale, base): (Val, Val, Val),
    (rows, many, scales): (u64, u64, u64),
    (part, from, n): (u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    requires
        part < scales && from + n <= many,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && are_read(*old(b), (by, scale, base), (rows, many, scales)) ==> (r matches Ok(
            v,
        ) ==> final(b).has_as(
            v,
            lines_of(rows, n),
            level_of((old(b).m(by), old(b).m(scale), old(b).m(base)), rows, (part, from, n)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let to = [rows, n];
    let (no_length, none, last): ([u64; 0], [usize; 0], [usize; 1]) = ([], [], [1]);
    proof {
        assert(to@ =~= seq![rows, n] && last@ =~= seq![1usize]);
        assert(no_length@ =~= Seq::<u64>::empty() && none@ =~= Seq::<usize>::empty());
        assert(seq![rows, many].update(1, n) =~= seq![rows, n]);
        assert(seq![scales].update(0, 1u64) =~= seq![1u64]);
        assert(seq![many].update(0, n) =~= seq![n]);
        assert(seq![1u64].len() == 1 && no_length@.len() == 0);
    }
    let some = b.slice(by, 1, from, from + n)?;
    let one = b.slice(scale, 0, part, part + 1)?;
    let one = b.reshape(one, &no_length)?;
    let one = b.broadcast(one, &to, &none)?;
    let scaled = b.binary(BinaryOperation::Multiply, some, one)?;
    let offsets = b.slice(base, 0, from, from + n)?;
    let offsets = b.broadcast(offsets, &to, &last)?;
    b.binary(BinaryOperation::Add, scaled, offsets)
}

/// Whether an epsilon's two words are a positive quotient of numbers that are kept.
fn is_epsilon(over: u64, under: u64) -> (r: bool)
    ensures
        r ==> 0 < over <= i64::MAX && under > 0,
{
    over != 0 && over <= i64::MAX as u64 && under != 0
}

/// `coral/hyper-last`, words copies, width, two epsilons as numerator and denominator, format: the
/// weights by which the copies behind the last layer are added, `sigmoid(z) + epsilon`.
pub fn hyper_last(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[0]]
            &&& lowers::<ShapedOp<HyperLast>>(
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

    const AT: &str = "hyper-last";
    if words.len() != 7 || inputs.len() != 4 {
        return refuse(AT, "not seven words and four inputs");
    }
    let (copies, width, stored) = (words[0], words[1], words[6]);
    if !is_epsilon(words[2], words[3]) || !is_epsilon(words[4], words[5]) {
        return refuse(AT, "an epsilon that is not positive, or of more digits than are kept");
    }
    let (under_root, more) = ((words[2] as i64, words[3]), (words[4] as i64, words[5]));
    let all = times(AT, &[copies, width])?;
    if all == 0 || all > i64::MAX as u64 {
        return refuse(AT, "no numbers that a mean is taken over");
    }
    proof {
        lemma_sizes(copies, width);
    }
    let ghost was = *b;
    let ghost z = LevelSizes { rows, many: copies, all, over: under_root.0, under: under_root.1 };
    let read = read_levels(b, AT, inputs, (rows, copies, all), 1, under_root)?;
    let ghost v = (b.m(read.0), b.m(read.1), b.m(read.2));
    let z_levels = level(b, read, (rows, copies, 1), (0, 0, copies))?;
    let open = sigmoid(b, z_levels)?;
    let ghost m_open = b.m(open);
    let epsilon = b.constant(Number::Ratio(more.0, more.1), Element::F32, &[rows, copies])?;
    let result = b.binary(BinaryOperation::Add, open, epsilon)?;
    let element = format(AT, stored)?;
    let made = in_format(b, result, element)?;
    proof {
        if was.wf() {
            assert([rows, copies]@ =~= seq![rows, copies]);
            b.lemma_typed_as(made);
            lemma_hyper_last(
                attr_words(words@),
                meanings(was, inputs@),
                z,
                v,
                (m_open, b.m(made)),
                more,
                b.type_of(made),
            );
        }
    }
    Ok(made)
}

/// The matrices `a`, each number over the sum of its column, or of its row, and the epsilon.
fn over_sums(
    b: &mut ModuleBuilder,
    a: Val,
    (rows, copies): (u64, u64),
    (over, under): (i64, u64),
    columns: bool,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = MatrixSizes { rows, copies, over, under };
            old(b).wf() && old(b).has(a) && old(b).type_of(a) == z.cube() ==> (r matches Ok(v)
                ==> final(b).has_as(
                v,
                z.cube(),
                if columns {
                    over_columns(old(b).m(a), z)
                } else {
                    over_rows(old(b).m(a), z)
                },
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (cube, each) = ([rows, copies, copies], [rows, copies]);
    let folded: [usize; 1] = [
        if columns {
            1
        } else {
            2
        },
    ];
    let along: [usize; 2] = [
        0,
        if columns {
            2
        } else {
            1
        },
    ];
    proof {
        lemma_middle_of_three(0, 0, 0);
        lemma_last_of_three(0, 0, 0);
        assert(cube@ =~= copies_shape(rows, copies, copies) && each@ =~= seq![rows, copies]);
        assert(columns ==> folded@ =~= seq![1usize] && along@ =~= seq![0usize, 2usize]);
        assert(!columns ==> folded@ =~= seq![2usize] && along@ =~= seq![0usize, 1usize]);
        assert(crate::builder::lengths_left(cube@, folded@) =~= seq![rows, copies]);
    }
    let sums = b.reduce(Fold::Add, a, &folded)?;
    let epsilon = b.constant(Number::Ratio(over, under), Element::F32, &each)?;
    let sums = b.binary(BinaryOperation::Add, sums, epsilon)?;
    let sums = b.broadcast(sums, &cube, &along)?;
    b.binary(BinaryOperation::Divide, a, sums)
}

/// The softmax of each row of the matrices `x`. Each row's largest number is taken off first, so
/// that no exponential overflows.
fn shares_of_rows(
    b: &mut ModuleBuilder,
    x: Val,
    (rows, copies): (u64, u64),
    z: Ghost<MatrixSizes>,
) -> (r: Result<Val, EmitError>)
    requires
        z@.rows == rows && z@.copies == copies,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x) == z@.cube() ==> (r matches Ok(v)
            ==> final(b).has_as(v, z@.cube(), row_shares(old(b).m(x), z@))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let cube = [rows, copies, copies];
    let (folded, along): ([usize; 1], [usize; 2]) = ([2], [0, 1]);
    proof {
        lemma_last_of_three(0, 0, 0);
        assert(cube@ =~= copies_shape(rows, copies, copies));
        assert(folded@ =~= seq![2usize] && along@ =~= seq![0usize, 1usize]);
        assert(crate::builder::lengths_left(cube@, folded@) =~= seq![rows, copies]);
    }
    let most = b.reduce(Fold::Maximum, x, &folded)?;
    let most = b.broadcast(most, &cube, &along)?;
    let less = b.binary(BinaryOperation::Subtract, x, most)?;
    let parts = b.unary(UnaryOperation::Exponential, less)?;
    let whole = b.reduce(Fold::Add, parts, &folded)?;
    let whole = b.broadcast(whole, &cube, &along)?;
    b.binary(BinaryOperation::Divide, parts, whole)
}

/// The matrices of `numbers`, `[rows, copies * copies]`: the softmax of each row plus the epsilon,
/// over its columns, and then `rounds - 1` rounds, each by rows and by columns.
fn matrices(
    b: &mut ModuleBuilder,
    numbers: Val,
    (rows, copies): (u64, u64),
    (over, under): (i64, u64),
    rounds: u64,
) -> (r: Result<Val, EmitError>)
    requires
        rounds >= 1 && (MatrixSizes { rows, copies, over, under }).fit(),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = MatrixSizes { rows, copies, over, under };
            old(b).wf() && old(b).has(numbers) && old(b).type_of(numbers) == z.flat() ==> (
            r matches Ok(v) ==> {
                let first = begun(means::reshape(old(b).m(numbers), z.cube()), z);
                &&& final(b).has(v) && final(b).type_of(v) == z.cube()
                &&& balances(final(b).m(v), over_columns(first, z), z, (rounds - 1) as nat)
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost z = MatrixSizes { rows, copies, over, under };
    let ghost fits = was.wf() && was.has(numbers) && was.type_of(numbers) == z.flat();
    let cube = [rows, copies, copies];
    proof {
        assert(cube@ =~= copies_shape(rows, copies, copies));
        assert(z.flat().shape.len() == 2 && cube@.len() == 3);
    }
    let x = b.reshape(numbers, &cube)?;
    let shares = shares_of_rows(b, x, (rows, copies), Ghost(z))?;
    let epsilon = b.constant(Number::Ratio(over, under), Element::F32, &cube)?;
    let first = b.binary(BinaryOperation::Add, shares, epsilon)?;
    let mut a = over_sums(b, first, (rows, copies), (over, under), true)?;
    let ghost start = over_columns(begun(means::reshape(was.m(numbers), z.cube()), z), z);
    proof {
        lemma_no_round(start, z);
    }
    let mut n: u64 = 1;
    while n < rounds
        invariant
            1 <= n <= rounds && z.fit() && z == (MatrixSizes { rows, copies, over, under }),
            was == *old(b),
            was.wf() ==> b.grows(was),
            fits ==> was.wf() && b.has(a) && b.type_of(a) == z.cube() && balances(
                b.m(a),
                start,
                z,
                (n - 1) as nat,
            ),
        decreases rounds - n,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        proof {
            if fits {
                b.lemma_typed_as(a);
                lemma_round(b.m(a), start, z, (n - 1) as nat);
            }
        }
        let half = over_sums(b, a, (rows, copies), (over, under), false)?;
        a = over_sums(b, half, (rows, copies), (over, under), true)?;
        n += 1;
    }
    proof {
        if fits {
            b.lemma_typed_as(a);
            lemma_behind_a_barrier(b.m(a), start, z, (rounds - 1) as nat);
        }
    }
    // The compiler makes one division of all rounds, by the product of their sums spread over the
    // matrix. A change of the matrix' shape behind it goes up in front of that product, and then
    // the spreads of 28 sums stand alone, each an operation of its own. It does not pass a barrier.
    b.barrier(a)
}

/// The weights that the copies are read by: the sigmoid of the first `copies` numbers plus the
/// epsilon. With them the sigmoid itself.
fn opened_weights(
    b: &mut ModuleBuilder,
    read: (Val, Val, Val),
    (rows, many, copies): (u64, u64, u64),
    (over, under): (i64, u64),
) -> (r: Result<(Val, Ghost<HloMeaning>), EmitError>)
    requires
        copies <= many,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && are_read(*old(b), read, (rows, many, 3)) ==> (r matches Ok(v) ==> {
            let to = lines_of(rows, copies);
            let given = (old(b).m(read.0), old(b).m(read.1), old(b).m(read.2));
            &&& final(b).has_as(v.0, to, opened(v.1@, (over, under), to))
            &&& is_sigmoid(v.1@, level_of(given, rows, (0, 0, copies)))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let numbers = level(b, read, (rows, many, 3), (0, 0, copies))?;
    let open = sigmoid(b, numbers)?;
    let ghost m_open = b.m(open);
    proof {
        assert([rows, copies]@ =~= seq![rows, copies]);
    }
    let epsilon = b.constant(Number::Ratio(over, under), Element::F32, &[rows, copies])?;
    let made = b.binary(BinaryOperation::Add, open, epsilon)?;
    Ok((made, Ghost(m_open)))
}

/// The weights that the half's result is added by: twice the sigmoid of the next `copies` numbers.
/// With them the sigmoid itself.
fn doubled_weights(
    b: &mut ModuleBuilder,
    read: (Val, Val, Val),
    (rows, many, copies): (u64, u64, u64),
) -> (r: Result<(Val, Ghost<HloMeaning>), EmitError>)
    requires
        2 * copies <= many,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && are_read(*old(b), read, (rows, many, 3)) ==> (r matches Ok(v) ==> {
            let to = lines_of(rows, copies);
            let given = (old(b).m(read.0), old(b).m(read.1), old(b).m(read.2));
            &&& final(b).has_as(v.0, to, twice(v.1@, to))
            &&& is_sigmoid(v.1@, level_of(given, rows, (1, copies, copies)))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let numbers = level(b, read, (rows, many, 3), (1, copies, copies))?;
    let open = sigmoid(b, numbers)?;
    let ghost m_open = b.m(open);
    proof {
        assert([rows, copies]@ =~= seq![rows, copies]);
    }
    let two = b.constant(Number::Int(2), Element::F32, &[rows, copies])?;
    let made = b.binary(BinaryOperation::Multiply, two, open)?;
    Ok((made, Ghost(m_open)))
}

/// Both kinds of weights and the matrices, as one row an item.
fn one_behind_the_other(
    b: &mut ModuleBuilder,
    (first, second, matrix): (Val, Val, Val),
    (rows, copies, square, many): (u64, u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    requires
        square == copies * copies && many == 2 * copies + square,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(first) && old(b).has(second) && old(b).has(matrix) && old(
            b,
        ).type_of(first) == lines_of(rows, copies) && old(b).type_of(second) == lines_of(
            rows,
            copies,
        ) && old(b).type_of(matrix) == (Ty {
            element: Element::F32,
            shape: copies_shape(rows, copies, copies),
        }) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            lines_of(rows, many),
            joined_parts(
                (old(b).m(first), old(b).m(second), old(b).m(matrix)),
                (rows, copies),
                many,
            ),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost fits = was.wf() && was.has(first) && was.has(second) && was.has(matrix)
        && was.type_of(first) == lines_of(rows, copies) && was.type_of(second) == lines_of(
        rows,
        copies,
    ) && was.type_of(matrix) == (Ty {
        element: Element::F32,
        shape: copies_shape(rows, copies, copies),
    });
    proof {
        assert([rows, square]@ =~= rows_of(rows, copies, copies));
        assert(rows_of(rows, copies, copies).len() == 2);
        assert(copies_shape(rows, copies, copies).len() == 3);
    }
    let third = b.reshape(matrix, &[rows, square])?;
    let ghost before = *b;
    let ghost parts = [first, second, third]@;
    let r = b.concatenate(&[first, second, third], 1)?;
    proof {
        if fits {
            let tys = parts.map_values(|p: Val| before.type_of(p));
            assert(parts =~= seq![first, second, third]);
            assert(together(tys, 1) == many) by {
                reveal_with_fuel(together, 4);
            }
            assert(tys[0].shape.update(1, many) =~= seq![rows, many]);
            assert(parts.map_values(|p: Val| before.m(p)) =~= seq![
                was.m(first),
                was.m(second),
                before.m(third),
            ]);
        }
    }
    Ok(r)
}

/// `coral/hyper-weights`, words copies, width, rounds, two epsilons as numerator and denominator,
/// format: the weights that the copies are read by, those that the half's result is added by, and
/// the balanced matrix, row by row.
pub fn hyper_weights(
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
                ((2 + words@[0]) * words@[0]) as u64,
            ]
            &&& lowers::<ShapedOp<HyperWeights>>(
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

    const AT: &str = "hyper-weights";
    if words.len() != 8 || inputs.len() != 4 {
        return refuse(AT, "not eight words and four inputs");
    }
    let (copies, width, rounds, stored) = (words[0], words[1], words[2], words[7]);
    if !is_epsilon(words[3], words[4]) || !is_epsilon(words[5], words[6]) {
        return refuse(AT, "an epsilon that is not positive, or of more digits than are kept");
    }
    if copies == 0 || copies > MOST_COPIES || rounds == 0 {
        return refuse(AT, "no copy, more than are kept, or no round");
    }
    let (under_root, more) = ((words[3] as i64, words[4]), (words[5] as i64, words[6]));
    let all = times(AT, &[copies, width])?;
    if all == 0 || all > i64::MAX as u64 {
        return refuse(AT, "no numbers that a mean is taken over");
    }
    proof {
        lemma_sizes(copies, width);
        lemma_mix(copies as int);
        vstd::arithmetic::mul::lemma_mul_upper_bound(
            copies as int,
            MOST_COPIES as int,
            copies as int,
            MOST_COPIES as int,
        );
        vstd::arithmetic::mul::lemma_mul_nonnegative(copies as int, copies as int);
    }
    let square = copies * copies;
    let many = 2 * copies + square;
    let ghost was = *b;
    let ghost y = LevelSizes { rows, many, all, over: under_root.0, under: under_root.1 };
    let ghost z = MatrixSizes { rows, copies, over: more.0, under: more.1 };
    let read = read_levels(b, AT, inputs, (rows, many, all), 3, under_root)?;
    let ghost v = (b.m(read.0), b.m(read.1), b.m(read.2));
    let (first, open_first) = opened_weights(b, read, (rows, many, copies), more)?;
    let (second, open_second) = doubled_weights(b, read, (rows, many, copies))?;
    let third = level(b, read, (rows, many, 3), (2, 2 * copies, square))?;
    let third = matrices(b, third, (rows, copies), more, rounds)?;
    let ghost m_third = b.m(third);
    proof {
        if was.wf() {
            b.lemma_typed_as(third);
        }
    }
    let joined = one_behind_the_other(b, (first, second, third), (rows, copies, square, many))?;
    let element = format(AT, stored)?;
    let made = in_format(b, joined, element)?;
    proof {
        if was.wf() {
            b.lemma_typed_as(made);
            let u = WeightValues {
                opens: (open_first@, open_second@),
                balanced: m_third,
                out: b.m(made),
            };
            lemma_hyper_weights(
                attr_words(words@),
                meanings(was, inputs@),
                v,
                u,
                (y, z),
                b.type_of(made),
            );
        }
    }
    Ok(made)
}

/// More copies than any model has: their square and what comes to it are far below `u64::MAX`.
const MOST_COPIES: u64 = 0x1_0000;

} // verus!
