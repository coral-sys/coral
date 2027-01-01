//! The experts of a layer as one function, from the choice to the sum over the chips.
use super::{names, plain_numbers, refuse};
use crate::builder::{same_shape, ModuleBuilder};
use crate::checked::{
    note::LoweringNote,
    routed::{RoutedCounts, RoutedOperands, SharedExpert},
};
#[cfg(verus_keep_ghost)]
use crate::checked::routed::{is_gate_for_all, is_gated_sum, is_routed, routed_types, routed_values};
use crate::emit::{
    bits_of_the_first_chip,
    dense::{exact_enough, in_format, sigmoid},
};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::lengths};
#[cfg(verus_keep_ghost)]
use crate::builder::lengths_left;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    experts::{
        contract::RoutedWords, gate::*, gated_nodes::lemma_gates_as_first, places::*, program::*,
        routed::*, shared::*, ExpertMatrixSizes,
    },
    gated::let_through,
    joins::lemma_barrier,
    norm::{lemma_one_line_left, regrouped},
    rows::*,
};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The experts of a layer on one chip: all of them, each with the chip's part of its inner width
/// `F`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ChipExperts {
    /// `[X, 2 F, D]`: the gate matrix of each, then its up matrix. Or `[X, 2, F, D]`, the same
    /// array.
    pub gate_up: Val,
    /// `[X, D, F]`: the down matrix of each.
    pub down: Val,
}

/// The values that a sum over the experts is of.
pub(crate) open spec fn values_of(
    b: ModuleBuilder,
    x: Val,
    ids: Val,
    weights: Val,
    experts: ChipExperts,
) -> ExpertValues {
    ExpertValues {
        x: b.m(x),
        ids: b.m(ids),
        weights: b.m(weights),
        gate_up: b.m(experts.gate_up),
        down: b.m(experts.down),
    }
}

/// Their types.
pub(crate) open spec fn types_of(
    b: ModuleBuilder,
    x: Val,
    ids: Val,
    weights: Val,
    experts: ChipExperts,
) -> ExpertTypes {
    ExpertTypes {
        x: b.type_of(x),
        ids: b.type_of(ids),
        weights: b.type_of(weights),
        gate_up: b.type_of(experts.gate_up),
        down: b.type_of(experts.down),
    }
}

/// The module has them all.
fn has_all(b: &ModuleBuilder, x: Val, ids: Val, weights: Val, experts: ChipExperts) -> (r: bool)
    ensures
        r ==> b.has(x) && b.has(ids) && b.has(weights) && b.has(experts.gate_up) && b.has(
            experts.down,
        ),
{
    b.knows(x) && b.knows(ids) && b.knows(weights) && b.knows(experts.gate_up) && b.knows(
        experts.down,
    )
}

/// **The experts of each row, whole**: `sum over j of weights[r, j] * down[e] (silu(gate[e] x[r]) *
/// (up[e] x[r]))` with `e = ids[r, j]`. `x` is `[R, D]`, `ids` (i32) and `weights` (f32) are
/// `[R, E]`, and the result is `[R, D]` in `x`'s element.
///
/// The result is the chip's part of the sum; the sum over the chips is the caller's `all_reduce`.
/// An id below 0 or from `X` on is an expert that is not here and adds 0.
///
/// Every row goes through every expert, and a table has what each row gives to each: a sum over all
/// `X * F` numbers inside is one product. The module's head says what it costs. The weights are put
/// in before the last product, which is the same sum, and what goes into that product is rounded
/// once.
///
/// # Errors
/// Shapes that do not fit.
pub(super) fn experts_sum(
    b: &mut ModuleBuilder,
    x: Val,
    ids: Val,
    weights: Val,
    experts: ChipExperts,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = types_of(*old(b), x, ids, weights, experts);
            &&& t.agree() && final(b).has(v) && final(b).type_of(v) == t.x
            &&& sums_experts(final(b).m(v), values_of(*old(b), x, ids, weights, experts), t.sizes())
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "experts-sum";
    if !has_all(b, x, ids, weights, experts) {
        return refuse(AT, "the module has no such value");
    }
    let ghost was = *b;
    let ghost types = types_of(was, x, ids, weights, experts);
    let ghost s = types.sizes();
    let (gate_up, down) = (experts.gate_up, experts.down);
    let (across, back) = (slice_to_vec(b.shape(x)), slice_to_vec(b.shape(down)));
    if across.len() != 2 || back.len() != 3 {
        return refuse(AT, "the rows are not [R, D], or the down matrices not [X, D, F]");
    }
    let (rows, width, count, inner) = (across[0], across[1], back[0], back[2]);
    if back[1] != width || inner > u64::MAX / 2 {
        return refuse(AT, "the down matrices are not [X, D, F]");
    }
    let twice = 2 * inner;
    let whole = same_shape(b.shape(gate_up), &[count, twice, width]) || same_shape(
        b.shape(gate_up),
        &[count, 2, inner, width],
    );
    if !whole {
        return refuse(AT, "the matrices are not [X, 2 F, D] and [X, D, F]");
    }
    let gate_up = b.reshape(gate_up, &[count, twice, width])?;
    let ghost m_gate_up = b.m(gate_up);
    names(b, AT, ids)?;
    plain_numbers(b, AT, x)?;
    plain_numbers(b, AT, gate_up)?;
    plain_numbers(b, AT, down)?;
    if !matches!(b.element(weights), Element::F32) {
        return refuse(AT, "the weights are no f32");
    }
    let share = shares(b, ids, weights, count)?;
    let ghost m_share = b.m(share);
    let element = b.element(x);
    let taken_in = b.element(gate_up);
    let same = in_format(b, x, taken_in)?;
    let ghost m_x = b.m(same);
    let both = into_experts(b, same, gate_up)?;
    let ghost m_both = b.m(both);
    let both = in_format(b, both, element)?;
    let ghost m_both_stored = b.m(both);
    let gate = b.slice(both, 2, 0, inner)?;
    let up = b.slice(both, 2, inner, twice)?;
    let ghost (m_gate, m_up) = (b.m(gate), b.m(up));
    let inside = gated(b, gate, up)?;
    let ghost m_inside = b.m(inside);
    let inside = weigh(b, inside, share)?;
    let ghost m_masked = b.m(inside);
    let taken_back = b.element(down);
    let inside = in_format(b, inside, taken_back)?;
    let ghost m_weighed = b.m(inside);
    let made = out_of_experts(b, inside, down)?;
    let ghost m_made = b.m(made);
    let out = in_format(b, made, element)?;
    proof {
        if was.wf() {
            let to = Ty { element: Element::F32, shape: seq![rows, count, inner] };
            assert([count, twice, width]@ =~= matrices(s));
            assert(seq![rows, count, twice].update(2, inner) =~= to.shape);
            assert(lengths(to.shape, seq![0usize, 1usize]) =~= seq![rows, count]);
            was.lemma_typed_as(x);
            was.lemma_typed_as(ids);
            was.lemma_typed_as(weights);
            was.lemma_typed_as(experts.gate_up);
            was.lemma_typed_as(down);
            b.lemma_typed_as(same);
            b.lemma_typed_as(both);
            b.lemma_typed_as(inside);
            let values = SumValues {
                gate_up: m_gate_up,
                share: m_share,
                x: m_x,
                both: m_both,
                both_stored: m_both_stored,
                gate: m_gate,
                up: m_up,
                inside: m_inside,
                weighed: m_weighed,
                made: m_made,
                out: b.m(out),
            };
            let steps = SumSteps {
                of: values_of(was, x, ids, weights, experts),
                types,
                sizes: s,
                rows,
                chosen: types.ids.shape[1],
                values,
            };
            assert(types.x.shape =~= seq![rows, width]);
            assert(types.down.shape =~= seq![count, width, inner]);
            assert(types.ids.shape =~= seq![rows, types.ids.shape[1]]);
            assert(types.weights.shape =~= types.ids.shape);
            steps.lemma_sums();
        }
    }
    Ok(out)
}

/// The rows `x`, `[R, D]`, through every row of `matrices`, `[X, H, D]`: `[R, X, H]` in f32.
fn into_experts(b: &mut ModuleBuilder, x: Val, matrices: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> old(b).has(x) && old(b).has(matrices) && ({
            let (tx, tm) = (old(b).type_of(x).shape, old(b).type_of(matrices).shape);
            tx.len() == 2 && tm.len() == 3 ==> {
                let to = Ty { element: Element::F32, shape: seq![tx[0], tm[0], tm[1]] };
                final(b).has_as(
                    v,
                    to,
                    means::dot(
                        (Seq::empty(), Seq::empty()),
                        (seq![1usize], seq![2usize]),
                        old(b).m(x),
                        old(b).m(matrices),
                        to,
                    ),
                )
            }
        })),
{
    proof {
        let (tx, tm) = (b.type_of(x).shape, b.type_of(matrices).shape);
        let (dx, dy) = (seq![1usize], seq![2usize]);
        lemma_last_of_three(0, 0, 0);
        assert([]@ =~= Seq::<usize>::empty() && [1usize]@ =~= dx && [2usize]@ =~= dy);
        assert(Seq::<usize>::empty() + dx =~= dx && Seq::<usize>::empty() + dy =~= dy);
        if tx.len() == 2 && tm.len() == 3 {
            lemma_one_line_left(tx[0], tx[1]);
            assert(tx =~= seq![tx[0], tx[1]]);
            assert(lengths_left(tm, dy) =~= seq![tm[0], tm[1]]);
            assert(lengths(tx, Seq::empty()) + seq![tx[0]] + seq![tm[0], tm[1]] =~= seq![
                tx[0],
                tm[0],
                tm[1],
            ]);
        }
    }
    b.dot(x, matrices, (&[], &[]), (&[1], &[2]), Element::F32)
}

/// The numbers inside the experts, `[R, X, F]`, each times what the row gives to its expert.
fn weigh(b: &mut ModuleBuilder, inside: Val, share: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(inside) && old(b).has(share) && old(b).type_of(
            inside,
        ).element is F32 && old(b).type_of(share).element is F32 ==> (r matches Ok(v) ==> {
            let to = old(b).type_of(inside);
            &&& old(b).type_of(share).shape == lengths(to.shape, seq![0usize, 1usize])
            &&& final(b).has_as(v, to, masked(old(b).m(inside), old(b).m(share), to))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let blocks = slice_to_vec(b.shape(inside));
    let share = b.broadcast(share, &blocks, &[0, 1])?;
    let zero = b.constant(Number::Int(0), Element::F32, &blocks)?;
    let taken = b.compare(Order::Ne, share, zero)?;
    let each = b.binary(BinaryOperation::Multiply, inside, share)?;
    proof {
        assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
    }
    // A number of an expert that the row does not take may be no number at all, and 0 times that is
    // none either: so it is replaced, not multiplied.
    b.select(taken, each, zero)
}

/// The numbers inside the experts through the down matrices, `[X, D, F]`, added up over the
/// experts: `[R, D]` in f32.
fn out_of_experts(b: &mut ModuleBuilder, inside: Val, down: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> old(b).has(inside) && old(b).has(down) && ({
            let (tx, td) = (old(b).type_of(inside).shape, old(b).type_of(down).shape);
            tx.len() == 3 && td.len() == 3 ==> {
                let to = Ty { element: Element::F32, shape: seq![tx[0], td[1]] };
                final(b).has_as(
                    v,
                    to,
                    means::dot(
                        (Seq::empty(), Seq::empty()),
                        (seq![1usize, 2usize], seq![0usize, 2usize]),
                        old(b).m(inside),
                        old(b).m(down),
                        to,
                    ),
                )
            }
        })),
{
    proof {
        let (tx, td) = (b.type_of(inside).shape, b.type_of(down).shape);
        let (dx, dy) = (seq![1usize, 2usize], seq![0usize, 2usize]);
        lemma_last_two_of_three(0, 0, 0);
        lemma_outer_two_of_three(0, 0, 0);
        assert([]@ =~= Seq::<usize>::empty());
        assert([1usize, 2usize]@ =~= dx && [0usize, 2usize]@ =~= dy);
        assert(Seq::<usize>::empty() + dx =~= dx && Seq::<usize>::empty() + dy =~= dy);
        if tx.len() == 3 && td.len() == 3 {
            assert(lengths_left(tx, dx) =~= seq![tx[0]]);
            assert(lengths_left(td, dy) =~= seq![td[1]]);
            assert(lengths(tx, Seq::empty()) + seq![tx[0]] + seq![td[1]] =~= seq![tx[0], td[1]]);
        }
    }
    b.dot(inside, down, (&[], &[]), (&[1, 2], &[0, 2]), Element::F32)
}

/// `silu(gate) * up` in f32.
fn gated(b: &mut ModuleBuilder, gate: Val, up: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(up) ==> (r matches Ok(v) ==> {
            &&& old(b).has(gate) && final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::F32,
                shape: old(b).type_of(gate).shape,
            })
            &&& is_gated(final(b).m(v), old(b).m(gate), old(b).m(up))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let same_gate = exact_enough(b, gate)?;
    let same_up = exact_enough(b, up)?;
    let ghost same = (b.m(same_gate), b.m(same_up));
    let open = sigmoid(b, same_gate)?;
    let ghost m_open = b.m(open);
    let silu = b.binary(BinaryOperation::Multiply, same_gate, open)?;
    let made = b.binary(BinaryOperation::Multiply, silu, same_up)?;
    proof {
        if was.wf() && was.has(up) {
            let to = Ty { element: Element::F32, shape: was.type_of(gate).shape };
            assert(b.m(made) == let_through(same.0, m_open, same.1, to));
            lemma_is_gated((was.m(gate), was.m(up)), same, m_open, to);
        }
    }
    Ok(made)
}

/// `[R, X]`: what each row gives to each expert here, the sum of its weights whose number is that
/// expert's.
fn shares(b: &mut ModuleBuilder, ids: Val, weights: Val, count: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ids) && old(b).has(weights) && old(b).type_of(ids).element is I32
            && old(b).type_of(weights).element is F32 ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(ids).shape;
            &&& of.len() == 2 && old(b).type_of(weights).shape == of && count <= i32::MAX
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::F32,
                shape: seq![of[0], count],
            })
            &&& is_shares(final(b).m(v), old(b).m(ids), old(b).m(weights), count)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let mine = is_expert(b, ids, count)?;
    let shape = slice_to_vec(b.shape(mine));
    let each = b.broadcast(weights, &shape, &[0, 1])?;
    let each = or_zero(b, mine, each)?;
    let made = b.reduce(Fold::Add, each, &[1])?;
    proof {
        let (ti, tw) = (was.type_of(ids), was.type_of(weights));
        if was.wf() && was.has(ids) && was.has(weights) && ti.element is I32 && tw.element is F32 {
            let (rows, chosen) = (ti.shape[0], ti.shape[1]);
            let all = seq![rows, chosen, count];
            assert([0usize, 1usize]@ =~= seq![0usize, 1usize] && [1usize]@ =~= seq![1usize]);
            assert(lengths(all, seq![0usize, 1usize]) =~= seq![rows, chosen]);
            assert(ti.shape =~= seq![rows, chosen]);
            lemma_middle_of_three(0, 0, 0);
            assert(lengths_left(all, seq![1usize]) =~= seq![rows, count]);
            was.lemma_typed_as(ids);
            was.lemma_typed_as(weights);
            lemma_shares(was.m(ids), was.m(weights), rows, chosen, count);
        }
    }
    Ok(made)
}

/// `[R, E, count]`: whether choice `j` of row `r` is expert `e`.
fn is_expert(b: &mut ModuleBuilder, ids: Val, count: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ids) && old(b).type_of(ids).element is I32 ==> (r matches Ok(v)
            ==> {
            let of = old(b).type_of(ids).shape;
            let shape = seq![of[0], of[1], count];
            &&& of.len() == 2 && count <= i32::MAX
            &&& final(b).has_as(
                v,
                Ty { element: Element::Bool, shape },
                is_that(old(b).m(ids), shape),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let of = slice_to_vec(b.shape(ids));
    if of.len() != 2 || count > i32::MAX as u64 {
        return refuse(
            "experts",
            "the experts' numbers are not [rows, chosen], or more than an i32 counts",
        );
    }
    let shape = [of[0], of[1], count];
    let each = b.broadcast(ids, &shape, &[0, 1])?;
    let expert = b.iota(Element::I32, &shape, 2)?;
    proof {
        assert(shape@ =~= seq![of[0], of[1], count]);
        assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
    }
    b.compare(Order::Eq, each, expert)
}

/// `x` where `on` is true, else 0.
fn or_zero(b: &mut ModuleBuilder, on: Val, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(on) && old(b).has(x) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            old(b).type_of(x),
            else_zero(old(b).m(on), old(b).m(x), old(b).type_of(x)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(x));
    let element = b.element(x);
    let zero = b.constant(Number::Int(0), element, &shape)?;
    b.select(on, x, zero)
}

/// **What one chip gives to the sum over the chips**: `experts_sum` in f32, rounded to the format
/// of `x`.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn routed_part(
    b: &mut ModuleBuilder,
    x: Val,
    ids: Val,
    weights: Val,
    experts: ChipExperts,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = types_of(*old(b), x, ids, weights, experts);
            &&& has_values(*old(b), x, ids, weights, experts)
            &&& t.agree() && final(b).has(v) && final(b).type_of(v) == t.x
            &&& sums_experts(final(b).m(v), values_of(*old(b), x, ids, weights, experts), t.sizes())
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "experts-part";
    if !has_all(b, x, ids, weights, experts) {
        return refuse(AT, "the module has no such value");
    }
    plain_numbers(b, AT, x)?;
    let ghost was = *b;
    let element = b.element(x);
    let same = exact_enough(b, x)?;
    let ghost m_same = b.m(same);
    let made = experts_sum(b, same, ids, weights, experts)?;
    let ghost m_made = b.m(made);
    let own = in_format(b, made, element)?;
    proof {
        if was.wf() {
            let types = types_of(was, x, ids, weights, experts);
            let to = Ty { element: Element::F32, shape: types.x.shape };
            was.lemma_typed_as(x);
            was.lemma_typed_as(ids);
            was.lemma_typed_as(weights);
            was.lemma_typed_as(experts.gate_up);
            was.lemma_typed_as(experts.down);
            b.lemma_typed_as(same);
            b.lemma_typed_as(made);
            lemma_part_kept(
                values_of(was, x, ids, weights, experts),
                types,
                types.sizes(),
                (m_same, m_made, b.m(own)),
                to,
            );
        }
    }
    Ok(own)
}

/// The module has them all, in words.
pub(crate) open spec fn has_values(
    b: ModuleBuilder,
    x: Val,
    ids: Val,
    weights: Val,
    experts: ChipExperts,
) -> bool {
    &&& b.has(x) && b.has(ids) && b.has(weights)
    &&& b.has(experts.gate_up) && b.has(experts.down)
}

/// `experts_sum` where each of `chips` chips has a part of every expert's inner width: the chips'
/// parts are added up behind the weights, `D` numbers a row and not `E * D`. The weights are the
/// same on every chip, so that is the same sum as weighing what the chips add up. A chip adds in
/// f32 and rounds its part, and the parts are added in that format, as every sum of the chips'
/// parts is.
///
/// **It is the contract's routed sum** for all words that fit the arrays (`routes`). That all chips
/// have the same weights is a condition there, and the unit's to show.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn routed_sum(
    b: &mut ModuleBuilder,
    x: Val,
    ids: Val,
    weights: Val,
    experts: ChipExperts,
    chips: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = types_of(*old(b), x, ids, weights, experts);
            let of = values_of(*old(b), x, ids, weights, experts);
            &&& has_values(*old(b), x, ids, weights, experts)
            &&& t.agree() && final(b).has(v) && final(b).type_of(v) == t.x
            &&& forall|z: RoutedWords|
                words_fit(z, t.sizes(), t.ids.shape[1]) ==> #[trigger] routes(
                    z,
                    chips as int,
                    t.x.shape[0] as int,
                    of,
                    final(b).m(v),
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let own = routed_part(b, x, ids, weights, experts)?;
    let ghost m_own = b.m(own);
    let sum = b.all_reduce(own, chips)?;
    let ghost m_sum = b.m(sum);
    let made = b.barrier(sum)?;
    proof {
        if was.wf() {
            let types = types_of(was, x, ids, weights, experts);
            let steps = RoutedSteps {
                of: values_of(was, x, ids, weights, experts),
                types,
                sizes: types.sizes(),
                rows: types.x.shape[0],
                chosen: types.ids.shape[1],
                values: RoutedValues { own: m_own, sum: m_sum, out: b.m(made) },
            };
            was.lemma_typed_as(x);
            was.lemma_typed_as(ids);
            was.lemma_typed_as(weights);
            was.lemma_typed_as(experts.gate_up);
            was.lemma_typed_as(experts.down);
            b.lemma_typed_as(sum);
            b.lemma_typed_as(made);
            lemma_barrier(m_sum, types.x);
            assert(steps.right(chips as int));
            assert forall|z: RoutedWords|
                words_fit(z, steps.sizes, steps.chosen) implies #[trigger] routes(
                z,
                chips as int,
                steps.rows as int,
                steps.of,
                steps.values.out,
            ) by {
                steps.lemma_routes(z, chips as int);
            }
        }
    }
    Ok(made)
}

/// Whether the module has these values, and the counts are those of their arrays.
fn counts_fit(b: &ModuleBuilder, sizes: &RoutedCounts, of: &RoutedOperands) -> (r: bool)
    ensures
        r ==> {
            let e = ChipExperts { gate_up: of.gate_up, down: of.down };
            let t = types_of(*b, of.x, of.ids, of.weights, e);
            &&& has_values(*b, of.x, of.ids, of.weights, e)
            &&& t.x.shape.len() == 2 && t.x.shape[0] == sizes.rows && t.ids.shape.len() == 2
            &&& t.down.shape.len() == 3
            &&& words_fit(sizes.words(), t.sizes(), t.ids.shape[1])
        },
{
    let experts = ChipExperts { gate_up: of.gate_up, down: of.down };
    if !has_all(b, of.x, of.ids, of.weights, experts) {
        return false;
    }
    let (across, taken, back) = (b.shape(of.x), b.shape(of.ids), b.shape(of.down));
    across.len() == 2 && taken.len() == 2 && back.len() == 3 && across[0] == sizes.rows && taken[1]
        == sizes.chosen && sizes.experts <= back[0] && back[1] == sizes.width && back[2]
        == sizes.inner
}

/// **[`routed_sum`] with its note**, for these counts of the contract's nodes, over all chips.
///
/// # Errors
/// Arrays that the counts do not fit.
pub(crate) fn noted_sum(b: &mut ModuleBuilder, sizes: RoutedCounts, of: RoutedOperands) -> (r:
    Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has(v),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "routed-sum";
    b.has_right_books();
    let experts = ChipExperts { gate_up: of.gate_up, down: of.down };
    let chips = b.chips();
    if chips == 0 || !counts_fit(b, &sizes, &of) {
        return refuse(AT, "arrays of other sizes than the words say");
    }
    let ghost was = *b;
    let made = routed_sum(b, of.x, of.ids, of.weights, experts, chips)?;
    let note = LoweringNote::Routed { sizes, operands: of, value: made };
    proof {
        reveal(LoweringNote::holds);
        let now = b.values();
        assert(routed_values(now, of) == values_of(was, of.x, of.ids, of.weights, experts));
        assert(routed_types(now, of) == types_of(was, of.x, of.ids, of.weights, experts));
        assert(words_fit(
            sizes.words(),
            routed_types(now, of).sizes(),
            routed_types(now, of).ids.shape[1],
        ));
        assert(is_routed(now, sizes, of, made));
    }
    b.note(note);
    Ok(made)
}

/// [`routed_sum`] with the expert that stands last as one more choice of each row, of the weight
/// `gate`, `[R, 1]`, in the same sum.
///
/// **It is the contract's routed sum and the last expert's result, weighed by the gate**, for all
/// words that fit the arrays (`routes_with`). That all chips have the same weights and the same
/// gate is a condition there, and the unit's to show.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn sum_with_the_shared(
    b: &mut ModuleBuilder,
    x: Val,
    (ids, weights, gate): (Val, Val, Val),
    experts: ChipExperts,
    chips: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = types_of(*old(b), x, ids, weights, experts);
            let of = values_of(*old(b), x, ids, weights, experts);
            &&& has_values(*old(b), x, ids, weights, experts) && old(b).has(gate)
            &&& t.agree() && 1 <= t.sizes().count && final(b).has(v) && final(b).type_of(v) == t.x
            &&& forall|z: RoutedWords|
                words_fit(z, t.sizes(), t.ids.shape[1]) ==> #[trigger] routes_with(
                    z,
                    t.sizes(),
                    (chips as int, t.x.shape[0] as int),
                    of,
                    old(b).m(gate),
                    final(b).m(v),
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "shared-gate";
    if !has_all(b, x, ids, weights, experts) || !b.knows(gate) {
        return refuse(AT, "the module has no such value");
    }
    plain_numbers(b, AT, x)?;
    names(b, AT, ids)?;
    if !matches!(b.element(weights), Element::F32) || !matches!(b.element(gate), Element::F32) {
        return refuse(AT, "the weights or the gate are no f32");
    }
    let (across, taken) = (slice_to_vec(b.shape(x)), slice_to_vec(b.shape(ids)));
    let back = slice_to_vec(b.shape(experts.down));
    if across.len() != 2 || taken.len() != 2 || back.len() != 3 {
        return refuse(AT, "the rows are not [R, D], or the down matrices not [X, D, F]");
    }
    let (rows, chosen, count) = (across[0], taken[1], back[0]);
    let one_each_row: [u64; 2] = [rows, 1];
    let fit = taken[0] == rows && same_shape(b.shape(weights), taken.as_slice()) && same_shape(
        b.shape(gate),
        &one_each_row,
    );
    if !fit || chosen == u64::MAX || count == 0 || count > i32::MAX as u64 {
        return refuse(AT, "weights or a gate of other rows, or there are no experts");
    }
    let ghost was = *b;
    let element = b.element(x);
    let same = exact_enough(b, x)?;
    let ghost m_same = b.m(same);
    let last = b.constant(Number::Int(count as i64 - 1), Element::I32, &one_each_row)?;
    let ghost m_last = b.m(last);
    let ghost first = *b;
    let all_ids = b.concatenate(&[ids, last], 1)?;
    let ghost m_ids = b.m(all_ids);
    let ghost second = *b;
    let all_weights = b.concatenate(&[weights, gate], 1)?;
    let ghost m_weights = b.m(all_weights);
    let ghost taking = *b;
    let made = experts_sum(b, same, all_ids, all_weights, experts)?;
    let ghost m_made = b.m(made);
    let own = in_format(b, made, element)?;
    let ghost m_own = b.m(own);
    let sum = b.all_reduce(own, chips)?;
    let ghost m_sum = b.m(sum);
    let out = b.barrier(sum)?;
    proof {
        if was.wf() {
            let types = types_of(was, x, ids, weights, experts);
            let of = values_of(was, x, ids, weights, experts);
            let more = with_the_last(of, was.m(gate), count, (rows, chosen));
            let wide = |e: Element| Ty { element: e, shape: seq![rows, (chosen + 1) as u64] };
            assert(one_each_row@ =~= seq![rows, 1u64]);
            assert(types.ids.shape =~= seq![rows, chosen]);
            assert(types.weights.shape =~= seq![rows, chosen]);
            was.lemma_typed_as(x);
            was.lemma_typed_as(ids);
            was.lemma_typed_as(weights);
            was.lemma_typed_as(gate);
            was.lemma_typed_as(experts.gate_up);
            was.lemma_typed_as(experts.down);
            lemma_two_beside(types.ids, one_each(rows, Element::I32), rows, chosen);
            lemma_two_beside(types.weights, one_each(rows, Element::F32), rows, chosen);
            let (one, two) = ([ids, last]@, [weights, gate]@);
            assert(one.map_values(|p: Val| first.type_of(p)) =~= seq![
                types.ids,
                one_each(rows, Element::I32),
            ]);
            assert(one.map_values(|p: Val| first.m(p)) =~= seq![was.m(ids), m_last]);
            assert(two.map_values(|p: Val| second.type_of(p)) =~= seq![
                types.weights,
                one_each(rows, Element::F32),
            ]);
            assert(two.map_values(|p: Val| second.m(p)) =~= seq![was.m(weights), was.m(gate)]);
            assert(m_ids == more.ids && m_weights == more.weights);
            assert(taking.type_of(all_ids) == wide(Element::I32));
            assert(taking.type_of(all_weights) == wide(Element::F32));
            taking.lemma_typed_as(all_ids);
            taking.lemma_typed_as(all_weights);
            b.lemma_typed_as(same);
            b.lemma_typed_as(made);
            b.lemma_typed_as(sum);
            b.lemma_typed_as(out);
            let many = ExpertTypes {
                ids: wide(Element::I32),
                weights: wide(Element::F32),
                ..types
            };
            lemma_part_kept(
                more,
                many,
                types.sizes(),
                (m_same, m_made, m_own),
                Ty { element: Element::F32, shape: types.x.shape },
            );
            lemma_barrier(m_sum, types.x);
            let steps = GatedSteps {
                of,
                types,
                gate: was.m(gate),
                sizes: types.sizes(),
                rows,
                chosen,
                values: RoutedValues { own: m_own, sum: m_sum, out: b.m(out) },
            };
            assert(steps.right(chips as int));
            assert forall|z: RoutedWords|
                words_fit(z, steps.sizes, steps.chosen) implies #[trigger] routes_with(
                z,
                steps.sizes,
                (chips as int, steps.rows as int),
                steps.of,
                steps.gate,
                steps.values.out,
            ) by {
                steps.lemma_routes_with(z, chips as int);
            }
        }
    }
    Ok(out)
}

/// **[`sum_with_the_shared`] with its note**, over all chips, where `gate` is the gate that
/// [`gate_for_all`] gave, or one like it with a note of its own.
///
/// # Errors
/// Arrays that the counts do not fit.
pub(crate) fn noted_with_the_shared(
    b: &mut ModuleBuilder,
    sizes: RoutedCounts,
    of: RoutedOperands,
    share: Val,
    gate: Val,
) -> (r: Result<(Val, SharedExpert), EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(made) ==> final(b).has(made.0),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "shared-gate";
    b.has_right_books();
    let experts = ChipExperts { gate_up: of.gate_up, down: of.down };
    let chips = b.chips();
    if chips == 0 || !counts_fit(b, &sizes, &of) || !b.knows(share) || !b.knows(gate) {
        return refuse(AT, "arrays of other sizes than the words say");
    }
    let one_each_row: [u64; 2] = [sizes.rows, 1];
    if !matches!(b.element(gate), Element::F32) || !same_shape(b.shape(gate), &one_each_row) {
        return refuse(AT, "a gate that is not one f32 a row");
    }
    let count = b.shape(of.down)[0];
    let shared = SharedExpert { share, count };
    let ghost was = *b;
    let made = sum_with_the_shared(b, of.x, (of.ids, of.weights, gate), experts, chips)?;
    let note = LoweringNote::Gated { sizes, operands: of, shared, gate, value: made };
    proof {
        reveal(LoweringNote::holds);
        let now = b.values();
        assert(one_each_row@ =~= seq![sizes.rows, 1u64]);
        assert(routed_values(now, of) == values_of(was, of.x, of.ids, of.weights, experts));
        assert(routed_types(now, of) == types_of(was, of.x, of.ids, of.weights, experts));
        assert(now.ty(gate) == one_each(sizes.rows, Element::F32));
        assert(is_gated_sum(now, sizes, of, shared, gate, made));
    }
    b.note(note);
    Ok((made, shared))
}

/// **How far each row opens the shared expert, by the first chip's row, on every chip**, with the
/// note of it: [`shared_gate`] on each chip, and the first one's bits to all.
///
/// # Errors
/// Those of [`shared_gate`].
pub(crate) fn gate_for_all(b: &mut ModuleBuilder, x: Val, share: Val) -> (r: Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has(v),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    if b.chips() == 0 {
        return refuse("shared-gate", "a mesh of no chips");
    }
    let ghost was = *b;
    let own = shared_gate(b, x, share)?;
    let ghost taken = *b;
    let value = bits_of_the_first_chip(b, own)?;
    proof {
        reveal(LoweringNote::holds);
        let (now, rows) = (b.values(), was.type_of(x).shape[0]);
        taken.lemma_typed_as(own);
        lemma_gates_as_first(
            (b.m(value), taken.m(own)),
            (was.m(x), was.m(share)),
            (was.on() as int, rows),
        );
        assert(is_gate_for_all(now, x, share, value));
    }
    b.note(LoweringNote::GateForAll { x, share, value });
    Ok(value)
}

/// How far each row opens the shared expert, `[R, 1]` in f32: the sigmoid of `x[r]`, `[R, D]`,
/// times `share`, `[D]`.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn shared_gate(b: &mut ModuleBuilder, x: Val, share: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(x) && old(b).has(share) && final(b).has(v)
            &&& final(b).type_of(v) == one_each(old(b).type_of(x).shape[0], Element::F32)
            &&& is_shared_gate(final(b).m(v), old(b).m(x), old(b).m(share))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "shared-gate";
    if !b.knows(x) || !b.knows(share) {
        return refuse(AT, "the module has no such value");
    }
    plain_numbers(b, AT, x)?;
    plain_numbers(b, AT, share)?;
    let (across, line) = (slice_to_vec(b.shape(x)), slice_to_vec(b.shape(share)));
    if across.len() != 2 || line.len() != 1 || across[1] != line[0] {
        return refuse(AT, "the shared expert's gate is not [D]");
    }
    let (rows, width) = (across[0], line[0]);
    let ghost was = *b;
    let element = b.element(share);
    let row = in_format(b, x, element)?;
    let ghost m_row = b.m(row);
    let column = b.reshape(share, &[width, 1])?;
    let (none, along, down): ([usize; 0], [usize; 1], [usize; 1]) = ([], [1], [0]);
    proof {
        lemma_scores_shape(rows, width);
        assert(none@ =~= Seq::<usize>::empty());
        assert(along@ =~= seq![1usize] && down@ =~= seq![0usize]);
        assert(none@ + along@ =~= seq![1usize] && none@ + down@ =~= seq![0usize]);
        assert([width, 1]@ =~= seq![width, 1u64]);
        assert(across@ =~= seq![rows, width] && line@ =~= seq![width]);
        assert(lengths(seq![rows, width], none@) + seq![rows] + seq![1u64] =~= seq![rows, 1u64]);
    }
    let scores = b.dot(row, column, (&none, &none), (&along, &down), Element::F32)?;
    let ghost m_scores = b.m(scores);
    let made = sigmoid(b, scores)?;
    proof {
        if was.wf() {
            was.lemma_typed_as(x);
            was.lemma_typed_as(share);
            b.lemma_typed_as(row);
            assert(m_scores == scores_by(m_row, was.m(share), element, (rows, width)));
            lemma_shared_gate(
                (was.m(x), was.m(share)),
                (m_row, b.m(made)),
                (was.type_of(x).element, element),
                (rows, width),
            );
        }
    }
    Ok(made)
}

} // verus!
