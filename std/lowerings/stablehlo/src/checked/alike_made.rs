//! **A value that each chip made for itself, of operands that are alike on all chips, is alike**
//! (the note `LoweringNote::Made` with `alike`): every chip knows the item's row, and it is the
//! same numbers. It is said of exact numbers, and nothing of bits is believed for it.
//!
//! The chips need it where they share rows out behind such a value (`super::shared_out`): what each
//! cuts out of its own is then the same as what another would.
#[cfg(verus_keep_ghost)]
use super::given_on::{lemma_exact_in_run, lemma_known_is_defined};
#[cfg(verus_keep_ghost)]
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::shared_out::found_alike;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*, compose::*, lookup::*, moves::*, norm::rows_of, operators::*, read_as::*, rows::*,
    shared_out::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    copy::{width_upto, Concat, Lookup, RepeatSlice, Slice},
    experts::weights::ExpertWeights,
    gate::GatedSigmoid,
    gated::GatedGeluTanh,
    linear::{Add, Matmul},
    norm::RmsNorm,
    norm_plus_one::RmsNormPlusOne,
    rotate::{Rotate, RotatePairs},
    routed::RoutedWeights,
    scale::Scale,
};
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, rms_scale::RmsScale, shaped::ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{AttendBlocks, GroupedMatmul, UnrotatePairs},
    entry::{BlockEntry, LookupBack, LookupInBlock},
    taken::AttendTakenBlocks,
};
use vstd::prelude::*;

verus! {

/// On EVERY chip the node's value is the operator of what the chip has, in each of the unit's own
/// runs, for each item for which the node is owed.
#[verifier::opaque]
spec fn lowers_on_all<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
) -> bool {
    forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b) && 0
            <= c < u.p.chips ==> #[trigger] lowers_at::<A>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            c,
            i,
        )
}

/// **Then every chip has the same row**, where the operands are alike.
proof fn lemma_made_on_all<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    (rows, to): (int, Ty),
    xs: Seq<OperandMeaning>,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        lowers_on_all::<A>(u, b, words, xs),
        forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
    ensures
        on_every_chip(u, b),
{
    let own = u.nodes[b].chip;
    lemma_is_operator::<A>(u.sem, u.k.body[b].op, words);
    lemma_found(u, b, xs);
    reveal(on_every_chip);
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, b, c) by {
        let w = u.start(r);
        lemma_own_run(u, r);
        lemma_known_with(u, r, i, b);
        lemma_known_is_defined(u, r, i, b);
        lemma_exact_in_run::<A>(u, b, (r, i), words, xs);
        assert forall|a: int| 0 <= a < xs.len() implies taken_alike(#[trigger] xs[a], w, i) by {
            assert(found_alike(u, b, xs[a]));
            reveal(found_alike);
        }
        lemma_taken_alike(xs, w, (own, c), i);
        assert(lowers_at::<A>(words, xs, u.nodes[b].m, w, c, i) && lowers_at::<A>(
            words,
            xs,
            u.nodes[b].m,
            w,
            own,
            i,
        )) by {
            reveal(lowers_on_all);
        }
        reveal(lowers_at);
        reveal(has_row_of);
    }
}

/// An operator's lowering is right on every chip.
proof fn lemma_lowered_on_all<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    (rows, to): (int, Ty),
    xs: Seq<OperandMeaning>,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        lowers::<A>(words, rows, xs, u.nodes[b].m),
        forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
    ensures
        on_every_chip(u, b),
{
    assert(lowers_on_all::<A>(u, b, words, xs)) by {
        reveal(lowers_on_all);
        assert forall|r: ProgramLaunch, i: int, c: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b) && 0
                <= c < u.p.chips implies #[trigger] lowers_at::<A>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            c,
            i,
        ) by {
            lemma_own_run(u, r);
            assert(0 <= i < rows) by {
                reveal(fewer_items);
            }
            reveal(lowers);
        }
    }
    lemma_made_on_all::<A>(u, b, words, (rows, to), xs);
}

/// **A note of an operator of numbers**: where its operands are alike, every chip has its value.
pub(crate) proof fn lemma_made_alike(
    u: Lowered,
    b: int,
    of: ProvedOperator,
    words: Seq<nat>,
    (rows, to): (int, Ty),
    xs: Seq<OperandMeaning>,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        of.stands(u.sem.policy, u.k.body[b].op, words),
        of.lowers(words, rows, xs, u.nodes[b].m) && !of.rounds_a_row(),
        forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
    ensures
        on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    match of {
        ProvedOperator::Add => { lemma_lowered_on_all::<Add>(u, b, words, (rows, to), xs) },
        ProvedOperator::Concat => { lemma_lowered_on_all::<Concat>(u, b, words, (rows, to), xs) },
        ProvedOperator::ExpertWeights => {
            lemma_lowered_on_all::<ExpertWeights>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::GatedSigmoid => {
            lemma_lowered_on_all::<GatedSigmoid>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::GatedGelu => {
            lemma_lowered_on_all::<GatedGeluTanh>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::GatedSilu => {
            lemma_lowered_on_all::<GatedSilu>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::Lookup => { lemma_lowered_on_all::<Lookup>(u, b, words, (rows, to), xs) },
        ProvedOperator::Matmul => { lemma_lowered_on_all::<Matmul>(u, b, words, (rows, to), xs) },
        ProvedOperator::RepeatSlice => {
            lemma_lowered_on_all::<RepeatSlice>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::RmsNorm => { lemma_lowered_on_all::<RmsNorm>(u, b, words, (rows, to), xs) },
        ProvedOperator::RmsNormPlusOne => {
            lemma_lowered_on_all::<RmsNormPlusOne>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::Rotate => { lemma_lowered_on_all::<Rotate>(u, b, words, (rows, to), xs) },
        ProvedOperator::Scale => { lemma_lowered_on_all::<Scale>(u, b, words, (rows, to), xs) },
        ProvedOperator::Slice => { lemma_lowered_on_all::<Slice>(u, b, words, (rows, to), xs) },
        ProvedOperator::RotatePairs => {
            lemma_lowered_on_all::<RotatePairs>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::CutGatedSilu => {
            lemma_lowered_on_all::<ShapedOp<CutGatedSilu>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::GroupedMatmul => {
            lemma_lowered_on_all::<ShapedOp<GroupedMatmul>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::RmsScale => {
            lemma_lowered_on_all::<ShapedOp<RmsScale>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::RoutedWeights => {
            lemma_lowered_on_all::<RoutedWeights>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::UnrotatePairs => {
            lemma_lowered_on_all::<ShapedOp<UnrotatePairs>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::BlockEntry => {
            lemma_lowered_on_all::<ShapedOp<BlockEntry>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::LookupBack => {
            lemma_lowered_on_all::<ShapedOp<LookupBack>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::LookupInBlock => {
            lemma_lowered_on_all::<ShapedOp<LookupInBlock>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::HyperIn => {
            lemma_lowered_on_all::<ShapedOp<HyperIn>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::HyperLast => {
            lemma_lowered_on_all::<ShapedOp<HyperLast>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::HyperOut => {
            lemma_lowered_on_all::<ShapedOp<HyperOut>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::HyperWeights => {
            lemma_lowered_on_all::<ShapedOp<HyperWeights>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::AttendBlocks => {
            lemma_lowered_on_all::<ShapedOp<AttendBlocks>>(u, b, words, (rows, to), xs)
        },
        ProvedOperator::AttendTakenBlocks => {
            lemma_lowered_on_all::<ShapedOp<AttendTakenBlocks>>(u, b, words, (rows, to), xs)
        },
        _ => {},
    }
}

/// The same where the elements were picked out of integers that are the numbers' bits.
proof fn lemma_picked_on_all<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    v: MovedBits,
    from: Origin,
)
    requires
        has_its_rows(u, b, rows, v.to.0) && all_found(u, b, as_rows(all_read(v.xs, v.to.1))),
        u.nodes[b].m == read_as(v.out, v.to.0),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        is_read(v.out, v.bits.0, v.to.0) && are_read(v.xs, v.bits, v.to),
        moved(v.out, v.xs, rows, v.to.0.shape[1] as int, from),
        picks::<A>(words, v.xs.len(), v.to.0.shape[1] as nat, from),
        picks_among(from, v.to.0.shape[1] as int, v.xs.len() as int),
        ({
            let xs = as_rows(all_read(v.xs, v.to.1));
            forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a])
        }),
    ensures
        on_every_chip(u, b),
{
    lemma_read_lowers::<A>(words, rows, v.out, v.xs, from, v.bits, v.to);
    let xs = as_rows(all_read(v.xs, v.to.1));
    lemma_lowered_on_all::<A>(u, b, words, (rows, v.to.0), xs);
}

/// **A note of moved elements, with a mark**, of operands that are alike. A lookup is
/// `lemma_looked_up_alike`.
pub(crate) proof fn lemma_moved_alike(
    u: Lowered,
    b: int,
    of: ProvedOperator,
    words: Seq<nat>,
    rows: int,
    v: MovedBits,
)
    requires
        has_its_rows(u, b, rows, v.to.0) && all_found(u, b, as_rows(all_read(v.xs, v.to.1))),
        u.nodes[b].m == read_as(v.out, v.to.0),
        of.stands(u.sem.policy, u.k.body[b].op, words),
        of.moves_elements(words, rows, v.xs, v.out),
        is_read(v.out, v.bits.0, v.to.0) && are_read(v.xs, v.bits, v.to),
        picks_inside(of, words, v.xs.len(), v.to.0.shape[1] as int),
        ({
            let xs = as_rows(all_read(v.xs, v.to.1));
            forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a])
        }),
    ensures
        on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    match of {
        ProvedOperator::Slice => {
            lemma_slice_picks(words);
            lemma_one_operand(
                words[1] as int,
                words[2] as int,
                words[3] as int,
                v.to.0.shape[1] as int,
            );
            let from = run_from(words[1] as int, words[2] as int, words[3] as int);
            lemma_picked_on_all::<Slice>(u, b, words, rows, v, from);
        },
        ProvedOperator::RepeatSlice => {
            lemma_repeat_picks(words);
            lemma_one_operand(0, words[1] as int, words[2] as int, v.to.0.shape[1] as int);
            let from = run_again(words[1] as int, words[2] as int);
            lemma_picked_on_all::<RepeatSlice>(u, b, words, rows, v, from);
        },
        ProvedOperator::Concat => {
            lemma_concat_picks(words);
            lemma_join_among(words);
            let width = width_upto(words, (words.len() - 1) as nat);
            let from = one_behind_the_other(widths_of(words), width as int);
            lemma_picked_on_all::<Concat>(u, b, words, rows, v, from);
        },
        _ => {},
    }
}

/// Numbers that are alike name the same rows of a table on each chip.
proof fn lemma_names_alike(
    u: Lowered,
    numbers: HloMeaning,
    given: Ty,
    entries: int,
    (r, i): (ProgramLaunch, int),
    (own, c): (int, int),
)
    requires
        typed_as(numbers, given) && given.shape.len() == 2 && !float_format(given.element),
        taken_alike(OperandMeaning::Rows(numbers), u.start(r), i),
        names_rows_of(numbers(u.start(r)), entries, own, i),
        0 <= own < u.start(r).chips && 0 <= c < u.start(r).chips,
    ensures
        names_rows_of(numbers(u.start(r)), entries, c, i),
{
    reveal(tensors_at);
    let (w, x) = (u.start(r), OperandMeaning::Rows(numbers));
    let n = numbers(w);
    reveal(names_rows_of);
    assert(n.ty == given) by {
        reveal(typed_as);
    }
    assert(is_row(n, own, i)) by {
        reveal(is_row);
    }
    assert(tensors_at(x, w, own, i) == tensors_at(x, w, c, i)) by {
        reveal(taken_alike);
        assert(tensors_at(x, w, own, i) == tensors_at(x, w, 0, i));
        assert(tensors_at(x, w, c, i) == tensors_at(x, w, 0, i));
    }
    assert(is_row(n, c, i) && row_of(n, c, i) == row_of(n, own, i)) by {
        reveal(tensor_of);
        assert(tensors_at(x, w, own, i)->0[0] == row_of(n, own, i));
        assert(tensors_at(x, w, c, i)->0[0] == row_of(n, c, i));
    }
    assert forall|p: int| 0 <= p < n.ty.shape[1] implies (#[trigger] cell(
        n,
        c,
        i,
        p,
    ) matches HloNum::Int(k) && 0 <= k < entries) by {
        assert(is_known(given.element, cell(n, c, i, p))) by {
            reveal(is_row);
        }
        assert(row_of(n, c, i)[p] == row_of(n, own, i)[p]);
        assert(cell(n, own, i, p) is Int);
        reveal(row_of);
    }
}

/// **A note of a lookup, with a mark**, of numbers and a table that are alike: the words are those
/// of `lemma_looked_up_node`.
pub(crate) proof fn lemma_looked_up_alike(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    s: LookupSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    given: Ty,
    bits: (Ty, Ty),
    to: (Ty, Ty),
)
    requires
        words == seq![s.places as nat, s.entries as nat, s.width as nat],
        s.places * s.width <= u64::MAX,
        has_its_rows(u, b, s.rows as int, to.1),
        all_found(u, b, seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(read_as(v.1, to.0))]),
        u.nodes[b].m == read_as(v.2, to.1),
        stands_for::<Lookup>(u.sem.policy, u.k.body[b].op, words),
        looks_up(v.2, v.0, v.1, s),
        typed_as(v.0, given) && given.shape == seq![s.rows, s.places] && !float_format(
            given.element,
        ),
        is_read(v.1, bits.0, to.0) && to.0.shape == seq![s.entries, s.width],
        is_read(v.2, bits.1, to.1) && to.1.shape == rows_of(s.rows, s.places, s.width),
        bits.0.element == bits.1.element && to.0.element == to.1.element,
        names_rows(u, u.nodes[b].chip, v.0, s.entries as int),
        found_alike(u, b, OperandMeaning::Rows(v.0)),
        found_alike(u, b, OperandMeaning::Flat(read_as(v.1, to.0))),
    ensures
        on_every_chip(u, b),
{
    let xs = seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(read_as(v.1, to.0))];
    assert(lowers_on_all::<Lookup>(u, b, words, xs)) by {
        reveal(lowers_on_all);
        assert forall|r: ProgramLaunch, i: int, c: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b) && 0
                <= c < u.p.chips implies #[trigger] lowers_at::<Lookup>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            c,
            i,
        ) by {
            let own = u.nodes[b].chip;
            lemma_own_run(u, r);
            assert(i < s.rows) by {
                reveal(fewer_items);
            }
            assert(names_rows_of(v.0(u.start(r)), s.entries as int, own, i)) by {
                reveal(names_rows);
            }
            assert(taken_alike(xs[0], u.start(r), i)) by {
                reveal(found_alike);
            }
            lemma_names_alike(u, v.0, given, s.entries as int, (r, i), (own, c));
            lemma_read_looked_up(words, s, v, given, bits, to, (u.start(r), c, i));
        }
    }
    lemma_made_on_all::<Lookup>(u, b, words, (s.rows as int, to.1), xs);
}

} // verus!
