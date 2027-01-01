//! **A node whose rows the chips share out and gather** (`made_by_the_owner`): each row is made by
//! one chip, of what that chip has. The node is right on every chip, if each operand is the same
//! numbers on all chips (`found_alike`): a node that every chip has is (`lemma_node_alike`), and so
//! is a weight of which each chip has a copy, if the contract says of each that it is a copy of one
//! of them (`Port::mirror`, `lemma_copies_alike`). That copies agree is no belief of this check:
//! the statement speaks of requests where they do (`rows_of_request_whole`), and the plan's own
//! proof shows it of each step.
//!
//! [`LoweringNote::SharedOut`] is such a node, by `check_shared_out`.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::given_on::{lemma_exact_in_run, lemma_known_is_defined};
#[cfg(verus_keep_ghost)]
use super::held::node_right; // and not the statement's own of this name
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::held::{NodesAsked, PortAsked, PortRead};
use super::nodes::{check_head, check_operands, is_everywhere};
#[cfg(verus_keep_ghost)]
use super::nodes::{lemma_all_found, lemma_one_right, mark_on, operands_right, taken};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::ports::port_is;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::emit::OperatorInput;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{unit::*, wire::*, HloMeaning};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{across::*, compose::*, operators::*, rows::*, shared_out::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    copy::{Concat, Lookup, RepeatSlice, Slice},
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
use coral_plan_schema::data::{OperandWire, PortWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// **Every chip has the same of `x`**, in each of the unit's own runs, for each item for which node
/// `b` is owed.
#[verifier::opaque]
pub(crate) open spec fn found_alike(u: Lowered, b: int, x: OperandMeaning) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b)
            ==> #[trigger] taken_alike(x, u.start(r), i)
}

/// An earlier node that every chip has is alike on all.
pub(crate) proof fn lemma_node_alike(u: Lowered, b: int, j: int)
    requires
        on_every_chip(u, j) && 0 <= j < b,
    ensures
        found_alike(u, b, OperandMeaning::Rows(u.nodes[j].m)),
{
    reveal(tensors_at);
    let x = OperandMeaning::Rows(u.nodes[j].m);
    reveal(found_alike);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
            r,
            i,
            b,
        ) implies #[trigger] taken_alike(x, u.start(r), i) by {
        let w = u.start(r);
        lemma_own_run(u, r);
        lemma_sources_before(u, r, i, b, j);
        reveal(taken_alike);
        assert forall|c: int| 0 <= c < w.chips implies #[trigger] tensors_at(x, w, c, i)
            == tensors_at(x, w, 0, i) by {
            assert(has_row_of(u, r, i, j, c) && has_row_of(u, r, i, j, 0)) by {
                reveal(on_every_chip);
            }
            reveal(has_row_of);
            reveal(tensor_of);
        }
    }
}

/// In a run where the node is owed, its row is on every chip `c` right for what its own chip has.
proof fn lemma_right_in_run(
    u: Lowered,
    b: int,
    (rows, right): (int, Right),
    xs: Seq<OperandMeaning>,
    (r, i): (ProgramLaunch, int),
    c: int,
)
    requires
        made_by_the_owner(right, (u.p.chips as int, rows), xs, u.nodes[b].m),
        u.p.chips > 0 && rows % (u.p.chips as int) == 0 && fewer_items(u, rows),
        0 <= c < u.p.chips && 0 <= u.nodes[b].chip < u.p.chips,
        forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        right_for(right, xs, (u.start(r), u.nodes[b].chip), u.nodes[b].m, (c, i)),
{
    let w = u.start(r);
    lemma_own_run(u, r);
    assert(0 <= i < rows) by {
        reveal(fewer_items);
    }
    assert forall|a: int| 0 <= a < xs.len() implies taken_alike(#[trigger] xs[a], w, i) by {
        assert(found_alike(u, b, xs[a]));
        reveal(found_alike);
    }
    lemma_right_everywhere(
        right,
        (u.p.chips as int, rows),
        xs,
        u.nodes[b].m,
        w,
        (c, u.nodes[b].chip),
        i,
    );
}

/// **A node of one value, shared out, owes nothing, and every chip has it.**
pub(crate) proof fn lemma_shared_out<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        u.p.chips > 0 && rows % (u.p.chips as int) == 0,
        made_by_the_owner(one_value::<A>(words), (u.p.chips as int, rows), xs, u.nodes[b].m),
        forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    let (out, own, right) = (u.nodes[b].m, u.nodes[b].chip, one_value::<A>(words));
    lemma_is_operator::<A>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, to);
    lemma_found(u, b, xs);
    assert(lowers_in_runs::<A>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<A>(words, xs, out, u.start(r), own, i) by {
            lemma_right_in_run(u, b, (rows, right), xs, (r, i), own);
            reveal(lowers_at);
        }
    }
    lemma_node_in_runs::<A>(u, b, words, rows, xs);
    reveal(on_every_chip);
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, b, c) by {
        lemma_known_with(u, r, i, b);
        lemma_known_is_defined(u, r, i, b);
        lemma_exact_in_run::<A>(u, b, (r, i), words, xs);
        lemma_right_in_run(u, b, (rows, right), xs, (r, i), own);
        lemma_right_in_run(u, b, (rows, right), xs, (r, i), c);
        reveal(has_row_of);
    }
}

// ---------------------------------------------------------------- What the emitter shows
/// An operator's own rows on each chip, gathered, are the operator by shared-out rows.
proof fn lemma_shares<A: OpSpec>(
    words: Seq<nat>,
    size: (int, int),
    (xs, ys): (Seq<OperandMeaning>, Seq<OperandMeaning>),
    (out, made): (HloMeaning, HloMeaning),
)
    requires
        size.0 > 0 && size.1 % size.0 == 0 && xs.len() == ys.len(),
        forall|a: int| 0 <= a < xs.len() ==> has_its_rows_of(#[trigger] ys[a], xs[a], size),
        lowers::<A>(words, size.1 / size.0, ys, made),
        gathers(out, made, size),
    ensures
        made_by_the_owner(one_value::<A>(words), size, xs, out),
{
    lemma_lowered_on_its_own::<A>(words, (size.0, size.1 / size.0), ys, made);
    lemma_gathered_is_shared(one_value::<A>(words), size, (xs, ys), (out, made));
}

/// **What an emitter that shares rows out shows for its note**: of any operator, from what it gives
/// for a chip's own rows `ys` of the operands `xs`, and from the gather `out` of what it `made`.
pub(crate) proof fn lemma_shares_out(
    of: ProvedOperator,
    words: Seq<nat>,
    size: (int, int),
    (xs, ys): (Seq<OperandMeaning>, Seq<OperandMeaning>),
    (out, made): (HloMeaning, HloMeaning),
)
    requires
        size.0 > 0 && size.1 % size.0 == 0 && xs.len() == ys.len(),
        forall|a: int| 0 <= a < xs.len() ==> has_its_rows_of(#[trigger] ys[a], xs[a], size),
        of.lowers(words, size.1 / size.0, ys, made) && !of.rounds_a_row(),
        gathers(out, made, size),
    ensures
        of.shares_out(words, size, xs, out),
{
    reveal(ProvedOperator::shares_out);
    match of {
        ProvedOperator::Add => { lemma_shares::<Add>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::Concat => { lemma_shares::<Concat>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::ExpertWeights => {
            lemma_shares::<ExpertWeights>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::GatedSigmoid => {
            lemma_shares::<GatedSigmoid>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::GatedGelu => {
            lemma_shares::<GatedGeluTanh>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::GatedSilu => { lemma_shares::<GatedSilu>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::Lookup => { lemma_shares::<Lookup>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::Matmul => { lemma_shares::<Matmul>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::RepeatSlice => {
            lemma_shares::<RepeatSlice>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::RmsNorm => { lemma_shares::<RmsNorm>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::RmsNormPlusOne => {
            lemma_shares::<RmsNormPlusOne>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::Rotate => { lemma_shares::<Rotate>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::Scale => { lemma_shares::<Scale>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::Slice => { lemma_shares::<Slice>(words, size, (xs, ys), (out, made)) },
        ProvedOperator::RotatePairs => {
            lemma_shares::<RotatePairs>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::CutGatedSilu => {
            lemma_shares::<ShapedOp<CutGatedSilu>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::GroupedMatmul => {
            lemma_shares::<ShapedOp<GroupedMatmul>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::RmsScale => {
            lemma_shares::<ShapedOp<RmsScale>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::RoutedWeights => {
            lemma_shares::<RoutedWeights>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::UnrotatePairs => {
            lemma_shares::<ShapedOp<UnrotatePairs>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::BlockEntry => {
            lemma_shares::<ShapedOp<BlockEntry>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::LookupBack => {
            lemma_shares::<ShapedOp<LookupBack>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::LookupInBlock => {
            lemma_shares::<ShapedOp<LookupInBlock>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::HyperIn => {
            lemma_shares::<ShapedOp<HyperIn>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::HyperLast => {
            lemma_shares::<ShapedOp<HyperLast>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::HyperOut => {
            lemma_shares::<ShapedOp<HyperOut>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::HyperWeights => {
            lemma_shares::<ShapedOp<HyperWeights>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::AttendBlocks => {
            lemma_shares::<ShapedOp<AttendBlocks>>(words, size, (xs, ys), (out, made))
        },
        ProvedOperator::AttendTakenBlocks => {
            lemma_shares::<ShapedOp<AttendTakenBlocks>>(words, size, (xs, ys), (out, made))
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- Copies of a weight
/// Port `p` of the contract is port `q`, or says that it is a copy of it.
spec fn is_copy(k: KernelContract, p: int, q: nat) -> bool {
    0 <= p < k.inputs.len() && (p == q || k.inputs[p].mirror == Some(q))
}

/// **What each chip reads from a copy of one port is alike on all chips.** `ports` are the copies,
/// chip by chip.
proof fn lemma_copies_alike(u: Lowered, b: int, x: OperandMeaning, ports: Seq<int>, q: nat)
    requires
        ports.len() == u.p.chips && q < u.k.inputs.len(),
        forall|c: int|
            0 <= c < ports.len() ==> is_copy(u.k, #[trigger] ports[c], q) && port_is(
                u,
                ports[c],
                c,
                x,
            ),
    ensures
        found_alike(u, b, x),
{
    reveal(tensors_at);
    reveal(found_alike);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
            r,
            i,
            b,
        ) implies #[trigger] taken_alike(x, u.start(r), i) by {
        let (w, ev, cx) = (u.start(r), u.unit(r), u.sem.codecs);
        lemma_own_run(u, r);
        assert(mirrors_agree(cx, u.k, ev, i)) by {
            lemma_own_row(u.k, ev, i);
            reveal(Lowered::sources_known);
            reveal(Lowered::request_known);
            reveal(Lowered::copies_agree);
        }
        assert(entry(ev) == r.m0 && ev.args == r.args);
        let one = port_tensors(cx, r.m0, r.args, u.k.inputs[q as int], i);
        assert forall|c: int| 0 <= c < w.chips implies #[trigger] tensors_at(x, w, c, i) == one by {
            let p = ports[c];
            assert(is_copy(u.k, p, q) && port_is(u, p, c, x));
            assert(mirror_agrees(cx, u.k, ev, i, p));
            reveal(port_is);
            assert(u.item(r, i));
        }
        reveal(taken_alike);
        assert(w.chips > 0 ==> tensors_at(x, w, 0, i) == one);
    }
}

// ---------------------------------------------------------------- The check
/// A node that is an operator by shared-out rows, of operands that are alike, owes nothing, and
/// every chip has it.
proof fn lemma_shared_node(
    u: Lowered,
    b: int,
    of: ProvedOperator,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        of.stands(u.sem.policy, u.k.body[b].op, words),
        u.p.chips > 0 && rows % (u.p.chips as int) == 0,
        of.shares_out(words, (u.p.chips as int, rows), xs, u.nodes[b].m),
        forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::shares_out);
    match of {
        ProvedOperator::Add => { lemma_shared_out::<Add>(u, b, words, rows, xs, to) },
        ProvedOperator::Concat => { lemma_shared_out::<Concat>(u, b, words, rows, xs, to) },
        ProvedOperator::ExpertWeights => {
            lemma_shared_out::<ExpertWeights>(u, b, words, rows, xs, to)
        },
        ProvedOperator::GatedSigmoid => {
            lemma_shared_out::<GatedSigmoid>(u, b, words, rows, xs, to)
        },
        ProvedOperator::GatedGelu => { lemma_shared_out::<GatedGeluTanh>(u, b, words, rows, xs, to)
        },
        ProvedOperator::GatedSilu => { lemma_shared_out::<GatedSilu>(u, b, words, rows, xs, to) },
        ProvedOperator::Lookup => { lemma_shared_out::<Lookup>(u, b, words, rows, xs, to) },
        ProvedOperator::Matmul => { lemma_shared_out::<Matmul>(u, b, words, rows, xs, to) },
        ProvedOperator::RepeatSlice => { lemma_shared_out::<RepeatSlice>(u, b, words, rows, xs, to)
        },
        ProvedOperator::RmsNorm => { lemma_shared_out::<RmsNorm>(u, b, words, rows, xs, to) },
        ProvedOperator::RmsNormPlusOne => {
            lemma_shared_out::<RmsNormPlusOne>(u, b, words, rows, xs, to)
        },
        ProvedOperator::Rotate => { lemma_shared_out::<Rotate>(u, b, words, rows, xs, to) },
        ProvedOperator::Scale => { lemma_shared_out::<Scale>(u, b, words, rows, xs, to) },
        ProvedOperator::Slice => { lemma_shared_out::<Slice>(u, b, words, rows, xs, to) },
        ProvedOperator::RotatePairs => { lemma_shared_out::<RotatePairs>(u, b, words, rows, xs, to)
        },
        ProvedOperator::CutGatedSilu => {
            lemma_shared_out::<ShapedOp<CutGatedSilu>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::GroupedMatmul => {
            lemma_shared_out::<ShapedOp<GroupedMatmul>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::RmsScale => {
            lemma_shared_out::<ShapedOp<RmsScale>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::RoutedWeights => {
            lemma_shared_out::<RoutedWeights>(u, b, words, rows, xs, to)
        },
        ProvedOperator::UnrotatePairs => {
            lemma_shared_out::<ShapedOp<UnrotatePairs>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::AttendBlocks => {
            lemma_shared_out::<ShapedOp<AttendBlocks>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::AttendTakenBlocks => {
            lemma_shared_out::<ShapedOp<AttendTakenBlocks>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::BlockEntry => {
            lemma_shared_out::<ShapedOp<BlockEntry>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::LookupBack => {
            lemma_shared_out::<ShapedOp<LookupBack>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::LookupInBlock => {
            lemma_shared_out::<ShapedOp<LookupInBlock>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::HyperIn => {
            lemma_shared_out::<ShapedOp<HyperIn>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::HyperLast => {
            lemma_shared_out::<ShapedOp<HyperLast>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::HyperOut => {
            lemma_shared_out::<ShapedOp<HyperOut>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::HyperWeights => {
            lemma_shared_out::<ShapedOp<HyperWeights>>(u, b, words, rows, xs, to)
        },
        _ => {},
    }
}

/// What the ports that were asked of the chips show: `x` is alike on all.
#[verifier::opaque]
pub(crate) open spec fn copies_asked(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    x: OperandMeaning,
) -> bool {
    forall|u: Lowered| #[trigger] h.given(u, asks, b) ==> found_alike(u, b, x)
}

/// Operand `a` of node `b` is alike on all chips: a node that every chip has, or copies of a port.
/// It is `v.0`, or with the format `v.1` the numbers that its bits are.
pub(crate) open spec fn alike_shown(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    a: int,
    v: (OperatorInput, Option<Element>),
) -> bool {
    match h.c.body@[b].args@[a] {
        OperandWire::Body(j) => j < b && h.is_everywhere(j as int),
        _ => copies_asked(h, asks, b, read_so(h.f.values(), v.0, v.1)),
    }
}

/// It stays so when more ports are asked.
pub(crate) proof fn lemma_alike_kept(
    h: HeldAgainst,
    (asks, more): (Seq<PortAsked>, Seq<PortAsked>),
    (b, a): (int, int),
    v: (OperatorInput, Option<Element>),
)
    requires
        asks.is_prefix_of(more) && alike_shown(h, asks, b, a, v),
    ensures
        alike_shown(h, more, b, a, v),
{
    if copies_asked(h, asks, b, read_so(h.f.values(), v.0, v.1)) {
        reveal(copies_asked);
        assert forall|u: Lowered| #[trigger] h.given(u, more, b) implies found_alike(
            u,
            b,
            read_so(h.f.values(), v.0, v.1),
        ) by {
            lemma_given_fewer(h, u, asks, more, b);
        }
    }
}

/// Such an operand, where it was found, is alike in each unit.
pub(crate) proof fn lemma_operand_alike(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    (b, a): (int, int),
    v: (OperatorInput, Option<Element>),
)
    requires
        h.given(u, asks, b) && 0 <= b < h.c.body@.len() && 0 <= a < h.c.body@[b].args@.len(),
        alike_shown(h, asks, b, a, v) && is_found(u, b, a, read_so(h.f.values(), v.0, v.1)),
    ensures
        found_alike(u, b, read_so(h.f.values(), v.0, v.1)),
{
    reveal(read_operand);
    assert(h.is_unit(u)) by {
        reveal(HeldAgainst::given);
    }
    lemma_unit(h, u);
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    match h.c.body@[b].args@[a] {
        OperandWire::Body(j) => {
            assert(u.k.body[b].args[a] == Operand::Body(j as nat));
            assert(on_every_chip(u, j as int)) by {
                reveal(HeldAgainst::given);
                assert(h.is_everywhere(j as int));
            }
            lemma_node_alike(u, b, j as int);
        },
        _ => {
            reveal(copies_asked);
        },
    }
}

/// Port `p` is port `q`, or says that it is a copy of it.
fn says_copy(ports: &[PortWire], p: usize, q: u64) -> (r: bool)
    requires
        p < ports@.len(),
    ensures
        r == (p == q || ports@[p as int].mirror == Some(q)),
{
    p as u64 == q || match ports[p].mirror {
        Some(of) => of == q,
        None => false,
    }
}

/// Whether the contract names a copy of port `q`.
fn has_copies(ports: &[PortWire], q: u64) -> bool {
    let mut p: usize = 0;
    while p < ports.len()
        invariant
            p <= ports@.len(),
        decreases ports@.len() - p,
    {
        if p as u64 != q && says_copy(ports, p, q) {
            return true;
        }
        p += 1;
    }
    false
}

/// Ask of each chip that it reads `read` from its own copy of port `p`. The copies are taken in the
/// contract's order, the first for chip 0. A port of which the contract names no copy is asked of
/// every chip: its array has to lie on all of them.
pub(crate) fn ask_copies(
    x: NodesAsked<'_>,
    b: usize,
    p: u64,
    read: PortRead,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> copies_asked(x.held(), final(asks)@, b as int, read.meaning(x.f.values())),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let inputs = x.asked.contract.inputs.as_slice();
    if p >= inputs.len() as u64 {
        return Err("a port that the contract has not");
    }
    let q = match inputs[p as usize].mirror {
        Some(q) => q,
        None => p,
    };
    if q >= inputs.len() as u64 {
        return Err("a copy of a port that the contract has not");
    }
    let chips = x.f.module().chips;
    let copied = has_copies(inputs, q);
    let ghost n = asks@.len();
    let ghost mut ports: Seq<int> = Seq::empty();
    let mut next: usize = q as usize;
    let mut c: u64 = 0;
    while c < chips
        invariant
            c <= chips && asks@.len() == n + c && n == old(asks)@.len() && ports.len() == c,
            next <= inputs@.len() && inputs@ == x.asked.contract.inputs@,
            !copied ==> next == q,
            old(asks)@.is_prefix_of(asks@),
            forall|d: int|
                #![trigger ports[d]]
                0 <= d < c ==> 0 <= ports[d] < inputs@.len() && ports[d] <= usize::MAX && (ports[d]
                    == q || inputs@[ports[d]].mirror == Some(q)) && asks@[n + d] == (PortAsked {
                    node: b,
                    port: ports[d] as usize,
                    chip: d as u64,
                    read,
                    below: None,
                }),
        decreases chips - c,
    {
        while copied && next < inputs.len() && !says_copy(inputs, next, q)
            invariant
                next <= inputs@.len() && (!copied ==> next == q),
            decreases inputs@.len() - next,
        {
            next += 1;
        }
        if next >= inputs.len() {
            return Err("a weight of which not every chip has a copy that the contract names");
        }
        let ghost was = asks@;
        asks.push(PortAsked { node: b, port: next, chip: c, read, below: None });
        proof {
            assert(was.is_prefix_of(asks@));
            lemma_prefix(old(asks)@, was, asks@);
            let had = ports;
            ports = ports.push(next as int);
            assert forall|d: int| #![trigger ports[d]] 0 <= d < c + 1 implies 0 <= ports[d]
                < inputs@.len() && ports[d] <= usize::MAX && (ports[d] == q
                || inputs@[ports[d]].mirror == Some(q)) && asks@[n + d] == (PortAsked {
                node: b,
                port: ports[d] as usize,
                chip: d as u64,
                read,
                below: None,
            }) by {
                if d < c {
                    assert(ports[d] == had[d] && asks@[n + d] == was[n + d]);
                }
            }
        }
        if copied {
            next += 1;
        }
        c += 1;
    }
    proof {
        let (h, f, all) = (x.held(), x.f.values(), asks@);
        reveal(copies_asked);
        assert forall|u: Lowered| #[trigger] h.given(u, all, b as int) implies found_alike(
            u,
            b as int,
            read.meaning(f),
        ) by {
            assert(h.is_unit(u) && all_stand(all, u, f)) by {
                reveal(HeldAgainst::given);
            }
            lemma_unit(h, u);
            assert(forall|k: int|
                0 <= k < inputs@.len() ==> #[trigger] u.k.inputs[k] == read_port(inputs@[k])) by {
                reveal(read_contract);
            }
            assert forall|d: int| 0 <= d < ports.len() implies is_copy(
                u.k,
                #[trigger] ports[d],
                q as nat,
            ) && port_is(u, ports[d], d, read.meaning(f)) by {
                let ask = all[n + d];
                assert(ask.stands(u, f)) by {
                    reveal(all_stand);
                }
                assert(ask.port == ports[d] && ask.chip == d && ask.read == read);
                let w = inputs@[ports[d]];
                assert(u.k.inputs[ports[d]] == read_port(w) && ports[d] < u.k.inputs.len());
                assert(ports[d] != q ==> read_port(w).mirror == Some(q as nat)) by {
                    reveal(read_port);
                }
                assert(is_copy(u.k, ports[d], q as nat));
                assert(port_is(u, ask.port as int, ask.chip as int, ask.read.meaning(f)));
            }
            lemma_copies_alike(u, b as int, read.meaning(f), ports, q as nat);
        }
    }
    Ok(())
}

/// Whether operand `a` of node `b` is alike on all chips. What that takes of the ports is added.
pub(crate) fn check_alike(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    v: (OperatorInput, Option<Element>),
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        a < x.asked.contract.body@[b as int].args@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> alike_shown(x.held(), final(asks)@, b as int, a as int, v),
{
    match &x.asked.contract.body[b].args[a] {
        OperandWire::Body(j) => {
            if *j < b as u64 && is_everywhere(x, *j as usize) {
                Ok(())
            } else {
                Err("rows that the chips share out, of a value that not every chip has")
            }
        },
        OperandWire::Input(p) => {
            ask_copies(x, b, *p, PortRead::Operand { x: v.0, bits_of: v.1 }, asks)
        },
        _ => Err("an operand that goes on over the items, which no note speaks of yet"),
    }
}

/// Each operand of the note is alike on all chips; `bits_of` is the mark of the node's value.
#[verifier::opaque]
pub(crate) open spec fn all_alike(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    (of, bits_of): (ProvedOperator, Option<Element>),
    operands: Seq<OperatorInput>,
) -> bool {
    forall|a: int|
        0 <= a < operands.len() ==> alike_shown(
            h,
            asks,
            b,
            a,
            (#[trigger] operands[a], mark_on(of, bits_of, a)),
        )
}

/// Whether each operand of node `b` is alike on all chips. What that takes of the ports is added.
pub(crate) fn check_all_alike(
    x: NodesAsked<'_>,
    b: usize,
    (of, bits_of): (ProvedOperator, Option<Element>),
    operands: &[OperatorInput],
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        operands@.len() == x.asked.contract.body@[b as int].args@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> all_alike(x.held(), final(asks)@, b as int, (of, bits_of), operands@),
{
    let ghost h = x.held();
    let numbers_first = matches!(of, ProvedOperator::Lookup);
    let mut a: usize = 0;
    while a < operands.len()
        invariant
            x.right() && b < x.who.nodes@.len() && h == x.held(),
            a <= operands@.len() == x.asked.contract.body@[b as int].args@.len(),
            numbers_first == (of is Lookup) && old(asks)@.is_prefix_of(asks@),
            forall|k: int|
                0 <= k < a ==> alike_shown(
                    h,
                    asks@,
                    b as int,
                    k,
                    (#[trigger] operands@[k], mark_on(of, bits_of, k)),
                ),
        decreases operands@.len() - a,
    {
        let own_bits = if numbers_first && a == 0 {
            None
        } else {
            bits_of
        };
        let ghost was = asks@;
        let said = check_alike(x, (b, a), (operands[a], own_bits), asks);
        proof {
            lemma_prefix(old(asks)@, was, asks@);
            assert forall|k: int| 0 <= k < a implies alike_shown(
                h,
                asks@,
                b as int,
                k,
                (#[trigger] operands@[k], mark_on(of, bits_of, k)),
            ) by {
                lemma_alike_kept(
                    h,
                    (was, asks@),
                    (b as int, k),
                    (operands@[k], mark_on(of, bits_of, k)),
                );
            }
        }
        said?;
        a += 1;
    }
    proof {
        reveal(all_alike);
    }
    Ok(())
}

/// **What the two checks of a node's operands give**: in each unit they are alike on all chips. The
/// first list of what is asked is where they were found.
pub(crate) proof fn lemma_all_alike(
    h: HeldAgainst,
    u: Lowered,
    (first, asks): (Seq<PortAsked>, Seq<PortAsked>),
    b: int,
    (of, bits_of): (ProvedOperator, Option<Element>),
    operands: Seq<OperatorInput>,
)
    requires
        h.given(u, asks, b) && first.is_prefix_of(asks) && 0 <= b < h.c.body@.len(),
        operands.len() == h.c.body@[b].args@.len(),
        operands_right(h, first, b, taken(h.f.values(), operands, of, bits_of)),
        all_alike(h, asks, b, (of, bits_of), operands),
    ensures
        ({
            let xs = taken(h.f.values(), operands, of, bits_of);
            &&& h.is_unit(u) && all_found(u, b, xs)
            &&& forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a])
        }),
{
    let (f, xs) = (h.f.values(), taken(h.f.values(), operands, of, bits_of));
    lemma_given_fewer(h, u, first, asks, b);
    assert forall|k: int| 0 <= k < xs.len() implies operand_right(
        h,
        first,
        b,
        k,
        #[trigger] xs[k],
    ) by {
        lemma_one_right(h, first, b, xs, k);
    }
    lemma_all_found(h, u, first, b, xs);
    assert forall|k: int| 0 <= k < xs.len() implies found_alike(u, b, #[trigger] xs[k]) by {
        let v = (operands[k], mark_on(of, bits_of, k));
        assert(xs[k] == read_so(f, v.0, v.1));
        assert(is_found(u, b, k, xs[k])) by {
            reveal(all_found);
        }
        assert(alike_shown(h, asks, b, k, v)) by {
            reveal(all_alike);
        }
        lemma_operand_alike(h, u, asks, (b, k), v);
    }
}

/// **A node of such a note** owes nothing, and every chip has it, in one unit.
proof fn lemma_found_shared_out(
    h: HeldAgainst,
    u: Lowered,
    (first, asks): (Seq<PortAsked>, Seq<PortAsked>),
    b: int,
    of: ProvedOperator,
    (words, rows, value): (Seq<u64>, u64, Val),
    operands: Seq<OperatorInput>,
)
    requires
        h.given(u, asks, b) && first.is_prefix_of(asks) && 0 <= b < h.c.body@.len(),
        h.who.nodes@.len() == h.c.body@.len() && operands.len() == h.c.body@[b].args@.len(),
        h.who.nodes@[b].at == (ValueSeen { value, bits_of: None, of: SeenAs::Itself }),
        head_right(h, b, of, words, rows),
        operands_right(h, first, b, taken(h.f.values(), operands, of, None)),
        all_alike(h, asks, b, (of, None), operands),
        0 < h.f.values().chips && rows as int % h.f.values().chips == 0,
        h.f.values().chips == h.f.it().chips,
        of.shares_out(
            attr_words(words),
            (h.f.values().chips, rows as int),
            operands.map_values(|v: OperatorInput| h.f.values().operand(v)),
            (h.f.values().m)(value),
        ),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    let (f, xs) = (h.f.values(), taken(h.f.values(), operands, of, None));
    lemma_all_alike(h, u, (first, asks), b, (of, None), operands);
    lemma_unit(h, u);
    reveal(head_right);
    assert(xs =~= operands.map_values(|v: OperatorInput| f.operand(v)));
    assert(u.nodes[b].m == (f.m)(value));
    lemma_shared_node(u, b, of, attr_words(words), rows as int, xs, f.ty(value));
}

/// Whether node `b` is the operator by shared-out rows that the note says.
pub(crate) fn check_shared_out(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is SharedOut && x.held().tokens_of(b as int) is None
            && !x.held().is_drawn(b as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let (of, words, rows, operands, value) = match note {
        LoweringNote::SharedOut { of, words, rows, operands, value } => (
            *of,
            words,
            *rows,
            operands,
            *value,
        ),
        _ => return Err("a node whose note is no operator's"),
    };
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    check_head(x, b, of, words.as_slice(), rows, value)?;
    check_operands(x, b, of, operands.as_slice(), None, asks)?;
    let ghost first = asks@;
    let said = check_all_alike(x, b, (of, None), operands.as_slice(), asks);
    proof {
        lemma_prefix(old(asks)@, first, asks@);
    }
    said?;
    proof {
        let h = x.held();
        reveal(LoweringNote::holds);
        reveal(node_right);
        assert(h.who.nodes@[b as int].at == (ValueSeen {
            value,
            bits_of: None,
            of: SeenAs::Itself,
        }));
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) && gives_on(h, u, b as int) by {
            let made = (words@, rows, value);
            lemma_found_shared_out(h, u, (first, asks@), b as int, of, made, operands@);
        }
    }
    Ok(())
}

} // verus!
