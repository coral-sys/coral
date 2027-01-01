//! **What the first chip computes and gives to all** ([`LoweringNote::GivenOn`]): the weights of a
//! row's experts. Each chip weighs its own part of the experts by them, so all have to have the
//! same bits, and what each would compute for itself is only believed to be the same. The node is
//! the first chip's, by what that chip has of its operands, and every chip has its value.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // and not the statement's own of this name
use super::nodes::{check_head, check_operands};
#[cfg(verus_keep_ghost)]
use super::nodes::{lemma_all_found, lemma_one_right, taken};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use crate::emit::OperatorInput;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::world,
    num::*,
    ops::{inside, is_own},
    requests::*,
    unit::*,
    HloMeaning, RunStart,
};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*,
    compose::*,
    experts::choice::{lemma_own_is_given, takes_experts},
    given_bits::{counts_given, numbers_given},
    operators::*,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::weights::ExpertWeights;
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::kernel_contract::*, model::eval::Tensor};
use vstd::prelude::*;

verus! {

/// **`own` is on the first chip the operator of what this chip has of `xs`**, for each of `rows`
/// items. Of the other chips nothing is said: where the first one weighs its own choice before it
/// gives both to all, what another chip computed is of another choice, and nobody reads it.
#[verifier::opaque]
pub(crate) open spec fn lowers_on_first<A: OpSpec>(
    words: Seq<nat>,
    (chips, rows): (int, int),
    xs: Seq<OperandMeaning>,
    own: HloMeaning,
) -> bool {
    forall|w: RunStart, i: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= i < rows ==> #[trigger] lowers_at::<A>(
            words,
            xs,
            own,
            w,
            0,
            i,
        )
}

/// What every chip has right the first one has.
pub(crate) proof fn lemma_first_too<A: OpSpec>(
    words: Seq<nat>,
    (chips, rows): (int, int),
    xs: Seq<OperandMeaning>,
    own: HloMeaning,
)
    requires
        lowers::<A>(words, rows, xs, own) && chips > 0,
    ensures
        lowers_on_first::<A>(words, (chips, rows), xs, own),
{
    reveal(lowers);
    reveal(lowers_on_first);
}

/// **What the first chip made of its own choice it made of the one that went to all.** The weights
/// go in one sum with their choice, so they are there before the chips have the choice.
pub(crate) proof fn lemma_of_given<A: OpSpec>(
    words: Seq<nat>,
    (chips, rows): (int, u64),
    (experts, chosen): (u64, u64),
    scores: HloMeaning,
    (ids, own_ids): (HloMeaning, HloMeaning),
    own: HloMeaning,
)
    requires
        lowers::<A>(
            words,
            rows as int,
            seq![OperandMeaning::Rows(scores), OperandMeaning::Rows(own_ids)],
            own,
        ),
        counts_given(ids, own_ids, chips) && chips > 0 && experts <= i32::MAX,
        typed_as(own_ids, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        typed_as(ids, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        takes_experts(own_ids, experts as nat, chosen as nat),
    ensures
        lowers_on_first::<A>(
            words,
            (chips, rows as int),
            seq![OperandMeaning::Rows(scores), OperandMeaning::Rows(ids)],
            own,
        ),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(scores), OperandMeaning::Rows(ids)];
    let ys = seq![OperandMeaning::Rows(scores), OperandMeaning::Rows(own_ids)];
    reveal(lowers_on_first);
    assert forall|w: RunStart, i: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= i
            < rows implies #[trigger] lowers_at::<A>(words, xs, own, w, 0, i) by {
        lemma_own_is_given((ids, own_ids), (chips, rows), (experts, chosen), w, i);
        assert(lowers_at::<A>(words, ys, own, w, 0, i)) by {
            reveal(lowers);
        }
        assert(tensor_of(xs[1], w, 0, i) == tensor_of(ys[1], w, 0, i)) by {
            reveal(tensor_of);
        }
        assert(tensors_at(xs[1], w, 0, i) == tensors_at(ys[1], w, 0, i));
        assert(tensors_of(xs, w, 0, i) =~= tensors_of(ys, w, 0, i)) by {
            assert(xs[0] == ys[0]);
        }
        reveal(all_known);
        reveal(lowers_at);
    }
}

/// **Where a node's operator has a value, it has one of the operands as they were found**, and all
/// of these are known.
pub(crate) proof fn lemma_exact_in_run<A: OpSpec>(
    u: Lowered,
    b: int,
    (r, i): (ProgramLaunch, int),
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
)
    requires
        0 <= b < u.k.body.len() && is_operator::<A>(u.sem, u.k.body[b].op, words),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
        node_defined(u.exact(), u.k, u.unit(r), i, b),
        xs.len() == u.k.body[b].args.len(),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
    ensures
        all_known(xs, u.start(r), u.nodes[b].chip, i),
        A::exact(words, tensors_of(xs, u.start(r), u.nodes[b].chip, i)) is Some,
{
    reveal(tensors_at);
    let (w, c) = (u.start(r), u.nodes[b].chip);
    let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
    let given = body_ins(u.k, u.unit(r), ins, i, b);
    assert forall|a: int| 0 <= a < xs.len() implies (#[trigger] tensors_at(xs[a], w, c, i)) is Some
        && given[a] == tensors_at(xs[a], w, c, i)->0 by {
        assert(u.operand_is(b, a, xs[a]));
        reveal(Lowered::operand_is);
    }
    assert(all_known(xs, w, c, i)) by {
        reveal(all_known);
    }
    assert(given =~= tensors_of(xs, w, c, i));
    reveal(is_operator);
    reveal(node_defined);
    let t = choose|t: Tensor| #[trigger] (u.exact().policy.rel)(u.k.body[b].op, given, t);
    assert((u.sem.policy.exact)(u.k.body[b].op, given) == A::exact(words, given));
}

/// A node that is known has a value.
pub(crate) proof fn lemma_known_is_defined(u: Lowered, r: ProgramLaunch, i: int, b: int)
    requires
        u.node_known(r, i, b),
    ensures
        node_defined(u.exact(), u.k, u.unit(r), i, b),
{
    reveal(node_defined);
}

/// A row that the first chip knows is every chip's.
proof fn lemma_row_given((out, own): (HloMeaning, HloMeaning), to: Ty, w: RunStart, c: int, i: int)
    requires
        w.exact && 0 <= c < w.chips && numbers_given(out, own, w.chips as int),
        typed_as(out, to) && typed_as(own, to) && float_format(to.element),
        is_row(own(w), 0, i) && 0 <= i < to.shape[0] && to.shape.len() == 2,
    ensures
        is_row(out(w), c, i) && row_of(out(w), c, i) == row_of(own(w), 0, i),
{
    assert(out(w).ty == to && own(w).ty == to) by {
        reveal(typed_as);
    }
    reveal(is_row);
    reveal(row_of);
    assert forall|e: int| 0 <= e < to.shape[1] implies #[trigger] cell(out(w), c, i, e) == cell(
        own(w),
        0,
        i,
        e,
    ) && cell(own(w), 0, i, e) is Real by {
        reveal(numbers_given);
        assert(is_known(to.element, cell(own(w), 0, i, e)));
        assert(inside(to.shape, seq![i, e])) by {
            reveal(inside);
        }
    }
    assert(row_of(out(w), c, i) =~= row_of(own(w), 0, i));
}

/// **The first chip's node of such a value** owes nothing, and every chip has it.
proof fn lemma_given_node<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    own: HloMeaning,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs) && u.nodes[b].chip == 0,
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        lowers_on_first::<A>(words, (u.p.chips as int, rows), xs, own),
        typed_as(own, to) && float_format(to.element) && to.shape[0] == rows,
        numbers_given(u.nodes[b].m, own, u.p.chips as int),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    reveal(tensors_at);
    let out = u.nodes[b].m;
    lemma_is_operator::<A>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, to);
    lemma_found(u, b, xs);
    // The first chip's own row, where the operator has a value of what it has.
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) && all_known(xs, u.start(r), 0, i) && A::exact(
            words,
            tensors_of(xs, u.start(r), 0, i),
        ) is Some implies is_row(own(u.start(r)), 0, i) && row_of(own(u.start(r)), 0, i)
        == A::exact(words, tensors_of(xs, u.start(r), 0, i))->0 by {
        let w = u.start(r);
        lemma_own_run(u, r);
        assert(0 <= i < rows) by {
            reveal(fewer_items);
        }
        assert(is_own(w.own)) by {
            reveal(Lowered::happened);
            reveal(world);
        }
        assert(lowers_at::<A>(words, xs, own, w, 0, i)) by {
            reveal(lowers_on_first);
        }
        reveal(lowers_at);
    }
    assert(lowers_in_runs::<A>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<A>(words, xs, out, u.start(r), u.nodes[b].chip, i) by {
            let w = u.start(r);
            lemma_own_run(u, r);
            reveal(lowers_at);
            assert(0 <= i < rows) by {
                reveal(fewer_items);
            }
            if all_known(xs, w, 0, i) && A::exact(words, tensors_of(xs, w, 0, i)) is Some {
                lemma_row_given((out, own), to, w, 0, i);
            }
        }
    }
    lemma_node_in_runs::<A>(u, b, words, rows, xs);
    reveal(on_every_chip);
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, b, c) by {
        lemma_own_run(u, r);
        assert(0 <= i < rows) by {
            reveal(fewer_items);
        }
        lemma_known_with(u, r, i, b);
        lemma_known_is_defined(u, r, i, b);
        lemma_exact_in_run::<A>(u, b, (r, i), words, xs);
        lemma_row_given((out, own), to, u.start(r), c, i);
        lemma_row_given((out, own), to, u.start(r), 0, i);
        reveal(has_row_of);
    }
}

/// Whether node `b` is what the first chip gives to all, by the note.
pub(crate) fn check_given_on(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is GivenOn && x.held().tokens_of(b as int) is None
            && !x.held().is_drawn(b as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (of, words, rows, operands, value) = match note {
        LoweringNote::GivenOn { of, words, rows, operands, value, .. } => (
            *of,
            words,
            *rows,
            operands,
            *value,
        ),
        _ => return Err("a node whose note is no operator's"),
    };
    match of {
        ProvedOperator::ExpertWeights => {},
        _ => return Err("an operator that is not known to go from the first chip to all"),
    }
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    check_head(x, b, of, words.as_slice(), rows, value)?;
    if x.who.nodes[b].chip != 0 {
        return Err("the first chip's numbers, for a node of another chip");
    }
    check_operands(x, b, of, operands.as_slice(), None, asks)?;
    proof {
        let (h, f, ws) = (x.held(), x.f.values(), attr_words(words@));
        let own = note->GivenOn_own;
        let xs = taken(f, operands@, of, None);
        lemma_has_types(x.steps);
        reveal(LoweringNote::holds);
        reveal(node_right);
        assert(xs =~= operands@.map_values(|v: OperatorInput| f.operand(v)));
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) && gives_on(h, u, b as int) by {
            assert forall|a: int| 0 <= a < xs.len() implies operand_right(
                h,
                asks@,
                b as int,
                a,
                #[trigger] xs[a],
            ) by {
                lemma_one_right(h, asks@, b as int, xs, a);
            }
            lemma_all_found(h, u, asks@, b as int, xs);
            lemma_unit(h, u);
            reveal(head_right);
            assert(u.nodes[b as int].m == (f.m)(value));
            assert(typed_as((f.m)(own), f.ty(own))) by {
                reveal(has_types);
                reveal(typed_as);
            }
            lemma_given_node::<ExpertWeights>(
                u,
                b as int,
                ws,
                rows as int,
                xs,
                (f.m)(own),
                f.ty(value),
            );
        }
    }
    Ok(())
}

} // verus!
