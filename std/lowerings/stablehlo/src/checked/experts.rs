//! **A choice of experts** ([`LoweringNote::Experts`], `check_experts`): on every chip the value
//! has for each row the numbers of the experts that one chip takes, by its own logits; or, as
//! DeepSeek-V4's router does it, by the score of each and a bias. That chip is the first one for
//! all rows, or each chip for its own run of them, which a gather then gives to all. In the second
//! form every operand has to be the same numbers on all chips (`super::shared_out`,
//! `check_all_alike`).
//!
//! The operator accepts more than one choice, where scores are as good as equal, so the statement
//! asks that what was taken is one that it accepts. Of nothing else is anything left out: only a
//! drawn token may be one that is not accepted (`may_be_asked`). The nodes behind a choice are then
//! right for the experts that were taken, as they are for any value of a node.
//!
//! Whatever the logits are, no numbers among them too, the row is `chosen` different experts, the
//! same on all chips. So the outputs that store it hold just that (`always_known`).
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::chosen::{all_have, lemma_known_everywhere, lemma_row_on_all};
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // and not the statement's own of this name
use super::held::{NodesAsked, PortAsked};
use super::nodes::{check_head, check_operands};
#[cfg(verus_keep_ghost)]
use super::nodes::{lemma_all_found, lemma_one_right, taken};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::*;
use super::shared_out::check_all_alike;
#[cfg(verus_keep_ghost)]
use super::shared_out::{found_alike, lemma_all_alike};
use crate::emit::OperatorInput;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::world,
    num::*,
    ops::{is_own, HloValue},
    requests::*,
    unit::*,
    HloMeaning, RunStart,
};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*,
    experts::{by_score::*, choice::*, score::*, shared_choice::accepted},
    operators::*,
    rows::*,
    shared_out::{lemma_right_everywhere, made_by_the_owner, right_for, taken_alike},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    experts::choice::{distinct_below, group_size, held, ExpertChoice},
    routed::RoutedChoice,
};
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::kernel_contract::*, model::eval::Tensor};
use vstd::prelude::*;

verus! {

/// **What the first chip took for a row is one that the operator accepts**, where that chip knows
/// what the operator takes in.
#[verifier::opaque]
spec fn takes_accepted<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
    (chips, rows): (int, int),
) -> bool {
    forall|w: RunStart, i: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= i < rows && #[trigger] all_known(
            xs,
            w,
            0,
            i,
        ) ==> acceptable::<A>(words, tensors_of(xs, w, 0, i), row_of(out(w), 0, i))
}

/// **What is found of a choice**: the node is operator `A` with these words, on the first chip, of
/// `xs`, and its value is the first chip's choice, on all. No choice is the only right one.
#[verifier::opaque]
spec fn is_choice_node<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: u64,
    (experts, chosen): (u64, u64),
) -> bool {
    let chips = u.p.chips as int;
    &&& 0 <= b < u.k.body.len() && u.k.body[b].args.len() == xs.len() && u.nodes[b].chip == 0
    &&& has_its_rows(u, b, rows as int, Ty { element: Element::I32, shape: seq![rows, chosen] })
    &&& stands_for::<A>(u.sem.policy, u.k.body[b].op, words)
    &&& forall|ins: Seq<Seq<Tensor>>| #[trigger] A::exact(words, ins) is None
    &&& experts <= i32::MAX && chips > 0
    &&& forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a])
    &&& chooses_for_all(u.nodes[b].m, chips, rows as int, experts as nat, chosen as nat)
    &&& accepted_in_runs::<A>(u, b, words, xs)
}

/// **What was taken for an item is one that the operator accepts**, in each of the unit's own runs,
/// where the first chip knows what the operator takes in and what the node may rest on is known.
#[verifier::opaque]
spec fn accepted_in_runs<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b)
            && #[trigger] all_known(xs, u.start(r), 0, i) ==> acceptable::<A>(
            words,
            tensors_of(xs, u.start(r), 0, i),
            row_of((u.nodes[b].m)(u.start(r)), 0, i),
        )
}

/// The first chip's choice for all rows is.
proof fn lemma_first_accepted<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: int,
)
    requires
        takes_accepted::<A>(words, xs, u.nodes[b].m, (u.p.chips as int, rows)),
        fewer_items(u, rows),
    ensures
        accepted_in_runs::<A>(u, b, words, xs),
{
    reveal(accepted_in_runs);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b)
            && #[trigger] all_known(xs, u.start(r), 0, i) implies acceptable::<A>(
        words,
        tensors_of(xs, u.start(r), 0, i),
        row_of((u.nodes[b].m)(u.start(r)), 0, i),
    ) by {
        lemma_own_run(u, r);
        lemma_run_is_own(u, r);
        assert(0 <= i < rows) by {
            reveal(fewer_items);
        }
        reveal(takes_accepted);
    }
}

/// So is a choice that each chip made for its own rows, if all chips have the operands alike.
proof fn lemma_owners_accepted<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: int,
)
    requires
        made_by_the_owner(accepted::<A>(words), (u.p.chips as int, rows), xs, u.nodes[b].m),
        u.p.chips > 0 && rows % (u.p.chips as int) == 0 && fewer_items(u, rows),
        forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
    ensures
        accepted_in_runs::<A>(u, b, words, xs),
{
    let (right, size, m) = (accepted::<A>(words), (u.p.chips as int, rows), u.nodes[b].m);
    reveal(accepted_in_runs);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b)
            && #[trigger] all_known(xs, u.start(r), 0, i) implies acceptable::<A>(
        words,
        tensors_of(xs, u.start(r), 0, i),
        row_of(m(u.start(r)), 0, i),
    ) by {
        let w = u.start(r);
        lemma_own_run(u, r);
        lemma_run_is_own(u, r);
        assert(0 <= i < rows) by {
            reveal(fewer_items);
        }
        assert forall|a: int| 0 <= a < xs.len() implies taken_alike(#[trigger] xs[a], w, i) by {
            assert(found_alike(u, b, xs[a]));
            reveal(found_alike);
        }
        lemma_right_everywhere(right, size, xs, m, w, (0, 0), i);
        assert(right_for(right, xs, (w, 0), m, (0, i)));
    }
}

/// The words of a softmax's choice without groups.
spec fn choice_words(experts: u64, chosen: u64) -> Seq<nat> {
    seq![experts as nat, chosen as nat, 0, 1, 1]
}

/// The operator takes them.
proof fn lemma_words_wf(experts: u64, chosen: u64)
    requires
        1 <= chosen <= experts,
    ensures
        ExpertChoice::wf(choice_words(experts, chosen)),
{
    let w = choice_words(experts, chosen);
    vstd::arithmetic::div_mod::lemma_div_basics(experts as int);
    assert(group_size(w) == experts);
    assert(experts as int % 1 == 0);
}

/// **Every row is known, and one on all chips**, whatever the operands are.
proof fn lemma_always_taken<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: u64,
    of: (u64, u64),
)
    requires
        is_choice_node::<A>(u, b, words, xs, rows, of),
    ensures
        u.always_known(b),
{
    let to = Ty { element: Element::I32, shape: seq![rows, of.1] };
    reveal(is_choice_node);
    lemma_has_shape(u, b, rows as int, to);
    reveal(Lowered::always_known);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) implies u.row_on_all(r, i, b) && has_its_length(
        u.k,
        u.unit(r),
        i,
        b,
    ) by {
        let (w, m, chips) = (u.start(r), u.nodes[b].m, u.p.chips as int);
        lemma_own_run(u, r);
        lemma_run_is_own(u, r);
        assert(0 <= i < rows) by {
            reveal(fewer_items);
        }
        assert(one_choice(m(w), chips, i, of.0 as nat, of.1 as nat)) by {
            reveal(chooses_for_all);
        }
        let ids = choose|ids: Seq<int>|
            distinct_below(ids, of.1 as nat, of.0 as nat) && #[trigger] all_hold_ids(
                m(w),
                chips,
                i,
                ids,
            );
        assert(ids.len() == of.1) by {
            reveal(distinct_below);
        }
        assert(m(w).ty == to) by {
            reveal(typed_as);
        }
        lemma_ids_known(m(w), chips, i, ids, to);
        lemma_row_on_all(u, r, i, b, held(ids));
        lemma_all_rows(u, b, rows as int, to, r, i);
    }
}

/// Such a row is known on every chip as these numbers.
proof fn lemma_ids_known(v: HloValue, chips: int, i: int, ids: Seq<int>, to: Ty)
    requires
        v.ty == to && to.element is I32 && to.shape.len() == 2,
        ids.len() == to.shape[1],
        all_hold_ids(v, chips, i, ids),
    ensures
        all_have(v, chips, i, held(ids)),
{
    reveal(all_have);
    assert forall|c: int| 0 <= c < chips implies #[trigger] is_row(v, c, i) && row_of(v, c, i)
        == held(ids) by {
        assert(holds_ids(v, c, i, ids));
        lemma_holds_row(v, c, i, ids);
    }
}

/// The run has what a choice's statement speaks of: its own orders are orders.
proof fn lemma_run_is_own(u: Lowered, r: ProgramLaunch)
    requires
        u.happened(r),
    ensures
        is_own(u.start(r).own),
{
    reveal(world);
    reveal(Lowered::happened);
}

/// The row of a choice, by the numbers that all chips hold.
proof fn lemma_held_row(
    out: HloMeaning,
    w: RunStart,
    i: int,
    ids: Seq<int>,
    (chips, rows, chosen): (int, u64, u64),
)
    requires
        chips > 0 && ids.len() == chosen,
        typed_as(out, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        all_hold_ids(out(w), chips, i, ids),
    ensures
        row_of(out(w), 0, i) == held(ids),
{
    assert(out(w).ty == (Ty { element: Element::I32, shape: seq![rows, chosen] })) by {
        reveal(typed_as);
    }
    assert(holds_ids(out(w), 0, i, ids));
    lemma_holds_row(out(w), 0, i, ids);
}

/// **The experts with the largest logits are accepted** by `coral/expert-choice`.
proof fn lemma_largest_accepted(
    (logits, out): (HloMeaning, HloMeaning),
    given: Ty,
    (chips, rows): (int, u64),
    of: (u64, u64),
)
    requires
        chips > 0 && 1 <= of.1 <= of.0,
        typed_as(logits, given) && is_logits(given, rows, of.0),
        typed_as(out, Ty { element: Element::I32, shape: seq![rows, of.1] }),
        chooses_largest(out, logits, (chips, rows as int), of.1 as nat),
    ensures
        takes_accepted::<ExpertChoice>(
            choice_words(of.0, of.1),
            seq![OperandMeaning::Rows(logits)],
            out,
            (chips, rows as int),
        ),
{
    reveal(tensors_at);
    let (words, xs) = (choice_words(of.0, of.1), seq![OperandMeaning::Rows(logits)]);
    reveal(takes_accepted);
    lemma_words_wf(of.0, of.1);
    assert forall|w: RunStart, i: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= i < rows && #[trigger] all_known(
            xs,
            w,
            0,
            i,
        ) implies acceptable::<ExpertChoice>(
        words,
        tensors_of(xs, w, 0, i),
        row_of(out(w), 0, i),
    ) by {
        let l = row_of(logits(w), 0, i);
        assert(is_row(logits(w), 0, i) && tensors_of(xs, w, 0, i) =~= seq![seq![l]]) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, 0, i) is Some);
        }
        assert(l.len() == of.0) by {
            reveal(typed_as);
            reveal(row_of);
        }
        reveal(chooses_largest);
        let ids = choose|ids: Seq<int>|
            {
                &&& distinct_below(ids, of.1 as nat, l.len()) && none_larger_left(l, ids)
                &&& #[trigger] all_hold_ids(out(w), chips, i, ids)
            };
        assert(ids.len() == of.1) by {
            reveal(distinct_below);
        }
        lemma_held_row(out, w, i, ids, (chips, rows, of.1));
        theorem_choice_accepted(words, l, ids);
    }
}

/// **The experts with the largest score and bias are accepted** by `coral/routed-choice`.
proof fn lemma_by_score_accepted(
    (logits, bias, out): (HloMeaning, HloMeaning, HloMeaning),
    (given, by): (Ty, Ty),
    (chips, rows): (int, u64),
    of: (u64, u64),
)
    requires
        chips > 0 && 1 <= of.1 <= of.0,
        typed_as(logits, given) && is_logits(given, rows, of.0),
        typed_as(bias, by) && is_bias(by, of.0),
        typed_as(out, Ty { element: Element::I32, shape: seq![rows, of.1] }),
        chooses_by_score(out, logits, bias, (chips, rows as int), of.1 as nat),
    ensures
        takes_accepted::<RoutedChoice>(
            seq![of.0 as nat, of.1 as nat],
            seq![OperandMeaning::Rows(logits), OperandMeaning::Flat(bias)],
            out,
            (chips, rows as int),
        ),
{
    reveal(tensors_at);
    let words = seq![of.0 as nat, of.1 as nat];
    let xs = seq![OperandMeaning::Rows(logits), OperandMeaning::Flat(bias)];
    reveal(takes_accepted);
    assert forall|w: RunStart, i: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= i < rows && #[trigger] all_known(
            xs,
            w,
            0,
            i,
        ) implies acceptable::<RoutedChoice>(
        words,
        tensors_of(xs, w, 0, i),
        row_of(out(w), 0, i),
    ) by {
        let (l, t) = (row_of(logits(w), 0, i), flat_of(bias(w), 0));
        assert(is_row(logits(w), 0, i) && is_flat(bias(w), 0) && tensors_of(xs, w, 0, i) =~= seq![
            seq![l],
            seq![t],
        ]) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, 0, i) is Some && tensor_of(xs[1], w, 0, i) is Some);
        }
        assert(l.len() == of.0 && t.len() == of.0) by {
            reveal(typed_as);
            reveal(row_of);
            reveal(flat_of);
            lemma_only_line(of.0, 0);
        }
        reveal(chooses_by_score);
        let s = biased(l, t);
        let ids = choose|ids: Seq<int>|
            {
                &&& distinct_below(ids, of.1 as nat, s.len()) && none_larger_left(s, ids)
                &&& #[trigger] all_hold_ids(out(w), chips, i, ids)
            };
        assert(ids.len() == of.1) by {
            reveal(distinct_below);
        }
        lemma_held_row(out, w, i, ids, (chips, rows, of.1));
        theorem_routed_choice_accepted(words, (l, t), ids);
    }
}

/// **What the contract's node takes in for an item is what the first chip has of `xs`**, and that
/// chip knows it.
proof fn lemma_takes_in(u: Lowered, b: int, xs: Seq<OperandMeaning>, r: ProgramLaunch, i: int)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == xs.len() && u.nodes[b].chip == 0,
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        all_known(xs, u.start(r), 0, i),
        body_ins(u.k, u.unit(r), item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b)
            == tensors_of(xs, u.start(r), 0, i),
{
    reveal(tensors_at);
    let w = u.start(r);
    let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
    let (given, ts) = (body_ins(u.k, u.unit(r), ins, i, b), tensors_of(xs, w, 0, i));
    assert forall|a: int| 0 <= a < xs.len() implies tensors_at(xs[a], w, 0, i) is Some && given[a]
        == #[trigger] ts[a] by {
        assert(u.operand_is(b, a, xs[a]));
        assert(u.operand_there((r, i), (b, a), xs[a], 0)) by {
            reveal(Lowered::operand_is);
        }
    }
    assert(given.len() == xs.len() && ts.len() == xs.len());
    assert(given =~= ts);
    reveal(all_known);
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] tensors_at(
        xs[a],
        w,
        0,
        i,
    ) is Some by {
        assert(given[a] == ts[a]);
    }
}

/// **The choice is the contract's node**: what was taken is what the operator accepts.
proof fn lemma_choice_node<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: u64,
    of: (u64, u64),
)
    requires
        is_choice_node::<A>(u, b, words, xs, rows, of),
        u.always_known(b),
    ensures
        u.node_owed(b),
{
    reveal(tensors_at);
    assert({
        &&& 0 <= b < u.k.body.len() && u.k.body[b].args.len() == xs.len() && u.nodes[b].chip == 0
        &&& stands_for::<A>(u.sem.policy, u.k.body[b].op, words) && fewer_items(u, rows as int)
        &&& forall|ins: Seq<Seq<Tensor>>| #[trigger] A::exact(words, ins) is None
        &&& forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a])
        &&& accepted_in_runs::<A>(u, b, words, xs)
    }) by {
        reveal(is_choice_node);
    }
    reveal(Lowered::node_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) && node_defined(u.exact(), u.k, u.unit(r), i, b) && may_be_asked(
            u.exact(),
            u.ops,
            u.k,
            u.unit(r),
            i,
            b,
        ) implies u.node_known(r, i, b) by {
        let (w, m, ev, op) = (u.start(r), u.nodes[b].m, u.unit(r), u.k.body[b].op);
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let given = body_ins(u.k, ev, ins, i, b);
        let t = row_of(m(w), 0, i);
        assert(entry(ev) == r.m0 && ev.args == r.args);
        assert(0 <= i < rows) by {
            reveal(fewer_items);
        }
        lemma_takes_in(u, b, xs, r, i);
        assert(acceptable::<A>(words, given, t)) by {
            reveal(accepted_in_runs);
        }
        assert(is_row(m(w), 0, i) && has_its_length(u.k, ev, i, b)) by {
            reveal(Lowered::always_known);
            reveal(Lowered::row_on_all);
            assert(u.item(r, i));
        }
        reveal(has_its_length);
        assert(ev.body_values[(i, b)] == t);
        assert((u.sem.policy.rel)(op, given, t) && (u.sem.policy.exact)(op, given) is None) by {
            reveal(stands_for);
            assert(A::exact(words, given) is None);
        }
        assert((u.exact().policy.rel)(op, given, ev.body_values[(i, b)]));
    }
}

/// What a true note of a choice says of a node that has its value on the first chip and its
/// operands.
proof fn lemma_note_owes(
    f: ModuleValues,
    note: LoweringNote,
    u: Lowered,
    b: int,
    xs: Seq<OperandMeaning>,
)
    requires
        note.holds(f) && note is Experts && has_types(f) && f.chips == u.p.chips,
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == xs.len() && u.nodes[b].chip == 0,
        u.nodes[b].m == (f.m)(note->Experts_value),
        has_its_rows(u, b, note->Experts_rows as int, f.ty(note->Experts_value)),
        operator_of(note).stands(u.sem.policy, u.k.body[b].op, attr_words(note->Experts_words@)),
        xs =~= operands_of(note).map_values(|v: OperatorInput| f.operand(v)),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
        note->Experts_by_owner ==> forall|a: int|
            0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a]),
    ensures
        u.always_known(b) && u.node_owed(b),
{
    let (rows, value) = (note->Experts_rows, note->Experts_value);
    let (ws, of) = (
        attr_words(note->Experts_words@),
        (note->Experts_words@[0], note->Experts_words@[1]),
    );
    let (logits, chips) = (note->Experts_logits, f.chips);
    let (own, out) = ((f.m)(logits), (f.m)(value));
    reveal(LoweringNote::holds);
    reveal(ProvedOperator::stands);
    assert(typed_as(own, f.ty(logits)) && typed_as(out, f.ty(value))) by {
        reveal(has_types);
        reveal(typed_as);
    }
    match note->Experts_bias {
        None => {
            assert(ws =~= choice_words(of.0, of.1));
            assert(xs =~= seq![OperandMeaning::Rows(own)]);
            if note->Experts_by_owner {
                lemma_owners_accepted::<ExpertChoice>(u, b, ws, xs, rows as int);
            } else {
                lemma_largest_accepted((own, out), f.ty(logits), (chips, rows), of);
                lemma_first_accepted::<ExpertChoice>(u, b, ws, xs, rows as int);
            }
            assert(is_choice_node::<ExpertChoice>(u, b, ws, xs, rows, of)) by {
                reveal(is_choice_node);
            }
            lemma_always_taken::<ExpertChoice>(u, b, ws, xs, rows, of);
            lemma_choice_node::<ExpertChoice>(u, b, ws, xs, rows, of);
        },
        Some(by) => {
            let bias = (f.m)(by);
            assert(typed_as(bias, f.ty(by))) by {
                reveal(has_types);
                reveal(typed_as);
            }
            assert(ws =~= seq![of.0 as nat, of.1 as nat]);
            assert(xs =~= seq![OperandMeaning::Rows(own), OperandMeaning::Flat(bias)]);
            if note->Experts_by_owner {
                lemma_owners_accepted::<RoutedChoice>(u, b, ws, xs, rows as int);
            } else {
                let tys = (f.ty(logits), f.ty(by));
                lemma_by_score_accepted((own, bias, out), tys, (chips, rows), of);
                lemma_first_accepted::<RoutedChoice>(u, b, ws, xs, rows as int);
            }
            assert(is_choice_node::<RoutedChoice>(u, b, ws, xs, rows, of)) by {
                reveal(is_choice_node);
            }
            lemma_always_taken::<RoutedChoice>(u, b, ws, xs, rows, of);
            lemma_choice_node::<RoutedChoice>(u, b, ws, xs, rows, of);
        },
    }
}

/// The operator that a choice's note is of.
spec fn operator_of(note: LoweringNote) -> ProvedOperator {
    if note->Experts_bias is Some {
        ProvedOperator::RoutedChoice
    } else {
        ProvedOperator::ExpertChoice
    }
}

/// And what it is of.
spec fn operands_of(note: LoweringNote) -> Seq<OperatorInput> {
    let logits = OperatorInput::Rows(note->Experts_logits);
    match note->Experts_bias {
        Some(by) => seq![logits, OperatorInput::Flat(by)],
        None => seq![logits],
    }
}

/// Whether node `b` is the choice that the note says.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
pub(crate) fn check_experts(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is Experts && x.held().tokens_of(b as int) is None,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (words, rows, logits, bias, by_owner, value) = match note {
        LoweringNote::Experts { words, rows, logits, bias, by_owner, value } => {
            (words, *rows, *logits, *bias, *by_owner, *value)
        },
        _ => return Err("a node whose note is no operator's"),
    };
    let mut operands: Vec<OperatorInput> = Vec::new();
    operands.push(OperatorInput::Rows(logits));
    let of = match bias {
        Some(by) => {
            operands.push(OperatorInput::Flat(by));
            ProvedOperator::RoutedChoice
        },
        None => ProvedOperator::ExpertChoice,
    };
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    check_head(x, b, of, words.as_slice(), rows, value)?;
    if x.who.nodes[b].chip != 0 {
        return Err("the first chip's choice, for a node of another chip");
    }
    check_operands(x, b, of, operands.as_slice(), None, asks)?;
    let ghost first = asks@;
    if by_owner {
        let said = check_all_alike(x, b, (of, None), operands.as_slice(), asks);
        proof {
            lemma_prefix(old(asks)@, first, asks@);
        }
        said?;
    }
    proof {
        let (h, f, all) = (x.held(), x.f.values(), asks@);
        let xs = taken(f, operands@, of, None);
        lemma_has_types(x.steps);
        assert(operands@ =~= operands_of(*note) && of == operator_of(*note));
        assert(xs =~= operands@.map_values(|v: OperatorInput| f.operand(v)));
        reveal(node_right);
        assert(first.is_prefix_of(all));
        assert forall|u: Lowered| #[trigger] h.given(u, all, b as int) implies u.node_owed(b as int)
            && gives_on(h, u, b as int) by {
            lemma_given_fewer(h, u, first, all, b as int);
            assert forall|a: int| 0 <= a < xs.len() implies operand_right(
                h,
                first,
                b as int,
                a,
                #[trigger] xs[a],
            ) by {
                lemma_one_right(h, first, b as int, xs, a);
            }
            lemma_all_found(h, u, first, b as int, xs);
            if by_owner {
                lemma_all_alike(h, u, (first, all), b as int, (of, None), operands@);
            }
            lemma_unit(h, u);
            reveal(head_right);
            lemma_found(u, b as int, xs);
            assert(u.nodes[b as int].m == (f.m)(value));
            lemma_note_owes(f, *note, u, b as int, xs);
            lemma_known_everywhere(u, b as int);
        }
    }
    Ok(())
}

} // verus!
