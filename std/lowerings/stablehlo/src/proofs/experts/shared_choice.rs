//! **A choice of experts whose rows the chips share out**: each chip takes the experts of its own
//! rows, by what it has of the operands, and a gather gives all the choices to every chip.
//!
//! What was taken is one for all chips whatever the operands are, as with the first chip's choice
//! (`chooses_for_all`, `lemma_gathered_for_all`). And it is one that the operator accepts of what
//! the row's OWNER has (`accepted`, in `made_by_the_owner`): the operators that choose have no one
//! exact value, so this stands in the place of `one_value`. It serves `coral/expert-choice` and
//! DeepSeek-V4's `coral/routed-choice`, which ranks by a score and a bias.
#[cfg(verus_keep_ghost)]
use super::{by_score::*, choice::*, score::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{rows::*, shared_out::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    experts::choice::{distinct_below, held, ExpertChoice},
    routed::RoutedChoice,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Of an operator that chooses: the row is there, and is one that it accepts. Only in a run whose
/// own orders are orders: a choice is made by a sort.
pub(crate) open spec fn accepted<A: OpSpec>(words: Seq<nat>) -> Right {
    |w: RunStart, ins: Seq<Seq<Tensor>>, t: Option<Tensor>|
        is_own(w.own) ==> t is Some && acceptable::<A>(words, ins, t->0)
}

// ---------------------------------------------------------------- What a chip takes for its own
/// A row of a chip's choice, by the numbers that it holds.
proof fn lemma_row_taken(made: HloMeaning, of: Ty, w: RunStart, d: int, r: int, ids: Seq<int>)
    requires
        typed_as(made, of) && of.element is I32 && of.shape.len() == 2,
        ids.len() == of.shape[1],
        holds_ids(made(w), d, r, ids),
    ensures
        row_there(made(w), d, r) == Some(held(ids)),
{
    assert(made(w).ty == of) by {
        reveal(typed_as);
    }
    lemma_holds_row(made(w), d, r, ids);
}

/// **The experts with the largest logits are accepted**, on each chip for its own rows.
pub(crate) proof fn lemma_own_largest_accepted(
    (mine, made): (HloMeaning, HloMeaning),
    given: Ty,
    (chips, own): (int, u64),
    (experts, chosen): (u64, u64),
    words: Seq<nat>,
)
    requires
        1 <= chosen <= experts && words == seq![experts as nat, chosen as nat, 0, 1, 1],
        ExpertChoice::wf(words),
        typed_as(mine, given) && is_logits(given, own, experts),
        typed_as(made, Ty { element: Element::I32, shape: seq![own, chosen] }),
        takes_largest(made, mine, chosen as nat),
    ensures
        right_on_its_own(
            accepted::<ExpertChoice>(words),
            (chips, own as int),
            seq![OperandMeaning::Rows(mine)],
            made,
        ),
{
    reveal(tensors_at);
    let (right, xs) = (accepted::<ExpertChoice>(words), seq![OperandMeaning::Rows(mine)]);
    let of = Ty { element: Element::I32, shape: seq![own, chosen] };
    reveal(right_on_its_own);
    assert forall|w: RunStart, d: int, r: int|
        w.exact && w.chips == chips && 0 <= d < chips && 0 <= r < own implies #[trigger] right_for(
        right,
        xs,
        (w, d),
        made,
        (d, r),
    ) by {
        if all_known(xs, w, d, r) && is_own(w.own) {
            let l = row_of(mine(w), d, r);
            assert(is_row(mine(w), d, r) && tensors_of(xs, w, d, r) =~= seq![seq![l]]) by {
                reveal(all_known);
                reveal(tensor_of);
                assert(tensor_of(xs[0], w, d, r) is Some);
            }
            assert(l.len() == experts) by {
                reveal(typed_as);
                reveal(row_of);
            }
            reveal(takes_largest);
            let ids = choose|ids: Seq<int>|
                distinct_below(ids, chosen as nat, l.len()) && #[trigger] holds_ids(
                    made(w),
                    d,
                    r,
                    ids,
                ) && none_larger_left(l, ids) && largest_first(l, ids);
            assert(ids.len() == chosen) by {
                reveal(distinct_below);
            }
            lemma_row_taken(made, of, w, d, r, ids);
            theorem_choice_accepted(words, l, ids);
        }
    }
}

/// **The experts with the largest score and bias are accepted**, on each chip for its own rows.
pub(crate) proof fn lemma_own_ranked_accepted(
    (mine, bias, made): (HloMeaning, HloMeaning, HloMeaning),
    (given, by): (Ty, Ty),
    (chips, own): (int, u64),
    (experts, chosen): (u64, u64),
    words: Seq<nat>,
)
    requires
        1 <= chosen <= experts && words == seq![experts as nat, chosen as nat],
        RoutedChoice::wf(words),
        typed_as(mine, given) && is_logits(given, own, experts),
        typed_as(bias, by) && is_bias(by, experts),
        typed_as(made, Ty { element: Element::I32, shape: seq![own, chosen] }),
        ranks_by_score(made, mine, bias, (own, experts, chosen)),
    ensures
        right_on_its_own(
            accepted::<RoutedChoice>(words),
            (chips, own as int),
            seq![OperandMeaning::Rows(mine), OperandMeaning::Flat(bias)],
            made,
        ),
{
    reveal(tensors_at);
    let right = accepted::<RoutedChoice>(words);
    let xs = seq![OperandMeaning::Rows(mine), OperandMeaning::Flat(bias)];
    let of = Ty { element: Element::I32, shape: seq![own, chosen] };
    reveal(ranks_by_score);
    let ranking = choose|y: HloMeaning| #[trigger]
        is_ranking(y, mine, bias) && typed_as(
            y,
            Ty { element: Element::F32, shape: seq![own, experts] },
        ) && takes_largest(made, y, chosen as nat);
    reveal(right_on_its_own);
    assert forall|w: RunStart, d: int, r: int|
        w.exact && w.chips == chips && 0 <= d < chips && 0 <= r < own implies #[trigger] right_for(
        right,
        xs,
        (w, d),
        made,
        (d, r),
    ) by {
        if all_known(xs, w, d, r) && is_own(w.own) {
            let (l, t) = (row_of(mine(w), d, r), flat_of(bias(w), d));
            assert(is_row(mine(w), d, r) && is_flat(bias(w), d) && tensors_of(xs, w, d, r) =~= seq![
                seq![l],
                seq![t],
            ]) by {
                reveal(all_known);
                reveal(tensor_of);
                assert(tensor_of(xs[0], w, d, r) is Some && tensor_of(xs[1], w, d, r) is Some);
            }
            assert(l.len() == experts && t.len() == experts) by {
                reveal(typed_as);
                reveal(row_of);
                reveal(flat_of);
                lemma_only_line(experts, 0);
            }
            let s = biased(l, t);
            assert(is_row(ranking(w), d, r) && row_of(ranking(w), d, r) == s) by {
                reveal(is_ranking);
            }
            reveal(takes_largest);
            let ids = choose|ids: Seq<int>|
                distinct_below(ids, chosen as nat, s.len()) && #[trigger] holds_ids(
                    made(w),
                    d,
                    r,
                    ids,
                ) && none_larger_left(s, ids) && largest_first(s, ids);
            assert(ids.len() == chosen) by {
                reveal(distinct_below);
            }
            lemma_row_taken(made, of, w, d, r, ids);
            theorem_routed_choice_accepted(words, (l, t), ids);
        }
    }
}

// ---------------------------------------------------------------- Gathered
/// What the owner of row `i` took for it every chip has, once it was gathered.
proof fn lemma_ids_gathered(
    made: HloMeaning,
    (of, to): (Ty, Ty),
    chips: u64,
    w: RunStart,
    i: int,
    ids: Seq<int>,
)
    requires
        chips > 0 && of.shape.len() == 2 && to.shape.len() == 2 && of.element is I32,
        to.element == of.element && to.shape[0] == chips * of.shape[0],
        typed_as(made, of) && w.chips == chips && 0 <= i < to.shape[0],
        holds_ids(
            made(w),
            owner(to.shape[0] as int, chips as int, i),
            i % (to.shape[0] as int / chips as int),
            ids,
        ),
    ensures
        all_hold_ids(one_behind_another(made, to, chips)(w), chips as int, i, ids),
{
    let (out, rows) = (one_behind_another(made, to, chips), to.shape[0] as int);
    let (o, r) = (owner(rows, chips as int, i), i % (rows / chips as int));
    assert forall|c: int| 0 <= c < chips implies #[trigger] holds_ids(out(w), c, i, ids) by {
        assert forall|j: int| 0 <= j < ids.len() implies #[trigger] cell(out(w), c, i, j)
            == HloNum::Int(ids[j]) by {
            lemma_gathered_cell(made, (of, to), chips, w, (c, i, j));
            assert(cell(made(w), o, r, j) == HloNum::Int(ids[j]));
        }
    }
}

/// **Choices that each chip made of its own rows, gathered in the chips' order, are one for all**,
/// whatever they were made of.
pub(crate) proof fn lemma_gathered_for_all(
    made: HloMeaning,
    (chips, own, rows): (u64, u64, u64),
    (experts, chosen): (u64, u64),
)
    requires
        chips > 0 && rows == chips * own,
        typed_as(made, Ty { element: Element::I32, shape: seq![own, chosen] }),
        takes_experts(made, experts as nat, chosen as nat),
    ensures
        chooses_for_all(
            one_behind_another(
                made,
                Ty { element: Element::I32, shape: seq![rows, chosen] },
                chips,
            ),
            chips as int,
            rows as int,
            experts as nat,
            chosen as nat,
        ),
{
    let of = Ty { element: Element::I32, shape: seq![own, chosen] };
    let to = Ty { element: Element::I32, shape: seq![rows, chosen] };
    let out = one_behind_another(made, to, chips);
    let (n, all) = (chips as int, rows as int);
    reveal(chooses_for_all);
    assert forall|w: RunStart, i: int|
        is_own(w.own) && w.chips == n && 0 <= i < all implies #[trigger] one_choice(
        out(w),
        n,
        i,
        experts as nat,
        chosen as nat,
    ) by {
        let (o, r) = (owner(all, n, i), i % (all / n));
        assert(some_experts(made(w), o, r, experts as nat, chosen as nat)) by {
            reveal(takes_experts);
        }
        let ids = choose|ids: Seq<int>|
            distinct_below(ids, chosen as nat, experts as nat) && #[trigger] holds_ids(
                made(w),
                o,
                r,
                ids,
            );
        lemma_ids_gathered(made, (of, to), chips, w, i, ids);
    }
}

} // verus!
