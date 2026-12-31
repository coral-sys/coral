//! **The items of a record that computes an auxiliary input**: the record's one batch token, or the
//! load step for a unit that computes nothing (`lemma_items_ok`, `lemma_items_listed`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
use vstd::prelude::*;

verus! {

/// The record's names and steps in terms of its batch, and that the plan's parameter for steps
/// counts them.
proof fn lemma_value_named(
    ns: ParamNames,
    u: ItemsAt,
    sub: SubmittedInvocation,
    bt: Batch,
    q: int,
    prev: Seq<StepId>,
)
    requires
        named_as(sub, q, SubmittedAs::Values(bt), prev),
        counted(ns, u.args.ints, SubmittedAs::Values(bt)),
    ensures
        sub.names == frame_names(bt.den(), StepId(0)),
        sub.steps == batch_steps(bt.den(), bt.den().len() as int) && sub.steps.no_duplicates(),
        param_is(u.args.ints, ns.steps, sub.steps.len() as int),
{
    reveal(rows_counted);
    let rr = batched_requests_of_kind(SubmittedAs::Values(bt));
    assert(rr.names(StepId(0)) == frame_names(bt.den(), StepId(0)));
    assert(rr.steps() == batch_steps(bt.den(), bt.den().len() as int));
}

/// `lemma_items_ok` for such a record.
pub(super) proof fn lemma_value_items(
    n: KeyParts,
    ns: ParamNames,
    u: ItemsAt,
    sub: SubmittedInvocation,
    bt: Batch,
    q: int,
    prev: Seq<StepId>,
)
    requires
        item_key_ok(n, u.contract, u.binding),
        items_fit(u.frame, n, u.contract, u.binding, InvocationKind::TakesValue),
        named_as(sub, q, SubmittedAs::Values(bt), prev),
        counted(ns, u.args.ints, SubmittedAs::Values(bt)),
        ns.steps == n.token_count_param,
    ensures
        items_ok(u, sub.names, sub.steps),
{
    lemma_value_named(ns, u, sub, bt, q, prev);
    lemma_old_key(u.binding.item_group, u.binding.item_index);
    reveal(item_key_ok);
    reveal(items_fit);
    if load_key(u.binding.item_group, u.binding.item_index) {
        lemma_load_name(bt.den(), StepId(0));
        lemma_quiet_load(u, sub.names, sub.steps);
    } else {
        lemma_batch_token_items(n, u, bt.den());
    }
}

/// `lemma_items_listed` for such a record.
pub(super) proof fn lemma_value_listed(
    n: KeyParts,
    ns: ParamNames,
    u: ItemsAt,
    sub: SubmittedInvocation,
    bt: Batch,
    q: int,
    prev: Seq<StepId>,
)
    requires
        items_fit(u.frame, n, u.contract, u.binding, InvocationKind::TakesValue),
        frame_valued(u),
        named_as(sub, q, SubmittedAs::Values(bt), prev),
        counted(ns, u.args.ints, SubmittedAs::Values(bt)),
        ns.steps == n.token_count_param,
        u.contract.body.len() > 0,
    ensures
        items_listed(u, sub.names, sub.steps),
{
    lemma_value_named(ns, u, sub, bt, q, prev);
    reveal(items_fit);
    reveal(count_known);
    let (b, steps) = (bt.den(), sub.steps);
    assert(is_var(u.contract.items, Var::Param(ParamId(n.token_count_param as nat))));
    lemma_count_param(u, n.token_count_param, steps.len() as int);
    lemma_key_item(u, -2, 0);
    assert forall|i: int| 0 <= i < steps.len() implies {
        &&& #[trigger] item_step(u.memory, u.args, sub.names, u.binding, i) == Some(steps[i])
        &&& eval_affine(u.memory, u.args, seq![i], u.binding.item_index) == Some(i)
        &&& steps.contains(steps[i])
    } by {
        lemma_key_item(u, -2, i);
        lemma_token_names(b, StepId(0), i);
    }
}

} // verus!
