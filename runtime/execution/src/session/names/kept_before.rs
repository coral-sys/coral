//! **The outputs that the GPU still holds when a record starts** (`kept_before`), computed from the
//! records before it. A batch token that takes its token ID on the GPU reads one of them, and key
//! `(-4, i)` names the step of entry `i`.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::PlanOpened;
use vstd::prelude::*;

verus! {

/// What a record that writes the kept outputs leaves there: its picks, or an empty list if it is
/// not a record of tokens.
// verus-lint: allow(no-new-open-spec): the last arm of `kept_before`, which its readers unfold
pub open spec fn left_by(kind: SubmittedAs) -> Seq<StepId> {
    match kind {
        SubmittedAs::Tokens(bt) => bt.output_steps_before(bt.requests@.len() as int),
        _ => Seq::empty(),
    }
}

/// **The steps whose outputs the GPU holds when record `q` starts**, in the order of their entries:
/// the picks of the last record before it that wrote them (`writes`, a fact of the record's plan),
/// and none if there is no such record. A record that writes them but is not a record of tokens
/// leaves an empty list, so nothing has a name after it.
///
/// Words of an older record may still lie past the end of the list. They do no harm: such an entry
/// has no name (`kept_names`), and the check of the feed table accepts no entry past the list. So
/// no kernel has to clear them.
// verus-lint: allow(no-new-open-spec): the one list that the names, the feed table and the session's own list are compared with
pub open spec fn kept_before(kinds: Seq<SubmittedAs>, writes: spec_fn(int) -> bool, q: int) -> Seq<
    StepId,
>
    decreases q,
{
    if q <= 0 {
        Seq::empty()
    } else if !writes(q - 1) {
        kept_before(kinds, writes, q - 1)
    } else {
        left_by(kinds[q - 1])
    }
}

/// The plan of record `q` writes the kept outputs.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn keeps_at<U>(
    records: Seq<SubmittedInvocation>,
    plans: Seq<PlanOpened<U>>,
) -> spec_fn(int) -> bool {
    |q: int| plans[records[q].plan as int].spec_writes_kept_outputs()
}

/// **The kept outputs when record `k` of a session starts**: `kept_before`, with `writes` read from
/// each record's opened plan.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn prev_in<U>(
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    plans: Seq<PlanOpened<U>>,
    k: int,
) -> Seq<StepId> {
    kept_before(kinds, keeps_at(records, plans), k)
}

/// **A one-request record whose plan writes the kept outputs replaces the older list**: record 1, a
/// record of tokens, leaves its picks, and after record 2 none of them has a name, since record 2
/// overwrote them.
proof fn lemma_one_request_leaves_none(
    kinds: Seq<SubmittedAs>,
    writes: spec_fn(int) -> bool,
    bt: Batch,
)
    requires
        kinds.len() == 3 && kinds[1] == SubmittedAs::Tokens(bt) && kinds[2] is OneRequest,
        writes(1) && writes(2),
    ensures
        kept_before(kinds, writes, 2) == bt.output_steps_before(bt.requests@.len() as int),
        kept_before(kinds, writes, 3) == Seq::<StepId>::empty(),
{
    reveal_with_fuel(kept_before, 2);
}

/// **What the GPU holds before record `q` depends only on the records before it.**
pub proof fn lemma_kept_same(
    a: (Seq<SubmittedAs>, spec_fn(int) -> bool),
    b: (Seq<SubmittedAs>, spec_fn(int) -> bool),
    q: int,
)
    requires
        forall|i: int| 0 <= i < q ==> #[trigger] a.0[i] == b.0[i] && (a.1)(i) == (b.1)(i),
    ensures
        kept_before(a.0, a.1, q) == kept_before(b.0, b.1, q),
    decreases q,
{
    if q > 0 {
        assert(a.0[q - 1] == b.0[q - 1]);
        lemma_kept_same(a, b, q - 1);
    }
}

} // verus!
