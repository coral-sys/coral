//! **What the kernels are told of a record does not hang on its names, nor on the steps that its
//! batched requests go on from**, where the plan keeps one unit for each request. So a record of a
//! round may be shown to a store under the names of the batch that the store was told of
//! (`frame_names::told`), and all that the tables say of it stands (`lemma_tables_told`,
//! `lemma_record_renamed`).
#[cfg(verus_keep_ghost)]
use crate::{
    frame_names::{
        first_token_index,
        told::{lemma_same_lists, same_rows},
        BatchedRequest,
    },
    served_shown::cells_stay,
    staged_facts::record_states::{
        batch_stated, intermediate_states_match_table, request_stated, starts_copy, starts_say,
        units_from_upload, units_in_run, units_say, SpecUnitWords, StoreCopy, StoreTables,
        UnitTableWords,
    },
    store_served::store_words_in_tables,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

/// The record `st` under the names `n`.
// verus-lint: allow(no-new-open-spec): one field of the record
pub open spec fn under_names(st: PlanInvocation, n: Names) -> PlanInvocation {
    PlanInvocation { names: n, ..st }
}

/// A record met the physical half of its contracts under any names.
pub proof fn lemma_record_renamed(
    d: Deployment,
    st: PlanInvocation,
    n: Names,
    first: PlanInvocation,
    m: Names,
    cells: Seq<u64>,
)
    ensures
        invocation_physical(d, st) ==> invocation_physical(d, under_names(st, n)),
        cells_stay(st, first, cells) ==> cells_stay(
            under_names(st, n),
            under_names(first, m),
            cells,
        ),
{
    let u = under_names(st, n);
    assert(invocation_entry(u) == invocation_entry(st) && invocation_exit(u) == invocation_exit(
        st,
    ));
    reveal(invocation_physical);
    reveal(cells_stay);
}

/// The store's words say the same of two batches with as many steps each.
proof fn lemma_units_same(
    x: Option<UnitTableWords>,
    w: SpecUnitWords,
    room: (int, int),
    a: Seq<BatchedRequest>,
    b: Seq<BatchedRequest>,
)
    requires
        same_rows(a, b) && units_say(x, w, b, room),
    ensures
        units_say(x, w, a, room),
{
    reveal(same_rows);
    reveal(units_say);
    reveal(starts_say);
    assert forall|k: int| 0 <= k <= b.len() implies #[trigger] first_token_index(a, k)
        == first_token_index(b, k) by {
        lemma_same_lists(a, b, k);
    }
}

/// **The tables of record `st` tell the kernels of the batch `a` what they tell them of `b`**: `a`
/// has the same steps, and the plan writes one unit for each batched request. `n`: names for the
/// record.
pub proof fn lemma_tables_told(
    st: PlanInvocation,
    n: Names,
    t: StoreTables,
    copies: Seq<StoreCopy>,
    a: Seq<BatchedRequest>,
    b: Seq<BatchedRequest>,
    of: (nat, SpecUnitWords),
)
    requires
        same_rows(a, b) && t.inbox.keeps == 1,
        store_words_in_tables(st, t, copies, of.0, of.1, b),
    ensures
        store_words_in_tables(under_names(st, n), t, copies, of.0, of.1, a),
{
    reveal(same_rows);
    let u = under_names(st, n);
    assert(invocation_entry(u) == invocation_entry(st) && invocation_exit(u) == invocation_exit(
        st,
    ));
    reveal(store_words_in_tables);
    assert forall|x: Option<UnitTableWords>, room: (int, int)| #[trigger]
        units_say(x, of.1, b, room) implies units_say(x, of.1, a, room) by {
        lemma_units_same(x, of.1, room, a, b);
    }
    assert(units_in_run(u, (t.inbox, t.starts), of.1, a)) by {
        reveal(units_in_run);
    }
    assert(batch_stated(t, a)) by {
        reveal(batch_stated);
        assert forall|i: int| 0 <= i < a.len() implies #[trigger] request_stated(t, a, i) by {
            assert(request_stated(t, b, i));
        }
    }
    assert(intermediate_states_match_table(t.inbox.cut is Some, a)) by {
        reveal(intermediate_states_match_table);
        assert forall|i: int| 0 <= i < a.len() implies (#[trigger] a[i]).way is Some
            == t.inbox.cut is Some by {
            assert(b[i].way is Some == t.inbox.cut is Some);
        }
    }
    assert forall|c: int| 0 <= c < copies.len() implies (#[trigger] copies[c]).at.requests
        == t.inbox.requests && units_from_upload(
        u,
        copies[c].by(),
        (copies[c].at, starts_copy(t, copies[c])),
        of.1,
        a,
    ) by {
        reveal(units_from_upload);
    }
}

} // verus!
