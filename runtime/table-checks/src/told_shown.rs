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
        batch_stated, intermediate_states_match_table, request_stated, starts_copy,
        starts_from_upload, starts_in_run, starts_there, words_from_upload, words_in_run,
        SpecUnitWords, StoreCopy, StoreTables,
    },
    store_served::{request_starts_in_tables, store_words_in_tables},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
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

/// The table of starts says the same of two batches with as many steps each.
proof fn lemma_starts_same(
    m: Mem,
    args: Args,
    t: Option<(TableAt, WordKindData)>,
    requests: u32,
    a: Seq<BatchedRequest>,
    b: Seq<BatchedRequest>,
)
    requires
        same_rows(a, b) && starts_there(m, args, t, requests, b),
    ensures
        starts_there(m, args, t, requests, a),
{
    reveal(same_rows);
    reveal(starts_there);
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
        request_starts_in_tables(st, t, copies, b),
        store_words_in_tables(st, t, copies, of.0, b.len(), of.1),
    ensures
        request_starts_in_tables(under_names(st, n), t, copies, a),
        store_words_in_tables(under_names(st, n), t, copies, of.0, a.len(), of.1),
{
    reveal(same_rows);
    let u = under_names(st, n);
    assert(invocation_entry(u) == invocation_entry(st) && invocation_exit(u) == invocation_exit(
        st,
    ));
    reveal(request_starts_in_tables);
    reveal(store_words_in_tables);
    assert forall|m: Mem, s: Option<(TableAt, WordKindData)>| #[trigger]
        starts_there(m, st.args, s, t.inbox.requests, b) implies starts_there(
        m,
        st.args,
        s,
        t.inbox.requests,
        a,
    ) by {
        lemma_starts_same(m, st.args, s, t.inbox.requests, a, b);
    }
    assert(starts_in_run(u, t.starts, t.inbox.requests, a)) by {
        reveal(starts_in_run);
    }
    assert(words_in_run(u, t.inbox, of.1)) by {
        reveal(words_in_run);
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
    assert forall|c: int| 0 <= c < copies.len() implies starts_from_upload(
        u,
        (#[trigger] copies[c]).by(),
        starts_copy(t, copies[c]),
        t.inbox.requests,
        a,
    ) && words_from_upload(u, copies[c].by(), copies[c].at, of.1) by {
        reveal(starts_from_upload);
        reveal(words_from_upload);
    }
}

} // verus!
