//! How a record states which of the request slots' pages it uses: which store, which batched
//! request, and which steps.
#[cfg(verus_keep_ghost)]
use super::batched_requests::table_order;
#[cfg(verus_keep_ghost)]
use super::rows::{next_chain, stores_once};
#[cfg(verus_keep_ghost)]
use super::rows::{ChainStore, BatchedRequestNumbers};
#[cfg(verus_keep_ghost)]
use super::{EngineHandle, OpList, InvocationPart, StepRule};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::BatchedRequestChain;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the record takes
/// Some later step reads store `g`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn reads_store(stores: Seq<ChainStore>, g: int) -> bool {
    exists|j: int| 0 <= j < stores.len() && (#[trigger] stores[j]).store.0 == g
}

/// The index of store `g` in the list (its last, and by `stores_once` its only one); -1 if it is
/// not there.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn chain_store_index(stores: Seq<ChainStore>, g: int) -> int
    decreases stores.len(),
{
    if stores.len() == 0 {
        -1
    } else if stores.last().store.0 == g {
        stores.len() - 1
    } else {
        chain_store_index(stores.drop_last(), g)
    }
}

/// If store `g` is listed, `chain_store_index` is a valid index of it.
proof fn lemma_store_at(stores: Seq<ChainStore>, g: int)
    requires
        reads_store(stores, g),
    ensures
        0 <= chain_store_index(stores, g) < stores.len(),
        stores[chain_store_index(stores, g)].store.0 == g,
    decreases stores.len(),
{
    let j = choose|j: int| 0 <= j < stores.len() && (#[trigger] stores[j]).store.0 == g;
    if stores.last().store.0 != g {
        let less = stores.drop_last();
        assert(less[j] == stores[j]);
        lemma_store_at(less, g);
    }
}

/// In a list without duplicates, the store at index `e` has `chain_store_index` equal to `e`.
pub proof fn lemma_store_place(stores: Seq<ChainStore>, e: int)
    requires
        super::rows::stores_once(stores),
        0 <= e < stores.len(),
    ensures
        reads_store(stores, stores[e].store.0 as int) && chain_store_index(
            stores,
            stores[e].store.0 as int,
        ) == e,
{
    let g = stores[e].store.0 as int;
    assert(stores[e].store.0 == g);
    lemma_store_at(stores, g);
    super::rows::lemma_stores_once(stores, chain_store_index(stores, g), e);
}

/// The cells of a unit, by store: 0 for a store that no later step reads. The cells of such a store
/// are in no record's list, so the list says nothing about them, and a reader
/// (`record_batched_requests`) asks for more than 0.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn cells_of(stores: Seq<ChainStore>) -> spec_fn(int) -> int {
    |g: int|
        if reads_store(stores, g) {
            stores[chain_store_index(stores, g)].size as int
        } else {
            0
        }
}

/// How many batched requests the record's batch has: up to the last row of the block table that it
/// names.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn batch_len(requests: Seq<InvocationPart>) -> nat {
    let last = requests.last().batch_index as int;
    if requests.len() == 0 {
        0
    } else {
        (last + 1) as nat
    }
}

/// The index of the linked request with batch index `s` (the only one, by `table_order`); -1 if
/// there is none.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn request_at_batch_index(requests: Seq<InvocationPart>, s: int) -> int
    decreases requests.len(),
{
    if requests.len() == 0 {
        -1
    } else if requests.last().batch_index == s {
        requests.len() - 1
    } else {
        request_at_batch_index(requests.drop_last(), s)
    }
}

/// What stands at a batch index that no linked request takes: no step.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn unused_batched_request() -> BatchedRequestChain {
    BatchedRequestChain { chain: Seq::empty(), old: 0 }
}

/// What linked request `i` takes: its chain with its new steps, and how many steps came before
/// them.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn linked_batched_request<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
) -> BatchedRequestChain {
    BatchedRequestChain {
        chain: next_chain(h.steps(), requests[i].link, xs[i].steps),
        old: xs[i].steps.previous_step_count as nat,
    }
}

/// `request_at_batch_index` either gives the linked request with batch index `s`, or no linked
/// request has it.
pub proof fn lemma_row_of(requests: Seq<InvocationPart>, s: int)
    ensures
        request_at_batch_index(requests, s) < requests.len(),
        request_at_batch_index(requests, s) >= 0 ==> requests[request_at_batch_index(
            requests,
            s,
        )].batch_index == s,
        request_at_batch_index(requests, s) < 0 ==> forall|i: int|
            0 <= i < requests.len() ==> (#[trigger] requests[i]).batch_index != s,
    decreases requests.len(),
{
    if requests.len() > 0 && requests.last().batch_index != s {
        let less = requests.drop_last();
        lemma_row_of(less, s);
        assert forall|i: int|
            request_at_batch_index(requests, s) < 0 && 0 <= i < requests.len() implies (
        #[trigger] requests[i]).batch_index != s by {
            if i < less.len() {
                assert(less[i] == requests[i]);
            }
        }
    }
}

/// Linked request `i` is found by its own batch index.
pub proof fn lemma_row_at(requests: Seq<InvocationPart>, i: int)
    requires
        table_order(requests),
        0 <= i < requests.len(),
    ensures
        requests[i].batch_index < batch_len(requests),
        request_at_batch_index(requests, requests[i].batch_index as int) == i,
{
    let j = request_at_batch_index(requests, requests[i].batch_index as int);
    lemma_row_of(requests, requests[i].batch_index as int);
    assert(requests.last() == requests[requests.len() - 1]);
    if j < i {
        assert(requests[j].batch_index == requests[i].batch_index);
    }
}

/// A store's index in the list is the only one with its number.
proof fn lemma_chain_store_index(stores: Seq<ChainStore>, j: int)
    requires
        stores_once(stores),
        0 <= j < stores.len(),
    ensures
        reads_store(stores, stores[j].store.0 as int),
        chain_store_index(stores, stores[j].store.0 as int) == j,
{
    assert(reads_store(stores, stores[j].store.0 as int));
    lemma_store_at(stores, stores[j].store.0 as int);
    super::rows::lemma_stores_once(stores, chain_store_index(stores, stores[j].store.0 as int), j);
}

} // verus!
