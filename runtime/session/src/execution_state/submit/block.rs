//! **The block of a record, built and checked before a batched request is linked**
//! ([`ExecutionState::build`]). The batch and the pages are made with the numbers that `resolve`
//! foresaw. The session stays as it was, except for the spare buffer that the path lends.
mod fed;
mod entries;

use coral_runtime_execution::session::path::build::StepInvocationInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::early::{feed_checked, feeds_ready};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::build::{rows_of, step_owned};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_feed::FeedGiven;
use super::super::steps::told_rows::follows_rounds;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{kind_matches_links, last_step_matches_link, steps_between};
use super::super::last_picks::find_fed_steps;
#[cfg(verus_keep_ghost)]
use super::super::last_picks::{leaves_right, up_of_link, fed_steps_kept, fed_steps_below};
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
use super::checks::BufferPartEntry;
use super::ready::Looked;
#[cfg(verus_keep_ghost)]
use super::ready::as_lent;
use super::parts::*;
use super::aux_input_words::aux_input_words;
#[cfg(verus_keep_ghost)]
use super::batch_tokens_match_lineage::batch_tokens_match_lineage;
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestNumbers};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::ready;
use coral_runtime_execution::session::control::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_next_first, next_are, next_chain, BatchedRequestSteps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{batch_named, last_steps_match, own_units_apart};
use coral_runtime_table_checks::store_driver::{RequestStores, RequestAndLastStep};
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{in_turn, links_of, steps_before_request};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::table_order;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::{lemma_links_next, links_next, taken_by};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::taken::batch_len;
#[cfg(verus_keep_ghost)]
use super::cells::{
    lemma_request_slots_took, request_slot_pages_listed, request_slots_paged,
    cells_taken_match_block,
};
#[cfg(verus_keep_ghost)]
use super::owned::{pages_sized, state_words_match_batch};
#[cfg(verus_keep_ghost)]
use super::states_by_request_slot::untouched::rows_named;
use coral_runtime_table_checks::request_cells::RequestSlotPages;
use coral_runtime_session_tables::origins::InvocationCellUse;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{FedToken, LinkInputs};
use coral_runtime_execution::session::control::{CallRefusal, Lineage};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::StepsToLink;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{items::record_kind, staged::gives_as};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{opened_ok::OpenCtx, opened_plans::OpenedPlans};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{
    build_asks, build_gives,
    given::{lemma_build_judged, lemma_may_build, lemma_rows_built, lemma_judged_rows},
};
use coral_collections::lent::LentLists;
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedStores;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_most::{dens_of, lemma_most_of, most_in, most_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{BatchedRequest, batch_steps, first_token_index};
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use super::runs::{numbers_for, TokenNumbers};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::numbers::step_inputs_valid;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::values_env;
use coral_runtime_table_checks::staged_facts::record_group::{
    CheckedStepInvocations, FedTokenInput, StepInvocationsFault, CheckedStep,
};
use coral_runtime_table_checks::staged_facts::written::rows_give::StepFault;
use coral_runtime_table_checks::staged_facts::record_cells::BatchPages;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::list_recorded;
use coral_runtime_table_checks::staged_facts::record_check::StoreCells;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{
    all_vouched, fed_steps_match_links, judged_for,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::fed_bytes;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Outcome;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use entries::{
    lemma_batch_placed, lemma_empty_entry_added, lemma_empty_wf, lemma_entry_adds, lemma_entry_wf,
    lemma_row_placed, lemma_run_pushed, lemma_steps_before,
};

use fed::requests_by_batch_index;
pub(super) use fed::{fed_of, left_for};
#[cfg(verus_keep_ghost)]
use fed::{lemma_batch_judged, lemma_fed_steps_match_links, lemma_keys_judged, lemma_step_asked};
#[cfg(verus_keep_ghost)]
pub(super) use fed::lemma_words_judged;

verus! {

/// The numbers of a record's batched requests: runs for batch tokens, and a list for a record of
/// one request.
struct Numbers<'s> {
    of: TokenNumbers<'s>,
    values: Vec<LeafValue>,
}

/// What the block was checked for: the batched requests, and what the record is for its names.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
pub(in crate::execution_state) ghost struct Judged {
    /// The batched requests as the check read them.
    pub(in crate::execution_state) g: CheckedStep<'static>,
    /// What the record is.
    pub(in crate::execution_state) kind: SubmittedAs,
    /// Which cells it takes.
    pub(in crate::execution_state) taken: InvocationCellUse,
}

/// Batch entry `s` of `b` is the part that names batch index `s`: its steps, with the numbers
/// foreseen, on its request's chain. An entry that no part names runs nothing and has no step
/// before it. The batch ends with the last entry that a part names.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn batch_as(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
) -> bool {
    &&& b.wf() && b.requests@.len() == batch_len(parts) && b.load@ == StepId(0)
        && kind_matches_links(d, links_of(parts), SubmittedAs::Tokens(b))
    &&& b.steps() == steps_between(
        d.step_graph().steps.len(),
        (d.step_graph().steps.len() + steps_before_request(
            xs,
            d.step_graph().steps.len() as int,
            xs.len() as int,
        )) as nat,
    )
    &&& forall|i: int|
        0 <= i < parts.len() ==> {
            let e = b.requests@[(#[trigger] parts[i]).batch_index as int];
            parts[i].batch_index < b.requests@.len() && e.way == xs[i].steps_before_state && e.first
                == xs[i].steps.first && e.count == xs[i].steps.count && e.old
                == xs[i].steps.previous_step_count && e.gives == ends[i].gives && e.chain@
                == next_chain(d, parts[i].link, xs[i].steps)
        }
    &&& forall|s: int|
        0 <= s < b.requests@.len() && (forall|i: int|
            0 <= i < parts.len() ==> (#[trigger] parts[i]).batch_index != s) ==> (
        #[trigger] b.requests@[s]).count == 0 && b.requests@[s].old == 0
            && b.requests@[s].gives.count == 0
}

/// The name of a refusal of the path's builder.
pub(in crate::execution_state) fn why_of(f: &StepInvocationsFault) -> (w: CallRefusal)
    ensures
        !(w is Faulted),
{
    match f {
        StepInvocationsFault::FromStep(_)
        | StepInvocationsFault::Unmet(StepFault::FromStep(_)) => CallRefusal::Unsupported,
        StepInvocationsFault::Pages(_) => CallRefusal::OutOfRange,
        // Another record has the plan's block, which comes back when that record is sent or thrown
        // away. The batched requests may be submitted again.
        StepInvocationsFault::Unmet(StepFault::Out) => CallRefusal::NotCompleted,
        _ => CallRefusal::BadBinding,
    }
}

// ---------------------------------------------------------------- The batch
/// **The links of the batched requests get the numbers `xs` on the lineage `d`**, one after another
/// from its end on, and `ends` says which of their steps give an output. This is what the batch
/// needs of `ready` and `stages_match_link`.
#[verifier::opaque]
pub(super) closed spec fn numbered_ahead(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
) -> bool {
    &&& xs.len() == parts.len() && ends.len() == parts.len() && in_turn(
        xs,
        d.step_graph().steps.len() as int,
    )
    &&& forall|i: int|
        0 <= i < parts.len() ==> {
            let r = xs[i].steps;
            next_are(d, (#[trigger] parts[i]).link, r.first as int, r) && r.first + r.count
                <= usize::MAX && gives_as(d, parts[i].link, ends[i].gives)
        }
}

/// The batch entry of a batched request before it is linked.
spec fn entry_ahead(
    d: Lineage,
    p: InvocationPart,
    x: BatchedRequestNumbers,
    gives: OutputSteps,
    e: BatchEntry,
) -> bool {
    e.way == x.steps_before_state && e.first == x.steps.first && e.count == x.steps.count && e.old
        == x.steps.previous_step_count && e.gives == gives && e.chain@ == next_chain(
        d,
        p.link,
        x.steps,
    )
}

/// The batch entry at a batch index that no batched request of the record takes.
spec fn entry_empty(e: BatchEntry) -> bool {
    e.first == 0 && e.count == 0 && e.old == 0 && e.gives.first == 0 && e.gives.count == 0
        && e.chain@ == Seq::<StepId>::empty()
}

/// Batch index `s` is that of one of the first `i` parts.
spec fn taken_batched_request(parts: Seq<InvocationPart>, i: int, s: int) -> bool {
    exists|j: int| 0 <= j < i && (#[trigger] parts[j]).batch_index == s
}

/// The entries as the record's names read them.
spec fn dens(e: Seq<BatchEntry>) -> Seq<BatchedRequest> {
    dens_of(e)
}

/// The entries `e` run the first `k` steps from `n0` on.
#[verifier::opaque]
spec fn entries_run(e: Seq<BatchEntry>, n0: nat, k: int) -> bool {
    k >= 0 && batch_steps(dens(e), e.len() as int) == steps_between(n0, (n0 + k) as nat)
        && first_token_index(dens(e), e.len() as int) == k
}

/// The entries `e` are those of the first `i` batched requests, each at its batch index, and empty
/// ones between.
#[verifier::opaque]
spec fn placed_to(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    e: Seq<BatchEntry>,
    i: int,
) -> bool {
    &&& forall|j: int|
        0 <= j < i ==> (#[trigger] parts[j]).batch_index < e.len() && entry_ahead(
            d,
            parts[j],
            xs[j],
            ends[j].gives,
            e[parts[j].batch_index as int],
        )
    &&& forall|s: int|
        0 <= s < e.len() ==> taken_batched_request(parts, i, s) || entry_empty(#[trigger] e[s])
    &&& forall|s: int| 0 <= s < e.len() ==> (#[trigger] e[s]).wf()
}

/// **The batch of a record before it is linked.** Batched request `i` is batch entry
/// `parts[i].batch_index`, and an empty batch entry runs nothing. The batched requests are in the
/// order of the block table. The numbers of the batch are counted as it is made, so the code that
/// writes the step's block and its parameters does not have to walk over the entries for them.
pub(super) fn batch_ahead(
    parts: &[InvocationPart<'_>],
    xs: &[BatchedRequestNumbers],
    ends: &[BatchedRequestEnds],
    Ghost(d): Ghost<Lineage>,
) -> (r: (Batch, BatchNumbers))
    requires
        numbered_ahead(d, parts@, xs@, ends@) && table_order(parts@) && parts@.len() > 0,
    ensures
        batch_as(d, parts@, xs@, ends@, r.0) && most_of(r.1, r.0),
{
    let mut most = BatchNumbers::none();
    let mut requests: Vec<BatchEntry> = Vec::new();
    let mut i: usize = 0;
    let ghost n0 = d.step_graph().steps.len();
    proof {
        assert(xs@.len() == parts@.len() && ends@.len() == parts@.len()) by {
            reveal(numbered_ahead);
        }
        assert(placed_to(d, parts@, xs@, ends@, requests@, 0)) by {
            reveal(placed_to);
        }
        assert(entries_run(requests@, n0, 0)) by {
            reveal(entries_run);
            assert(batch_steps(dens(requests@), 0) =~= steps_between(n0, n0));
        }
    }
    while i < parts.len() && i < xs.len() && i < ends.len()
        invariant
            numbered_ahead(d, parts@, xs@, ends@) && n0 == d.step_graph().steps.len(),
            xs@.len() == parts@.len() && ends@.len() == parts@.len() && table_order(parts@),
            i <= parts@.len(),
            requests@.len() == if i == 0 {
                0
            } else {
                parts@[i - 1].batch_index + 1
            },
            placed_to(d, parts@, xs@, ends@, requests@, i as int),
            entries_run(requests@, n0, steps_before_request(xs@, n0 as int, i as int)) && most_in(
                most,
                requests@,
            ),
        decreases parts@.len() - i,
    {
        while requests.len() < parts[i].batch_index as usize
            invariant
                i < parts@.len(),
                requests@.len() <= parts@[i as int].batch_index,
                placed_to(d, parts@, xs@, ends@, requests@, i as int),
                entries_run(requests@, n0, steps_before_request(xs@, n0 as int, i as int))
                    && most_in(most, requests@),
            decreases parts@[i as int].batch_index - requests@.len(),
        {
            let empty = BatchEntry {
                first: 0,
                count: 0,
                old: 0,
                gives: OutputSteps::none(),
                way: None,
                chain: Ghost(Seq::empty()),
            };
            proof {
                lemma_empty_entry_added(d, parts@, xs@, ends@, requests@, i as int, empty);
                lemma_run_pushed(
                    requests@,
                    empty,
                    n0,
                    steps_before_request(xs@, n0 as int, i as int),
                );
                lemma_empty_wf(empty);
                lemma_entry_adds(
                    requests@,
                    empty,
                    most,
                    n0,
                    steps_before_request(xs@, n0 as int, i as int),
                );
            }
            most.add(&empty, Ghost(requests@));
            requests.push(empty);
        }
        let s = &xs[i].steps;
        let gives = ends[i].gives;
        let request = BatchEntry {
            first: s.first,
            count: s.count as usize,
            old: s.previous_step_count as usize,
            gives,
            way: xs[i].steps_before_state,
            chain: Ghost(next_chain(d, parts@[i as int].link, xs@[i as int].steps)),
        };
        proof {
            lemma_steps_before(d, parts@, xs@, ends@, i as int);
            lemma_row_placed(d, parts@, xs@, ends@, requests@, i as int, request);
            lemma_run_pushed(
                requests@,
                request,
                n0,
                steps_before_request(xs@, n0 as int, i as int),
            );
            assert(request.wf() && xs@[i as int].steps.first + request.count <= usize::MAX) by {
                reveal(numbered_ahead);
                lemma_entry_wf(d, parts@[i as int], xs@[i as int], ends@[i as int].gives, request);
            }
            lemma_entry_adds(
                requests@,
                request,
                most,
                n0,
                steps_before_request(xs@, n0 as int, i as int),
            );
        }
        most.add(&request, Ghost(requests@));
        requests.push(request);
        i += 1;
    }
    let b = Batch { requests, load: Ghost(StepId(0)), held: Ghost(d.step_in_unit()) };
    proof {
        lemma_batch_placed(d, parts@, xs@, ends@, b);
    }
    let n = b.requests.len();
    proof {
        lemma_most_of(most, b, n);
    }
    let most = BatchNumbers { requests: n, ..most };
    (b, most)
}

/// **The pages of the batched requests' request slots in store `g`**, a list for each. The lists
/// are the request slots' own, lent. The plan has `requests` batch indices, and those after the
/// record's get no page. No request slot's list can change until the record is made, and no page
/// number is copied, so the cost grows with the batched requests, not with their texts.
fn page_lists_of_request_slots<'x>(
    x: &'x RequestSlotPages,
    g: usize,
    on: &[(usize, u64)],
    requests: usize,
) -> (r: BatchPages<'x>)
    requires
        x.inv() && g < x.stores().count() && forall|i: int|
            0 <= i < on@.len() ==> (#[trigger] on@[i]).0 < x.stores().request_slot_holders().len(),
        // No two batched requests are in one request slot, so what a request slot has alone its
        // batched request has alone.
        forall|i: int, j: int|
            0 <= i < j < on@.len() ==> (#[trigger] on@[i]).0 != (#[trigger] on@[j]).0,
    ensures
        request_slot_pages_listed(*x, g as int, on@, r),
{
    let mut units: LentLists<'x, u32> = LentLists::with_capacity(
        if requests < on.len() {
            on.len()
        } else {
            requests
        },
    );
    let mut first: Vec<u32> = Vec::with_capacity(on.len());
    let mut marks: Vec<u64> = Vec::with_capacity(on.len());
    let mut own: Vec<usize> = Vec::with_capacity(on.len());
    let mut i: usize = 0;
    while i < on.len()
        invariant
            x.inv() && g < x.stores().count() && i <= on@.len() && units@.len() == i && first@.len()
                == i && marks@.len() == i && own@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] own@[k] == x.own(g as int, on@[k].0 as int),
            forall|k: int|
                0 <= k < on@.len() ==> (#[trigger] on@[k]).0
                    < x.stores().request_slot_holders().len(),
            forall|k: int|
                0 <= k < i && #[trigger] marks@[k] != 0 ==> list_recorded(
                    x.listed(),
                    marks@[k],
                    units@[k],
                ),
            forall|k: int|
                0 <= k < i ==> #[trigger] first@[k] == x.first(g as int, on@[k].0 as int),
            forall|k: int|
                0 <= k < i ==> #[trigger] units@[k] == x.stores().store(g as int).list(
                    on@[k].0 as int,
                ),
        decreases on@.len() - i,
    {
        units.push_list(x.pages_of(g, on[i].0));
        first.push(x.first_of(g, on[i].0));
        marks.push(x.number_of(g, on[i].0));
        own.push(x.find_writable_from(g, on[i].0));
        i += 1;
    }
    while units.lists() < requests
        invariant
            units@.len() >= on@.len() && marks@.len() == on@.len(),
            forall|k: int| on@.len() <= k < units@.len() ==> (#[trigger] units@[k]).len() == 0,
            forall|k: int|
                0 <= k < on@.len() && #[trigger] marks@[k] != 0 ==> list_recorded(
                    x.listed(),
                    marks@[k],
                    units@[k],
                ),
            forall|k: int|
                0 <= k < on@.len() ==> #[trigger] units@[k] == x.stores().store(g as int).list(
                    on@[k].0 as int,
                ),
        decreases requests - units@.len(),
    {
        push_none(&mut units);
    }
    let Tracked(voucher) = x.copy_voucher();
    let r = BatchPages { units, first, marks, voucher: Tracked(Some(voucher)), own };
    proof {
        reveal(request_slot_pages_listed);
        assert(r.lone()) by {
            reveal(BatchPages::lone);
            assert forall|s: int, j: int, t: int, k: int|
                #![trigger r.units@[s][j], r.units@[t][k]]
                0 <= s < r.units@.len() && r.own_start_of(s) <= j < r.units@[s].len() && 0 <= t
                    < r.units@.len() && 0 <= k < r.units@[t].len() && (s != t || j
                    != k) implies r.units@[s][j] != r.units@[t][k] by {
                // A batch index after the record's lists no page.
                assert(s < on@.len() && t < on@.len());
                assert(r.own_start_of(s) == x.own(g as int, on@[s].0 as int));
                assert(on@[s].0 < x.stores().request_slot_holders().len() && on@[t].0
                    < x.stores().request_slot_holders().len());
                assert(s != t ==> on@[s].0 != on@[t].0) by {
                    if s < t {
                        assert(on@[s].0 != on@[t].0);
                    } else if t < s {
                        assert(on@[t].0 != on@[s].0);
                    }
                }
                x.lemma_own_alone(g as int, (on@[s].0 as int, j), (on@[t].0 as int, k));
            }
        }
        assert(r.vouched(x.issuer())) by {
            reveal(BatchPages::vouched);
        }
    }
    r
}

/// **The pages of the batched requests' request slots, for each chain store**
/// (`page_lists_of_request_slots`). `cells[e]` says how many rows the table of store `e` has.
pub(super) fn page_lists_of_each_store<'x, O: OpList, R: StepRule<O>>(
    h: &EngineHandle<O, R>,
    x: &'x RequestSlotPages,
    on: &[(usize, u64)],
    cells: &[StoreCells],
) -> (rs: Vec<BatchPages<'x>>)
    requires
        h.inv() && h.pages() == *x && forall|i: int|
            0 <= i < on@.len() ==> (#[trigger] on@[i]).0 < x.stores().request_slot_holders().len(),
        forall|i: int, j: int|
            0 <= i < j < on@.len() ==> (#[trigger] on@[i]).0 != (#[trigger] on@[j]).0,
    ensures
        request_slots_paged(*h, on@, rs@),
        all_vouched(rs@, h.issuer()),
{
    proof {
        h.lemma_pages();
    }
    let stores = h.chain_stores_ref();
    let mut rs: Vec<BatchPages<'x>> = Vec::with_capacity(stores.len());
    let mut e: usize = 0;
    while e < stores.len()
        invariant
            h.inv() && h.pages() == *x && x.inv() && stores@ == h.chain_stores() && e
                <= stores@.len() && rs@.len() == e,
            forall|i: int|
                0 <= i < on@.len() ==> (#[trigger] on@[i]).0
                    < x.stores().request_slot_holders().len(),
            forall|i: int, j: int|
                0 <= i < j < on@.len() ==> (#[trigger] on@[i]).0 != (#[trigger] on@[j]).0,
            forall|d: int|
                0 <= d < stores@.len() ==> (#[trigger] stores@[d]).store.0 < x.stores().count(),
            forall|d: int|
                0 <= d < e ==> request_slot_pages_listed(
                    *x,
                    stores@[d].store.0 as int,
                    on@,
                    #[trigger] rs@[d],
                ),
        decreases stores@.len() - e,
    {
        let requests = if e < cells.len() {
            cells[e].at.requests as usize
        } else {
            0
        };
        rs.push(page_lists_of_request_slots(x, stores[e].store.0 as usize, on, requests));
        e += 1;
    }
    proof {
        reveal(request_slots_paged);
        assert(all_vouched(rs@, h.issuer())) by {
            reveal(all_vouched);
            reveal(request_slot_pages_listed);
        }
    }
    rs
}

/// One more list, with nothing in it.
fn push_none(out: &mut LentLists<'_, u32>)
    ensures
        final(out)@ == old(out)@.push(Seq::empty()),
{
    out.push_list(&[]);
    assert(out@.last() =~= Seq::empty());
}

// ---------------------------------------------------------------- The fed tokens
/// The fed tokens of the first `n` links, in order.
pub(super) closed spec fn fed_links<'t>(
    at: FedInputMeaning,
    parts: Seq<InvocationPart<'t>>,
    xs: Seq<BatchedRequestNumbers>,
    n: int,
) -> Seq<FedTokenInput<'t>>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        match parts[n - 1].link.take {
            LinkInputs::Fed { token_id, .. } => fed_links(at, parts, xs, n - 1).push(
                FedTokenInput {
                    token_id,
                    leaf: fed_leaf(xs[n - 1], at.2),
                    means: row_at(at.1, fed_bytes(at.3, token_id), 0).meaning(at.0)->0,
                },
            ),
            _ => fed_links(at, parts, xs, n - 1),
        }
    }
}

/// What `fed_given` says of the tokens `fed`, the links `links` and what the leaves hold.
#[verifier::opaque]
pub(super) open(super) spec fn fed_matches(
    fed: Seq<FedToken>,
    links: Seq<FedTokenInput>,
    env: Env,
) -> bool {
    &&& fed.len() == links.len() && forall|i: int|
        0 <= i < fed.len() ==> #[trigger] fed[i] == links[i].token_id
    &&& forall|i: int|
        0 <= i < links.len() ==> env.contains_pair(
            (#[trigger] links[i]).leaf,
            Outcome::Ok(links[i].means),
        )
}

/// What a record with these keys is for its names.
pub(super) open(super) spec fn kind_of_keys(keys: InvocationKeys, buffer_part: u32) -> SubmittedAs {
    match keys {
        InvocationKeys::Tokens(b) => SubmittedAs::Tokens(*b),
        InvocationKeys::Last(e) => SubmittedAs::OneRequest { last_step: e.den(), buffer_part },
    }
}

/// The entry of a record of one request says what link `l` runs (`buffer_part_right`, but for the
/// buffer part).
pub(super) open(super) spec fn one_right(d: Lineage, l: StepsToLink, s: BufferPartEntry) -> bool {
    s.entry.wf() && s.entry.load@ == StepId(0) && last_step_matches_link(d, l, s.entry.den()) && (
    s.entry.den().last is None) == s.entry.takes_input
}

// ---------------------------------------------------------------- What the library's own stores
// are asked
/// The request of `x`, and the last step that the request has had in the stores. A store knows a
/// later run of a text by the run's own number, since that run got a place of its own when it began
/// (`preempt`).
spec fn request_of_link(x: BatchedRequestNumbers) -> RequestAndLastStep {
    RequestAndLastStep { request: x.steps.req.0, last: x.steps.before }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// **The block `c` was checked for the batched requests that will be linked**: at the plan's
    /// own places, for the batch that the numbers foresaw. `made`: the numbers of the batched
    /// requests, and how each ends. `steps::submit::sent_record` says the same of the session after
    /// the links.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn judged_right(
        &self,
        plan: usize,
        parts: Seq<InvocationPart>,
        made: (Seq<BatchedRequestNumbers>, Seq<BatchedRequestEnds>),
        one: Option<&BufferPartEntry>,
        c: CheckedStepInvocations,
        j: Judged,
    ) -> bool {
        let (xs, ends) = made;
        let (p, d, n) = (
            self.path.view(),
            self.handle.steps(),
            self.handle.steps().step_graph().steps.len(),
        );
        let po = p.opened.0.spec_plans()[plan as int];
        &&& *j.g.places == po.spec_table_places() && *j.g.leaves.opened
            == po.spec_plan_entry_facts() && po.spec_params() == Some(*j.g.params)
        &&& j.g.uploads.contracts@ == p.opened.1.raw.contracts@ && j.g.uploads.list@
            == po.spec_uploads()
        &&& build_asks(p, j.g, plan as int) && build_gives(
            (p, p),
            (self.path.table(), self.path.table()),
            j.g,
            Ok(c),
        )
        &&& match *j.g.keys {
            InvocationKeys::Tokens(b) => one is None && j.kind == SubmittedAs::Tokens(*b)
                && batch_as(d, parts, xs, ends, *b),
            InvocationKeys::Last(e) => one matches Some(s) && *e == s.entry && j.g.buffer_part
                == s.buffer_part && j.kind == (SubmittedAs::OneRequest {
                last_step: e.den(),
                buffer_part: s.buffer_part,
            }),
        }
        &&& c.record().made().batch == match j.kind {
            SubmittedAs::Tokens(b) => Some(b),
            _ => None,
        }
        &&& j.g.keys.load() == StepId(0) && record_kind(j.kind) == po.spec_plan_invocation_kind()
            && kind_matches_links(d, links_of(parts), j.kind)
        &&& j.g.keys.steps() == steps_between(
            n,
            (n + steps_before_request(xs, n as int, xs.len() as int)) as nat,
        )
        &&& cells_taken_match_block(self.handle, parts, xs, j.g.pages@, j.taken) && all_vouched(
            c.record().made().pages,
            self.handle.issuer(),
        )
    }

    /// **`ups` is the step whose output each batch token of `parts` takes in on the GPU**, and the
    /// session's own list of kept outputs has each. On a plan without a feed table no batched
    /// request takes in such an output, and `ups` is empty.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn gpu_parent_steps_valid(
        &self,
        plan: usize,
        parts: Seq<InvocationPart>,
        xs: Seq<BatchedRequestNumbers>,
        ups: Seq<Option<usize>>,
    ) -> bool {
        if self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some {
            ups == fed_steps_below(parts, xs, parts.len() as int) && fed_steps_kept(
                ups,
                self.last_picks.steps(),
            )
        } else {
            ups.len() == 0 && forall|i: int|
                0 <= i < parts.len() ==> up_of_link((#[trigger] parts[i]).link) is None
        }
    }

    /// **The record's feed table was checked for the right two lists**: that of the batched
    /// requests (`gpu_parent_steps_valid`) and that of the session. A plan without the table was
    /// given none.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn feed_right(
        &self,
        plan: usize,
        parts: Seq<InvocationPart>,
        xs: Seq<BatchedRequestNumbers>,
        j: Judged,
    ) -> bool {
        &&& j.g.feed is Some
            == self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some
            && batch_tokens_match_lineage(self.handle.steps(), parts, xs, j.g.aux_inputs@)
        &&& match j.g.feed {
            Some(f) => f.prev@ == self.last_picks.steps() && self.gpu_parent_steps_valid(
                plan,
                parts,
                xs,
                f.ups@,
            ),
            None => self.gpu_parent_steps_valid(plan, parts, xs, Seq::empty()),
        }
    }

    /// The batch tokens that take their token in on the GPU, looked up before anything changes
    /// (`gpu_parent_steps_valid`). `table`: the plan has a feed table.
    pub(super) fn gpu_fed_parent_steps(
        &self,
        plan: usize,
        table: bool,
        parts: &[InvocationPart<'_>],
        xs: &[BatchedRequestNumbers],
    ) -> (r: Result<Vec<Option<usize>>, CallRefusal>)
        requires
            parts@.len() == xs@.len(),
            table
                == self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some,
        ensures
            r matches Ok(u) ==> self.gpu_parent_steps_valid(plan, parts@, xs@, u@),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ups = find_fed_steps(parts, xs, table)?;
        if table {
            self.last_picks.check_kept(ups.as_slice())?;
        }
        proof {
            reveal(ExecutionState::gpu_parent_steps_valid);
        }
        Ok(ups)
    }

    /// **The list that is given to the feed table's check is the links' own**, for a plan with the
    /// table.
    proof fn lemma_feed_list_of_links(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        ups: Seq<Option<usize>>,
        of: (InvocationKeys, u32, Batch),
    )
        requires
            self.holds() && self.looked_right(plan, parts, v),
            self.gpu_parent_steps_valid(plan, parts, v.x.requests@, ups),
            self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some,
            batch_as(self.handle.steps(), parts, v.x.requests@, v.ends@, of.2),
            match v.one {
                Some(s) => of.0 == InvocationKeys::Last(&s.entry) && of.1 == s.buffer_part,
                None => of.0 == InvocationKeys::Tokens(&of.2),
            },
        ensures
            fed_steps_match_links(
                fed_links(self.fed_at(), parts, v.x.requests@, parts.len() as int),
                of.0.steps(),
                ups,
            ),
    {
        let (d, xs) = (self.handle.steps(), v.x.requests@);
        self.lemma_block_looked(plan, parts, v);
        lemma_keys_judged(d, parts, (xs, v.ends@), as_lent(v.one), of.0, of.1, of.2);
        reveal(ExecutionState::gpu_parent_steps_valid);
        assert(in_turn(xs, d.step_graph().steps.len() as int) && xs.len() == parts.len()) by {
            reveal(ExecutionState::looked_right);
        }
        assert forall|i: int|
            0 <= i < parts.len() && up_of_link(
                (#[trigger] parts[i]).link,
            ) is Some implies xs[i].steps.count == 1 by {
            let l = parts[i].link;
            reveal(ExecutionState::looked_right);
            assert(feed_checked(self.handle, l, self.reads.ready()));
            reveal(feed_checked);
            reveal(feeds_ready);
            // Neither a delivered output nor one that waits has such a token, so the link has one
            // step.
            assert(self.handle.gpu_feed_ok(l));
            assert(next_are(d, l, xs[i].steps.first as int, xs[i].steps));
            lemma_next_first(d, l, xs[i].steps.first as int, xs[i].steps);
        }
        lemma_fed_steps_match_links(
            self.fed_at(),
            parts,
            xs,
            d.step_graph().steps.len(),
            parts.len() as int,
        );
    }

    /// `feed_right`, from the batched requests for which the block was built.
    pub(super) proof fn lemma_feed_table_right(
        &self,
        plan: usize,
        parts: Seq<InvocationPart>,
        xs: Seq<BatchedRequestNumbers>,
        ups: Seq<Option<usize>>,
        step: StepInvocationInputs,
        j: Judged,
    )
        requires
            self.gpu_parent_steps_valid(plan, parts, xs, ups),
            rows_of(step, self.path.view().opened, plan as int, j.g),
            step.feed is Some
                == self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some,
            step.feed matches Some(f) ==> f.given() == (FeedGiven {
                ups,
                prev: self.last_picks.steps(),
            }),
            batch_tokens_match_lineage(self.handle.steps(), parts, xs, step.aux_inputs@),
        ensures
            self.feed_right(plan, parts, xs, j),
    {
        lemma_judged_rows(step, self.path.view().opened, plan as int, j.g);
        reveal(ExecutionState::feed_right);
        if step.feed is None {
            assert(ups =~= Seq::empty()) by {
                reveal(ExecutionState::gpu_parent_steps_valid);
            }
        }
    }

    /// **`b` is the checked record of what was looked up of the batched requests `parts`** (`v`),
    /// with what it leaves on the GPU for the next record, what it was judged for, and what it does
    /// in the library's own stores. This holds for a record that is made in one go, and for one
    /// whose tokens were written in after the wait. `w`: a run of the session.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn built_right(
        &self,
        w: Served,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        b: (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
    ) -> bool {
        &&& self.judged_right(
            plan,
            parts,
            (v.x.requests@, v.ends@),
            as_lent(v.one),
            b.0,
            b.2@,
        )
        // What the block has for the leaves is what the run takes in once the links are made.
        &&& self.env_ahead(w, links_of(parts), b.2@.g.leaves.env@)
        &&& leaves_right(
            b.1,
            self.path.view().opened.0.spec_plans()[plan as int].spec_writes_kept_outputs(),
            b.2@.kind,
        ) && self.feed_right(plan, parts, v.x.requests@, b.2@)
        &&& b.2@.taken == taken_by(
            self.handle,
            parts,
            v.x,
        )
        // The block has the words that the stores gave.
        &&& b.0.record().made().words == <DriverListOf<L> as RequestStores>::words_of(b.3)
        &&& self.own_right_for(plan, parts, v.x.request_slots, store_batch(b.2@.kind), b.3)
    }

    /// The buffer part `one` fits a record of a plan of kind `k`: one that takes the input in, or
    /// one that runs a step after it. A record of batch tokens has none.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn buffer_part_matches_kind(
        k: InvocationKind,
        one: Option<&BufferPartEntry>,
    ) -> bool {
        match one {
            None => k is Tokens,
            Some(s) => k == if s.entry.takes_input {
                InvocationKind::TakesInput
            } else {
                InvocationKind::RunsStep
            },
        }
    }

    /// **The links of the batched requests get the numbers that were looked up**, and `ends` says
    /// which of their steps give an output.
    pub(super) proof fn lemma_numbered(
        &self,
        parts: Seq<InvocationPart<'_>>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
    )
        requires
            ready(self.handle, parts, x) && ends.len() == parts.len(),
            forall|i: int|
                0 <= i < parts.len() ==> stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts[i]).link,
                    self.links(),
                    ends[i],
                ),
        ensures
            numbered_ahead(self.handle.steps(), parts, x.requests@, ends),
    {
        reveal(numbered_ahead);
        assert forall|i: int| 0 <= i < parts.len() implies {
            let r = x.requests@[i].steps;
            next_are(self.handle.steps(), (#[trigger] parts[i]).link, r.first as int, r) && r.first
                + r.count <= usize::MAX && gives_as(
                self.handle.steps(),
                parts[i].link,
                ends[i].gives,
            )
        } by {
            assert(stages_match_link(self.handle.steps(), parts[i].link, self.links(), ends[i]));
            reveal(stages_match_link);
        }
    }

    /// **What was looked up gives what the block needs**: the numbers that the batch is made of,
    /// and the buffer part of a record of one request.
    pub(super) proof fn lemma_block_looked(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
    )
        requires
            self.looked_right(plan, parts, v),
        ensures
            plan < self.path.view().opened.0.spec_plans().len() && parts.len() > 0 && table_order(
                parts,
            ) && v.x.requests@.len() == parts.len(),
            numbered_ahead(self.handle.steps(), parts, v.x.requests@, v.ends@),
            next_are(
                self.handle.steps(),
                parts[0].link,
                v.x.requests@[0].steps.first as int,
                v.x.requests@[0].steps,
            ),
            v.x.requests@[0].steps.first == self.handle.steps().step_graph().steps.len(),
            Self::buffer_part_matches_kind(
                self.path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind(),
                as_lent(v.one),
            ),
            v.one matches Some(s) ==> parts.len() == 1 && one_right(
                self.handle.steps(),
                parts[0].link,
                s,
            ),
    {
        reveal(ExecutionState::looked_right);
        self.lemma_numbered(parts, v.x, v.ends@);
        assert(next_are(
            self.handle.steps(),
            parts[0].link,
            v.x.requests@[0].steps.first as int,
            v.x.requests@[0].steps,
        ));
    }

    /// **A record that was looked up can be numbered**: the invariants of the path and the engine
    /// hold, its batched requests are ready, and its links follow the steps that there are.
    pub(super) proof fn lemma_rows_ready(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
    )
        requires
            self.holds() && self.looked_right(plan, parts, v),
        ensures
            self.path.inv() && self.path.startup().spec_opened_plans() == self.path.view().opened.0,
            self.handle.inv() && ready(self.handle, parts, v.x) && links_next(
                self.handle.steps(),
                parts,
                v.x.requests@,
            ),
    {
        assert(self.path.inv()) by {
            reveal(ExecutionState::state_holds);
        }
        self.path.lemma_view_opened();
        self.lemma_block_looked(plan, parts, v);
        self.lemma_engine_inv();
        assert(ready(self.handle, parts, v.x)) by {
            reveal(ExecutionState::looked_right);
        }
        lemma_links_next(self.handle.steps(), parts, v.x.requests@);
    }

    /// The path may be asked for the step `s`, whichever batched requests it reads from it.
    proof fn lemma_steps_asked(&self, s: StepInvocationInputs, plan: usize)
        requires
            plan < self.path.view().opened.0.spec_plans().len(),
            s.keys.wf() && (s.feed matches Some(f) ==> fed_steps_match_links(
                s.links@,
                s.keys.steps(),
                f.ups@,
            )),
            fed_matches(s.fed@, s.links@, s.env@) && step_inputs_valid(
                self.path.view().kept_sides(),
                plan as int,
                s,
            ),
        ensures
            forall|g: CheckedStep| #[trigger]
                rows_of(s, self.path.view().opened, plan as int, g) ==> build_asks(
                    self.path.view(),
                    g,
                    plan as int,
                ),
    {
        assert forall|g: CheckedStep| #[trigger]
            rows_of(s, self.path.view().opened, plan as int, g) implies build_asks(
            self.path.view(),
            g,
            plan as int,
        ) by {
            lemma_step_asked(s, self.path.view(), plan as int, g);
            lemma_may_build(self.path.view(), g, plan as int);
        }
    }

    /// The tables on the GPU were sent for the request slots' lists, so they agree with pages that
    /// the same engine vouches for.
    pub(super) proof fn lemma_tables_agree(&self, pages: Seq<BatchPages>)
        requires
            self.holds() && all_vouched(pages, self.handle.issuer()),
        ensures
            self.path.table() matches Some(t) ==> t.agrees(pages),
    {
        if let Some(t) = self.path.table() {
            assert(t.vouched(self.handle.issuer())) by {
                reveal(ExecutionState::state_holds);
                reveal(tables_vouched);
            }
            t.lemma_agrees(pages, self.handle.issuer());
        }
    }

    /// **The path may be asked for the step that `build` makes** of a record that was looked up.
    /// `of`: its batch, where its batched requests take in a token that only the GPU has, and what
    /// the record does in the library's own stores.
    proof fn lemma_step_asks(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        step: StepInvocationInputs,
        of: (Batch, Seq<Option<usize>>, <DriverListOf<L> as StoreDrivers>::Actions),
    )
        requires
            self.holds() && self.looked_right(plan, parts, v) && batch_as(
                self.handle.steps(),
                parts,
                v.x.requests@,
                v.ends@,
                of.0,
            ) && most_of(step.batch_limits, of.0),
            match v.one {
                Some(s) => *step.keys == InvocationKeys::Last(&s.entry) && step.buffer_part
                    == s.buffer_part,
                None => *step.keys == InvocationKeys::Tokens(&of.0),
            },
            // Its pages and its units.
            request_slots_paged(self.handle, v.x.request_slots.slots_and_last_steps@, step.pages@)
                && all_vouched(step.pages@, self.handle.issuer()),
            step.words.den() == <DriverListOf<L> as RequestStores>::words_of(of.2),
            v.one is None ==> rows_named::<DriverListOf<L>>(
                of.2,
                of.0.den(),
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ),
            pages_sized(self.handle, step.owned.pages@),
            v.one is None && step.owned.units > 0 ==> state_words_match_batch::<DriverListOf<L>>(
                of.2,
                self.own.keeps(plan as int),
                of.0,
                step.owned.units as int,
            ),
            // Its numbers and its fed tokens.
            step_inputs_valid(self.path.view().kept_sides(), plan as int, step),
            step.links@ == fed_links(self.fed_at(), parts, v.x.requests@, parts.len() as int)
                && fed_matches(step.fed@, step.links@, step.env@),
            self.gpu_parent_steps_valid(plan, parts, v.x.requests@, of.1),
            step.feed matches Some(f) ==> f.ups@ == of.1
                && self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some,
        ensures
            step.keys.wf() && step_owned(step),
            // The tables were sent for the request slots' lists, and the step's pages are these
            // lists.
            self.path.table() matches Some(t) ==> t.agrees(step.pages@),
            forall|g: CheckedStep| #[trigger]
                rows_of(step, self.path.view().opened, plan as int, g) ==> build_asks(
                    self.path.view(),
                    g,
                    plan as int,
                ),
    {
        self.lemma_block_looked(plan, parts, v);
        self.lemma_built_owned(plan, parts, v, of.0, of.2, step);
        assert(step.keys.wf()) by {
            reveal(batch_as);
        }
        if step.feed is Some {
            self.lemma_feed_list_of_links(
                plan,
                parts,
                v,
                of.1,
                (*step.keys, step.buffer_part, of.0),
            );
        }
        self.lemma_steps_asked(step, plan);
        self.lemma_tables_agree(step.pages@);
    }

    /// **What the path built is right for the batched requests.** `step` is what it was given, and
    /// `g` is the batched requests as it judged them.
    pub(super) proof fn lemma_judged(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        step: StepInvocationInputs,
        batch: Batch,
        built: (CheckedStep, CheckedStepInvocations),
    )
        requires
            self.looked_right(plan, parts, v) && self.handle.inv(),
            batch_as(self.handle.steps(), parts, v.x.requests@, v.ends@, batch)
                && cells_taken_match_block(
                self.handle,
                parts,
                v.x.requests@,
                step.pages@,
                taken_by(self.handle, parts, v.x),
            ) && all_vouched(step.pages@, self.handle.issuer()),
            match v.one {
                Some(s) => *step.keys == InvocationKeys::Last(&s.entry) && step.buffer_part
                    == s.buffer_part,
                None => *step.keys == InvocationKeys::Tokens(&batch),
            },
            rows_of(step, self.path.view().opened, plan as int, built.0),
            build_asks(self.path.view(), built.0, plan as int),
            build_gives(
                (self.path.view(), self.path.view()),
                (self.path.table(), self.path.table()),
                built.0,
                Ok(built.1),
            ),
        ensures
            self.judged_right(
                plan,
                parts,
                (v.x.requests@, v.ends@),
                as_lent(v.one),
                built.1,
                Judged {
                    g: built.0,
                    kind: kind_of_keys(*step.keys, step.buffer_part),
                    taken: taken_by(self.handle, parts, v.x),
                },
            ),
    {
        let (po, kind, g, c) = (
            self.path.view().opened.0.spec_plans()[plan as int],
            kind_of_keys(*step.keys, step.buffer_part),
            built.0,
            built.1,
        );
        self.lemma_block_looked(plan, parts, v);
        lemma_keys_judged(
            self.handle.steps(),
            parts,
            (v.x.requests@, v.ends@),
            as_lent(v.one),
            *step.keys,
            step.buffer_part,
            batch,
        );
        lemma_build_judged(
            (self.path.view(), self.path.view()),
            (self.path.table(), self.path.table()),
            g,
            c,
        );
        lemma_batch_judged(c, g);
        assert(*g.places == po.spec_table_places() && *g.leaves.opened == po.spec_plan_entry_facts()
            && po.spec_params() == Some(*g.params) && *g.keys == *step.keys && g.buffer_part
            == step.buffer_part && g.pages@ == step.pages@ && g.uploads.contracts@
            == self.path.view().opened.1.raw.contracts@ && g.uploads.list@ == po.spec_uploads())
            by {
            lemma_judged_rows(step, self.path.view().opened, plan as int, g);
        }
        assert(c.record().made().pages == g.pages@) by {
            reveal(judged_for);
        }
        reveal(ExecutionState::judged_right);
    }

    /// **Why a batch that a store refuses is refused.** A store may be short of units only for a
    /// moment, since those of a record in flight come back when it has ended. So while one is in
    /// flight nobody is told that the batch can never be served. With nothing in flight no later
    /// moment is better.
    pub(super) fn stores_refuse(&self) -> (why: CallRefusal)
        requires
            self.holds(),
        ensures
            why == if self.reads.flights().len() > 0 {
                CallRefusal::NotCompleted
            } else {
                CallRefusal::Unsupported
            },
    {
        if ReadoutCalls::on_way(&self.reads) > 0 {
            CallRefusal::NotCompleted
        } else {
            CallRefusal::Unsupported
        }
    }

    /// **What the record does in the library's own stores.** Refused: a store cannot serve the
    /// batch (`Unsupported`), or cannot serve it while a record is in flight, or a request goes on
    /// from a step whose record was not collected (both `NotCompleted`). A request with something
    /// in such a store has one record in flight at a time. `one`: the record is of one request and
    /// has no batch, so the stores are asked about none (`clauses::store_batch`).
    pub(super) fn own_rows(
        &self,
        plan: usize,
        batch: &Batch,
        one: bool,
        parts: &[InvocationPart<'_>],
        xs: &[BatchedRequestNumbers],
        Ghost(ends): Ghost<Seq<BatchedRequestEnds>>,
    ) -> (r: Result<<DriverListOf<L> as StoreDrivers>::Actions, CallRefusal>)
        requires
            self.holds() && links_next(self.handle.steps(), parts@, xs@) && batch_as(
                self.handle.steps(),
                parts@,
                xs@,
                ends,
                *batch,
            ) && table_order(parts@),
        ensures
            r matches Ok(x) ==> self.own.drivers().takes(x),
            r matches Ok(x) ==> batch_named::<DriverListOf<L>>(
                x,
                if one {
                    Seq::empty()
                } else {
                    batch.den()
                },
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ),
            r matches Ok(x) ==> !one ==> own_units_apart::<DriverListOf<L>>(
                x,
                self.own.keeps(plan as int),
                *batch,
                self.own.drivers().units(),
            ),
            r matches Err(why) ==> !(why is Faulted),
            // The caller ends a request that is refused as `Unsupported`, so that is said only when
            // nothing is in flight.
            r matches Err(why) ==> why is Unsupported ==> self.reads.flights().len() == 0,
    {
        proof {
            self.lemma_engine_inv();
            assert(self.own.right() && batch.wf()) by {
                reveal(ExecutionState::state_holds);
                reveal(batch_as);
            }
        }
        let asked = if one {
            let none: Vec<RequestAndLastStep> = Vec::new();
            let batch = batch.without_requests();
            assert(last_steps_match(batch.den(), none@)) by {
                reveal(last_steps_match);
            }
            self.own.actions(&batch, none.as_slice(), plan)
        } else {
            let whose = requests_by_batch_index::<L::Ops, R>(
                parts,
                xs,
                batch,
                Ghost(self.handle),
                Ghost(ends),
            );
            self.own.actions(batch, whose.as_slice(), plan)
        };
        match asked {
            Some(x) => Ok(x),
            None => Err(self.stores_refuse()),
        }
    }

    /// What a record that was looked up does in the library's own stores. The units of its request
    /// slots say it, or the stores find it ([`ExecutionState::own_rows`]).
    pub(super) fn own_looked(
        &self,
        plan: usize,
        parts: &[InvocationPart<'_>],
        v: &Looked,
        batch: &Batch,
    ) -> (r: Result<<DriverListOf<L> as StoreDrivers>::Actions, CallRefusal>)
        requires
            self.holds() && self.looked_right(plan, parts@, *v) && batch_as(
                self.handle.steps(),
                parts@,
                v.x.requests@,
                v.ends@,
                *batch,
            ),
        ensures
            r matches Ok(x) ==> self.own_right_for(
                plan,
                parts@,
                v.x.request_slots,
                if v.one is Some {
                    Seq::empty()
                } else {
                    batch.den()
                },
                x,
            ),
            r matches Ok(x) ==> v.x.request_slots.per_step_states is None ==> (
            self.handle.pages().stores().units() matches Some(u) ==> state_words_match_batch::<
                DriverListOf<L>,
            >(x, self.own.keeps(plan as int), *batch, u.units() as int)),
            r matches Ok(x) ==> v.one is None ==> self.handle.pages().stores().units() is None
                ==> own_units_apart::<DriverListOf<L>>(
                x,
                self.own.keeps(plan as int),
                *batch,
                self.own.drivers().units(),
            ),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            self.lemma_block_looked(plan, parts@, *v);
            self.lemma_rows_ready(plan, parts@, *v);
            self.lemma_engine_inv();
        }
        if !v.x.request_slots.without_state && !self.handle.pages_ref().keeps_states()
            && follows_rounds(&self.handle) && self.own.states_a_request(plan).is_some() {
            // Only the request slots know a request's last round.
            return Err(self.stores_refuse());
        }
        // Where the request slots keep the states, their units say what the record does in the
        // states' store. Otherwise the stores find it.

        let p = self.handle.pages_ref();
        let r = if v.x.request_slots.without_state {
            self.own_rows_without_state(plan, batch, v.one.is_some(), parts, &v.x, Ghost(v.ends@))
        } else if p.keeps_states() {
            proof {
                self.lemma_followed();
            }
            self.handle.states_agree(&self.recurrent_states);
            proof {
                self.handle.lemma_pages();
                self.lemma_states_now();
            }
            self.own_stores_for_request_slots(
                p,
                plan,
                v.one.is_some(),
                &v.x,
                batch,
                Ghost((parts@, v.ends@, *batch)),
            )
        } else {
            self.own_rows(
                plan,
                batch,
                v.one.is_some(),
                parts,
                v.x.requests.as_slice(),
                Ghost(v.ends@),
            )
        };
        proof {
            if r is Ok {
                let k = r->Ok_0;
                let (at, b) = (
                    v.x.request_slots,
                    if v.one is Some {
                        Seq::empty()
                    } else {
                        batch.den()
                    },
                );
                if !at.without_state && self.handle.pages().stores().units() is Some {
                    self.lemma_own_by_slots(plan, parts@, at, b, k);
                } else {
                    self.lemma_own_as_is(plan, parts@, at, b, k);
                }
            }
        }
        r
    }

    /// **The batched requests of the record that was looked up are in their request slots**, and
    /// the lists that the request slots have there (`page_lists_of_each_store`) are the pages that
    /// the record takes. So `build` may borrow them from the engine's own part of the session while
    /// it writes to the path.
    proof fn lemma_pages_looked(&self, plan: usize, parts: Seq<InvocationPart<'_>>, v: Looked)
        requires
            self.holds() && self.looked_right(plan, parts, v),
        ensures
            self.handle.inv() && forall|i: int|
                0 <= i < v.x.request_slots.slots_and_last_steps@.len() ==> (
                #[trigger] v.x.request_slots.slots_and_last_steps@[i]).0
                    < self.handle.pages().stores().request_slot_holders().len(),
            forall|i: int, j: int|
                0 <= i < j < v.x.request_slots.slots_and_last_steps@.len() ==> (
                #[trigger] v.x.request_slots.slots_and_last_steps@[i]).0 != (
                #[trigger] v.x.request_slots.slots_and_last_steps@[j]).0,
            forall|pages: Seq<BatchPages>| #[trigger]
                request_slots_paged(self.handle, v.x.request_slots.slots_and_last_steps@, pages)
                    ==> cells_taken_match_block(
                    self.handle,
                    parts,
                    v.x.requests@,
                    pages,
                    taken_by(self.handle, parts, v.x),
                ),
    {
        self.lemma_block_looked(plan, parts, v);
        self.lemma_rows_ready(plan, parts, v);
        self.handle.lemma_request_slots_exist(parts, v.x);
        assert forall|pages: Seq<BatchPages>| #[trigger]
            request_slots_paged(
                self.handle,
                v.x.request_slots.slots_and_last_steps@,
                pages,
            ) implies cells_taken_match_block(
            self.handle,
            parts,
            v.x.requests@,
            pages,
            taken_by(self.handle, parts, v.x),
        ) by {
            lemma_request_slots_took(self.handle, parts, v.x, pages);
        }
    }

    /// **What `build` gives is right** (`built_right`). The path built the block for the batched
    /// requests in `b.2`. `of`: the step that it was given, its batch, and where its batched
    /// requests take in a token that only the GPU has.
    proof fn lemma_built(
        &self,
        w: Served,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        of: (StepInvocationInputs, Batch, Seq<Option<usize>>),
        b: (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
    )
        requires
            self.looked_right(plan, parts, v) && self.handle.inv(),
            batch_as(self.handle.steps(), parts, v.x.requests@, v.ends@, of.1),
            cells_taken_match_block(
                self.handle,
                parts,
                v.x.requests@,
                of.0.pages@,
                taken_by(self.handle, parts, v.x),
            ) && all_vouched(of.0.pages@, self.handle.issuer()),
            match v.one {
                Some(s) => *of.0.keys == InvocationKeys::Last(&s.entry) && of.0.buffer_part
                    == s.buffer_part,
                None => *of.0.keys == InvocationKeys::Tokens(&of.1),
            },
            rows_of(of.0, self.path.view().opened, plan as int, b.2@.g) && build_asks(
                self.path.view(),
                b.2@.g,
                plan as int,
            ),
            build_gives(
                (self.path.view(), self.path.view()),
                (self.path.table(), self.path.table()),
                b.2@.g,
                Ok(b.0),
            ),
            b.2@.kind == kind_of_keys(*of.0.keys, of.0.buffer_part) && b.2@.taken == taken_by(
                self.handle,
                parts,
                v.x,
            ),
            leaves_right(
                b.1,
                self.path.view().opened.0.spec_plans()[plan as int].spec_writes_kept_outputs(),
                b.2@.kind,
            ),
            self.gpu_parent_steps_valid(plan, parts, v.x.requests@, of.2) && of.0.feed is Some
                == self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some,
            of.0.feed matches Some(f) ==> f.given() == (FeedGiven {
                ups: of.2,
                prev: self.last_picks.steps(),
            }),
            batch_tokens_match_lineage(self.handle.steps(), parts, v.x.requests@, of.0.aux_inputs@),
            of.0.words.den() == <DriverListOf<L> as RequestStores>::words_of(b.3),
            self.env_ahead(w, links_of(parts), of.0.env@),
            self.own_right_for(
                plan,
                parts,
                v.x.request_slots,
                if v.one is Some {
                    Seq::empty()
                } else {
                    of.1.den()
                },
                b.3,
            ),
        ensures
            self.built_right(w, plan, parts, v, b),
    {
        let (step, g, c) = (of.0, b.2@.g, b.0);
        self.lemma_judged(plan, parts, v, step, of.1, (g, c));
        lemma_build_judged(
            (self.path.view(), self.path.view()),
            (self.path.table(), self.path.table()),
            g,
            c,
        );
        lemma_judged_rows(step, self.path.view().opened, plan as int, g);
        lemma_words_judged(c, g);
        self.lemma_feed_table_right(plan, parts, v.x.requests@, of.2, step, b.2@);
        reveal(ExecutionState::built_right);
    }

    /// **Builds and judges the record of a step that is ready**: the last part of `build`. `path`:
    /// the session's own path, as the session `was` has it at that call. `keeps`: whether the plan
    /// keeps its outputs on the GPU. `own`: what the record does in the library's stores. `of`: a
    /// run of the session, the batched requests, what was looked up of them, their batch, and those
    /// that the GPU feeds.
    #[allow(clippy::type_complexity, reason = "as build, with its ghost witness")]
    fn built_from(
        path: &mut PathParts<'a, L, R, F, B, K>,
        plan: usize,
        step: &StepInvocationInputs<'_>,
        keeps: bool,
        own: <DriverListOf<L> as StoreDrivers>::Actions,
        Ghost(was): Ghost<Self>,
        Ghost(of): Ghost<(Served, Seq<InvocationPart<'_>>, Looked, Batch, Seq<Option<usize>>)>,
    ) -> (r: Result<
        (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
        CallRefusal,
    >)
        requires
            *old(path) == was.path && was.path.inv() && plan
                < was.path.view().opened.0.spec_plans().len() && keeps
                == was.path.view().opened.0.spec_plans()[plan as int].spec_writes_kept_outputs(),
            ({
                let (w, parts, v, batch, ups) = of;
                &&& was.looked_right(plan, parts, v) && was.handle.inv() && batch_as(
                    was.handle.steps(),
                    parts,
                    v.x.requests@,
                    v.ends@,
                    batch,
                )
                &&& cells_taken_match_block(
                    was.handle,
                    parts,
                    v.x.requests@,
                    step.pages@,
                    taken_by(was.handle, parts, v.x),
                ) && all_vouched(step.pages@, was.handle.issuer())
                &&& match v.one {
                    Some(s) => *step.keys == InvocationKeys::Last(&s.entry) && step.buffer_part
                        == s.buffer_part,
                    None => *step.keys == InvocationKeys::Tokens(&batch),
                }
                &&& was.gpu_parent_steps_valid(plan, parts, v.x.requests@, ups) && step.feed is Some
                    == was.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some
                &&& step.feed matches Some(f) ==> f.given() == (FeedGiven {
                    ups,
                    prev: was.last_picks.steps(),
                })
                &&& batch_tokens_match_lineage(
                    was.handle.steps(),
                    parts,
                    v.x.requests@,
                    step.aux_inputs@,
                ) && step.words.den() == <DriverListOf<L> as RequestStores>::words_of(own)
                &&& was.env_ahead(w, links_of(parts), step.env@)
                &&& was.own_right_for(
                    plan,
                    parts,
                    v.x.request_slots,
                    if v.one is Some {
                        Seq::empty()
                    } else {
                        batch.den()
                    },
                    own,
                )
            }),
            // What `lemma_step_asks` says.
            step.keys.wf() && step_owned(*step) && (was.path.table() matches Some(t) ==> t.agrees(
                step.pages@,
            )),
            forall|g: CheckedStep| #[trigger]
                rows_of(*step, was.path.view().opened, plan as int, g) ==> build_asks(
                    was.path.view(),
                    g,
                    plan as int,
                ),
        ensures
            final(path).view() == was.path.view() && final(path).table() == was.path.table()
                && final(path).startup() == was.path.startup() && final(path).inv(),
            r matches Ok(b) ==> was.built_right(of.0, plan, of.1, of.2, b),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ghost (w, parts, v, batch, ups) = of;
        match path.build(step, plan) {
            Ok(c) => {
                let ghost mut g: CheckedStep = arbitrary();
                proof {
                    g =
                    lemma_rows_built(
                        *step,
                        (was.path.view(), path.view()),
                        (was.path.table(), path.table()),
                        plan as int,
                        c,
                    );
                }
                let ghost j = Judged {
                    g,
                    kind: kind_of_keys(*step.keys, step.buffer_part),
                    taken: taken_by(was.handle, parts, v.x),
                };
                let left = left_for(step.keys, keeps, Ghost(step.buffer_part));
                proof {
                    was.lemma_built(
                        w,
                        plan,
                        parts,
                        v,
                        (*step, batch, ups),
                        (c, left, Ghost(j), own),
                    );
                }
                Ok((c, left, Ghost(j), own))
            },
            Err(f) => Err(why_of(&f)),
        }
    }

    /// Builds and checks the record's block. The path stays as it was, except for the block that it
    /// lends.
    ///
    /// It also gives what the record does in the library's own stores (`own_rows`), and the steps
    /// whose outputs the record leaves on the GPU for the next one, if its plan writes them. A
    /// batched request that takes in an output that only the GPU has is refused by name where the
    /// plan has no feed table (`Unsupported`), and where that output is not kept (`NotCompleted`).
    #[allow(clippy::type_complexity, reason = "the record, what it leaves, and its ghost witness")]
    pub(in crate::execution_state) fn build(
        &mut self,
        plan: usize,
        parts: &[InvocationPart<'_>],
        v: &Looked,
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<
        (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
        CallRefusal,
    >)
        requires
            old(self).holds() && old(self).is_run(w) && old(self).looked_right(plan, parts@, *v),
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            final(self).path.view() == old(self).path.view() && final(self).path.table() == old(
                self,
            ).path.table(),
            final(self).path.startup() == old(self).path.startup() && final(self).path.inv(),
            r matches Ok(b) ==> old(self).built_right(w, plan, parts@, *v, b),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ghost (was, at) = (*self, self.fed_at());
        proof {
            self.lemma_block_looked(plan, parts@, *v);
            self.lemma_rows_ready(plan, parts@, *v);
            assert(self.fault is None && v.ends@.len() == parts@.len() && forall|i: int|
                0 <= i < parts@.len() ==> stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts@[i]).link,
                    self.links(),
                    v.ends@[i],
                )) by {
                reveal(ExecutionState::looked_right);
            }
        }
        let (batch, most) = batch_ahead(
            parts,
            v.x.requests.as_slice(),
            v.ends.as_slice(),
            Ghost(self.handle.steps()),
        );
        let own = self.own_looked(plan, parts, v, &batch)?;
        let (keeps, table) = {
            let po = self.path.startup_ref().plans().plan(plan);
            (po.keeps(), po.table_places().feed.is_some())
        };
        let ups = self.gpu_fed_parent_steps(plan, table, parts, v.x.requests.as_slice())?;
        let feed = if table {
            Some(self.last_picks.feed_rows(ups.as_slice()))
        } else {
            None
        };
        proof {
            self.lemma_pages_looked(plan, parts@, *v);
        }
        let cells = self.path.startup_ref().plans().plan(plan).table_places().cells.as_slice();
        let pages = page_lists_of_each_store(
            &self.handle,
            self.handle.pages_ref(),
            v.x.request_slots.slots_and_last_steps.as_slice(),
            cells,
        );
        let numbers = if v.one.is_some() {
            let values = self.values_of(parts, &v.x, v.ends.as_slice(), Ghost(w))?;
            let ghost env = values_env(values@);
            Numbers {
                of: TokenNumbers { runs: Vec::new(), late: Vec::new(), env: Ghost(env) },
                values,
            }
        } else {
            let requests_by_run = super::super::preempt::requests_by_run_of(
                &self.delivery,
                &self.handle,
                Ghost(self.later()),
            );
            let of = numbers_for::<P, L, R, F, B, K, W>(
                (&self.handle, &requests_by_run),
                (&self.path, plan),
                parts,
                (&v.x, v.ends.as_slice()),
                &batch,
                Ghost(*self),
                Ghost(w),
            )?;
            Numbers { of, values: Vec::new() }
        };
        let env = numbers.of.env;
        let fed = fed_of(parts, Ghost(at), Ghost(v.x.requests@), env);
        let (keys, buffer_part) = match &v.one {
            Some(s) => (InvocationKeys::Last(&s.entry), s.buffer_part),
            None => (InvocationKeys::Tokens(&batch), 0),
        };
        let mut store_words = UnitWordsByStore::new();
        <DriverListOf<L> as RequestStores>::words(&own, &mut store_words);
        let aux_inputs = aux_input_words(&self.handle, parts, v.x.requests.as_slice())?;
        let promised = self.promised_units(
            plan,
            v.x.request_slots.per_step_states.is_some(),
            v.one.is_some(),
            Ghost(own),
            Ghost(batch),
        );
        let step = StepInvocationInputs {
            keys: &keys,
            pages: pages.as_slice(),
            runs: numbers.of.runs.as_slice(),
            late: numbers.of.late.as_slice(),
            values: numbers.values.as_slice(),
            env,
            fed: fed.as_slice(),
            links: Ghost(fed_links(at, parts@, v.x.requests@, parts@.len() as int)),
            buffer_part,
            feed,
            words: &store_words,
            aux_inputs: aux_inputs.as_slice(),
            owned: OwnedStores { pages: self.handle.owned_sizes(), units: promised },
            batch_limits: most,
        };
        proof {
            assert(store_words.den() =~= <DriverListOf<L> as RequestStores>::words_of(own));
            if v.one is None {
                self.lemma_own_right_lines(plan, parts@, v.x.request_slots, batch.den(), own);
            }
            self.lemma_step_asks(plan, parts@, *v, step, (batch, ups@, own));
        }
        Self::built_from(
            &mut self.path,
            plan,
            &step,
            keeps,
            own,
            Ghost(was),
            Ghost((w, parts@, *v, batch, ups@)),
        )
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::parts::BatchedRequestEnds;
    use super::{
        batch_ahead, page_lists_of_request_slots, why_of, StepInvocationsFault, RequestSlotPages,
        StepFault, CallRefusal,
    };
    use coral_runtime_execution::session::control::rows::{
        InvocationPart, BatchedRequestNumbers, BatchedRequestSteps,
    };
    use coral_runtime_execution::session::control::{StepsToLink, LinkInputs};
    use coral_runtime_execution::session::control::rows::StepBefore;
    use coral_runtime_table_checks::batch::OutputSteps;
    use coral_runtime_execution::session::leaves_given::StepStage;
    use coral_spec::serving::request::ReqId;
    use vstd::prelude::Ghost;

    /// The numbers that `batch_ahead` gives: batch entries, steps, outputs, the most and the least
    /// steps of an entry, the longest text. A batched request here is its batch index, its steps,
    /// those before them, and which give an output.
    fn six(requests: &[(u32, u32, u32, OutputSteps)]) -> (usize, usize, usize, usize, usize, u64) {
        let part = |r: &(u32, u32, u32, OutputSteps)| InvocationPart {
            batch_index: r.0,
            link: StepsToLink {
                parents: &[],
                take: LinkInputs::Parent,
                marks: &[],
            },
        };
        let mut next = 16;
        let mut numbered = |r: &(u32, u32, u32, OutputSteps)| {
            let steps = BatchedRequestSteps {
                req: ReqId(1),
                first: next,
                count: r.1,
                previous_step_count: r.2,
                before: None,
                step_before: StepBefore::Shared,
            };
            next += r.1 as usize;
            BatchedRequestNumbers {
                steps,
                batch_index: r.0,
                steps_before_state: None,
            }
        };
        let end = |r: &(u32, u32, u32, OutputSteps)| BatchedRequestEnds {
            inner: StepStage::Later,
            last: StepStage::Later,
            gives: r.3,
            first: false,
        };
        let parts: Vec<_> = requests.iter().map(part).collect();
        let xs: Vec<_> = requests.iter().map(&mut numbered).collect();
        let ends: Vec<_> = requests.iter().map(end).collect();
        let (batch, m) = batch_ahead(&parts, &xs, &ends, Ghost::assume_new());
        assert_eq!(batch.requests.len(), m.requests);
        (m.requests, m.steps, m.outputs, m.count, m.least, m.end)
    }

    /// The proof bounds the least, the most and the longest from one side only, so a number that
    /// says too much would only refuse right steps. Here each of the six has to be exact.
    #[test]
    fn the_numbers_of_a_batch_are_its_rows_own() {
        // One with three proposed tokens, whose four steps all give an output; one that gives none;
        // and one after a text as long as 32 bits can say.
        let (every_step, quiet) = (OutputSteps { first: 0, count: 4 }, OutputSteps::none());
        let last = OutputSteps::last(2, true);
        assert_eq!(
            six(&[
                (0, 4, 90, every_step),
                (1, 3, 7, quiet),
                (2, 2, u32::MAX, last)
            ]),
            (3, 9, 5, 4, 2, 4_294_967_297)
        );
        // The same with two empty batch entries, the first and one in the middle.
        assert_eq!(
            six(&[(1, 4, 90, every_step), (2, 3, 7, quiet), (4, 2, 60, last)]),
            (5, 9, 5, 4, 0, 94)
        );
        assert_eq!(six(&[(0, 1, 0, quiet)]), (1, 1, 0, 1, 1, 1));
    }

    /// `requests` request slots, each with the pages of a text of `words` tokens, `cells` tokens a
    /// page. They get their pages in turn, so the pages of one request slot do not lie together.
    fn filled_request_slots(requests: usize, words: usize, cells: usize) -> RequestSlotPages {
        let pages = words.div_ceil(cells);
        let mut x = RequestSlotPages::new(
            &[(requests * pages) as u32],
            requests,
            pages,
            None,
            vec![cells],
            vec![None],
        );
        assert!((0..requests).all(|q| x.try_assign_request_slot(q)));
        assert!((0..pages).all(|_| (0..requests).all(|q| x.grow(0, q))));
        x
    }

    /// What the page lists of a step cost, by batched requests, tokens of each chat and tokens of a
    /// page. Nothing changes between two steps.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cost_of_the_lists_of_a_step() {
        const STEPS: u32 = 500;
        for cells in [64, 16] {
            for words in [1_000, 120_000] {
                for rows in [1, 8, 32] {
                    let x = filled_request_slots(rows, words, cells);
                    let on: Vec<(usize, u64)> = (0..rows).map(|q| (q, 0)).collect();
                    let mut us: Vec<f64> = (0..21)
                        .map(|_| {
                            let start = std::time::Instant::now();
                            (0..STEPS).for_each(|_| {
                                drop(std::hint::black_box(page_lists_of_request_slots(
                                    std::hint::black_box(&x),
                                    0,
                                    &on,
                                    rows,
                                )))
                            });
                            start.elapsed().as_secs_f64() * 1e6 / f64::from(STEPS)
                        })
                        .collect();
                    us.sort_by(f64::total_cmp);
                    let entries = rows * words.div_ceil(cells);
                    println!(
                        "TIME {rows:2} rows, {words:6} words, {cells} a page, {entries:6} entries: middle {:.3} us, least {:.3}, most {:.3}",
                        us[10], us[0], us[20]
                    );
                }
            }
        }
    }

    /// A token that only the GPU has is named as such, whichever half of the path's builder refuses
    /// it. A caller ends such a request, and submits any other one again alone.
    #[test]
    fn a_token_that_only_the_gpu_has_is_named_as_such() {
        assert_eq!(
            why_of(&StepInvocationsFault::FromStep(3)),
            CallRefusal::Unsupported
        );
        assert_eq!(
            why_of(&StepInvocationsFault::Unmet(StepFault::FromStep(3))),
            CallRefusal::Unsupported
        );
        assert_eq!(
            why_of(&StepInvocationsFault::Unmet(StepFault::Room)),
            CallRefusal::BadBinding
        );
        assert_eq!(
            why_of(&StepInvocationsFault::Unmet(StepFault::Out)),
            CallRefusal::NotCompleted
        );
    }
}
