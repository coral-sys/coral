//! **What is in the pages of a request slot** (`RequestSlotPages`): the pool says who owns a page
//! (`coral_memory_pools::request_slots`), the log says which step each cell holds
//! (`coral_runtime_session_tables::cell_log`), and this module ties the two together. In each store
//! the cells of a request slot's pages hold the steps of its request, one after the other, and the
//! cells after those hold nothing. So a batched request finds what it reads from its own list
//! alone, and writes only into empty cells.
//!
//! The log and the chains exist only in the proof: at run time a call here is the pool's own.
//!
//! A record writes only pages that belong to its batched requests alone, and the pool knows which
//! those are. So no list of another request has to be looked at when a record is launched
//! (`RequestSlotPages::launch`).
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    held::{
        lemma_holds, lemma_own, names, moves_on, rises, pass_positions_stay, holder_unaffected,
    },
    pool::{cache_holder, PageOwner},
    request_slots::{
        holder_ids_distinct, added_states::states_came, reserved_pages_of, same_states,
        units_stand, stays_cached, units_went, RequestSlotHolder,
    },
};
use coral_runtime_table_checks::staged_facts::record_cells::ListVoucher;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::list_recorded;
use coral_memory_pools::request_slots::{StateUnits, Stores};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
pub use coral_memory_pools::units::{StateReadUnit, UnitWords};
#[cfg(verus_keep_ghost)]
pub use coral_memory_pools::request_slots::proposed_steps::{step_count_of_first, steps_went};
#[cfg(verus_keep_ghost)]
pub use coral_memory_pools::held::holds_pages;
#[cfg(verus_keep_ghost)]
use host_transfers::unit_same;
use coral_runtime_session_tables::cell_log::CellLog;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{
    has_cells, lemma_chain_goes_on, lemma_gone_rises, lemma_no_cells, lemma_none_left,
    lemma_others_stay, lemma_page_added, lemma_page_emptied, lemma_row_went, lemma_rows_go,
    batched_request_ready, none_too_early, numbers_fit, of_page, written_pages_exclusive,
    store_may_go, takes, cells_filled_by_record, window_cells, writes_page, PagedChain,
    BatchedRequestPages, BatchedRequestWithPages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::padded;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_quotient_between;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_bound},
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_strict_inequality_converse,
    },
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

mod slot_cells;
mod unchanged_form;
mod after_growth;
mod after_launch;
pub mod host_transfers;
mod fronts;
mod proposed_steps;
mod last_round;
mod last_rows;
pub mod left;
pub mod states;
pub mod states_seen;
pub mod state_units;
pub mod states_stamped;
pub mod moved;
mod over;
mod moves;
mod numbers;
pub mod passes;
pub mod ran;
pub mod shared;
pub mod stamps;
pub mod step_words;
mod taken_back;
pub mod copy_conflicts;
pub mod units_given;
mod tied;
pub mod waited;
pub mod way_rows;
pub mod ways_given;
#[cfg(verus_keep_ghost)]
pub use last_rows::{last_run_batched_requests, same_requests};
use last_rows::LastInvocationSteps;
#[cfg(verus_keep_ghost)]
pub use last_round::number_told;
#[cfg(verus_keep_ghost)]
use stamps::{noted, noted_on, units_of_requests};
#[cfg(verus_keep_ghost)]
use ran::{lemma_only_copies_new, only_copies_list_pages_before_first_step};
#[cfg(verus_keep_ghost)]
use stamps::stamped;
#[cfg(verus_keep_ghost)]
pub use state_units::units_match_slots;
#[cfg(verus_keep_ghost)]
use shared::{claims_stay, lemma_claims_stay, lemma_owners_cached, lemma_same_cached};

verus! {

/// **The request slots' pages, and what is in them.**
pub struct RequestSlotPages {
    stores: Stores,
    /// The units of the recurrent states, a store beside the pages (`state_units`).
    units: StateUnits,
    /// By store, the cells of a page, as `sizes` says.
    cells: Vec<usize>,
    /// By request slot, whether somebody has it, and how far its request is by the records that
    /// were launched.
    ran: Vec<RequestProgress>,
    /// By store, how many positions a step reads, its own among them. `None`: all, so no page ever
    /// leaves the window.
    backs: Vec<Option<u32>>,
    /// The last record that was launched, and the last one that is over.
    last_launched: u64,
    done: u64,
    /// By store, the cells of a page. 0: no step reads it across steps, and nothing is said of it.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    sizes: Ghost<Seq<nat>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    log: Ghost<CellLog>,
    /// By request slot, the steps of its request whose records were launched. An empty request slot
    /// has none.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    chains: Ghost<IMap<int, Seq<StepId>>>,
    /// By request slot, how many of these are judged: their tokens were accepted. Only the verdict
    /// changes this, a record does not.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    good: Ghost<Seq<nat>>,
    /// The number of each request slot's list. No other list ever had it, and the list keeps it
    /// while it grows.
    numbers: numbers::ListNumbers,
    /// By request slot, the copies in flight for it.
    transfers: Vec<host_transfers::SlotTransfers>,
    /// By request slot and store, how many steps of its text lie in its pages there. It is read
    /// only for a request slot that still lacks something (`RequestProgress::bare`): for any other
    /// the number is that of all its steps.
    ends: Vec<host_transfers::StepsThere>,
    /// The batched requests of the last record that ran steps.
    last_steps: LastInvocationSteps,
    /// The state of a request slot goes on from its last round, on an edge that is not that of its
    /// pages.
    by_round: bool,
    /// By request slot, the number of the last round that was launched, whose state its unit has.
    /// `None`: none, as everywhere where the request slots do not follow rounds.
    rounds: Vec<Option<u64>>,
}

/// How far the request of a request slot is, by the records that were launched.
#[derive(Clone, Copy)]
pub struct RequestProgress {
    /// Somebody has the request slot.
    pub here: bool,
    /// How many steps it has.
    pub steps: usize,
    /// The number of the last one, if there is one.
    pub last: u64,
    /// How many of them are judged.
    pub good: usize,
    /// How many states wait for the verdict on the other steps: one for each of them, or a single
    /// one after the last (`covers`). It is 0 except after a batched request whose steps may not
    /// all count.
    pub waits: usize,
    /// How many of the last steps were run by one batched request, so that their numbers go up by
    /// one.
    pub run: usize,
    /// The number of the step before those, if there is one.
    pub before: u64,
    /// Its last steps came by a copy (`RequestSlotPages::launch_copy_in`) whose end was not told
    /// yet: no batched request may go from here, and nothing waits for a verdict.
    pub moved: bool,
    /// It was moved by a copy, and some of what it lacks is not in flight yet: no unit has the
    /// state after its last step, and no copy in flight brings it.
    pub bare: bool,
    /// It is held for a copy out: its pages are whichever the copy reads, and it has no step.
    pub out: bool,
    /// A batched request with a step was launched from here since somebody got the request slot,
    /// even if its steps were taken back. No copy may bring anything after that.
    pub stepped: bool,
}

/// **The steps of a batched request are numbered one after another**, as the record gives the
/// numbers out.
#[verifier::opaque]
pub open spec fn numbered(new: Seq<StepId>) -> bool {
    forall|j: int| 0 <= j < new.len() ==> (#[trigger] new[j]).0 == new[0].0 + j
}

/// The last `n` of the steps are numbered one after another.
#[verifier::opaque]
pub open spec fn numbered_last(new: Seq<StepId>, n: int) -> bool {
    0 <= n <= new.len() && forall|j: int|
        new.len() - n <= j < new.len() ==> (#[trigger] new[j]).0 + (new.len() - 1 - j)
            == new.last().0
}

/// If all steps of a batched request are numbered so, this holds for all of them.
proof fn lemma_numbered_last(new: Seq<StepId>)
    requires
        numbered(new) && new.len() > 0,
    ensures
        numbered_last(new, new.len() as int),
{
    reveal(numbered);
    reveal(numbered_last);
    assert(new[new.len() - 1].0 == new[0].0 + (new.len() - 1));
}

/// **`n` states wait at a request slot for a verdict on its last `k` steps**: one after each of
/// them, or a single one after the last. The latter is a piece of a prompt, whose steps all count.
// verus-lint: allow(no-new-open-spec): one of three cases
pub open spec fn covers(n: int, k: int) -> bool {
    n == 0 || k > 0 && (n == k || n == 1)
}

/// Which of the last `k` steps state `j` follows, of the `n` that wait.
// verus-lint: allow(no-new-open-spec): one of two places
pub open spec fn covered(n: int, k: int, j: int) -> int {
    if n == k {
        j
    } else {
        k - 1
    }
}

/// **`ends` are those steps of the batched request `new` that leave a state each**: every one, or
/// the last alone.
#[verifier::opaque]
pub open spec fn leave_states(new: Seq<StepId>, ends: Seq<u64>) -> bool {
    &&& covers(ends.len() as int, new.len() as int) && ends.len() > 0
    &&& forall|j: int|
        0 <= j < ends.len() ==> new[covered(ends.len() as int, new.len() as int, j)].0
            == #[trigger] ends[j]
}

/// A batched request of a record, for the proof: its request slot, and the steps that it runs in
/// this record. One that sits out has request slot -1 and no step.
pub ghost struct RequestSlotSteps {
    /// The request slot.
    pub request_slot: int,
    /// Its new steps, in order.
    pub new: Seq<StepId>,
}

/// **What the stores say of a record that went out** (`Stores::launch`): no list and no holder
/// changed, and the record used the pages `uses`. `was` and `now`: the stores before and after it.
#[verifier::opaque]
spec fn record_in_stores(was: Stores, now: Stores, uses: Seq<Set<int>>, record: u64) -> bool {
    &&& now.inv() && now.last_invocations() == (record as nat, was.last_invocations().1)
        && now.request_slot_holders() == was.request_slot_holders() && now.marks() == was.marks()
    &&& now.count() == was.count() && now.next() == was.next()
    &&& forall|e: int, x: int|
        0 <= e < was.count() && 0 <= x < was.request_slot_holders().len() ==> #[trigger] now.store(
            e,
        ).list(x) == was.store(e).list(x)
    &&& forall|e: int, x: int|
        0 <= e < was.count() && 0 <= x < was.request_slot_holders().len() ==> #[trigger] now.store(
            e,
        ).first(x) == was.store(e).first(x)
    &&& forall|e: int|
        0 <= e < was.count() ==> rises(was.store(e).pool(), (#[trigger] now.store(e)).pool())
    &&& forall|e: int, p: int|
        0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> now.store(e).pool().used(p)
            == record
    &&& forall|e: int, p: int|
        0 <= e < uses.len() && #[trigger] uses[e].contains(p) && !was.store(e).pool().owner(
            p,
        ).holders().contains(cache_holder()) ==> now.store(e).pool().last_write_of(p) == record
    &&& forall|e: int, p: int|
        0 <= e < was.count() && 0 <= p < was.store(e).pool().pages() ==> #[trigger] now.store(
            e,
        ).pool().owner(p) == was.store(e).pool().owner(p)
}

impl RequestSlotPages {
    /// The request slots' pages.
    pub closed spec fn stores(self) -> Stores {
        self.stores
    }

    /// The cells of a page, by store.
    pub closed spec fn sizes(self) -> Seq<nat> {
        self.sizes@
    }

    /// Who issues the lists' numbers: one issuer for the whole session.
    pub closed spec fn issuer(self) -> Loc {
        self.numbers.issuer()
    }

    /// For every number that was ever issued, the pages of its list.
    pub closed spec fn listed(self) -> Map<(u64, int), u32> {
        self.numbers.listed()
    }

    /// What is in the cells, and what each record used.
    pub closed spec fn log(self) -> CellLog {
        self.log@
    }

    /// The steps of the request at request slot `q` whose records were launched.
    pub closed spec fn chain(self, q: int) -> Seq<StepId> {
        self.chains@[q]
    }

    /// How many steps of the request at request slot `q` are judged.
    pub closed spec fn judged_to(self, q: int) -> nat {
        self.good@[q]
    }

    /// Request slot `q` is held for a copy out, and has no step.
    pub closed spec fn out(self, q: int) -> bool {
        self.ran@[q].out && self.ran@[q].moved
    }

    /// The last steps of request slot `q` came by a copy whose end was not told yet, so no batched
    /// request may go from here.
    pub closed spec fn moved(self, q: int) -> bool {
        self.ran@[q].moved
    }

    /// The numbers of the copies in flight for request slot `q`, the first one that was launched in
    /// front.
    pub closed spec fn copies(self, q: int) -> Seq<u64> {
        self.transfers@[q].copies@
    }

    /// The transfer of request slot `q` comes to nothing: one of its copies failed, or nobody wants
    /// it any more. The request slot is given back after its last copy.
    pub closed spec fn failed_or_cancelled(self, q: int) -> bool {
        self.transfers@[q].failed_or_cancelled
    }

    /// Whether a copy is in flight for request slot `q`. The copy holds the request slot's pages.
    pub closed spec fn copy_in_flight(self, q: int) -> bool {
        0 <= q < self.transfers@.len() && self.transfers@[q].copies@.len() > 0
    }

    /// The units of the recurrent states. `None`: the model keeps none.
    // verus-lint: allow(no-new-open-spec): the units' store, as readers name it
    pub open spec fn units(self) -> Option<RecurrentStatePool> {
        self.state_units().units()
    }

    /// The store of the units, as a caller that borrows it sees it.
    pub closed spec fn state_units(self) -> StateUnits {
        self.units
    }

    /// `self` is `was`, with the units `u` in place of its own.
    pub closed spec fn over_units(self, was: RequestSlotPages, u: StateUnits) -> bool {
        self == (RequestSlotPages { units: u, ..was })
    }

    /// `self` is `was`, with the stores `s` and the units `u` in place of its own.
    pub closed spec fn over_both(self, was: RequestSlotPages, s: Stores, u: StateUnits) -> bool {
        self == (RequestSlotPages { stores: s, units: u, ..was })
    }

    /// `self` is `was`, with the stores `s` in place of its own.
    pub closed spec fn over_stores(self, was: RequestSlotPages, s: Stores) -> bool {
        self == (RequestSlotPages { stores: s, ..was })
    }

    /// Not all that request slot `q` lacks is in flight: nothing is said of the state after its
    /// last step.
    pub closed spec fn bare(self, q: int) -> bool {
        self.ran@[q].bare
    }

    /// **How many steps of its text lie in the pages of request slot `q` in store `e`**, counting
    /// those of the pages before its list. It is all of them, except while a transfer still lacks
    /// something: then each store has a count of its own.
    pub closed spec fn filled(self, e: int, q: int) -> int {
        if self.ran@[q].bare && !self.ran@[q].out {
            self.ends@[q].by_store@[e] as int
        } else {
            self.chains@[q].len() as int
        }
    }

    /// How many pages of request slot `q` have left its window in store `e`. The request slot's
    /// list there begins with the page after them.
    pub closed spec fn first(self, e: int, q: int) -> nat {
        self.stores.store(e).first(q) as nat
    }

    /// How many positions a step reads, by store.
    pub closed spec fn all_backs(self) -> Seq<Option<u32>> {
        self.backs@
    }

    /// How many positions a step reads in store `e`, its own among them. `None`: all.
    pub closed spec fn back(self, e: int) -> Option<nat> {
        match self.backs@[e] {
            Some(b) => Some(b as nat),
            None => None,
        }
    }

    /// **In store `e` the cells of request slot `q`'s pages hold its steps, and the other cells
    /// hold nothing.** The open page is that of the first step that is not judged. The pages before
    /// it are full of judged steps, so no page with a step that may still be refused is offered. No
    /// page has left that a step after the judged ones reads.
    ///
    /// A request slot that a copy moved has in each store the steps that came there (`filled`), and
    /// the pages before the open one are full of these. Nothing is asked of the steps that a next
    /// one reads until all is in flight.
    spec fn cells_right(self, e: int, q: int) -> bool {
        &&& 0 <= self.stores.store(e).first(q) <= u32::MAX
        &&& self.stores.request_slot_holders()[q] is Some
            ==> self.stores.request_slot_holders()[q]->0.first_open_pages.len()
            == self.stores.count() && (0 < self.sizes@[e] ==> {
            let (first, open, size) = (
                self.first(e, q),
                self.stores.request_slot_holders()[q]->0.first_open_pages[e],
                self.sizes@[e] as int,
            );
            &&& self.out(q) || {
                &&& window_cells(
                    self.log@.held,
                    e,
                    size,
                    first,
                    self.stores.store(e).list(q),
                    self.chains@[q],
                    self.filled(e, q),
                )
                &&& 0 <= open && (first + open) * size <= self.filled(
                    e,
                    q,
                )
                // With a single store the count is always that of the steps.
                &&& self.stores.count() == 1 ==> self.filled(e, q) == self.chains@[q].len()
                &&& !self.moved(q) ==> (first + open) * size <= self.good@[q] < (first + open + 1)
                    * size
            }
            &&& self.out(q) || self.back(e) is None ==> first == 0
            &&& !self.moved(q) ==> none_too_early(first, self.good@[q] as int, self.back(e), size)
            &&& !self.bare(q) ==> none_too_early(
                first,
                self.chains@[q].len() as int,
                self.back(e),
                size,
            )
        })
    }

    /// The host's numbers for request slot `q` agree with its steps.
    spec fn ran_right(self, r: RequestProgress, q: int) -> bool {
        r.here == (self.stores.request_slot_holders()[q] is Some) && r.steps
            == self.chains@[q].len() && (r.steps > 0 ==> r.last == self.chains@[q].last().0)
            && r.good == self.good@[q] && r.waits == self.state_units().unjudged(q) && r.run
            <= r.steps && (0 < r.run < r.steps ==> r.before == self.chains@[q][r.steps - r.run
            - 1].0) && (r.moved ==> r.here && r.waits == 0 && r.run == 0) && (r.bare ==> r.moved)
            && (r.out ==> r.bare && r.steps == 0) && forall|j: int|
            r.steps - r.run <= j < r.steps ==> (#[trigger] self.chains@[q][j]).0 + (r.steps - 1 - j)
                == r.last
    }

    /// **Copies are in flight only for a request slot that they moved**, and a transfer is marked
    /// as failed or cancelled only while one still is. So a request slot that is empty, or whose
    /// steps all ran here, has a clean transfer.
    spec fn transfers_right(self, t: host_transfers::SlotTransfers, q: int) -> bool {
        (t.copies@.len() > 0 ==> self.ran@[q].moved) && (t.failed_or_cancelled ==> t.copies@.len()
            > 0)
    }

    /// Each request slot's pages hold what its request's steps wrote, each cell holds what a record
    /// of the log wrote there last, and the units that the request slots go on from hold the states
    /// after their steps.
    pub closed spec fn inv(self) -> bool {
        self.right() && self.tied_but(-1)
    }

    /// The invariant without the states.
    spec fn right(self) -> bool {
        self.placed() && only_copies_list_pages_before_first_step(
            self.log@.taken,
            self.stores,
            self.ran@,
        ) && self.last_steps.of(self.log@.taken)
    }

    /// The same, without what is said about who lists the pages of a request slot that ran no step.
    spec fn placed(self) -> bool {
        &&& self.stores.inv() && self.log@.inv() && self.numbers.right(self.stores)
            && self.rounds_right()
        // The units fit the request slots, and count the same records.
        &&& self.units.inv() && units_match_slots(self.stores, self.units())
        &&& self.backs@.len() == self.stores.count() && self.transfers@.len()
            == self.stores.request_slot_holders().len()
        // No page that a record in flight uses is given to anybody else.
        &&& stamped(
            self.log@.taken,
            self.stores,
        )
        // Nor is a unit of a state that such a record reads or writes.
        &&& noted(self.log@.units, self.stores, self.units()) && self.log@.units.len()
            == self.log@.taken.len()
        &&& self.sizes@.len() == self.stores.count() && self.good@.len()
            == self.stores.request_slot_holders().len()
        &&& self.log@.taken.len() <= self.stores.last_invocations().0
            && self.stores.last_invocations() == (self.last_launched as nat, self.done as nat)
            && self.done <= self.last_launched
        &&& forall|q: int|
            0 <= q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is None ==> (
            #[trigger] self.chains@[q]).len() == 0
        &&& forall|q: int|
            0 <= q < self.stores.request_slot_holders().len() ==> #[trigger] self.good@[q]
                <= self.chains@[q].len()
        // Where states wait for a verdict, they cover all steps after the judged ones.
        &&& forall|q: int|
            0 <= q < self.stores.request_slot_holders().len() ==> covers(
                #[trigger] self.state_units().unjudged(q) as int,
                self.chains@[q].len() - self.good@[q],
            )
        &&& self.cells@.len() == self.sizes@.len() && forall|e: int|
            0 <= e < self.cells@.len() ==> #[trigger] self.cells@[e] == self.sizes@[e]
        &&& self.ran@.len() == self.stores.request_slot_holders().len() && forall|q: int|
            0 <= q < self.ran@.len() ==> self.ran_right(#[trigger] self.ran@[q], q)
        &&& forall|q: int|
            0 <= q < self.transfers@.len() ==> self.transfers_right(
                #[trigger] self.transfers@[q],
                q,
            )
        &&& self.ends@.len() == self.stores.request_slot_holders().len() && forall|q: int|
            0 <= q < self.ends@.len() ==> (#[trigger] self.ends@[q]).by_store@.len()
                == self.stores.count()
        &&& forall|e: int, q: int|
            0 <= e < self.stores.count() && 0 <= q < self.stores.request_slot_holders().len()
                ==> #[trigger] self.cells_right(e, q)
    }

    /// Batched request `r` as the log describes it. One that sits out has no step and no page.
    // verus-lint: allow(no-new-open-spec): one row as the log has it, read by who says what a record took
    pub open spec fn with_pages_of(self, r: RequestSlotSteps) -> BatchedRequestWithPages {
        if r.request_slot < 0 {
            BatchedRequestWithPages {
                chain: Seq::empty(),
                old: 0,
                stores: Seq::new(
                    self.stores().count(),
                    |e: int| BatchedRequestPages { list: Seq::empty(), first: 0, back: None },
                ),
            }
        } else {
            BatchedRequestWithPages {
                chain: self.chain(r.request_slot) + r.new,
                old: self.chain(r.request_slot).len(),
                stores: Seq::new(
                    self.stores().count(),
                    |e: int|
                        BatchedRequestPages {
                            list: self.stores().store(e).list(r.request_slot),
                            first: self.first(e, r.request_slot),
                            back: self.back(e),
                        },
                ),
            }
        }
    }

    /// The batched requests of a record as the log describes them.
    // verus-lint: allow(no-new-open-spec): each row by itself
    pub open spec fn all_with_pages(self, requests: Seq<RequestSlotSteps>) -> Seq<
        BatchedRequestWithPages,
    > {
        requests.map_values(|r: RequestSlotSteps| self.with_pages_of(r))
    }

    /// **Batched request `r` may go**: somebody has its request slot, none of the slot's states
    /// waits for a verdict, and in each store its pages have room for its new steps. The steps
    /// before it ran here, so the state after them is where the units say. A batched request that
    /// sits out may always go.
    #[verifier::opaque]
    pub open spec fn has_room(self, r: RequestSlotSteps) -> bool {
        if r.request_slot < 0 {
            r.request_slot == -1 && r.new.len() == 0
        } else {
            &&& r.request_slot < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[r.request_slot] is Some
                && self.state_units().unjudged(r.request_slot) == 0 && !self.moved(r.request_slot)
            &&& forall|e: int|
                0 <= e < self.stores().count() && 0 < self.sizes()[e] ==> self.chain(
                    r.request_slot,
                ).len() + r.new.len() <= (self.first(e, r.request_slot) + (
                #[trigger] self.stores().store(e)).list(r.request_slot).len()) * self.sizes()[e]
            &&& forall|j: int| 0 <= j < r.new.len() ==> (#[trigger] r.new[j]).0 <= u64::MAX
        }
    }

    /// No two batched requests have the same request slot.
    #[verifier::opaque]
    pub open spec fn distinct_request_slots(requests: Seq<RequestSlotSteps>) -> bool {
        forall|a: int, b: int|
            0 <= a < b < requests.len() && (#[trigger] requests[a]).request_slot >= 0
                ==> requests[a].request_slot != (#[trigger] requests[b]).request_slot
    }

    /// The pages of the batched requests' slots in store `e`: what the record uses.
    #[verifier::opaque]
    pub open spec fn used_by(self, requests: Seq<RequestSlotSteps>, e: int) -> Set<int> {
        vstd::set_lib::set_int_range(0, self.stores().store(e).pool().pages() as int).filter(
            |p: int|
                exists|s: int|
                    0 <= s < requests.len() && (#[trigger] requests[s]).request_slot >= 0 && names(
                        self.stores().store(e).list(requests[s].request_slot),
                        p,
                    ),
        )
    }

    /// Batched request `s` of the record is that of request slot `q`.
    spec fn in_record_at(requests: Seq<RequestSlotSteps>, s: int, q: int) -> bool {
        0 <= s < requests.len() && requests[s].request_slot == q
    }

    /// **What the prefix cache keeps stays in its cells**: a list of pages that nobody writes any
    /// more (`PageOwner::SharedPage`) holds the same steps as before.
    #[verifier::opaque]
    pub open spec fn kept_stay(self, was: RequestSlotPages) -> bool {
        forall|e: int, list: Seq<u32>, chain: Seq<StepId>, done: int|
            #![trigger has_cells(self.log().held, e, self.sizes()[e] as int, list, chain, done)]
            0 <= e < was.stores().count() && has_cells(
                was.log().held,
                e,
                was.sizes()[e] as int,
                list,
                chain,
                done,
            ) && (forall|i: int|
                0 <= i < list.len() ==> was.stores().store(e).pool().owner(
                    #[trigger] list[i] as int,
                ) is SharedPage) ==> has_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                list,
                chain,
                done,
            )
    }

    /// Each store has as many pages as before and is read as far back, there are as many request
    /// slots, and the lists' numbers come from the same issuer. What a copy in flight holds is
    /// still held (`RequestSlotPages::copy_holds`).
    // verus-lint: allow(no-new-open-spec): what each call of the handle reads, but for the pages of each store
    pub open spec fn same_sizes(self, was: RequestSlotPages) -> bool {
        self.same_shape(was) && was.copy_holds().subset_of(self.copy_holds())
    }

    /// The first half of `same_sizes`. It is true also after the end of a copy was told.
    // verus-lint: allow(no-new-open-spec): the half of `same_sizes` that says nothing of the copies
    pub open spec fn same_shape(self, was: RequestSlotPages) -> bool {
        self.same_form(was) && self.stores().names_stay(was.stores())
    }

    /// `same_shape` without the cached positions that passes made, so it is true also after a pass.
    // verus-lint: allow(no-new-open-spec): the part of `same_shape` that a pass leaves alone
    pub open spec fn same_form(self, was: RequestSlotPages) -> bool {
        &&& self.issuer() == was.issuer() && self.sizes() == was.sizes() && self.same_read_windows(
            was,
        ) && self.follows_rounds() == was.follows_rounds()
        &&& self.stores().count() == was.stores().count()
            && self.stores().request_slot_holders().len()
            == was.stores().request_slot_holders().len() && self.same_pages(was)
    }

    /// Each store has as many pages as before, and as many of them reserved.
    #[verifier::opaque]
    pub open spec fn same_pages(self, was: RequestSlotPages) -> bool {
        forall|e: int|
            0 <= e < was.stores().count() ==> (#[trigger] self.stores().store(e)).pool().pages()
                == was.stores().store(e).pool().pages() && self.stores().store(
                e,
            ).pool().reserved_pages() == was.stores().store(e).pool().reserved_pages()
    }

    /// Empty pools of the sizes `pages`, whose pages have `cells` cells and are read `backs`
    /// positions back, for `request_slots` request slots of at most `most` pages. No page is set
    /// aside (`RequestSlotPages::with_reserved_pages`).
    pub fn new(
        pages: &[u32],
        request_slots: usize,
        most: usize,
        units: Option<(usize, usize, usize)>,
        cells: Vec<usize>,
        backs: Vec<Option<u32>>,
    ) -> (s: RequestSlotPages)
        requires
            units matches Some((n, _, _)) ==> n > 0,
            cells@.len() == pages@.len() && backs@.len() == pages@.len(),
        ensures
            forall|q: int| 0 <= q < request_slots ==> #[trigger] s.judged_to(q) == 0,
            s.nothing_cached() && s.stores().names_none() && !s.follows_rounds(),
            s.units() matches Some(u) ==> forall|x: int|
                0 <= x < u.units() ==> (#[trigger] u.state_in(x)) is None,
            s.inv() && s.sizes() == cells@.map_values(|c: usize| c as nat) && s.stores().count()
                == pages@.len() && s.log() == CellLog::new() && s.stores().last_invocations() == (
                0nat,
                0nat,
            ) && s.stores().marks().len() == 0,
            s.stores().request_slot_holders() == Seq::new(
                request_slots as nat,
                |q: int| None::<RequestSlotHolder>,
            ) && s.units() is Some == units is Some,
            forall|e: int|
                0 <= e < pages@.len() ==> (#[trigger] s.stores().store(e)).pool().pages()
                    == pages@[e],
            forall|q: int| 0 <= q < request_slots ==> (#[trigger] s.chain(q)).len() == 0,
            forall|e: int|
                0 <= e < pages@.len() ==> #[trigger] s.back(e) == (match backs@[e] {
                    Some(b) => Some(b as nat),
                    None => None::<nat>,
                }),
    {
        let none: [u32; 0] = [];
        RequestSlotPages::with_reserved_pages(
            (pages, &none),
            request_slots,
            most,
            units,
            cells,
            backs,
        )
    }

    /// Empty pools of the sizes `pages.0`. In each store the first pages, as many as `pages.1`
    /// says, are nobody's (`reserved_pages_of`). The pages have `cells` cells and are read `backs`
    /// positions back. There are `request_slots` request slots of at most `most` pages.
    pub fn with_reserved_pages(
        pages: (&[u32], &[u32]),
        request_slots: usize,
        most: usize,
        units: Option<(usize, usize, usize)>,
        cells: Vec<usize>,
        backs: Vec<Option<u32>>,
    ) -> (s: RequestSlotPages)
        requires
            units matches Some((n, _, _)) ==> n > 0,
            forall|e: int|
                0 <= e < pages.0@.len() ==> reserved_pages_of(pages.1@, e)
                    <= #[trigger] pages.0@[e],
            cells@.len() == pages.0@.len() && backs@.len() == pages.0@.len(),
        ensures
            forall|q: int| 0 <= q < request_slots ==> #[trigger] s.judged_to(q) == 0,
            s.nothing_cached() && s.stores().names_none() && !s.follows_rounds(),
            s.units() matches Some(u) ==> forall|x: int|
                0 <= x < u.units() ==> (#[trigger] u.state_in(x)) is None,
            s.inv() && s.sizes() == cells@.map_values(|c: usize| c as nat) && s.stores().count()
                == pages.0@.len() && s.log() == CellLog::new() && s.stores().last_invocations() == (
                0nat,
                0nat,
            ) && s.stores().marks().len() == 0,
            s.stores().request_slot_holders() == Seq::new(
                request_slots as nat,
                |q: int| None::<RequestSlotHolder>,
            ) && s.units() is Some == units is Some,
            forall|e: int|
                0 <= e < pages.0@.len() ==> (#[trigger] s.stores().store(e)).pool().pages()
                    == pages.0@[e] && s.stores().store(e).pool().reserved_pages()
                    == reserved_pages_of(pages.1@, e),
            forall|q: int| 0 <= q < request_slots ==> (#[trigger] s.chain(q)).len() == 0,
            forall|e: int|
                0 <= e < pages.0@.len() ==> #[trigger] s.back(e) == (match backs@[e] {
                    Some(b) => Some(b as nat),
                    None => None::<nat>,
                }),
    {
        proof {
            CellLog::lemma_new();
        }
        let mut ran: Vec<RequestProgress> = Vec::with_capacity(request_slots);
        while ran.len() < request_slots
            invariant
                ran@.len() <= request_slots && forall|q: int|
                    0 <= q < ran@.len() ==> #[trigger] ran@[q] == (RequestProgress {
                        here: false,
                        steps: 0,
                        last: 0,
                        good: 0,
                        waits: 0,
                        run: 0,
                        before: 0,
                        moved: false,
                        bare: false,
                        out: false,
                        stepped: false,
                    }),
            decreases request_slots - ran@.len(),
        {
            ran.push(
                RequestProgress {
                    here: false,
                    steps: 0,
                    last: 0,
                    good: 0,
                    waits: 0,
                    run: 0,
                    before: 0,
                    moved: false,
                    bare: false,
                    out: false,
                    stepped: false,
                },
            );
        }
        let ghost sizes = cells@.map_values(|c: usize| c as nat);
        let stores = Stores::with_reserved_pages(pages.0, pages.1, request_slots, most);
        let units = StateUnits::new(request_slots, units);
        assert forall|e: int, q: int|
            0 <= e < stores.count() && 0 <= q
                < stores.request_slot_holders().len() implies #[trigger] stores.store(e).first(q)
            == 0 by {
            stores.lemma_request_slot(e, q);
        }
        proof {
            stores.lemma_records();
            assert forall|e: int, p: int|
                0 <= e < stores.count() && 0 <= p < stores.store(e).pool().pages() implies (
            #[trigger] stores.store(e).pool().owner(p)) is Free || stores.store(e).pool().owner(
                p,
            ) is Reserved by {
                stores.store(e).pool().lemma_reserved_pages(p);
            }
            shared::lemma_new_cached(stores, units.units());
        }
        let mut ends: Vec<host_transfers::StepsThere> = Vec::with_capacity(request_slots);
        while ends.len() < request_slots
            invariant
                ends@.len() <= request_slots && forall|q: int|
                    0 <= q < ends@.len() ==> (#[trigger] ends@[q]).by_store@.len() == cells@.len(),
            decreases request_slots - ends@.len(),
        {
            ends.push(host_transfers::StepsThere::same(cells.len(), 0));
        }
        let lists = numbers::ListNumbers::new(pages.0.len(), request_slots, Ghost(stores));
        let s = RequestSlotPages {
            numbers: lists,
            transfers: host_transfers::SlotTransfers::none_for(request_slots),
            ends,
            stores,
            units,
            cells,
            ran,
            backs,
            last_launched: 0,
            done: 0,
            sizes: Ghost(sizes),
            log: Ghost(CellLog::new()),
            chains: Ghost(IMap::total(|q: int| Seq::empty())),
            good: Ghost(Seq::new(request_slots as nat, |q: int| 0nat)),
            last_steps: LastInvocationSteps::none(),
            by_round: false,
            rounds: last_round::no_rounds(request_slots),
        };
        proof {
            reveal(RequestSlotPages::rounds_right);
            s.lemma_nobody_tied();
            RequestSlotPages::lemma_stamps_new(s.stores, s.units());
            lemma_only_copies_new(s.stores, s.ran@);
            assert(units_match_slots(s.stores, s.units())) by {
                reveal(units_match_slots);
                if let Some(u) = s.units() {
                    assert forall|q: int|
                        0 <= q
                            < s.stores.request_slot_holders().len() implies #[trigger] u.is_allocated(
                    q) == (s.stores.request_slot_holders()[q] is Some) by {
                        assert(!u.is_allocated(q));
                    }
                }
            }
            assert forall|q: int|
                0 <= q < request_slots implies #[trigger] s.state_units().unjudged(q) == 0 by {
                assert(units.unjudged(q) == 0);
            }
            assert(s.placed());
            assert(s.right());
            assert(s.tied_but(-1));
        }
        s
    }

    /// **The number of the list that request slot `q` has in store `e`**: no other list ever had
    /// it, and the list has only grown since it got the number. 0: it has none.
    pub fn number_of(&self, e: usize, q: usize) -> (k: u64)
        requires
            self.inv() && e < self.stores().count() && q
                < self.stores().request_slot_holders().len(),
        ensures
            k != 0 ==> list_recorded(
                self.listed(),
                k,
                self.stores().store(e as int).list(q as int),
            ),
    {
        self.numbers.number_of(e, q, Ghost(self.stores))
    }

    /// The issuer's voucher for every number that it gave.
    pub fn copy_voucher(&self) -> (v: Tracked<ListVoucher>)
        requires
            self.inv(),
        ensures
            v@.id() == self.issuer() && v@@ == self.listed(),
    {
        self.numbers.copy_voucher(Ghost(self.stores))
    }

    /// The pages of request slot `q` in store `e`, in order.
    pub fn pages_of(&self, e: usize, q: usize) -> (r: &[u32])
        requires
            self.inv() && e < self.stores().count() && q
                < self.stores().request_slot_holders().len(),
        ensures
            r@ == self.stores().store(e as int).list(q as int),
    {
        self.stores.pages_of(e, q)
    }

    /// How many pages of request slot `q` have left its window in store `e`.
    pub fn first_of(&self, e: usize, q: usize) -> (n: u32)
        requires
            self.inv() && e < self.stores().count() && q
                < self.stores().request_slot_holders().len(),
        ensures
            n == self.first(e as int, q as int),
    {
        assert(self.cells_right(e as int, q as int));
        self.stores.first_page_index(e, q) as u32
    }

    /// The place in its list in store `e` from which the pages of request slot `q` are its own
    /// alone: that of the open page. It is the end of the list for a request slot that nobody has
    /// or that is held for a copy out, and in a store whose pages have no cells.
    pub closed spec fn open_from(self, e: int, q: int) -> int {
        if self.stores.request_slot_holders()[q] is Some && 0 < self.sizes@[e] && !self.out(q) {
            self.stores.request_slot_holders()[q]->0.first_open_pages[e]
        } else {
            self.stores.store(e).list(q).len() as int
        }
    }

    /// The place in the list from which a batched request may write (`open_from`). For a request
    /// slot that a copy moved it is the end of the list: no batched request goes from there, and
    /// only the copies write into its own pages.
    pub closed spec fn own(self, e: int, q: int) -> int {
        if self.moved(q) {
            self.stores.store(e).list(q).len() as int
        } else {
            self.open_from(e, q)
        }
    }

    /// `own`.
    pub fn find_writable_from(&self, e: usize, q: usize) -> (n: usize)
        requires
            self.inv() && e < self.stores().count() && q
                < self.stores().request_slot_holders().len(),
        ensures
            n == self.own(e as int, q as int),
    {
        let size = self.cells[e];
        assert(size == self.sizes@[e as int]);
        assert(self.ran_right(self.ran@[q as int], q as int));
        if size == 0 || !self.ran[q].here || self.ran[q].moved {
            return self.stores.pages_of(e, q).len();
        }
        let left = self.stores.first_page_index(e, q);
        proof {
            assert(self.cells_right(e as int, q as int));
            let (open, good) = (
                self.stores.request_slot_holders()[q as int]->0.first_open_pages[e as int],
                self.good@[q as int] as int,
            );
            lemma_quotient_between(good, left + open, left + open + 1, size as int);
        }
        self.ran[q].good / size - left
    }

    /// How many request slots there are.
    pub fn request_slot_count(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.stores().request_slot_holders().len(),
    {
        self.ran.len()
    }

    /// **Whether a batched request may go**: somebody has request slot `q`, `last` is the number of
    /// its request's last step (`None`: it has none yet), nothing there waits for a verdict or for
    /// a copy, and in each store its pages have room for `more` steps. Where the request slots
    /// follow rounds, `round` is the number of the round that the batched request goes on from
    /// (`None`: it is the first one), and it has to be the last one of the request slot.
    pub fn check_can_launch(
        &self,
        q: usize,
        last: Option<u64>,
        round: Option<u64>,
        more: usize,
    ) -> (ok: bool)
        requires
            self.inv() && q < self.stores().request_slot_holders().len(),
        ensures
            ok ==> self.stores().request_slot_holders()[q as int] is Some
                && self.state_units().unjudged(q as int) == 0 && !self.moved(q as int)
                && self.chain(q as int).len() + more <= usize::MAX,
            ok ==> match last {
                Some(n) => self.chain(q as int).len() > 0 && self.chain(q as int).last().0 == n,
                None => self.chain(q as int).len() == 0,
            },
            ok ==> forall|e: int|
                0 <= e < self.stores().count() && 0 < self.sizes()[e] ==> self.chain(q as int).len()
                    + more <= (self.first(e, q as int) + (#[trigger] self.stores().store(e)).list(
                    q as int,
                ).len()) * self.sizes()[e],
            ok ==> self.goes_on_from_round(q as int, number_told(round)),
    {
        let r = self.ran[q];
        assert(self.ran_right(r, q as int));
        let there = match last {
            Some(n) => r.steps > 0 && r.last == n,
            None => r.steps == 0,
        };
        if !r.here || !there || r.waits > 0 || r.moved {
            return false;
        }
        proof {
            self.lemma_rounds_len();
        }
        if self.by_round && self.units.keeps_states() {
            let same = match (round, self.rounds[q]) {
                (Some(a), Some(b)) => a == b,
                (None, None) => true,
                _ => false,
            };
            if !same {
                return false;
            }
        }
        let Some(all) = r.steps.checked_add(more) else {
            return false;
        };
        let mut e: usize = 0;
        while e < self.cells.len()
            invariant
                self.inv() && q < self.stores().request_slot_holders().len() && e
                    <= self.cells@.len() == self.stores().count(),
                all == self.chain(q as int).len() + more,
                forall|d: int|
                    0 <= d < e && 0 < self.sizes()[d] ==> all <= (self.first(d, q as int) + (
                    #[trigger] self.stores().store(d)).list(q as int).len()) * self.sizes()[d],
            decreases self.cells@.len() - e,
        {
            let c = self.cells[e];
            assert(c == self.sizes()[e as int]);
            if c > 0 {
                let Some(n) = self.stores.pages_of(e, q).len().checked_add(
                    self.first_of(e, q) as usize,
                ) else {
                    return false;
                };
                // If the product overflows, the list has more cells than any count that is asked
                // for.
                if let Some(room) = n.checked_mul(c) {
                    if room < all {
                        return false;
                    }
                }
            }
            e += 1;
        }
        true
    }

    /// **Gives the empty request slot `q` to somebody** (`StateUnits::allocate`, then
    /// `Stores::assign_request_slot`), with no step yet.
    pub fn try_assign_request_slot(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv() && q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is None,
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).sizes() == old(
                self,
            ).sizes() && final(self).log() == old(self).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            final(self).stores().unchanged_except(old(self).stores(), q as int)
                && final(self).stores().marks() == old(self).stores().marks(),
            final(self).stores().last_invocations() == old(self).stores().last_invocations(),
            ok == (old(self).units() matches Some(u) ==> u.can_have(true) > 0),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).stores().store(e)
                    == old(self).stores().store(e),
            !ok ==> final(self).stores() == old(self).stores(),
            ok ==> (final(self).units() matches Some(u) ==> u.prior_step(q as int) is None)
                && final(self).state_units().unjudged(q as int) == 0,
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).moved(x) == if ok && x == q {
                    false
                } else {
                    old(self).moved(x)
                },
            ok ==> final(self).stores().request_slot_holders()[q as int] is Some
                && final(self).stores().request_slot_holders()[q as int]->0.holder_id == old(
                self,
            ).stores().next() && final(self).chain(q as int).len() == 0 && final(self).judged_to(
                q as int,
            ) == 0,
            ok ==> forall|e: int|
                0 <= e < old(self).stores().count() ==> (#[trigger] final(self).stores().store(
                    e,
                )).list(q as int).len() == 0
                    && final(self).stores().request_slot_holders()[q as int]->0.first_open_pages[e]
                    == 0,
            // The new holder finds no transfer there.
            ok ==> !final(self).copy_in_flight(q as int),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        let ghost was = *self;
        let ok = self.try_assign_request_slot_with(q, false);
        proof {
            // Its last sentence is found by a store, and its second half names none.
            assert forall|e: int| ok && 0 <= e < was.stores().count() implies (
            #[trigger] self.stores().store(e)).list(q as int).len() == 0
                && self.stores().request_slot_holders()[q as int]->0.first_open_pages[e] == 0 by {}
        }
        ok
    }

    /// **After a request slot was given, the host's numbers and the waiting states are right at
    /// every request slot**: request slot `q` has a holder and nothing yet, every other one is as
    /// it was.
    proof fn lemma_assigned_counts(self, was: RequestSlotPages, q: int)
        requires
            was.inv() && 0 <= q < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is None,
            self.chains == was.chains && self.good == was.good,
            self.ran@ == was.ran@.update(
                q,
                RequestProgress {
                    here: true,
                    steps: 0,
                    last: 0,
                    good: 0,
                    waits: 0,
                    run: 0,
                    before: 0,
                    moved: false,
                    bare: false,
                    out: false,
                    stepped: false,
                },
            ),
            self.stores.request_slot_holders().len() == was.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some,
            forall|x: int|
                0 <= x < was.stores.request_slot_holders().len() && x != q
                    ==> #[trigger] self.stores.request_slot_holders()[x]
                    == was.stores.request_slot_holders()[x],
            self.state_units().unjudged(q) == 0,
            forall|x: int|
                0 <= x < was.stores.request_slot_holders().len() && x != q
                    ==> #[trigger] self.state_units().unjudged(x) == was.state_units().unjudged(x),
        ensures
            forall|x: int| 0 <= x < self.ran@.len() ==> self.ran_right(#[trigger] self.ran@[x], x),
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() ==> covers(
                    #[trigger] self.state_units().unjudged(x) as int,
                    self.chains@[x].len() - self.good@[x],
                ),
    {
        assert(was.chains@[q].len() == 0 && was.good@[q] == 0) by {
            assert(was.good@[q] <= was.chains@[q].len());
        }
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) by {
            if x != q {
                assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                assert(was.ran_right(was.ran@[x], x));
            }
        }
        assert forall|x: int| 0 <= x < self.stores.request_slot_holders().len() implies covers(
            #[trigger] self.state_units().unjudged(x) as int,
            self.chains@[x].len() - self.good@[x],
        ) by {
            if x != q {
                assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                assert(covers(
                    was.state_units().unjudged(x) as int,
                    was.chains@[x].len() - was.good@[x],
                ));
            }
        }
    }

    /// **All is right after request slot `q` got a holder and a unit**: the pages' stores gave it
    /// a fresh holder number, the units gave it a unit, the host's numbers say it is here with no
    /// step, and nothing else moved.
    proof fn lemma_assigned(self, was: RequestSlotPages, q: int)
        requires
            was.inv() && 0 <= q < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is None,
            self == (RequestSlotPages {
                stores: self.stores,
                units: self.units,
                numbers: self.numbers,
                ran: self.ran,
                ..was
            }),
            self.stores.inv() && self.stores.unchanged_except(was.stores, q) && self.stores.marks()
                == was.stores.marks(),
            self.stores.request_slot_holders()[q] == Some(
                RequestSlotHolder {
                    holder_id: was.stores.next(),
                    first_open_pages: Seq::new(was.stores.count(), |e: int| 0int),
                },
            ) && self.stores.next() == was.stores.next() + 1,
            forall|e: int|
                0 <= e < was.stores.count() ==> (#[trigger] self.stores.store(e)).list(q).len() == 0
                    && self.stores.store(e).first(q) == 0,
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            self.state_units().inv() && units_stand(was.units(), self.units(), q) && same_states(
                was.units(),
                self.units(),
            ) && self.state_units().allocated(q),
            self.units() matches Some(u) ==> u.prior_step(q) is None && u.last(q) == u.ended()
                && u.launched() == was.units()->0.launched() && u.ended() == was.units()->0.ended(),
            self.units.unjudged(q) == 0,
            self.numbers.right(self.stores) && self.numbers.issuer() == was.numbers.issuer(),
            self.ran@ == was.ran@.update(
                q,
                RequestProgress {
                    here: true,
                    steps: 0,
                    last: 0,
                    good: 0,
                    waits: 0,
                    run: 0,
                    before: 0,
                    moved: false,
                    bare: false,
                    out: false,
                    stepped: false,
                },
            ),
        ensures
            self.inv() && self.same_sizes(was) && self.keeps_cache(was) && self.adds_no_state(was),
    {
        reveal(Stores::slots_unchanged_except);
        crate::request_cells::state_units::lemma_slot_moved(
            (was.stores, was.units()),
            (self.stores, self.units()),
            q,
        );
        assert(was.ran_right(was.ran@[q], q) && was.transfers_right(was.transfers@[q], q));
        self.lemma_same_sizes(was, q, q);
        reveal(Stores::slots_unchanged_except);
        self.lemma_unjudged_kept(was, q);
        assert(self.state_units().unjudged(q) == self.units.unjudged(q));
        self.lemma_assigned_counts(was, q);
        assert forall|e: int, x: int|
            0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
            e,
            x,
        ) by {
            assert(was.cells_right(e, x));
            if x == q && 0 < self.sizes@[e] {
                assert(self.chains@[x].len() == 0 && was.good@[x] <= was.chains@[x].len());
                lemma_no_cells(self.log@.held, e, self.sizes@[e] as int, self.chains@[x]);
                assert(self.stores.store(e).list(x) =~= Seq::empty());
                lemma_none_left(
                    self.log@.held,
                    e,
                    self.sizes@[e] as int,
                    Seq::empty(),
                    self.chains@[x],
                    0,
                );
                assert(self.first(e, x) == 0);
                // Its open page is the first one, which has no judged step yet.
                let (open, size) = (
                    self.stores.request_slot_holders()[x]->0.first_open_pages[e],
                    self.sizes@[e] as int,
                );
                assert(open == 0 && self.good@[x] == 0);
                vstd::arithmetic::mul::lemma_mul_basics(size);
                assert((self.first(e, x) + open) * size == 0 && (self.first(e, x) + open + 1) * size
                    == size);
            }
        }
        lemma_same_cached(was.stores, self.stores);
        lemma_claims_stay(was.units(), self.units());
        self.lemma_keeps_by_log(was);
        assert(was.rounds@[q] is None) by {
            reveal(RequestSlotPages::rounds_right);
        }
        self.lemma_rounds_stay(was, q);
        self.lemma_ties_stay(was, q);
        self.lemma_stamps_stay(was);
        self.lemma_only_copies_after_move(was, q);
        assert(self.tied(q)) by {
            self.stores.lemma_records();
            crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
        }
        self.lemma_ties_all(q);
    }

    /// The same. `again`: a request just left the request
    /// slot, so any free unit may be taken.
    pub fn try_assign_request_slot_with(&mut self, q: usize, again: bool) -> (ok: bool)
        requires
            old(self).inv() && q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is None,
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).sizes() == old(
                self,
            ).sizes() && final(self).log() == old(self).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            final(self).stores().unchanged_except(old(self).stores(), q as int)
                && final(self).stores().marks() == old(self).stores().marks(),
            final(self).stores().last_invocations() == old(self).stores().last_invocations(),
            ok == (old(self).units() matches Some(u) ==> if again {
                u.free_unit_count() > 0
            } else {
                u.can_have(true) > 0
            }),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).stores().store(e)
                    == old(self).stores().store(e),
            !ok ==> final(self).stores() == old(self).stores(),
            ok ==> (final(self).units() matches Some(u) ==> u.prior_step(q as int) is None)
                && final(self).state_units().unjudged(q as int) == 0,
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).moved(x) == if ok && x == q {
                    false
                } else {
                    old(self).moved(x)
                },
            ok ==> final(self).stores().request_slot_holders()[q as int] is Some
                && final(self).stores().request_slot_holders()[q as int]->0.holder_id == old(
                self,
            ).stores().next() && final(self).chain(q as int).len() == 0 && final(self).judged_to(
                q as int,
            ) == 0,
            ok ==> forall|e: int|
                0 <= e < old(self).stores().count() ==> (#[trigger] final(self).stores().store(
                    e,
                )).list(q as int).len() == 0
                    && final(self).stores().request_slot_holders()[q as int]->0.first_open_pages[e]
                    == 0,
            // The new holder finds no transfer there.
            ok ==> !final(self).copy_in_flight(q as int),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        let ghost was = *self;
        proof {
            assert(was.units() matches Some(u) ==> q < u.request_slots() && !u.is_allocated(
                q as int,
            )) by {
                was.lemma_units_ready();
            }
        }
        // The unit first: a request slot that gets none gets no holder either.
        let ok = self.units.allocate(q, again);
        if ok {
            self.stores.assign_request_slot(q);
            proof {
                reveal(Stores::slots_unchanged_except);
            }
            self.numbers.moved_all(q, Ghost(was.stores), Ghost(self.stores));
            self.ran.set(
                q,
                RequestProgress {
                    here: true,
                    steps: 0,
                    last: 0,
                    good: 0,
                    waits: 0,
                    run: 0,
                    before: 0,
                    moved: false,
                    bare: false,
                    out: false,
                    stepped: false,
                },
            );
            proof {
                assert(was.ran_right(was.ran@[q as int], q as int) && was.transfers_right(
                    was.transfers@[q as int],
                    q as int,
                ));
                self.lemma_assigned(was, q as int);
            }
        } else {
            proof {
                was.stores.lemma_itself_but(q as int);
                was.lemma_keeps_itself();
                was.lemma_sizes_itself(was);
                was.lemma_no_state_itself();
            }
        }
        ok
    }

    /// **What a copy in flight holds stays held when only the log moved**: `self` is `mid` with
    /// another log.
    proof fn lemma_copy_holds_by_log(self, mid: RequestSlotPages, was: RequestSlotPages, q: int)
        requires
            self == (RequestSlotPages { log: self.log, ..mid }),
            mid.copy_holds_kept(was, q, None),
        ensures
            self.copy_holds_kept(was, q, None),
    {
        if was.copies(q).len() > 0 {
            assert forall|x: int, alone: bool| #[trigger]
                was.has_unit(q, x, alone) implies self.has_unit(q, x, alone) by {
                assert(mid.has_unit(q, x, alone));
            }
            assert forall|d: int, p: u32, alone: bool|
                0 <= d < was.stores().count() && #[trigger] was.has_page(
                    d,
                    q,
                    p,
                    alone,
                ) implies self.has_page(d, q, p, alone) by {
                assert(mid.has_page(d, q, p, alone));
                let i = choose|i: int|
                    0 <= i < mid.stores().store(d).list(q).len() && #[trigger] mid.stores().store(
                        d,
                    ).list(q)[i] == p && (alone ==> mid.open_from(d, q) <= i);
                assert(self.stores() == mid.stores());
                assert(self.open_from(d, q) == mid.open_from(d, q));
                assert(self.stores().store(d).list(q)[i] == p);
            }
        }
    }

    /// **The host's numbers and the waiting states stay right** where neither the steps, the host's
    /// numbers, the units nor who holds a request slot moved.
    proof fn lemma_counts_stay(self, was: RequestSlotPages)
        requires
            was.inv(),
            self.chains == was.chains && self.good == was.good && self.ran == was.ran && self.units
                == was.units,
            self.stores.request_slot_holders().len() == was.stores.request_slot_holders().len(),
            forall|x: int|
                0 <= x < was.stores.request_slot_holders().len() ==> (
                #[trigger] self.stores.request_slot_holders()[x] is Some) == (
                was.stores.request_slot_holders()[x] is Some),
        ensures
            forall|x: int| 0 <= x < self.ran@.len() ==> self.ran_right(#[trigger] self.ran@[x], x),
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() ==> covers(
                    #[trigger] self.state_units().unjudged(x) as int,
                    self.chains@[x].len() - self.good@[x],
                ),
    {
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) by {
            assert(was.ran_right(was.ran@[x], x));
        }
        assert forall|x: int| 0 <= x < self.stores.request_slot_holders().len() implies covers(
            #[trigger] self.state_units().unjudged(x) as int,
            self.chains@[x].len() - self.good@[x],
        ) by {
            assert(covers(
                was.state_units().unjudged(x) as int,
                was.chains@[x].len() - was.good@[x],
            ));
        }
    }

    /// **One more page of store `e` for request slot `q`**, after its others (`Stores::grow`).
    /// Whatever lay in it no longer counts.
    pub fn grow(&mut self, e: usize, q: usize) -> (ok: bool)
        requires
            old(self).inv() && e < old(self).stores().count() && q < old(
                self,
            ).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some,
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).sizes() == old(
                self,
            ).sizes() && final(self).log().taken == old(self).log().taken && final(self).log().units
                == old(self).log().units,
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            final(self).stores().request_slot_holders() == old(self).stores().request_slot_holders()
                && final(self).stores().marks() == old(self).stores().marks() && final(self).units()
                == old(self).units(),
            final(self).stores().unchanged_except(
                old(self).stores(),
                if ok {
                    q as int
                } else {
                    -1
                },
            ) && final(self).stores().next() == old(self).stores().next(),
            final(self).stores().last_invocations() == old(self).stores().last_invocations(),
            ok == (old(self).stores().store(e as int).pool().free_page_count() > 0),
            final(self).stores().store(e as int).pool().free_page_count() == old(
                self,
            ).stores().store(e as int).pool().free_page_count() - if ok {
                1int
            } else {
                0
            },
            !ok ==> final(self).log() == old(self).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
            forall|x: int|
                0 <= x < old(self).stores().count() && x != e
                    ==> #[trigger] final(self).stores().store(x) == old(self).stores().store(x),
            old(self).stores().store(e as int).list(q as int).is_prefix_of(
                final(self).stores().store(e as int).list(q as int),
            ),
            // Its list begins where it began, and no step was added.
            forall|g: int, x: int|
                0 <= g < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).first(g, x)
                    == old(self).first(g, x),
            forall|g: int, x: int| #[trigger] final(self).filled(g, x) == old(self).filled(g, x),
            forall|x: int| #[trigger] final(self).bare(x) == old(self).bare(x),
            forall|x: int| #[trigger] final(self).out(x) == old(self).out(x),
            forall|x: int| #[trigger] final(self).copy_in_flight(x) == old(self).copy_in_flight(x),
            final(self).stores().store(e as int).list(q as int).len() == old(self).stores().store(
                e as int,
            ).list(q as int).len() + if ok {
                1int
            } else {
                0
            },
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        let ghost was = *self;
        let ok = self.stores.grow(e, q);
        proof {
            reveal(Stores::slots_unchanged_except);
        }
        if ok {
            self.numbers.record_growth(e, q, Ghost(was.stores), Ghost(self.stores));
            proof {
                was.lemma_grown_way(*self, e as int, q as int);
            }
        } else {
            proof {
                self.numbers.lemma_same_lists(was.stores, self.stores);
            }
        }
        proof {
            self.lemma_same_sizes(
                was,
                if ok {
                    q as int
                } else {
                    -1
                },
                -1,
            );
            reveal(Stores::slots_unchanged_except);
            if ok {
                let (list, more) = (
                    was.stores.store(e as int).list(q as int),
                    self.stores.store(e as int).list(q as int),
                );
                let u = more.last();
                assert(more =~= list.push(u));
                let ghost mid = *self;
                self.log@ = was.log@.emptied(of_page(e as int, u));
                assert(was.transfers@[q as int].copies@.len() == 0 || self.copy_holds_kept(
                    was,
                    q as int,
                    None,
                )) by {
                    if was.transfers@[q as int].copies@.len() > 0 {
                        self.lemma_copy_holds_by_log(mid, was, q as int);
                    }
                }
                was.log@.lemma_emptied(of_page(e as int, u));
                assert forall|d: int, x: int|
                    0 <= d < self.stores.count() && 0 <= x
                        < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                d, x) by {
                    was.lemma_grown(*self, e as int, q as int, u, d, x);
                }
                was.lemma_new_page(*self, e as int, q as int, u);
                lemma_claims_stay(was.units(), self.units());
                self.lemma_keeps_by_free(was, e as int, u);
            } else {
                lemma_claims_stay(was.units(), self.units());
                self.lemma_keeps_by_log(was);
                assert forall|d: int, x: int|
                    0 <= d < self.stores.count() && 0 <= x
                        < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                d, x) by {
                    assert(was.cells_right(d, x));
                }
            }
            self.lemma_counts_stay(was);
            self.lemma_ties_stay(was, -1);
            self.lemma_stamps_stay(was);
            self.lemma_only_copies_after_move(was, -1);
            self.lemma_same_sizes(
                was,
                if ok {
                    q as int
                } else {
                    -1
                },
                -1,
            );
            assert forall|g: int, x: int|
                0 <= g < was.stores().count() && 0 <= x
                    < was.stores().request_slot_holders().len() implies #[trigger] self.first(g, x)
                == was.first(g, x) by {
                assert(self.stores.store(g).first(x) == was.stores.store(g).first(x));
            }
        }
        ok
    }

    /// **Record `record` was launched from the state `was`, with the batched requests `rows`**:
    /// what a launch promises.
    #[verifier::opaque]
    pub open spec fn launched_from(
        self,
        was: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        record: u64,
    ) -> bool {
        let t = takes(was.all_with_pages(requests), was.sizes());
        // The log after the record: it lists these batched requests, and their new steps are in
        // their cells.
        &&& self.log().taken == padded(was.log().taken, record - 1, t.cells).push(t)
            && cells_filled_by_record(was.log().held, self.log().held, t)
        &&& self.request_slots_updated(was, requests, record) && self.follows_rounds()
            == was.follows_rounds()
    }

    /// What a launch promises beside the log's new entry.
    #[verifier::opaque]
    pub open spec fn request_slots_updated(
        self,
        was: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        record: u64,
    ) -> bool {
        &&& self.sizes() == was.sizes() && self.issuer()
            == was.issuer()
        // It tells no copy's end.
        &&& was.copy_holds().subset_of(self.copy_holds())
        &&& self.log().taken.len() == record
        // A launch is no verdict.
        &&& forall|x: int|
            0 <= x < was.stores().request_slot_holders().len() ==> #[trigger] self.judged_to(x)
                == was.judged_to(x)
        &&& forall|s: int|
            0 <= s < requests.len() && (#[trigger] requests[s]).request_slot >= 0 ==> self.chain(
                requests[s].request_slot,
            ) == was.chain(requests[s].request_slot) + requests[s].new
        &&& forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() && (forall|s: int|
                0 <= s < requests.len() ==> (#[trigger] requests[s]).request_slot != q)
                ==> #[trigger] self.chain(q) == was.chain(q)
        &&& self.stores().last_invocations() == (record as nat, was.stores().last_invocations().1)
        &&& self.stores().request_slot_holders() == was.stores().request_slot_holders()
            && self.stores().marks() == was.stores().marks() && self.stores().next()
            == was.stores().next()
        &&& self.stores().count() == was.stores().count()
        &&& forall|e: int|
            0 <= e < was.stores().count() ==> (#[trigger] self.stores().store(e)).pool().pages()
                == was.stores().store(e).pool().pages() && self.stores().store(
                e,
            ).pool().reserved_pages() == was.stores().store(e).pool().reserved_pages()
        &&& forall|e: int, x: int|
            0 <= e < was.stores().count() && 0 <= x < was.stores().request_slot_holders().len()
                ==> #[trigger] self.stores().store(e).list(x) == was.stores().store(e).list(
                x,
            )
        // No page of a batched request is given to anybody else before the record is over.
        &&& forall|e: int, p: int|
            0 <= e < was.stores().count() && #[trigger] was.used_by(requests, e).contains(p)
                ==> self.stores().store(e).pool().used(p) == record
        &&& forall|e: int, p: int|
            0 <= e < was.stores().count() && 0 <= p < was.stores().store(e).pool().pages()
                ==> #[trigger] self.stores().store(e).pool().owner(p) == was.stores().store(
                e,
            ).pool().owner(p)
        &&& self.kept_stay(
            was,
        )
        // A step makes no cached position of a proposing network.
        &&& self.stores().names_stay(was.stores())
    }

    /// **Launches record `record` with the batched requests `rows`** (`Stores::launch`): each one's
    /// new steps are in its request slot's pages, right after its older ones, and the record uses
    /// every page that one of them lists. `units`: the batched requests' slots, each with the
    /// number of its last step. `counts`: how many steps each runs.
    pub fn launch(
        &mut self,
        record: u64,
        units: &[(usize, u64)],
        counts: &[usize],
        words: &mut Vec<UnitWords>,
        Ghost(requests): Ghost<Seq<RequestSlotSteps>>,
    )
        requires
            old(self).inv() && record > old(self).stores().last_invocations().0,
            forall|s: int| 0 <= s < requests.len() ==> old(self).has_room(#[trigger] requests[s]),
            Self::distinct_request_slots(requests),
            old(self).units() is Some ==> units@.len() > 0,
            units@.len() == requests.len() && counts@.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> requests[i].request_slot == (#[trigger] units@[i]).0
                    && counts@[i] == requests[i].new.len() && counts@[i] > 0
                    && requests[i].new.last().0 == units@[i].1,
            forall|i: int|
                0 <= i < requests.len() ==> old(self).chain(
                    (#[trigger] requests[i]).request_slot,
                ).len() + requests[i].new.len() <= usize::MAX && numbered(requests[i].new),
        ensures
            final(self).inv() && final(self).launched_from(*old(self), requests, record),
            final(self).keeps_cache(*old(self)),
            final(self).units() is Some == old(self).units() is Some,
            // The log has the units that the words name.
            old(self).units() is Some ==> final(self).log().units == noted_on(
                old(self).log().units,
                record,
                units_of_requests(final(words)@),
            ),
            old(self).units() is Some ==> {
                &&& units_went(
                    old(self).units()->0,
                    final(self).units()->0,
                    units@,
                    units@.len() as int,
                    final(words)@,
                    record,
                )
                &&& states_came(old(self).units()->0, final(self).units()->0, units@, final(words)@)
            },
            // Each batched request that left a state is its request slot's last round, and the
            // others keep theirs.
            final(self).follows_rounds() == old(self).follows_rounds(),
            old(self).follows_rounds() && old(self).units() is Some ==> forall|s: int|
                0 <= s < requests.len() ==> final(self).last_round(
                    (#[trigger] requests[s]).request_slot,
                ) == Some(requests[s].new.last().0),
            forall|q: int|
                0 <= q < old(self).stores().request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] final(self).last_round(q) == old(self).last_round(q),
    {
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        let ghost uses = Seq::new(was.stores.count(), |e: int| was.used_by(requests, e));
        proof {
            was.lemma_batched_requests_hold_request_slots_and_pages(requests, uses, units@);
        }
        self.stores.launch(record, units, Ghost(uses));
        self.units.launch(record, units, words);
        proof {
            assert(record_in_stores(was.stores, self.stores, uses, record)) by {
                reveal(record_in_stores);
            }
            assert forall|s: int| 0 <= s < requests.len() implies was.has_room(
                #[trigger] requests[s],
            ) && was.chain(requests[s].request_slot).len() + requests[s].new.len() <= usize::MAX
                && numbered(requests[s].new) && requests[s].new.len() > 0 by {
                assert(units@[s].0 == requests[s].request_slot);
            }
            assert forall|k: int| 0 <= k < requests.len() implies requests[k].request_slot == (
            #[trigger] units@[k]).0 && counts@[k] == requests[k].new.len() && counts@[k] > 0
                && requests[k].new.last().0 == units@[k].1 by {}
        }
        self.note_progress(record, units, counts, Ghost(was), Ghost(requests));
        proof {
            was.lemma_rounds_len();
        }
        if self.by_round && self.units.keeps_states() {
            self.note_rounds(units);
        }
        proof {
            was.lemma_rounds_noted(*self, requests, units@);
            self.log@ = CellLog {
                units: noted_on(was.log@.units, record, units_of_requests(words@)),
                ..was.lemma_log_went(requests, record)
            };
            self.chains@ = was.chains_after(requests);
            assert(units_match_slots(self.stores, self.units())) by {
                reveal(units_went);
                state_units::lemma_records_counted(
                    (was.stores, was.units()),
                    (self.stores, self.units()),
                );
            }
            was.lemma_launch_ends(*self, requests, units@, words@, uses, record);
        }
    }

    /// **After a launch all is right**, by what the stores say of the record and what the host
    /// noted: `now` is `self` after it.
    proof fn lemma_launch_ends(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        units: Seq<(usize, u64)>,
        words: Seq<UnitWords>,
        uses: Seq<Set<int>>,
        record: u64,
    )
        requires
            now.units.inv() && units_match_slots(now.stores, now.units()),
            self.inv() && record > self.stores.last_invocations().0 && Self::distinct_request_slots(
                requests,
            ) && units.len() == requests.len(),
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]) && self.chain(
                    requests[s].request_slot,
                ).len() + requests[s].new.len() <= usize::MAX && numbered(requests[s].new)
                    && requests[s].new.len() > 0,
            forall|i: int|
                0 <= i < requests.len() ==> requests[i].request_slot == (#[trigger] units[i]).0
                    && requests[i].new.last().0 == units[i].1,
            uses == Seq::new(self.stores.count(), |e: int| self.used_by(requests, e)),
            record_in_stores(self.stores, now.stores, uses, record),
            now.units() is Some == self.units() is Some,
            self.units() is Some ==> units_went(
                self.units()->0,
                now.units()->0,
                units,
                units.len() as int,
                words,
                record,
            ),
            now == (RequestSlotPages {
                stores: now.stores,
                units: now.units,
                ran: now.ran,
                last_launched: record,
                log: now.log,
                chains: now.chains,
                last_steps: now.last_steps,
                rounds: now.rounds,
                ..self
            }) && now.ran@.len() == self.ran@.len() && now.rounds_went(self, requests),
            now.last_steps.noted(self.last_steps, self, requests, requests.len() as int),
            self.log_after_launch(now.log@, requests, record) && now.log@.units == noted_on(
                self.log@.units,
                record,
                units_of_requests(words),
            ) && now.chains@ == self.chains_after(requests),
            forall|k: int|
                0 <= k < requests.len() ==> now.ran@[(#[trigger] requests[k]).request_slot]
                    == self.ran_after(requests[k], 0),
            forall|q: int|
                0 <= q < self.ran@.len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.ran@[q] == self.ran@[q],
        ensures
            now.inv() && now.launched_from(self, requests, record) && now.keeps_cache(self),
    {
        let waits = Seq::new(requests.len(), |k: int| 0nat);
        assert(now.stores.inv() && now.stores.last_invocations().1
            == self.stores.last_invocations().1 && now.stores.request_slot_holders()
            == self.stores.request_slot_holders()) by {
            reveal(record_in_stores);
        }
        self.lemma_noted_words(now, units, words, record);
        assert forall|s: int| 0 <= s < requests.len() implies (#[trigger] requests[s]).request_slot
            == units[s].0 by {
            assert(units[s].0 == requests[s].request_slot);
        }
        self.lemma_none_waits_more(now, units, words, record);
        assert forall|k: int| 0 <= k < requests.len() implies now.state_units().unjudged(
            (#[trigger] requests[k]).request_slot,
        ) == waits[k] by {
            reveal(RequestSlotPages::has_room);
            assert(self.has_room(requests[k]));
        }
        self.lemma_all_go(now, requests, waits);
        self.lemma_movers_stay(now, requests);
        assert forall|x: int|
            0 <= x < self.stores.request_slot_holders().len() && (forall|k: int|
                0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot
                    != x) implies #[trigger] unit_same(self.units(), now.units(), x) by {
            self.stores.lemma_records();
            self.lemma_units_ready();
            reveal(units_went);
            assert forall|i: int| 0 <= i < units.len() implies (#[trigger] units[i]).0 != x by {
                assert(requests[i].request_slot == units[i].0);
            }
            if let (Some(a), Some(b)) = (self.units(), now.units()) {
                assert(b.slot_unchanged(a, x));
            }
        }
        self.lemma_units_kept_for_copies(now, requests);
        self.lemma_requests_noted(now, requests, record);
        self.lemma_rounds_went(now, requests, waits);
        self.lemma_went(now, requests, uses, record, waits);
        self.lemma_ties_went(now, requests, units, words, record);
        self.lemma_owners_stand(now, uses, record);
        assert(same_states(self.units(), now.units())) by {
            reveal(units_went);
        }
        lemma_claims_stay(self.units(), now.units());
        now.lemma_keeps_by_kept(self);
    }

    /// What the prefix cache holds is as it was: the record gave no page to anybody.
    proof fn lemma_owners_stand(self, now: RequestSlotPages, uses: Seq<Set<int>>, record: u64)
        requires
            record_in_stores(self.stores, now.stores, uses, record),
        ensures
            stays_cached(self.stores, now.stores),
    {
        reveal(record_in_stores);
        lemma_owners_cached(self.stores, now.stores);
    }

    /// The host's numbers after a launch: how far each batched request's request slot is, and which
    /// batched requests ran. `was`: the request slots before the launch, whose stores alone have
    /// the record so far.
    fn note_progress(
        &mut self,
        record: u64,
        units: &[(usize, u64)],
        counts: &[usize],
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(requests): Ghost<Seq<RequestSlotSteps>>,
    )
        requires
            was.inv() && Self::distinct_request_slots(requests) && *old(self) == (RequestSlotPages {
                stores: old(self).stores,
                units: old(self).units,
                ..was
            }),
            units@.len() == requests.len() && counts@.len() == requests.len(),
            forall|s: int|
                0 <= s < requests.len() ==> was.has_room(#[trigger] requests[s]) && was.chain(
                    requests[s].request_slot,
                ).len() + requests[s].new.len() <= usize::MAX && numbered(requests[s].new),
            forall|k: int|
                0 <= k < requests.len() ==> requests[k].request_slot == (#[trigger] units@[k]).0
                    && counts@[k] == requests[k].new.len() && counts@[k] > 0
                    && requests[k].new.last().0 == units@[k].1,
        ensures
            *final(self) == (RequestSlotPages {
                stores: old(self).stores,
                units: old(self).units,
                ran: final(self).ran,
                last_launched: record,
                last_steps: final(self).last_steps,
                ..was
            }) && final(self).ran@.len() == was.ran@.len(),
            final(self).last_steps.noted(was.last_steps, was, requests, requests.len() as int),
            forall|k: int|
                0 <= k < requests.len() ==> final(self).ran@[(#[trigger] requests[k]).request_slot]
                    == was.ran_after(requests[k], 0),
            forall|q: int|
                0 <= q < was.ran@.len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] final(self).ran@[q] == was.ran@[q],
    {
        let ghost stores = self.stores;
        let ghost kept_units = self.units;
        self.last_launched = record;
        self.last_steps.begin(!units.is_empty(), Ghost(was), Ghost(requests));
        let mut i: usize = 0;
        while i < units.len()
            invariant
                i <= units@.len() == requests.len() && counts@.len() == requests.len() && was.inv()
                    && Self::distinct_request_slots(requests),
                *self == (RequestSlotPages {
                    stores,
                    units: kept_units,
                    ran: self.ran,
                    last_launched: record,
                    last_steps: self.last_steps,
                    ..was
                }) && self.ran@.len() == was.ran@.len(),
                self.last_steps.noted(was.last_steps, was, requests, i as int),
                forall|s: int|
                    0 <= s < requests.len() ==> was.has_room(#[trigger] requests[s]) && was.chain(
                        requests[s].request_slot,
                    ).len() + requests[s].new.len() <= usize::MAX && numbered(requests[s].new),
                forall|k: int|
                    0 <= k < requests.len() ==> requests[k].request_slot == (#[trigger] units@[k]).0
                        && counts@[k] == requests[k].new.len() && counts@[k] > 0
                        && requests[k].new.last().0 == units@[k].1,
                forall|k: int|
                    0 <= k < i ==> self.ran@[(#[trigger] requests[k]).request_slot]
                        == was.ran_after(requests[k], 0),
                forall|q: int|
                    0 <= q < was.ran@.len() && (forall|k: int|
                        0 <= k < i ==> (#[trigger] requests[k]).request_slot != q)
                        ==> #[trigger] self.ran@[q] == was.ran@[q],
            decreases units@.len() - i,
        {
            proof {
                reveal(numbered);
                reveal(RequestSlotPages::has_room);
                reveal(RequestSlotPages::distinct_request_slots);
                reveal(RequestSlotPages::used_by);
            }
            let (q, last) = units[i];
            proof {
                assert(was.has_room(requests[i as int]));
                assert forall|k: int| 0 <= k < i implies (#[trigger] requests[k]).request_slot
                    != q by {
                    assert(requests[k].request_slot != requests[i as int].request_slot);
                }
                assert(self.ran@[q as int] == was.ran@[q as int]);
                assert(was.ran_right(was.ran@[q as int], q as int));
            }
            let r = self.ran[q];
            let steps = r.steps + counts[i];
            self.last_steps.note(
                r.steps,
                steps,
                Ghost(was.last_steps),
                Ghost(was),
                Ghost(requests),
                Ghost(i as int),
            );
            self.ran.set(
                q,
                RequestProgress {
                    here: true,
                    steps,
                    last,
                    good: r.good,
                    waits: 0,
                    run: counts[i],
                    before: r.last,
                    moved: false,
                    bare: false,
                    out: false,
                    stepped: true,
                },
            );
            i += 1;
        }
    }

    /// The host's numbers for the request slot of batched request `r` after it was launched, when
    /// `waits` of its states wait for a verdict.
    spec fn ran_after(self, r: RequestSlotSteps, waits: nat) -> RequestProgress {
        RequestProgress {
            here: true,
            steps: (self.chain(r.request_slot).len() + r.new.len()) as usize,
            last: r.new.last().0 as u64,
            good: self.judged_to(r.request_slot) as usize,
            waits: waits as usize,
            run: r.new.len() as usize,
            before: self.ran@[r.request_slot].last,
            moved: false,
            bare: false,
            out: false,
            stepped: true,
        }
    }

    /// `x` is `ran_after`, except that it may record none of the last steps as numbered one after
    /// another.
    spec fn ran_goes(self, x: RequestProgress, r: RequestSlotSteps, waits: nat) -> bool {
        x == (RequestProgress { run: x.run, before: x.before, ..self.ran_after(r, waits) })
            && numbered_last(r.new, x.run as int) && (x.run == 0 || x.run == r.new.len() && x.before
            == self.ran@[r.request_slot].last)
    }

    /// The steps of each request slot after the batched requests were launched.
    spec fn chains_after(self, requests: Seq<RequestSlotSteps>) -> IMap<int, Seq<StepId>> {
        IMap::total(|q: int| self.chain_after(requests, q, requests.len() as int))
    }

    /// The steps of request slot `q` after the first `n` batched requests: its own, then the new
    /// ones of its batched request, if it has one among them.
    spec fn chain_after(self, requests: Seq<RequestSlotSteps>, q: int, n: int) -> Seq<StepId>
        decreases n,
    {
        if n <= 0 {
            self.chains@[q]
        } else if requests[n - 1].request_slot == q {
            self.chains@[q] + requests[n - 1].new
        } else {
            self.chain_after(requests, q, n - 1)
        }
    }

    /// `now` is the log after record `record` with the batched requests `rows`.
    spec fn log_after_launch(
        self,
        now: CellLog,
        requests: Seq<RequestSlotSteps>,
        record: u64,
    ) -> bool {
        let t = takes(self.all_with_pages(requests), self.sizes@);
        now.inv() && now.taken == padded(self.log@.taken, record - 1, t.cells).push(t)
            && now.taken.len() == record && cells_filled_by_record(self.log@.held, now.held, t)
    }

    /// A request slot that copies moved still counts as moved.
    #[verifier::opaque]
    spec fn movers_stay(self, now: RequestSlotPages) -> bool {
        forall|x: int|
            0 <= x < self.ran@.len() && self.ran@[x].moved ==> (#[trigger] now.ran@[x]).moved
    }
}

} // verus!
