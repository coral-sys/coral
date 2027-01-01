//! **Brings a page or a state back from the host's memory**
//! (`ExecutionState::submit_next_restore`): one record of the plan that brings one, for the request
//! with a request slot that has waited longest. It runs no step and owes no token. Unlike any other
//! record that copies, it changes what the engine has: the pools take the page for the request's
//! slot, with the steps that it holds (`copy_was_restored`), and the library's own stores see the
//! state.
//!
//! **Everything that can refuse is asked first.** After `EngineHandle::choose_restore_copy` only
//! the submission path can still refuse, and then the session has stopped.
//!
//! What the record says of itself is what came (`says_what_came`), and each value that it finds in
//! the host's memory was left by the record that filled the place
//! (`restored_values_were_offloaded`). The place knows that record (`FilledBy`), the clause
//! `filled_right` says which steps the record had there, and a step has one chain
//! (`lemma_one_chain`).
use super::checked_execution::host_offload::ExecutionTransferCounts;
use super::record_kinds::Noted;
use super::runs::stopped_by;
#[cfg(verus_keep_ghost)]
use super::clauses::*;
use super::steps::propose::{CopyOf, Passing};
#[cfg(verus_keep_ghost)]
use super::steps::{
    propose::{restore_submitted_right, library_stores_after_pass, engine_after_pass, passed_out},
    quiet::engine_same,
    run::SessionTransition,
};
use super::*;
use coral_runtime_execution::session::control::prefix_cache::transfers::{
    RestoreContents, FilledBy, NextRestore,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::prefix_cache::transfers::{
    copy_matches_next_restore, copy_was_restored,
    took::{
        had_in, lemma_move_of_page, lemma_move_of_state, restore_fills_page,
        restore_fills_only_item,
    },
};
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
use coral_runtime_execution::session::control::EngineHandle;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
use coral_runtime_execution::session::path::host_cache_slot_table::HostCacheSlot;
use coral_runtime_execution::session::path::open::offload_plans::{RestorePlan, OffloadedPage};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::{
    copies_say::{
        restore_plan_for, lemma_back_leaves_at, lemma_back_numbers, lemma_pair_slot,
        lemma_restore_plan,
    },
    offload_plans::{restores_one, reads_all, offload_plans_right, OffloadPlans},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    host_cache_slot_table::restored_from_named_slots,
    submit::copy::{copy_gives, lemma_copy_listed},
};
#[cfg(verus_keep_ghost)]
use super::own_state_restored::{
    held_but, lemma_left_back, lemma_own_came, lemma_state_restored, lemma_units_now, store_no,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    groups::lemma_state, open::copies::leaves_only_state_store,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    state_records::says_state,
    store_driver::{
        restored_state_at, restores_one_state, RestoredStateAt, held_back, records_longer, unit_of,
    },
    unit_restore::{unit_key, unit_named},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    states::state_cells, states_seen::units_since, RequestSlotPages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::no_steps_added;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::restore_params::restore_params_are;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
use coral_runtime_table_checks::{batch::Batch, frame_names::kind::InvocationKind};
use coral_plan_dataflow::page_copies::CopyAt;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

mod submitted;
#[cfg(verus_keep_ghost)]
use submitted::{
    all_stores_hold_restored, restore_record_as_prepared, restore_record_matches_moves,
    lemma_restore_submitted_right, lemma_restore_numbers, lemma_restore_matches_plan,
    lemma_plan_asked, stores_hold_restored,
};
#[cfg(verus_keep_ghost)]
use super::{
    copies_written::CopySaid,
    proved::pages_came::{restored_steps, lemma_came_chain, lemma_had_some},
};

verus! {

/// The integers of a record that brings one page or one state back: its place on the GPU, and the
/// position of its first token. All others are those of `rest`, which is the same for every record
/// of the plan; the request's batch index is 0 there.
#[verifier::opaque]
pub(super) open spec fn back_ints(
    at: CopyAt,
    rest: Seq<i64>,
    device_place: int,
    first: int,
    ints: Seq<i64>,
) -> bool {
    &&& ints.len() == rest.len() && ints[at.device_unit as int] == device_place
        && ints[at.first as int] == first
    &&& forall|p: int|
        0 <= p < rest.len() && p != at.device_unit && p != at.first ==> #[trigger] ints[p]
            == rest[p]
}

/// Writes these integers. The caller checked that `first` fits in an integer, before anything
/// moves.
fn write_back(at: CopyAt, rest: &[i64], device_place: u32, first: i64) -> (ints: Vec<i64>)
    requires
        at.device_unit < rest@.len() && at.first < rest@.len() && at.device_unit != at.first,
    ensures
        back_ints(at, rest@, device_place as int, first as int, ints@),
{
    let mut ints: Vec<i64> = slice_to_vec(rest);
    assert(ints@ =~= rest@);
    // So both parameters are in the list.
    assert(ints.len() == ints@.len());
    ints.set(at.device_unit as usize, device_place as i64);
    ints.set(at.first as usize, first);
    proof {
        reveal(back_ints);
    }
    ints
}

/// **The slots `l` are those that `by` filled.** Page `by.at` of a record of plan `by.plan` was in
/// certain buffers (`OffloadedPage`, `page_by`), and each buffer of the plan that restores finds
/// what one of these held. For each such pair the list has the slot of the buffer that restores,
/// with the record and the buffer that filled it. So `lemma_restored_from_named_slot` gives for
/// each offloaded value of the record one slot, filled from the buffer that `page_by` names and by
/// nobody since.
///
/// The path checks that the slot has the right number for its place and its part of the page when
/// the record goes out: it keeps for each slot the record and the buffer that filled it last, and
/// refuses any other.
#[verifier::opaque]
pub(super) open spec fn slots_filled_by(
    b: RestorePlan,
    by: FilledBy,
    l: Seq<HostCacheSlot>,
) -> bool {
    exists|i: int|
        0 <= i < b.offloaded_pages@.len() && (#[trigger] b.offloaded_pages@[i]).plan == by.plan
            && b.offloaded_pages@[i].page == by.page_index && slots_cover_pairs(
            b.offloaded_pages@[i],
            by,
            l,
        )
}

/// The list has the slot of each pair of `v`.
pub(super) open spec fn slots_cover_pairs(
    v: OffloadedPage,
    by: FilledBy,
    l: Seq<HostCacheSlot>,
) -> bool {
    forall|j: int| 0 <= j < v.pairs@.len() ==> slot_at(l, by.record, #[trigger] v.pairs@[j])
}

/// The list has a slot for the first buffer of the pair, which `record` filled from the second.
// verus-lint: allow(no-new-open-spec): two fields of one entry
pub(super) open spec fn slot_at(l: Seq<HostCacheSlot>, record: u64, pair: (u64, u64)) -> bool {
    exists|n: int|
        0 <= n < l.len() && (#[trigger] l[n]).buffer == pair.0 && l[n].last_fill == Some(
            (record, pair.1),
        )
}

/// The slots that the path gives for the copies of `v`, in order, are those of its pairs.
proof fn lemma_slots_back(v: OffloadedPage, by: FilledBy, l: Seq<HostCacheSlot>)
    requires
        reads_all(v.pairs@, v.reads@) && l.len() == v.reads@.len(),
        forall|n: int|
            0 <= n < l.len() ==> (#[trigger] l[n]).buffer == v.reads@[n].buffer && l[n].last_fill
                == Some((by.record, v.reads@[n].offload_buffer)),
    ensures
        slots_cover_pairs(v, by, l),
{
    assert forall|j: int| 0 <= j < v.pairs@.len() implies slot_at(
        l,
        by.record,
        #[trigger] v.pairs@[j],
    ) by {
        let n = lemma_pair_slot(v.pairs@, v.reads@, j);
        assert(l[n].buffer == v.pairs@[j].0);
    }
}

/// The store of the page that `n` names. `None`: `n` is a state.
// verus-lint: allow(no-new-open-spec): one number by two cases
pub(super) open spec fn restored_page_store(n: NextRestore) -> Option<int> {
    if n.recurrent_state {
        None
    } else {
        Some(n.kind as int)
    }
}

/// If a page comes, a page of its store has as many cached positions as the plan brings.
#[verifier::opaque]
pub(super) open spec fn page_sized(x: RequestSlotPages, n: NextRestore, positions: i64) -> bool {
    !n.recurrent_state ==> n.kind < x.sizes().len() && x.sizes()[n.kind as int] == positions
}

/// What the next record brings. All of it is asked before anything moves.
struct Asked {
    /// What comes, and the record that filled its place.
    next: NextRestore,
    filled_by: FilledBy,
    /// The plan and what a record of it writes.
    plan: usize,
    copy_params: CopyAt,
    rest: Vec<i64>,
    page_positions: i64,
    /// The slots that it reads.
    host_cache_slots: Vec<HostCacheSlot>,
    /// Which of the library's own stores takes the state. `None`: a page comes.
    own: Option<usize>,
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
    /// **What comes back next**, if a request waits and a record may go out. `None`: nothing at
    /// this moment, or never in this session.
    #[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
    fn next_restore(&self) -> (a: Option<Asked>)
        requires
            self.holds() && self.fault is None,
        ensures
            a matches Some(a) ==> self.path.view().next < u64::MAX - 1
                && self.restore_matches_host_cache(a) && page_sized(
                self.handle.pages(),
                a.next,
                a.page_positions,
            ) && a.plan < self.path.view().opened.0.spec_plans().len()
                && self.path.view().opened.0.spec_plans()[a.plan as int].spec_plan_invocation_kind() is Copies
                && self.own_can(a.own),
    {
        proof {
            assert(self.path.inv()) by {
                self.lemma_path_inv();
            }
        }
        if self.path.copy_submissions_in_flight() >= self.path.copies_most()
            || self.path.next_record() >= u64::MAX - 1 || self.handle.schema().values.len() != 0 {
            return None;
        }
        let f = self.policy.host_cache.as_ref()?;
        let next = f.next_back()?;
        let (b, own) = self.plan_for_restore(&next)?;
        // The store can take a state, and has every unit of the request slots: after the request
        // slots' own call nothing refuses.
        if let Some(g) = own {
            if !self.check_library_store_can_restore(g) {
                return None;
            }
        }
        // A page of the plan has as many cached positions as a page of the request slots' store of
        // that number.

        if !next.recurrent_state && !self.page_size_matches(next.kind, b.positions) {
            return None;
        }
        let by = f.filled_by(next.kind, next.host_place)?;
        // The place still holds what its mark says.
        if by.step != next.step {
            return None;
        }
        let host_cache_slots = self.host_slots_of_batch(b, next, by)?;
        proof {
            self.path.lemma_view_opened();
        }
        // The path submits a copy only by a plan of that kind.
        if !matches!(self.path.startup_ref().plans().plan(b.plan).plan_invocation_kind(), InvocationKind::Copies) {
            return None;
        }
        let rest = slice_to_vec(b.rest.as_slice());
        proof {
            assert(rest@ =~= b.rest@);
            reveal(ExecutionState::restore_matches_host_cache);
            reveal(page_sized);
        }
        Some(
            Asked {
                next,
                filled_by: by,
                plan: b.plan,
                copy_params: b.position_params,
                rest,
                page_positions: b.positions,
                host_cache_slots,
                own,
            },
        )
    }

    /// **The plan that brings `next` back**, a state or a page of its store, and the library's own
    /// store that takes the state. `None`: this session has no such plan.
    fn plan_for_restore(&self, next: &NextRestore) -> (r: Option<(&RestorePlan, Option<usize>)>)
        requires
            self.holds(),
        ensures
            r matches Some((b, own)) ==> self.is_restore_plan_for(
                restored_page_store(*next),
                *b,
                own,
            ) && b.plan < self.path.view().opened.0.spec_plans().len() && forall|i: int|
                0 <= i < b.offloaded_pages@.len() ==> reads_all(
                    (#[trigger] b.offloaded_pages@[i]).pairs@,
                    b.offloaded_pages@[i].reads@,
                ),
    {
        let t = self.copying.offload_plans()?;
        let (b, own): (&RestorePlan, Option<usize>) = if next.recurrent_state {
            match &t.recurrent_states {
                Some(x) => (&x.1, Some(self.copying.of_plan(x.0)?.store_or_table)),
                None => return None,
            }
        } else if next.kind < t.pages.len() {
            (&t.pages[next.kind].restore, None)
        } else {
            return None;
        };
        proof {
            assert(self.path.view().opened.0.spec_plans().len()
                == self.copying.over().raw.plans@.len()) by {
                self.lemma_plans_right();
                self.lemma_copying_right();
                reveal(plans_right);
            }
            reveal(ExecutionState::is_restore_plan_for);
            self.lemma_back_reads(restored_page_store(*next), *b, own);
        }
        Some((b, own))
    }

    /// `b` is that plan, one of the session's plans for transfers: for a page of store `of`, or for
    /// a state if `of` is `None`. `own` is the store that takes the state.
    #[verifier::opaque]
    closed spec fn is_restore_plan_for(
        &self,
        of: Option<int>,
        b: RestorePlan,
        own: Option<usize>,
    ) -> bool {
        exists|t: OffloadPlans|
            #![trigger offload_plans_right(self.copying.over(), self.copying.plans(), t)]
            offload_plans_right(self.copying.over(), self.copying.plans(), t) && restore_plan_for(
                t,
                of,
            ) == Some(b) && own == (if of is None {
                Some(self.copying.plans()[(t.recurrent_states->0).0 as int]->0.store_or_table)
            } else {
                None
            })
    }

    /// The plan brings one page or state, by the plans' own check, and each pair of its buffers has
    /// its slot. The store that takes the state is the one that the plan names, and no other.
    proof fn lemma_back_reads(&self, of: Option<int>, b: RestorePlan, own: Option<usize>)
        requires
            self.is_restore_plan_for(of, b, own),
        ensures
            restores_one(self.copying.over(), self.copying.plans(), b, of) && 0 <= b.plan
                < self.copying.over().raw.plans@.len(),
            forall|i: int|
                0 <= i < b.offloaded_pages@.len() ==> reads_all(
                    (#[trigger] b.offloaded_pages@[i]).pairs@,
                    b.offloaded_pages@[i].reads@,
                ),
            own is Some == (of is None) && leaves_only_state_store(
                self.copying.over(),
                b.plan as int,
                store_no(own),
            ),
    {
        reveal(ExecutionState::is_restore_plan_for);
        let (x, p) = (self.copying.over(), self.copying.plans());
        let t = choose|t: OffloadPlans|
            #![trigger offload_plans_right(x, p, t)]
            offload_plans_right(x, p, t) && restore_plan_for(t, of) == Some(b) && own == (
            if of is None {
                Some(p[(t.recurrent_states->0).0 as int]->0.store_or_table)
            } else {
                None
            });
        lemma_restore_plan(x, p, t, b, of);
        assert(store_no(own) == (if of is None {
            Some(p[(t.recurrent_states->0).0 as int]->0.store_or_table as int)
        } else {
            None::<int>
        }));
    }

    /// Handles the case that nothing could be asked for. Unless that is only for the moment
    /// (`next_restore`), the place does not hold what the first request waits for, or no plan
    /// brings it. The request then waits no longer, and computes its tokens again.
    fn discard_lost_restore(&mut self)
        requires
            old(self).holds() && old(self).fault is None,
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).same_clients(
                &*old(self),
            ),
            final(self).handle.steps() == old(self).handle.steps() && final(self).fault is None,
    {
        let ghost old = *self;
        proof {
            super::grown::lemma_grew_same(*self);
            self.lemma_engine_inv();
            assert(self.path.inv()) by {
                self.lemma_path_inv();
            }
        }
        if self.path.copy_submissions_in_flight() >= self.path.copies_most()
            || self.path.next_record() >= u64::MAX - 1 {
            return;
        }
        proof {
            old.lemma_marks_begin();
        }
        if let Some(f) = &mut self.policy.host_cache {
            self.handle.drop_lost_restore(f);
        }
        proof {
            self.lemma_marks_end(old);
            self.lemma_clients_kept(&old);
            self.lemma_only_engine(&old);
        }
    }

    /// Whether a page of the request slots' store `kind` has `positions` cached positions.
    fn page_size_matches(&self, kind: usize, positions: i64) -> (b: bool)
        requires
            self.holds(),
        ensures
            b ==> kind < self.handle.pages().sizes().len()
                && self.handle.pages().sizes()[kind as int] == positions,
    {
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_pages();
        }
        match self.table_of(kind) {
            Some(e) => self.handle.chain_stores_ref()[e].size as i64 == positions,
            None => false,
        }
    }

    /// What is asked agrees with the host cache and the plans for transfers, in a session whose
    /// requests bring no values. A session whose requests do has no host cache
    /// (`values::check_values`).
    #[verifier::opaque]
    closed spec fn restore_matches_host_cache(&self, a: Asked) -> bool {
        &&& self.policy.host_cache matches Some(f) && f.first_waiting_restore() == Some(a.next)
            && f.filled(a.next.kind as int, a.next.host_place as int) == Some(a.filled_by)
            && self.handle.steps().schema().values@.len() == 0
        &&& exists|b: RestorePlan| #[trigger]
            self.is_restore_plan_for(restored_page_store(a.next), b, a.own) && a.plan == b.plan
                && a.copy_params == b.position_params && a.rest@ == b.rest@ && a.page_positions
                == b.positions && slots_filled_by(b, a.filled_by, a.host_cache_slots@)
                && a.filled_by.step == a.next.step
    }

    /// Store `to` of the library's own can take a state that comes back, and has all the units of
    /// the request slots. Nothing is asked if a page comes.
    spec fn own_can(&self, to: Option<usize>) -> bool {
        to matches Some(g) ==> self.own.accepts_restore_into(g) && g
            < self.own.drivers().units().len() && (self.handle.pages().units() matches Some(u)
            ==> u.units() <= self.own.drivers().units()[g as int])
    }

    /// Decides `own_can`. Changes nothing.
    fn check_library_store_can_restore(&self, g: usize) -> (ok: bool)
        requires
            self.holds(),
        ensures
            ok ==> self.own_can(Some(g)),
    {
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_pages();
            self.handle.pages().lemma_parts();
            self.handle.pages().lemma_units_ready();
            self.lemma_own_right();
        }
        self.own.can_restore(g, self.handle.pages_ref().units_now().all_units())
    }

    /// **Reserves a place for what was asked, in the request slot that waits for it.** The pools
    /// and the host cache note it as record `k`, which is the next one, and so does the session's
    /// half of the states. Returns the place, and the steps that the request slot then has. `None`:
    /// what was to come is no longer there, and at most a request slot was left.
    fn reserve_restore_destination(&mut self, ask: &Asked, k: u64) -> (m: Option<
        (u32, usize, Ghost<RestoreContents>),
    >)
        requires
            old(self).holds() && old(self).fault is None && old(self).restore_matches_host_cache(
                *ask,
            ),
            k == old(self).path.view().next && k < u64::MAX - 1,
            page_sized(old(self).handle.pages(), ask.next, ask.page_positions),
        ensures
            m is None ==> final(self).holds() && final(self).grew(&*old(self))
                && final(self).same_clients(&*old(self)) && final(self).handle.steps() == old(
                self,
            ).handle.steps(),
            m matches Some((device_place, steps, came)) ==> {
                &&& *final(self) == (ExecutionState {
                    handle: final(self).handle,
                    policy: final(self).policy,
                    recurrent_states: final(self).recurrent_states,
                    ..*old(self)
                })
                &&& restored_as_asked(*old(self), *final(self), *ask, came@) && device_place
                    == came@.moves[0].device_place && steps == came@.steps <= i64::MAX
                &&& 0 < ask.page_positions <= steps && ask.copy_params.device_unit < ask.rest@.len()
                    && ask.copy_params.first < ask.rest@.len() && ask.copy_params.device_unit
                    != ask.copy_params.first
            },
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
            old.lemma_records_below(k);
            self.lemma_own_followed();
            self.lemma_at_hand();
            assert(self.policy.host_cache matches Some(f) && f.first_waiting_restore() == Some(
                ask.next,
            )) by {
                reveal(ExecutionState::restore_matches_host_cache);
            }
        }
        self.handle.states_agree(&self.recurrent_states);
        // The pools hold its places under the record's own number, counted from 1 as they do.
        let mut went = None;
        if let (Some(a), Some(f)) = (&self.policy.cache, &mut self.policy.host_cache) {
            went = self.handle.choose_restore_copy(a, f, k + 1, k + 1, &mut self.recurrent_states);
        }
        let Some((moves, steps, Ghost(came))) = went else {
            proof {
                self.lemma_marks_end(old);
                self.lemma_clients_kept(&old);
                self.lemma_only_engine(&old);
            }
            return None;
        };
        proof {
            self.lemma_one_move(old, *ask, came, k);
            self.policy.lemma_cache(self.handle.name());
            lemma_came_chain(old.handle, self.handle, came, (k + 1) as u64);
        }
        Some((moves[0].device_place, steps, Ghost(came)))
    }

    /// **Brings back the next page or state that a request lacks**, by one record, and does not
    /// wait for its end. `None`: nobody waits, or no record may go out at this moment, or what was
    /// to come is no longer there. In the last case the request is told.
    ///
    /// # Errors
    /// The path refused the record, or a call of it failed: the session has stopped.
    pub(super) fn submit_next_restore(&mut self) -> (r: Result<
        Option<ExecutionTransferCounts>,
        CallErr,
    >)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).same_clients(
                &*old(self),
            ),
            final(self).handle.steps() == old(self).handle.steps(),
            r matches Ok(Some(_)) ==> final(self).fault is None && final(self).next_record() == old(
                self,
            ).next_record() + 1 && final(self).in_flight() == old(self).in_flight() + 1,
    {
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        proof {
            super::grown::lemma_grew_same(*self);
            self.lemma_engine_inv();
        }
        self.check_runs()?;
        let Some(ask) = self.next_restore() else {
            self.discard_lost_restore();
            return Ok(None);
        };
        let Some(ran) = self.steps_ran_now() else {
            return Ok(None);
        };
        let k = self.path.next_record();
        proof {
            self.lemma_at_hand();
        }
        let Some((device_place, steps, Ghost(came))) = self.reserve_restore_destination(
            &ask,
            k,
        ) else {
            return Ok(None);
        };
        let (ints, Ghost(c)) = make_restore_record::<P, L, R, F, B, K, W>(
            &ask,
            device_place,
            steps,
            Ghost((old, *self, came)),
        );
        let ghost b = lemma_plan_asked(old, ask);
        proof {
            lemma_restore_matches_plan(old, self.handle, ask, b, c, came, (k + 1) as u64);
        }
        let sent = self.path.send_copy(
            ask.plan,
            ask.host_cache_slots.as_slice(),
            ints.as_slice(),
            Ghost(c.steps()),
        );
        proof {
            lemma_store_asked(old, ask);
        }
        self.own_stores_take_restore(
            ask.own,
            device_place,
            ask.filled_by.step,
            k,
            Ghost(came),
            Ghost(
                RestoreInvocationContext {
                    was: old,
                    plan: b,
                    of: restored_page_store(ask.next),
                    copy: c,
                },
            ),
        );
        let ghost gone = *self;
        let ghost s = Passing {
            plan: ask.plan,
            made: arbitrary(),
            ran,
            block: Seq::empty(),
            tables: (old.path.table(), self.path.table()),
            r: sent,
            copy: Some(c),
        };
        let ghost listed = self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1;
        proof {
            // A submitted copy is on the list (`InvocationKinds::note`).
            if sent is Ok {
                self.lemma_copy_on_list(old, s);
            }
        }
        self.kinds.note(
            Ghost(
                if listed {
                    old.kinds@.push(s.kind())
                } else {
                    old.kinds@
                },
            ),
            if sent.is_ok() {
                Noted::Copy
            } else {
                Noted::Other
            },
        );
        let stopped = match sent {
            Err(ended) => {
                let why = stopped_by(ended);
                self.stop(why);
                Some(why)
            },
            Ok(()) => {
                let none: Vec<(coral_runtime_execution::session::control::deliver::StepNote, u32)> =
                    Vec::new();
                self.reads.note(Some(ask.plan), ran, none);
                proof {
                    super::propose::lemma_owes_none(old.reads, self.reads, ask.plan, ran);
                }
                None
            },
        };
        proof {
            lemma_restore_stays(old, gone, *self, came, c.said(ask.plan as int));
            self.lemma_restore_sent(old, w, s, ask, came);
            self.lemma_proposed(old, w, s);
        }
        if let Some(why) = stopped {
            return Err(CallErr::Stopped(why));
        }
        Ok(
            Some(
                ExecutionTransferCounts {
                    pages: if ask.next.recurrent_state {
                        0
                    } else {
                        1
                    },
                    recurrent_states: if ask.next.recurrent_state {
                        1
                    } else {
                        0
                    },
                },
            ),
        )
    }

    /// The library's own stores have an entry for each record that has a kind.
    pub(super) proof fn lemma_said_len(&self)
        requires
            self.holds() && self.fault is None,
        ensures
            self.own.right() && self.own.recorded_actions().len() == self.kinds@.len()
                && self.kinds@.len() >= 1,
            self.kinds@.len() == self.path.view().next && self.path.view().lists.0.len()
                == self.kinds@.len(),
    {
        let (p, d) = (self.path.view(), self.path.startup().served().d());
        assert(path_state(p, d) && numbers_right(self.reads, p, false) && written_right(
            self.written(),
        ) && own_right(self.own, p.next as nat, self.reads.collected() as nat, false)) by {
            self.lemma_path_state();
            self.lemma_numbers_right();
            self.lemma_written_right();
            self.lemma_own_right();
        }
        lemma_state(p, d);
        lemma_listed_number(p.host, p.sides, p.lists, d);
        reveal(numbers_right);
        reveal(written_right);
    }

    /// What the path and the readouts ask before a record goes out.
    pub(super) proof fn lemma_at_hand(&self)
        requires
            self.holds() && self.fault is None,
        ensures
            self.path.inv() && readouts_holds(self.reads) && self.reads.next_record()
                == self.path.view().next && !self.handle.broken(),
            self.kinds@.len() == self.path.view().next && self.path.view().lists.0.len()
                == self.kinds@.len(),
    {
        self.lemma_said_len();
        self.lemma_path_inv();
        self.lemma_readouts_holds();
        self.lemma_numbers_right();
        self.lemma_watermark_right();
        reveal(numbers_right);
        reveal(watermark_right);
    }

    /// Record `k` is not in the pools yet, which count from 1.
    pub(super) proof fn lemma_records_below(&self, k: u64)
        requires
            self.holds() && self.fault is None && k == self.path.view().next,
        ensures
            k + 1 > self.handle.pages().stores().last_invocations().0 && self.kinds@.len() == k,
    {
        self.lemma_said_len();
        self.lemma_engine_inv();
        self.handle.lemma_pages();
        self.lemma_caught_up();
        reveal(caught_up);
    }

    /// One page or state came, for the place that was asked, and the position of its first token
    /// fits in an integer.
    proof fn lemma_one_move(&self, old: Self, a: Asked, c: RestoreContents, k: u64)
        requires
            old.restore_matches_host_cache(a) && copy_was_restored(
                old.handle,
                self.handle,
                c,
                (k + 1) as u64,
            ) && copy_matches_next_restore(Some(a.next), c),
            page_sized(old.handle.pages(), a.next, a.page_positions),
        ensures
            c.moves.len() > 0 && c.moves[0].host_place == a.next.host_place && 0 < a.page_positions
                <= c.steps && a.copy_params.device_unit < a.rest@.len() && a.copy_params.first
                < a.rest@.len() && a.copy_params.device_unit != a.copy_params.first,
            c.recurrent_state is Some == a.next.recurrent_state && c.last == a.filled_by.step,
            c.steps == if a.next.recurrent_state {
                old.handle.pages().chain(c.request_slot).len() as int
            } else {
                had_in(old.handle.pages(), c.request_slot, a.next.kind as int) + a.page_positions
            },
    {
        let b = lemma_plan_asked(old, a);
        reveal(ExecutionState::restore_matches_host_cache);
        lemma_back_numbers(old.copying.over(), old.copying.plans(), b, restored_page_store(a.next));
        if a.next.recurrent_state {
            lemma_move_of_state(old.handle, self.handle, c, (k + 1) as u64);
            assert(c.steps == old.handle.pages().chain(c.request_slot).len()) by {
                reveal(copy_was_restored);
            }
            lemma_came_chain(old.handle, self.handle, c, (k + 1) as u64);
        } else {
            reveal(page_sized);
            lemma_move_of_page(old.handle, self.handle, c, (k + 1) as u64, a.next.kind as int);
            lemma_had_some(old.handle, self.handle, c, (k + 1) as u64, a.next.kind as int);
            assert(restore_fills_page(old.handle.pages(), c, a.next.kind as int)) by {
                reveal(copy_was_restored);
                reveal(restore_fills_only_item);
            }
        }
    }

    /// **The host cache slots that the record reads**, one for each buffer of plan `b.plan` that
    /// lies in the host's memory, in the order of the plan's copies. Each is the slot of that
    /// buffer's part of place `next.host_place` of its kind. With it come the record that filled
    /// the place and the buffer of that record's plan which held what this one finds
    /// (`slots_filled_by`). `None`: the plan that filled the place is not one for transfers, or the
    /// place has no such part. This is asked before anything moves.
    fn host_slots_of_batch(&self, b: &RestorePlan, next: NextRestore, by: FilledBy) -> (l: Option<
        Vec<HostCacheSlot>,
    >)
        requires
            self.holds(),
            forall|i: int|
                0 <= i < b.offloaded_pages@.len() ==> reads_all(
                    (#[trigger] b.offloaded_pages@[i]).pairs@,
                    b.offloaded_pages@[i].reads@,
                ),
        ensures
            l matches Some(l) ==> slots_filled_by(*b, by, l@),
    {
        let mut i: usize = 0;
        while i < b.offloaded_pages.len()
            invariant
                i <= b.offloaded_pages@.len(),
                forall|i: int|
                    0 <= i < b.offloaded_pages@.len() ==> reads_all(
                        (#[trigger] b.offloaded_pages@[i]).pairs@,
                        b.offloaded_pages@[i].reads@,
                    ),
            decreases b.offloaded_pages@.len() - i,
        {
            let x = &b.offloaded_pages[i];
            if x.plan == by.plan && x.page == by.page_index {
                let l = self.path.restore_slots(x, by.record, next.kind, next.host_place)?;
                proof {
                    assert(b.offloaded_pages@[i as int] == *x);
                    lemma_slots_back(*x, by, l@);
                    reveal(slots_filled_by);
                }
                return Some(l);
            }
            i += 1;
        }
        None
    }

    /// **The library's own stores take the record**: the state of step `step` for unit `unit` of
    /// store `to`, or nothing if a page came. It cannot fail. What the record left in each of them
    /// is what its plan says of it (`stores_hold_restored`).
    fn own_stores_take_restore(
        &mut self,
        to: Option<usize>,
        unit: u32,
        step: u64,
        record: u64,
        Ghost(c): Ghost<RestoreContents>,
        Ghost(by): Ghost<RestoreInvocationContext<'a, P, L, R, F, B, K, W>>,
    )
        requires
            old(self).own == by.was.own && by.was.holds() && by.was.fault is None,
            record == by.was.kinds@.len() < u64::MAX && c.moves.len() > 0 && unit
                == c.moves[0].device_place && as_asked_kind(to is Some, c),
            copy_was_restored(by.was.handle, old(self).handle, c, (record + 1) as u64) && old(
                self,
            ).recurrent_states.seen() == old(self).handle.pages().units(),
            units_since(by.was.recurrent_states.seen(), by.was.handle.pages().units()),
            restores_one(by.was.copying.over(), by.was.copying.plans(), by.plan, by.of) && (
            by.of is None) == (to is Some) && restore_record_matches_moves(by.plan, by.copy, c),
            to is Some == c.recurrent_state is Some && step == c.last && by.was.own_can(to),
            leaves_only_state_store(by.was.copying.over(), by.plan.plan as int, store_no(to)),
        ensures
            *final(self) == (ExecutionState { own: final(self).own, ..*old(self) }),
            library_stores_after_pass(
                SessionTransition {
                    old: by.was,
                    new: *final(self),
                    w: arbitrary(),
                    w2: arbitrary(),
                },
                Some(c),
            ),
            stores_hold_restored(by.was, *final(self), by.copy.said(by.plan.plan as int)),
    {
        let ghost was = by.was;
        let ghost n = was.kinds@.len() as int;
        let ghost at = restored_state_at(to, unit, step);
        proof {
            was.lemma_said_len();
        }
        match to {
            Some(g) => {
                let ghost held = held_but(was.handle.pages().units()->0, unit as int);
                proof {
                    was.lemma_own_followed();
                    lemma_unit_came(was, self.handle, c, record, unit, step);
                    self.own.lemma_follows(state_cells(was.handle.pages().units()->0), held);
                }
                let actions = self.own.restore_actions(g, unit, step, Ghost(held));
                self.own.submit(&actions, record);
                proof {
                    self.own.lemma_follows(
                        held_back(held, unit as int, step),
                        state_cells(self.handle.pages().units()->0),
                    );
                    assert(self.own.recorded_actions().last() == Some(actions));
                    assert(restores_one_state::<DriverListOf<L>>(
                        actions,
                        self.own.drivers().units(),
                        at->0,
                    ));
                    lemma_came_chain(was.handle, self.handle, c, (record + 1) as u64);
                    lemma_state_said(was, by, c, at->0);
                }
            },
            None => self.own.skip(Ghost(1nat)),
        }
        proof {
            let (a, b) = (was.own, self.own);
            assert(b.right() && b.plans() == a.plans() && b.drivers().units() == a.drivers().units()
                && records_longer(a.records(), b.records()));
            assert(b.recorded_actions().len() == a.recorded_actions().len() + 1);
            assert forall|j: int|
                0 <= j < a.recorded_actions().len() implies #[trigger] b.recorded_actions()[j]
                == a.recorded_actions()[j] by {}
            assert(self.handle == old(self).handle && self.recurrent_states == old(
                self,
            ).recurrent_states);
            if c.recurrent_state is Some {
                // The state comes alone, so its unit is that of the one move.
                assert(c.page_store is None) by {
                    reveal(copy_was_restored);
                    reveal(restore_fills_only_item);
                }
                lemma_move_of_state(was.handle, self.handle, c, (record + 1) as u64);
                assert(at->0.unit == c.moves.last().device_place);
                assert(self.recurrent_states.seen() matches Some(u) ==> b.follows(state_cells(u)));
                assert(b.recorded_actions().last() is Some && restores_one_state::<DriverListOf<L>>(
                    b.recorded_actions().last()->0,
                    b.drivers().units(),
                    at->0,
                ));
            } else {
                assert(b.recorded_actions().last() is None);
            }
            assert(library_stores_after_pass(
                SessionTransition { old: was, new: *self, w: arbitrary(), w2: arbitrary() },
                Some(c),
            ));
            lemma_left_back(was, *self, n, at);
            lemma_plan_numbers(was, by);
            lemma_own_came(
                was,
                *self,
                n,
                by.copy.said(by.plan.plan as int),
                by.plan.position_params,
                at,
            );
            reveal(stores_hold_restored);
            reveal(all_stores_hold_restored);
        }
    }

    /// **The call was a pass that brings something** (`passed_out`): what the record says of itself
    /// (`lemma_restore_submitted_right`) and the parts that the call's steps left, put together
    /// (`lemma_sent_out`).
    proof fn lemma_restore_sent(
        &self,
        old: Self,
        w: Served,
        s: Passing,
        a: Asked,
        m: RestoreContents,
    )
        requires
            old.holds() && old.is_run(w) && old.fault is None && old.restore_matches_host_cache(a)
                && old.kinds@.len() < u64::MAX,
            s.plan == a.plan && s.copy is Some && restore_record_as_prepared(old, a, s.copy->0, m)
                && s.back() == Some(m),
            s.plan < old.path.view().opened.0.spec_plans().len()
                && old.path.view().opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Copies,
            copy_gives(
                (old.path.view(), self.path.view()),
                s.tables,
                (s.plan as int, s.copy->0.ints, s.copy->0.steps()),
                s.r,
            ),
            s.r is Ok ==> restored_from_named_slots(
                self.path.view(),
                old.kinds@.len() as int,
                a.plan as int,
                a.host_cache_slots@,
            ),
            stores_hold_restored(old, *self, s.copy->0.said(a.plan as int)),
            self.path.inv() && self.path.startup() == old.path.startup() && s.tables == (
                old.path.table(),
                self.path.table(),
            ),
            *self == (ExecutionState {
                path: self.path,
                reads: self.reads,
                handle: self.handle,
                own: self.own,
                kinds: self.kinds,
                fault: self.fault,
                policy: self.policy,
                recurrent_states: self.recurrent_states,
                ..old
            }),
            self.fault is Some == (s.r is Err),
            self.handle.inv() && engine_same(old.handle, self.handle) && engine_after_pass(
                SessionTransition { old, new: *self, w, w2: w },
                s.back(),
            ) && self.handle.broken() == (s.r is Err),
            self.kinds@ == if self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1 {
                old.kinds@.push(s.kind())
            } else {
                old.kinds@
            },
            library_stores_after_pass(SessionTransition { old, new: *self, w, w2: w }, s.back()),
            s.r is Ok ==> super::propose::pass_flight(old.reads, self.reads, s.plan, s.ran)
                && s.ran as nat == old.ran(),
            s.r is Err ==> self.reads == old.reads,
        ensures
            passed_out(SessionTransition { old, new: *self, w, w2: w }, s),
    {
        let t = SessionTransition { old, new: *self, w, w2: w };
        let d = old.path.startup().served().d();
        old.lemma_engine_inv();
        self.path.lemma_inv_state();
        assert(path_state(old.path.view(), d)) by {
            old.lemma_path_state();
        }
        lemma_copy_listed(
            (old.path.view(), self.path.view()),
            s.tables,
            (s.plan as int, s.copy->0.ints, s.copy->0.steps()),
            s.r,
            d,
        );
        assert(old.kinds@.push(s.kind()).subrange(0, old.kinds@.len() as int) =~= old.kinds@);
        lemma_restore_submitted_right(t, a, s.copy->0, m);
        self.lemma_sent_out(old, w, s);
    }
}

/// What an invocation that brings something is made of, for the call that notes the invocation in
/// the library's own stores.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
#[verifier::reject_recursive_types(W)]
ghost struct RestoreInvocationContext<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> {
    /// The session before the call.
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    /// The plan, the store of pages that it brings one page of, and the record.
    plan: RestorePlan,
    of: Option<int>,
    copy: CopyOf,
}

/// After the call that told the stores, nothing moves the pages or the stores, also if the session
/// stops: what came is still what came.
proof fn lemma_restore_stays<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    now: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: RestoreContents,
    s: CopySaid,
)
    requires
        copy_was_restored(old.handle, was.handle, c, (old.kinds@.len() + 1) as u64)
            && stores_hold_restored(old, was, s),
        now.handle.pages() == was.handle.pages() && now.own == was.own,
    ensures
        copy_was_restored(old.handle, now.handle, c, (old.kinds@.len() + 1) as u64)
            && stores_hold_restored(old, now, s),
{
    reveal(copy_was_restored);
    reveal(stores_hold_restored);
    assert(now.handle.taken() == was.handle.taken());
}

/// The store that takes the state is the one that the plan of what was asked names, and no other.
proof fn lemma_store_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, a: Asked)
    requires
        s.restore_matches_host_cache(a),
    ensures
        a.own is Some == a.next.recurrent_state && leaves_only_state_store(
            s.copying.over(),
            a.plan as int,
            store_no(a.own),
        ),
{
    reveal(ExecutionState::restore_matches_host_cache);
    let b = choose|b: RestorePlan| #[trigger]
        s.is_restore_plan_for(restored_page_store(a.next), b, a.own) && a.plan == b.plan;
    s.lemma_back_reads(restored_page_store(a.next), b, a.own);
}

/// The plan has the same parameters for every value that it copies back.
proof fn lemma_plan_numbers<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    by: RestoreInvocationContext<'a, P, L, R, F, B, K, W>,
)
    requires
        restores_one(was.copying.over(), was.copying.plans(), by.plan, by.of),
    ensures
        restore_params_are(was.copying.over().raw, by.plan.plan as int, by.plan.position_params),
{
    lemma_back_leaves_at(was.copying.over(), was.copying.plans(), by.plan, by.of);
}

/// **The unit that the one move names is the request slot's own, and holds the state after the
/// record.** If it is emptied first and the state is put there, the store has all that the units
/// hold.
proof fn lemma_unit_came<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    now: EngineHandle<L::Ops, R>,
    c: RestoreContents,
    record: u64,
    unit: u32,
    step: u64,
)
    requires
        own_followed(
            was.own,
            was.recurrent_states,
            was.handle.states_name(),
            was.handle.steps().step_graph().steps.len(),
        ),
        units_since(was.recurrent_states.seen(), was.handle.pages().units()) && copy_was_restored(
            was.handle,
            now,
            c,
            (record + 1) as u64,
        ) && as_asked_kind(true, c),
        c.recurrent_state is Some && c.moves.len() > 0 && unit == c.moves[0].device_place && step
            == c.last,
    ensures
        ({
            let (a, b) = (was.handle.pages().units(), now.pages().units());
            let held = held_but(a->0, unit as int);
            &&& a is Some && b is Some && 0 < unit < a->0.units() && was.own.follows(
                state_cells(a->0),
            ) && held(unit_of(unit as int)) is None
            &&& no_steps_added(state_cells(a->0), held) && no_steps_added(
                held_back(held, unit as int, step),
                state_cells(b->0),
            )
        }),
{
    let (x, y, n) = (was.handle.pages(), now.pages(), was.handle.steps().step_graph().steps.len());
    lemma_units_now(was.own, was.recurrent_states, was.handle.states_name(), x.units(), n);
    lemma_move_of_state(was.handle, now, c, (record + 1) as u64);
    assert(c.moves.last() == c.moves[0]);
    assert(y.one_state_came(x, c.request_slot, c.last) && c.moves.last().device_place == (
    x.units()->0).next_unit_words(c.request_slot).write_unit as u32) by {
        reveal(copy_was_restored);
    }
    lemma_came_chain(was.handle, now, c, (record + 1) as u64);
    assert(x.units() is Some) by {
        reveal(RequestSlotPages::one_state_came);
    }
    lemma_state_restored(x, y, c.request_slot, step, n);
}

/// **The record says of itself the unit and the step that came.**
proof fn lemma_state_said<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    by: RestoreInvocationContext<'a, P, L, R, F, B, K, W>,
    c: RestoreContents,
    at: RestoredStateAt,
)
    requires
        restores_one(was.copying.over(), was.copying.plans(), by.plan, None)
            && restore_record_matches_moves(by.plan, by.copy, c),
        at.unit == c.moves[0].device_place && at.step == c.last && 0 <= at.store
            < was.own.drivers().units().len() && 0 <= at.unit < was.own.drivers().units()[at.store],
        0 < c.steps <= c.text.len() && restored_steps(c).last() == StepId(c.last),
    ensures
        says_state(
            by.copy.said(by.plan.plan as int),
            was.own.drivers().units()[at.store],
            by.plan.position_params,
            (at.unit, at.step),
        ),
{
    let (s, k) = (by.copy.said(by.plan.plan as int), by.plan.position_params);
    lemma_restore_numbers(was.copying.over(), was.copying.plans(), by.plan, None, by.copy, c);
    assert(by.plan.positions == 1) by {
        lemma_back_numbers(was.copying.over(), was.copying.plans(), by.plan, None);
    }
    let j = c.steps - 1;
    assert(unit_key(s, k, 0) == ItemKey { group: 0, index: j });
    assert(s.names.contains_key(ItemKey { group: 0, index: j }));
    assert(s.names[ItemKey { group: 0, index: j }] == c.text[j]);
    reveal(unit_named);
    reveal(says_state);
}

/// `m` came as it was asked, and the engine and the session's own parts are in the state after
/// that.
// verus-lint: allow(no-new-open-spec): the parts of a turn that the call has in hand, which its second half reads
spec fn restored_as_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    a: Asked,
    m: RestoreContents,
) -> bool {
    &&& new.handle.inv() && !new.handle.broken() && engine_same(old.handle, new.handle)
        && engine_after_pass(
        SessionTransition { old, new, w: arbitrary(), w2: arbitrary() },
        Some(m),
    )
    &&& copy_matches_next_restore(Some(a.next), m) && m.last == a.filled_by.step && m.moves.len()
        > 0 && m.steps <= m.text.len()
}

/// **The record of what came**: its integers, and as its one batched request the steps of the
/// request slot up to the end of what came. So it is the record that was asked
/// (`restore_record_as_prepared`). `at`: the session before the request slots' call and after it,
/// and what came.
#[allow(clippy::type_complexity, reason = "the integers, and the record that proofs speak of")]
fn make_restore_record<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    ask: &Asked,
    device_place: u32,
    steps: usize,
    at: Ghost<
        (
            ExecutionState<'a, P, L, R, F, B, K, W>,
            ExecutionState<'a, P, L, R, F, B, K, W>,
            RestoreContents,
        ),
    >,
) -> (r: (Vec<i64>, Ghost<CopyOf>))
    requires
        restored_as_asked(at@.0, at@.1, *ask, at@.2) && page_sized(
            at@.0.handle.pages(),
            ask.next,
            ask.page_positions,
        ),
        device_place == at@.2.moves[0].device_place && steps == at@.2.steps <= i64::MAX && 0
            < ask.page_positions <= steps,
        ask.copy_params.device_unit < ask.rest@.len() && ask.copy_params.first < ask.rest@.len()
            && ask.copy_params.device_unit != ask.copy_params.first,
    ensures
        r.1@.ints == r.0@ && r.1@.back == Some(at@.2) && restore_record_as_prepared(
            at@.0,
            *ask,
            r.1@,
            at@.2,
        ),
{
    let ints = write_back(
        ask.copy_params,
        ask.rest.as_slice(),
        device_place,
        (steps as i64) - ask.page_positions,
    );
    let batch = Batch::for_copied_request(steps, Ghost(restored_steps(at@.2)));
    let ghost c = CopyOf { ints: ints@, batch, back: Some(at@.2) };
    proof {
        reveal(restore_record_as_prepared);
    }
    (ints, Ghost(c))
}

/// A state came alone, or a page did.
// verus-lint: allow(no-new-open-spec): one comparison
spec fn as_asked_kind(recurrent_state: bool, c: RestoreContents) -> bool {
    recurrent_state == (c.page_store is None)
}

} // verus!
