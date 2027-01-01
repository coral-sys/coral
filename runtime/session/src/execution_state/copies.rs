//! **Submits a record that copies** (`ExecutionState::send_copies`): one record of a plan that
//! copies pages or a state that older steps of a request left. It runs no step, gives no output and
//! touches no table. The linked steps, the buffer parts and the clients stay as they are. It has a
//! number like any record, so what a later record does to the same cells is told apart from what
//! this one read.
//!
//! **What it copies is the request's.** The caller shows this before the record goes out
//! (`copy_ready`): the names are those of the request, and each page and state that the record's
//! numbers point to held the steps that they name there. The session keeps this fact
//! (`copies_written::copies_right`).
use super::*;
use super::record_kinds::Noted;
use super::runs::stopped_by;
#[cfg(verus_keep_ghost)]
use super::clauses::*;
use super::proved::copies_fit::RequestShown;
#[cfg(verus_keep_ghost)]
use super::copies_written::CopiesKept;
#[cfg(verus_keep_ghost)]
use super::{
    copies_held::{list_held, offload_in_flight},
    offload_has_no_writers::{all_settled, units_settled},
    states_held::units_held,
};
#[cfg(verus_keep_ghost)]
use super::proved::copies_fit::{
    copied_request_there, lemma_copy_ready, plan_copies_from_store, unit_there,
};
use super::steps::propose::CopyOf;
#[cfg(verus_keep_ghost)]
use super::steps::{
    propose::{copy_ready, Passing},
    quiet::{engine_same, engine_and_pages_same},
};
#[cfg(verus_keep_ghost)]
use super::submit::send::noted;
#[cfg(verus_keep_ghost)]
use super::propose::pass_flight;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{records_longer, skipped};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::notes::InFlight;
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    open::{
        copies::{copy_opened, request_index_zero},
        copies_say::{lemma_copy_numbers, lemma_rows_none},
    },
    submit::copy::{copy_gives, lemma_copy_listed},
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::copies::CopyPlans;
use coral_runtime_execution::session::path::{
    host_cache_slot_table::HostCacheSlot, open::copies::CopyOpened,
};
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{states::state_cells, states_seen::units_since};
use coral_plan_dataflow::copy_numbers::PlanNumbers;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::copy_numbers::{numbers_of, params_apart, three};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// One page or state of a request that a record copies. For a state, `page` is the position of the
/// step whose state it is.
pub struct CopiedPage {
    /// Which page of the request's text.
    pub page: u32,
    /// Its place on the GPU: the page in the pool, or the unit of the state.
    pub device_place: u32,
}

/// What a record copies, and where it lies.
#[derive(Clone, Copy)]
pub(super) enum CopiedFrom {
    /// Pages of store `store` of the session. The stores are in the order of the block tables.
    Pages {
        /// The store.
        store: usize,
    },
    /// Recurrent states, in the units that the request slots have.
    States,
}

/// The integers of a record that copies `pages`, at the plan's numbers `n`. For each page: the
/// request's batch index, which is 0, the page's place, and the position of its first token. All
/// others are those of `rest`, which is the same for every record of the plan.
#[verifier::opaque]
pub(super) open spec fn ints_written(
    n: PlanNumbers,
    rest: Seq<i64>,
    pages: Seq<CopiedPage>,
    ints: Seq<i64>,
) -> bool {
    &&& ints.len() == rest.len() && pages.len() == n.pages@.len()
    &&& forall|i: int|
        0 <= i < pages.len() ==> {
            let k = #[trigger] n.pages@[i];
            ints[k.row as int] == 0 && ints[k.first as int] == pages[i].page * n.rows
                && ints[k.device_unit as int] == pages[i].device_place
        }
    &&& forall|p: int|
        0 <= p < rest.len() && !(exists|i: int, j: int|
            0 <= i < pages.len() && 0 <= j < 3 && p == #[trigger] three(n.pages@[i])[j])
            ==> #[trigger] ints[p] == rest[p]
}

/// **What the lists have of record `k`, which copied `pages`**: it is a record of the request
/// `request`, its plan copies exactly what `of` says, and by its integers each page is the one in
/// `pages`. `of`: what is copied from, and how many cached positions a page has there; 1 for a
/// state.
#[verifier::opaque]
pub(super) open spec fn copy_listed(
    z: CopiesKept,
    copying: CopyPlans,
    k: int,
    plan: int,
    of: (CopiedFrom, int),
    pages: Seq<CopiedPage>,
    request: RequestShown,
) -> bool {
    let plans = copying.plans();
    &&& 0 <= k < z.kinds.len() && k < z.records.len() && z.kinds[k] == SubmittedAs::Copies(
        request.batch,
    ) && z.records[k].plan == plan
    &&& 0 <= plan < plans.len() && plans[plan] is Some && ({
        let c = plans[plan]->0;
        &&& copy_opened(copying.over(), plan, c) && copying.over().raw == z.raw && c.numbers.rows
            == of.1 && (of.0 is Pages) == (c.numbers.caches@.len() > 0) && (
        of.0 matches CopiedFrom::Pages { store } ==> c.store_or_table == store)
        &&& exists|ints: Seq<i64>| #[trigger]
            ints_written(c.numbers, c.rest@, pages, ints) && z.records[k].args.ints == ints_den(
                ints,
            )
    })
}

/// Writes these integers. `None`: a position is too large for an integer, or there is another
/// number of pages than the plan copies.
fn write_ints(n: &PlanNumbers, rest: &[i64], pages: &[CopiedPage]) -> (r: Option<Vec<i64>>)
    requires
        params_apart(n.pages@, rest@.len()) && 0 < n.rows && request_index_zero(n.pages@, rest@),
    ensures
        r matches Some(ints) ==> ints_written(*n, rest@, pages@, ints@),
{
    if pages.len() != n.pages.len() {
        return None;
    }
    let mut ints: Vec<i64> = slice_to_vec(rest);
    assert(ints@ =~= rest@);
    proof {
        reveal(params_apart);
    }
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            i <= pages@.len() == n.pages@.len() && ints@.len() == rest@.len() && params_apart(
                n.pages@,
                rest@.len(),
            ) && 0 < n.rows,
            forall|e: int|
                0 <= e < i ==> {
                    let k = #[trigger] n.pages@[e];
                    ints@[k.first as int] == pages@[e].page * n.rows && ints@[k.device_unit as int]
                        == pages@[e].device_place
                },
            forall|p: int|
                0 <= p < rest@.len() && !(exists|e: int, j: int|
                    0 <= e < i && 1 <= j < 3 && p == #[trigger] three(n.pages@[e])[j])
                    ==> #[trigger] ints@[p] == rest@[p],
        decreases pages@.len() - i,
    {
        let k = n.pages[i];
        let first = (pages[i].page as i64).checked_mul(n.rows)?;
        let ghost was = ints@;
        proof {
            reveal(params_apart);
            let t = three(k);
            assert(t[0] == k.row && t[1] == k.first && t[2] == k.device_unit);
            assert(three(n.pages@[i as int])[1] < rest@.len() && three(n.pages@[i as int])[2]
                < rest@.len());
        }
        // Both parameters are in the list.
        assert(ints.len() == ints@.len());
        ints.set(k.first as usize, first);
        ints.set(k.device_unit as usize, pages[i].device_place as i64);
        proof {
            assert forall|e: int| 0 <= e < i + 1 implies {
                let q = #[trigger] n.pages@[e];
                ints@[q.first as int] == pages@[e].page * n.rows && ints@[q.device_unit as int]
                    == pages@[e].device_place
            } by {
                let (q, a, b) = (n.pages@[e], three(n.pages@[e]), three(n.pages@[i as int]));
                assert(a[1] == q.first && a[2] == q.device_unit && b[1] == k.first && b[2]
                    == k.device_unit);
                assert(a[1] != b[2] && a[2] != b[1]);
                if e < i {
                    assert(a[1] != b[1] && a[2] != b[2]);
                }
            }
            assert forall|p: int|
                0 <= p < rest@.len() && !(exists|e: int, j: int|
                    0 <= e < i + 1 && 1 <= j < 3 && p == #[trigger] three(
                        n.pages@[e],
                    )[j]) implies #[trigger] ints@[p] == rest@[p] by {
                let b = three(n.pages@[i as int]);
                assert(p != b[1] && p != b[2]);
                assert(was[p] == rest@[p]);
            }
        }
        i += 1;
    }
    proof {
        reveal(params_apart);
        lemma_rows_none(n.pages@, rest@);
        assert forall|e: int| 0 <= e < pages@.len() implies {
            let k = #[trigger] n.pages@[e];
            ints@[k.row as int] == 0
        } by {
            let k = n.pages@[e];
            assert(three(k)[0] == k.row && three(n.pages@[e])[0] < rest@.len());
            assert forall|x: int, j: int| 0 <= x < pages@.len() && 1 <= j < 3 implies k.row
                != #[trigger] three(n.pages@[x])[j] by {
                assert(three(n.pages@[e])[0] == k.row);
            }
            assert(ints@[k.row as int] == rest@[k.row as int]);
        }
        assert forall|p: int|
            0 <= p < rest@.len() && !(exists|e: int, j: int|
                0 <= e < pages@.len() && 0 <= j < 3 && p == #[trigger] three(
                    n.pages@[e],
                )[j]) implies #[trigger] ints@[p] == rest@[p] by {
            assert(!(exists|e: int, j: int|
                0 <= e < pages@.len() && 1 <= j < 3 && p == #[trigger] three(n.pages@[e])[j]));
        }
        reveal(ints_written);
    }
    Some(ints)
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
    /// Submits one record of plan `plan`, which copies, and does not wait for it. `ints`: all
    /// integers of the plan, in the plan's order. Returns the record's number.
    ///
    /// # Errors
    /// Refused: the most copies allowed are in flight. Nothing changed then. After any other error
    /// the session has stopped.
    fn submit_copy_record(
        &mut self,
        plan: usize,
        host_cache_slots: &[HostCacheSlot],
        ints: &[i64],
        Ghost(c): Ghost<CopyOf>,
    ) -> (r: Result<u64, CallErr>)
        requires
            old(self).holds(),
            plan < old(self).path.view().opened.0.spec_plans().len() && old(
                self,
            ).path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind() is Copies,
            c.ints == ints@ && c.back is None,
            old(self).fault is None ==> copy_ready(*old(self), plan as int, c),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).same_clients(
                &*old(self),
            ),
            final(self).handle.steps() == old(self).handle.steps() && final(self).handle.pages()
                == old(self).handle.pages(),
            r is Err && final(self).fault is None ==> *final(self) == *old(self),
            r matches Ok(k) ==> k == old(self).next_record() && final(self).next_record() == k + 1
                && final(self).in_flight() == old(self).in_flight() + 1
                && final(self).path.view().lists.2[k as int].plan == plan
                && final(self).fault is None,
            final(self).copying == old(self).copying && (r is Ok ==> final(self).policy == old(
                self,
            ).policy),
            // The list has the record as it was submitted.
            r matches Ok(k) ==> k < final(self).kinds@.len() && k
                < final(self).path.view().lists.2.len() && final(self).kinds@[k as int]
                == SubmittedAs::Copies(c.batch)
                && final(self).path.view().lists.2[k as int].args.ints == ints_den(c.ints),
            // It touched no store of the library's own.
            r matches Ok(k) ==> final(self).recurrent_states == old(self).recurrent_states && k
                < final(self).own.recorded_actions().len()
                && final(self).own.recorded_actions()[k as int] is None,
    {
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        proof {
            super::grown::lemma_grew_same(*self);
            self.lemma_engine_inv();
        }
        self.check_runs()?;
        if self.path.copy_submissions_in_flight() >= self.path.copies_most()
            || self.path.next_record() >= u64::MAX - 1 {
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        let ran = match self.steps_ran_now() {
            Some(n) => n,
            None => return Err(CallErr::Refused(CallRefusal::Full)),
        };
        proof {
            self.lemma_as_begun();
        }
        let k = self.path.next_record();
        let sent = self.path.send_copy(plan, host_cache_slots, ints, Ghost(c.steps()));
        self.own.skip(Ghost(1nat));
        let ghost s = Passing {
            plan,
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
            Ok(_) => {
                let none: Vec<(coral_runtime_execution::session::control::deliver::StepNote, u32)> =
                    Vec::new();
                self.reads.note(Some(plan), ran, none);
                proof {
                    super::propose::lemma_owes_none(old.reads, self.reads, plan, ran);
                }
                None
            },
            Err(ended) => {
                let why = stopped_by(ended);
                self.stop(why);
                Some(why)
            },
        };
        proof {
            self.lemma_copy_out(old, w, s);
        }
        match stopped {
            Some(why) => Err(CallErr::Stopped(why)),
            None => Ok(k),
        }
    }

    /// A submitted copy is one more record on the path's list.
    pub(super) proof fn lemma_copy_on_list(&self, old: Self, s: Passing)
        requires
            old.path.inv() && self.path.inv() && self.path.startup() == old.path.startup()
                && s.r is Ok,
            s.copy matches Some(c) && copy_gives(
                (old.path.view(), self.path.view()),
                s.tables,
                (s.plan as int, c.ints, c.steps()),
                s.r,
            ),
        ensures
            self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1,
    {
        old.path.lemma_inv_state();
        self.path.lemma_inv_state();
        lemma_copy_listed(
            (old.path.view(), self.path.view()),
            s.tables,
            (s.plan as int, s.copy->0.ints, s.copy->0.steps()),
            s.r,
            self.path.startup().served().d(),
        );
    }

    /// **All that the call promises of a record that copies**, from what the path, the list of
    /// reads and the library's stores said of it.
    proof fn lemma_copy_out(&self, old: Self, w: Served, s: Passing)
        requires
            old.holds() && old.state_holds() && old.is_run(w) && old.fault is None
                && old.handle.inv() && !old.handle.broken() && old.path.view().next < u64::MAX,
            s.plan < old.path.view().opened.0.spec_plans().len()
                && old.path.view().opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Copies,
            s.copy matches Some(c) && c.back is None && copy_ready(old, s.plan as int, c)
                && copy_gives(
                (old.path.view(), self.path.view()),
                s.tables,
                (s.plan as int, c.ints, c.steps()),
                s.r,
            ),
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
                ..old
            }),
            self.fault is Some == (s.r is Err),
            self.handle.inv() && engine_same(old.handle, self.handle) && self.handle.pages()
                == old.handle.pages() && self.handle.broken() == (s.r is Err),
            self.kinds@ == if self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1 {
                old.kinds@.push(s.kind())
            } else {
                old.kinds@
            },
            self.own.right() && self.own.plans() == old.own.plans() && self.own.drivers()
                == old.own.drivers(),
            self.own.recorded_actions() == old.own.recorded_actions() + skipped::<DriverListOf<L>>(
                1,
            ) && records_longer(old.own.records(), self.own.records())
                && old.own.recorded_actions().len() == old.path.view().next,
            forall|x: CellContents| #[trigger] old.own.follows(x) ==> self.own.follows(x),
            s.r is Ok ==> pass_flight(old.reads, self.reads, s.plan, s.ran) && s.ran as nat
                == old.ran(),
            s.r is Err ==> self.reads == old.reads,
        ensures
            self.holds() && self.grew(&old) && self.same_clients(&old) && self.handle.steps()
                == old.handle.steps(),
            s.r is Ok ==> self.next_record() == old.next_record() + 1 && self.in_flight()
                == old.in_flight() + 1 && self.path.view().lists.2[old.next_record() as int].plan
                == s.plan,
            s.r is Ok ==> ({
                let (k, c) = (old.next_record() as int, s.copy->0);
                &&& k < self.kinds@.len() && k < self.path.view().lists.2.len() && self.kinds@[k]
                    == SubmittedAs::Copies(c.batch) && self.path.view().lists.2[k].args.ints
                    == ints_den(c.ints)
                &&& k < self.own.recorded_actions().len() && self.own.recorded_actions()[k] is None
            }),
    {
        super::proved::pass_names::lemma_names_same(old.handle, self.handle);
        self.lemma_sent_out(old, w, s);
        self.lemma_proposed(old, w, s);
        if s.r is Ok {
            self.lemma_as_sent(old, s);
            assert(old.next_record() == old.path.view().next);
            assert(self.own.recorded_actions()[old.next_record() as int] == skipped::<
                DriverListOf<L>,
            >(1)[0]);
        }
    }

    /// What the submission of such a record needs of the session's invariant.
    proof fn lemma_as_begun(&self)
        requires
            self.state_holds() && self.fault is None,
        ensures
            self.path.inv() && self.next_record() == self.path.view().next && readouts_holds(
                self.reads,
            ) && self.own.right() && self.path.view().sides.live(),
            self.own.recorded_actions().len() == self.path.view().next,
    {
        self.lemma_path_inv();
        self.lemma_readouts_holds();
        self.lemma_numbers_right();
        self.lemma_own_right();
        reveal(numbers_right);
    }

    /// After a record that copies was submitted, the list has its integers, and the kinds have its
    /// request.
    proof fn lemma_as_sent(&self, old: Self, s: Passing)
        requires
            old.state_holds() && old.fault is None && self.path.inv() && self.path.startup()
                == old.path.startup(),
            s.r is Ok && s.copy is Some && copy_gives(
                (old.path.view(), self.path.view()),
                s.tables,
                (s.plan as int, (s.copy->0).ints, (s.copy->0).steps()),
                s.r,
            ),
            self.kinds@ == if self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1 {
                old.kinds@.push(s.kind())
            } else {
                old.kinds@
            },
        ensures
            ({
                let (k, c) = (old.next_record() as int, s.copy->0);
                &&& k < self.kinds@.len() && k < self.path.view().lists.2.len() && self.kinds@[k]
                    == SubmittedAs::Copies(c.batch) && self.path.view().lists.2[k].args.ints
                    == ints_den(c.ints)
            }),
    {
        let (c, d, p) = (
            s.copy->0,
            old.path.startup().served().d(),
            (old.path.view(), self.path.view()),
        );
        assert(old.path.inv() && written_right(old.written()) && numbers_right(
            old.reads,
            p.0,
            false,
        )) by {
            old.lemma_path_inv();
            old.lemma_written_right();
            old.lemma_numbers_right();
        }
        old.path.lemma_inv_state();
        self.path.lemma_inv_state();
        lemma_copy_listed(p, s.tables, (s.plan as int, c.ints, c.steps()), s.r, d);
        assert(old.kinds@.len() == p.0.lists.2.len()) by {
            reveal(written_right);
        }
        assert(old.next_record() == p.0.next) by {
            reveal(numbers_right);
        }
    }

    /// **Copies `pages` of one request**, or states of it (`from`), by one record of plan `plan`,
    /// which has to be a plan that copies. It does not wait for the record. Returns the record's
    /// number.
    ///
    /// `request`: whose they are, and that they are there at this moment: the pages that the prefix
    /// cache has of the text, or the unit that holds the state (`copied_request_there`).
    ///
    /// `host_cache_slots`: the slots of the host's memory that the plan's buffers go to. The path
    /// checks the list, and stops the session if it is not the plan's.
    ///
    /// # Errors
    /// Refused: the plan copies nothing, or something else than `from` says, or another number of
    /// pages; or the most records allowed are in flight. Nothing changed then. After any other
    /// error the session has stopped.
    pub(super) fn send_copies(
        &mut self,
        plan: usize,
        from: CopiedFrom,
        pages: &[CopiedPage],
        host_cache_slots: &[HostCacheSlot],
        Ghost(request): Ghost<RequestShown>,
    ) -> (r: Result<u64, CallErr>)
        requires
            old(self).holds(),
            old(self).fault is None ==> copied_request_there(*old(self), from, pages@, request),
            // Each page is held for the transfer that the record belongs to, until the pools are
            // told that the transfer ended (`copies_held`).
            old(self).fault is None && from is Pages ==> list_held(
                old(self).handle.pages(),
                offload_in_flight(old(self).policy.host_cache),
                old(self).path.view().next as int,
                old(self).store_of(from),
                pages@,
            ) && all_settled(old(self).handle.pages(), old(self).store_of(from), pages@),
            old(self).fault is None && from is States ==> units_held(
                old(self).handle.pages(),
                offload_in_flight(old(self).policy.host_cache),
                old(self).path.view().next as int,
                pages@,
            ) && units_settled(old(self).handle.pages(), pages@) && units_since(
                old(self).recurrent_states.seen(),
                old(self).handle.pages().units(),
            ),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).same_clients(
                &*old(self),
            ),
            final(self).handle.steps() == old(self).handle.steps() && final(self).handle.pages()
                == old(self).handle.pages(),
            r is Err && final(self).fault is None ==> *final(self) == *old(self),
            r matches Ok(k) ==> k == old(self).next_record() && final(self).next_record() == k + 1
                && final(self).in_flight() == old(self).in_flight() + 1
                && final(self).path.view().lists.2[k as int].plan == plan
                && final(self).fault is None,
            final(self).copying == old(self).copying && (r is Ok ==> final(self).policy == old(
                self,
            ).policy),
            r matches Ok(k) ==> copy_listed(
                final(self).copied(),
                final(self).copying,
                k as int,
                plan as int,
                (from, old(self).positions_per_page(from)),
                pages@,
                request,
            ),
            // It touched no store of the library's own.
            r matches Ok(k) ==> final(self).recurrent_states == old(self).recurrent_states && k
                < final(self).own.recorded_actions().len()
                && final(self).own.recorded_actions()[k as int] is None,
    {
        proof {
            super::grown::lemma_grew_same(*self);
            self.lemma_engine_inv();
            assert(self.copying_right() && self.own.right() && own_followed(
                self.own,
                self.recurrent_states,
                self.handle.states_name(),
                self.handle.steps().step_graph().steps.len(),
            )) by {
                self.lemma_copying_right();
                self.lemma_own_right();
                self.lemma_own_followed();
            }
        }
        self.check_runs()?;
        // No record has the highest number.
        if self.path.next_record() >= u64::MAX - 1 {
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        let c = match self.copying.of_plan(plan) {
            Some(c) => c,
            None => return Err(CallErr::Refused(CallRefusal::BadBinding)),
        };
        proof {
            self.path.lemma_view_opened();
            assert(plan < self.path.view().opened.0.spec_plans().len()) by {
                self.lemma_plans_right();
                reveal(plans_right);
            }
        }
        if !matches!(self.path.startup_ref().plans().plan(plan).plan_invocation_kind(), InvocationKind::Copies) {
            return Err(CallErr::Refused(CallRefusal::BadBinding));
        }
        if !self.copy_source_matches_plan(c, from, pages, Ghost(request)) {
            return Err(CallErr::Refused(CallRefusal::BadBinding));
        }
        proof {
            lemma_copy_numbers(self.copying.over(), plan as int, *c);
            reveal(numbers_of);
        }
        let ints = match write_ints(&c.numbers, c.rest.as_slice(), pages) {
            Some(x) => x,
            None => return Err(CallErr::Refused(CallRefusal::OutOfRange)),
        };
        let ghost of = CopyOf { ints: ints@, batch: request.batch, back: None };
        proof {
            lemma_copy_ready(*self, (plan as int, *c), from, pages@, request, of);
        }
        let ghost was = *self;
        let r = self.submit_copy_record(plan, host_cache_slots, ints.as_slice(), Ghost(of));
        proof {
            if r is Ok {
                assert(copy_listed(
                    self.copied(),
                    self.copying,
                    r->Ok_0 as int,
                    plan as int,
                    (from, was.positions_per_page(from)),
                    pages@,
                    request,
                )) by {
                    reveal(copy_listed);
                    reveal(plan_copies_from_store);
                    assert(self.copying_right()) by {
                        self.lemma_copying_right();
                    }
                    assert(ints_written(c.numbers, c.rest@, pages@, ints@));
                }
            }
        }
        r
    }

    /// The number of the store that a record copies from. It is -1 for the states, as the pools
    /// name it in a hold (`way_store`).
    pub(super) open(super) spec fn store_of(&self, from: CopiedFrom) -> int {
        match from {
            CopiedFrom::Pages { store } => self.handle.chain_stores()[store as int].store.0 as int,
            CopiedFrom::States => -1,
        }
    }

    /// How many cached positions a page of what `from` names has.
    pub(super) open(super) spec fn positions_per_page(&self, from: CopiedFrom) -> int {
        match from {
            CopiedFrom::Pages { store } => self.handle.chain_stores()[store as int].size as int,
            CopiedFrom::States => 1,
        }
    }

    /// Whether the plan copies what `from` says, from that store, and the store has these places
    /// (`plan_copies_from_store`).
    fn copy_source_matches_plan(
        &self,
        c: &CopyOpened,
        from: CopiedFrom,
        pages: &[CopiedPage],
        Ghost(request): Ghost<RequestShown>,
    ) -> (ok: bool)
        requires
            self.own.right() && self.handle.inv(),
            self.recurrent_states.seen() matches Some(u) ==> self.own.follows(state_cells(u)),
            copied_request_there(*self, from, pages@, request),
        ensures
            ok ==> plan_copies_from_store(*self, *c, from, pages@),
    {
        proof {
            reveal(plan_copies_from_store);
            reveal(copied_request_there);
        }
        match from {
            CopiedFrom::Pages { store } => {
                let stores = self.handle.chain_stores_ref();
                store < stores.len() && c.store_or_table == store && !c.numbers.caches.is_empty()
                    && c.numbers.rows == stores[store].size as i64
            },
            CopiedFrom::States => {
                if !c.numbers.caches.is_empty() || c.numbers.rows != 1 {
                    return false;
                }
                let ghost cells = state_cells(self.recurrent_states.seen()->0);
                let mut i: usize = 0;
                while i < pages.len()
                    invariant
                        i <= pages@.len() && self.own.right() && self.own.follows(cells),
                        forall|e: int|
                            0 <= e < i ==> unit_there(
                                *self,
                                c.store_or_table as int,
                                (#[trigger] pages@[e]).device_place as int,
                                cells,
                            ),
                    decreases pages@.len() - i,
                {
                    if !self.own.has_unit(c.store_or_table, pages[i].device_place, Ghost(cells)) {
                        return false;
                    }
                    i += 1;
                }
                true
            },
        }
    }
}

} // verus!
