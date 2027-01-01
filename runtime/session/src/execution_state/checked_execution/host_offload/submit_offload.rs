//! **An offload is submitted as records** (`ExecutionState::submit_offload_batches`): the pages by
//! as few records as the copying plans allow, and the state after them by a record of its own. All
//! of them are one transfer: the pools hold its places under one number until its last record is
//! over.
//!
//! **After each record, its places in the host's memory are told which record filled them**
//! (`note_host_cache_fill`), and with which of its pages. This never happens before the record is
//! submitted: a record that was refused filled nothing.
use super::*;
use super::super::super::copies::{CopiedFrom, CopiedPage};
use super::super::super::own_stop::OwnStop;
#[cfg(verus_keep_ghost)]
use super::super::super::copies::copy_listed;
#[cfg(verus_keep_ghost)]
use super::super::super::{
    copies_filled::filled_by_copy,
    offload_has_no_writers::{all_settled, units_settled},
};
#[cfg(verus_keep_ghost)]
use super::super::super::proved::{
    copies_fit::{copied_request_there, RequestShown},
    out_there::{lemma_page_filled, lemma_pages_there, lemma_state_there, of_kind},
};
use coral_runtime_execution::session::control::{
    prefix_cache::transfers::{FilledBy, OffloadItem, RequestTextPages},
    CallErr, CallRefusal,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::prefix_cache::transfers::offload_list_valid,
    path::open::copies_say::{lemma_offload_plan_takes_pages, lemma_offload_plan_tables},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::states_seen::units_since;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{host_transfers::CopyHold, RequestSlotPages};
#[cfg(verus_keep_ghost)]
use super::super::super::{
    copies_held::{held_for_offload, list_held, offload_in_flight},
    states_held::units_held,
};
use vstd::slice::slice_subrange;

verus! {

/// Each of `values` is held for the offload in flight, whose last record is not submitted yet: as a
/// page of the store with the number `store`, or, for `store` -1, as a unit of the states.
#[verifier::opaque]
pub(super) open spec fn values_held(
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    values: Seq<OffloadItem>,
    store: int,
) -> bool {
    offload matches Some(o) && o.1 == u64::MAX && forall|i: int|
        0 <= i < values.len() ==> x.copy_holds().contains(
            CopyHold { copy: o.0, store, page: (#[trigger] values[i]).device_place, alone: false },
        )
}

/// Each page of `goes` is held for that transfer in its own store, and the state as a unit of the
/// states.
#[verifier::opaque]
pub(super) open spec fn goes_held(
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    goes: OffloadList,
) -> bool {
    &&& offload matches Some(o) && o.1 == u64::MAX && forall|i: int|
        0 <= i < goes.pages@.len() ==> x.copy_holds().contains(
            CopyHold {
                copy: o.0,
                store: (#[trigger] goes.pages@[i]).kind as int,
                page: goes.pages@[i].device_place,
                alone: false,
            },
        )
    &&& goes.recurrent_state matches Some(s) ==> values_held(x, offload, seq![s], -1)
}

/// The values in the form of a record's list.
fn as_listed(values: &[OffloadItem]) -> (l: Vec<CopiedPage>)
    ensures
        l@.len() == values@.len() && forall|i: int|
            0 <= i < l@.len() ==> (#[trigger] l@[i]).page == values@[i].text_position
                && l@[i].device_place == values@[i].device_place,
{
    let mut l: Vec<CopiedPage> = Vec::with_capacity(values.len());
    let mut i: usize = 0;
    while i < values.len()
        invariant
            i <= values@.len() && l@.len() == i && forall|k: int|
                0 <= k < i ==> (#[trigger] l@[k]).page == values@[k].text_position
                    && l@[k].device_place == values@[k].device_place,
        decreases values@.len() - i,
    {
        l.push(CopiedPage { page: values[i].text_position, device_place: values[i].device_place });
        i += 1;
    }
    l
}

/// The places in the host's memory that the values go to, in the same order.
fn places(values: &[OffloadItem]) -> (l: Vec<u32>) {
    let mut l: Vec<u32> = Vec::with_capacity(values.len());
    let mut i: usize = 0;
    while i < values.len()
        decreases values@.len() - i,
    {
        l.push(values[i].host_place);
        i += 1;
    }
    l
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
    /// Each of `values` belongs to the request `w` as it lies on the device, and is what `from`
    /// names: a page that this store has of the request, or the state after one of its steps. No
    /// record still writes them.
    spec fn values_there(
        &self,
        w: RequestTextPages,
        values: Seq<OffloadItem>,
        from: CopiedFrom,
    ) -> bool {
        let x = self.handle.pages();
        &&& w.right(self.handle.steps(), x)
        &&& match from {
            CopiedFrom::Pages { store } => store < self.handle.chain_stores().len() && forall|
                i: int,
            |
                0 <= i < values.len() ==> w.page_at(
                    x,
                    self.store_of(from),
                    (#[trigger] values[i]).text_position as int,
                    values[i].device_place,
                    values[i].step,
                ) && x.settled(self.store_of(from), values[i].device_place as int),
            CopiedFrom::States => values.len() == 1 && w.state_at(
                x,
                values[0].text_position as int,
                values[0].device_place,
                values[0].step,
            ) && x.settled_unit(values[0].device_place as int),
        }
    }

    /// The index of the store of pages with the number `kind` among the stores that the plans'
    /// block tables name, which have an order of their own.
    pub(in crate::execution_state) fn table_of(&self, kind: usize) -> (e: Option<usize>)
        requires
            self.handle.inv(),
        ensures
            e matches Some(e) ==> e < self.handle.chain_stores().len()
                && self.handle.chain_stores()[e as int].store.0 == kind,
    {
        let stores = self.handle.chain_stores_ref();
        let mut e: usize = 0;
        while e < stores.len()
            invariant
                e <= stores@.len() && stores@ == self.handle.chain_stores(),
            decreases stores@.len() - e,
        {
            if stores[e].store.0 as usize == kind {
                return Some(e);
            }
            e += 1;
        }
        None
    }

    /// Stops the session because an offload that its own lists chose cannot be submitted, which no
    /// honest load meets. `own` says why. An earlier reason stays.
    fn stop_on_refused_offload(&mut self, own: OwnStop)
        requires
            old(self).holds(),
        ensures
            copies_went(*old(self), *final(self)),
    {
        let ghost old = *self;
        proof {
            self.lemma_engine_inv();
        }
        self.stop(own.why());
        proof {
            self.lemma_stopped(old);
            reveal(copies_went);
        }
    }

    /// The values belong to the request, so a record that copies them may be submitted.
    proof fn lemma_values_there(
        &self,
        w: RequestTextPages,
        batch: Batch,
        values: Seq<OffloadItem>,
        list: Seq<CopiedPage>,
        from: CopiedFrom,
    ) -> (request: RequestShown)
        requires
            self.holds() && self.values_there(w, values, from) && units_since(
                self.recurrent_states.seen(),
                self.handle.pages().units(),
            ) && self.handle.steps().schema().values@.len() == 0,
            batch.wf() && batch.den() == seq![
                BatchedRequest { chain: w.chain, first: 0, count: 0, way: None },
            ] && batch.held@ == Map::<(nat, nat), coral_spec::model::graph::StepId>::empty(),
            list.len() == values.len() && forall|i: int|
                0 <= i < list.len() ==> (#[trigger] list[i]).page == values[i].text_position
                    && list[i].device_place == values[i].device_place,
        ensures
            request.batch == batch && copied_request_there(*self, from, list, request),
    {
        match from {
            CopiedFrom::States => lemma_state_there(*self, w, batch, list, values[0].step),
            CopiedFrom::Pages { store } => {
                let k = self.handle.chain_stores()[store as int].store.0 as int;
                assert forall|i: int| 0 <= i < list.len() implies (w.way)(
                    k,
                    (#[trigger] list[i]).page as int,
                ) == Some(list[i].device_place) && list[i].device_place
                    < self.handle.pages().stores().store(k).pool().pages() by {
                    assert(w.page_at(
                        self.handle.pages(),
                        k,
                        values[i].text_position as int,
                        values[i].device_place,
                        values[i].step,
                    ));
                }
                lemma_pages_there(*self, w, batch, store, list)
            },
        }
    }

    /// The list of a record is held for the transfer, in the store that the record copies out of
    /// and whatever number the record gets, and no record still writes what is on the list.
    proof fn lemma_list_ready(
        &self,
        w: RequestTextPages,
        values: Seq<OffloadItem>,
        list: Seq<CopiedPage>,
        from: CopiedFrom,
    )
        requires
            self.values_there(w, values, from) && values_held(
                self.handle.pages(),
                offload_in_flight(self.policy.host_cache),
                values,
                self.store_of(from),
            ),
            list.len() == values.len() && forall|i: int|
                0 <= i < list.len() ==> (#[trigger] list[i]).device_place == values[i].device_place,
        ensures
            from is States ==> units_held(
                self.handle.pages(),
                offload_in_flight(self.policy.host_cache),
                self.path.view().next as int,
                list,
            ) && units_settled(self.handle.pages(), list),
            from is Pages ==> list_held(
                self.handle.pages(),
                offload_in_flight(self.policy.host_cache),
                self.path.view().next as int,
                self.store_of(from),
                list,
            ) && all_settled(self.handle.pages(), self.store_of(from), list),
    {
        reveal(values_held);
        let (x, offload, n, k) = (
            self.handle.pages(),
            offload_in_flight(self.policy.host_cache),
            self.path.view().next as int,
            self.store_of(from),
        );
        assert forall|i: int| 0 <= i < list.len() && n < u64::MAX implies held_for_offload(
            x,
            offload,
            n,
            (k, (#[trigger] list[i]).device_place as int),
        ) by {
            assert(values[i].device_place == list[i].device_place);
        }
        match from {
            CopiedFrom::States => {
                reveal(units_held);
                assert forall|i: int| 0 <= i < list.len() implies x.settled_unit(
                    (#[trigger] list[i]).device_place as int,
                ) by {
                    assert(list[i].device_place == values[0].device_place);
                }
            },
            CopiedFrom::Pages { .. } => {
                reveal(list_held);
                assert forall|i: int| 0 <= i < list.len() implies x.settled(
                    k,
                    (#[trigger] list[i]).device_place as int,
                ) by {
                    assert(x.settled(k, values[i].device_place as int));
                }
            },
        }
    }

    /// Once record `by.record` is submitted, the place of value `by.at` was filled by it. `old`:
    /// the session before the record. `of.0`: the kind of the places.
    proof fn lemma_value_filled(
        &self,
        old: Self,
        w: RequestTextPages,
        request: RequestShown,
        values: Seq<OffloadItem>,
        list: Seq<CopiedPage>,
        of: (int, CopiedFrom),
        by: FilledBy,
    )
        requires
            old.holds() && old.values_there(w, values, of.1) && of_kind(
                self.copying.over(),
                of.1,
                of.0,
            ),
            copy_listed(
                self.copied(),
                self.copying,
                by.record as int,
                by.plan as int,
                (of.1, old.positions_per_page(of.1)),
                list,
                request,
            ),
            request.batch.den().len() == 1 && request.batch.den()[0].chain == w.chain,
            list.len() == values.len() && forall|i: int|
                0 <= i < list.len() ==> (#[trigger] list[i]).page == values[i].text_position
                    && list[i].device_place == values[i].device_place,
            by.page_index < values.len() && by.step == values[by.page_index as int].step,
        ensures
            filled_by_copy(self.copied(), self.copying, of.0, by),
    {
        let (x, i) = (old.handle.pages(), by.page_index as int);
        assert(list[i].page == values[i].text_position);
        old.lemma_engine_inv();
        old.handle.lemma_pages();
        if let CopiedFrom::Pages { store } = of.1 {
            let c = old.handle.chain_stores()[store as int];
            assert(w.page_at(
                x,
                c.store.0 as int,
                values[i].text_position as int,
                values[i].device_place,
                values[i].step,
            ));
            assert((values[i].text_position + 1) * c.size <= w.chain.len()) by {
                reveal(RequestTextPages::right);
                reveal(RequestTextPages::pages_held);
            }
        }
        lemma_page_filled(
            self.copied(),
            self.copying,
            (of.1, old.positions_per_page(of.1)),
            list,
            request,
            of.0,
            by,
        );
    }

    /// **One record of plan `plan` copies `values`**, pages of the request `w` or its state, and
    /// each of their places in the host's memory is told so. `of`: the kind of these places, and
    /// what the plan copies out of. `batch`: a batch of this request alone. `false`: the session
    /// has ended.
    #[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
    fn submit_offload_batch(
        &mut self,
        plan: usize,
        values: &[OffloadItem],
        of: (usize, CopiedFrom),
        Ghost(w): Ghost<RequestTextPages>,
        Ghost(batch): Ghost<Batch>,
    ) -> (ok: bool)
        requires
    // The pools hold them until the end of the transfer is told, and the transfer has none
    // yet.

            values_held(
                old(self).handle.pages(),
                offload_in_flight(old(self).policy.host_cache),
                values@,
                old(self).store_of(of.1),
            ),
            old(self).holds() && old(self).fault is None && old(self).values_there(w, values@, of.1)
                && of_kind(old(self).copying.over(), of.1, of.0 as int),
            batch.wf() && batch.den() == seq![
                BatchedRequest { chain: w.chain, first: 0, count: 0, way: None },
            ] && batch.held@ == Map::<(nat, nat), coral_spec::model::graph::StepId>::empty(),
        ensures
            copies_went(*old(self), *final(self)),
            ok ==> final(self).fault is None && final(self).handle.steps() == old(
                self,
            ).handle.steps() && final(self).handle.pages() == old(self).handle.pages()
                && offload_in_flight(final(self).policy.host_cache) == offload_in_flight(
                old(self).policy.host_cache,
            ),
    {
        let (kind, from) = of;
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
            self.lemma_own_followed();
        }
        self.handle.states_agree(&self.recurrent_states);
        // A deployment whose requests read auxiliary values has no places in the host's memory
        // (`values::check_values`), and no offload has so many pages.
        if values.len() > u32::MAX as usize || self.handle.schema().values.len() != 0 {
            self.stop_on_refused_offload(OwnStop::OffloadWithAuxInputs);
            return false;
        }
        let list = as_listed(values);
        let ghost request = self.lemma_values_there(w, batch, values@, list@, from);
        // Which slot of the host's memory each buffer goes to. The path checks the list.
        let slots = match self.copying.offload_plans() {
            Some(t) => if plan < t.uses.rows() {
                self.path.offload_slots(t.uses.row(plan), kind, places(values).as_slice())
            } else {
                None
            },
            None => None,
        };
        let Some(slots) = slots else {
            self.stop_on_refused_offload(OwnStop::NoOffloadPlan);
            return false;
        };
        proof {
            self.lemma_list_ready(w, values@, list@, from);
        }
        let sent = self.send_copies(plan, from, list.as_slice(), slots.as_slice(), Ghost(request));
        let ghost mid = *self;
        proof {
            reveal(copies_went);
        }
        let (sent, own) = match sent {
            Ok(k) => (Some(k), OwnStop::NoOffloadPlan),
            Err(CallErr::Refused(CallRefusal::Full)) => (None, OwnStop::OffloadRecordLimit),
            // When the path refuses, it has already stopped the session with its own reason.
            Err(_) => (None, OwnStop::NoOffloadPlan),
        };
        let Some(record) = sent else {
            self.stop_on_refused_offload(own);
            proof {
                lemma_copies_twice(old, mid, *self);
            }
            return false;
        };
        let mut i: usize = 0;
        while i < values.len()
            invariant
                i <= values@.len() <= u32::MAX && values@.len() == list@.len() && of_kind(
                    mid.copying.over(),
                    from,
                    kind as int,
                ),
                offload_in_flight(self.policy.host_cache) == offload_in_flight(
                    old.policy.host_cache,
                ),
                self.holds() && self.fault is None && copies_went(old, *self) && self.handle
                    == mid.handle && self.copied() == mid.copied() && self.copying == mid.copying,
                old.holds() && old.values_there(w, values@, from),
                copy_listed(
                    mid.copied(),
                    mid.copying,
                    record as int,
                    plan as int,
                    (from, old.positions_per_page(from)),
                    list@,
                    request,
                ),
                request.batch.den().len() == 1 && request.batch.den()[0].chain == w.chain,
                forall|i: int|
                    0 <= i < list@.len() ==> (#[trigger] list@[i]).page == values@[i].text_position
                        && list@[i].device_place == values@[i].device_place,
            decreases values@.len() - i,
        {
            let v = values[i];
            let by = FilledBy { record, plan, step: v.step, page_index: i as u32 };
            let ghost before = *self;
            proof {
                self.lemma_value_filled(old, w, request, values@, list@, (kind as int, from), by);
            }
            self.note_host_cache_fill(kind, v.host_place, by);
            proof {
                self.lemma_clients_kept(&before);
                self.lemma_only_engine(&before);
                assert(copies_went(before, *self)) by {
                    reveal(copies_went);
                }
                lemma_copies_twice(old, before, *self);
            }
            i += 1;
        }
        true
    }

    /// **Submits the offload that the engine chose** (`EngineHandle::choose_offload`): the pages of
    /// one store after those of another, as many at once as a plan takes, the largest plan first,
    /// and the state last. Returns what was submitted. After a refusal the session has ended, and
    /// says why.
    pub(super) fn submit_offload_batches(&mut self, goes: &OffloadList) -> (n:
        ExecutionTransferCounts)
        requires
            old(self).holds() && offload_list_valid(
                old(self).handle.steps(),
                old(self).handle.pages(),
                *goes,
            ),
            goes_held(
                old(self).handle.pages(),
                offload_in_flight(old(self).policy.host_cache),
                *goes,
            ),
        ensures
            copies_went(*old(self), *final(self)),
    {
        let ghost (began, w) = (*self, goes.whose@);
        proof {
            began.lemma_marks_begin();
            reveal(copies_went);
            reveal(offload_list_valid);
        }
        if self.fault.is_some() {
            return no_copy_contents();
        }
        let batch = Batch::for_copied_request(goes.steps, Ghost(w.chain));
        let n = goes.pages.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == goes.pages@.len() && w == goes.whose@ && began == *old(self),
                copies_went(began, *self) && self.fault is None && offload_list_valid(
                    self.handle.steps(),
                    self.handle.pages(),
                    *goes,
                ),
                goes_held(self.handle.pages(), offload_in_flight(self.policy.host_cache), *goes),
                batch.wf() && batch.den() == seq![
                    BatchedRequest { chain: w.chain, first: 0, count: 0, way: None },
                ] && batch.held@ == Map::<(nat, nat), coral_spec::model::graph::StepId>::empty(),
            decreases n - i,
        {
            let ghost before = *self;
            proof {
                assert(self.holds()) by {
                    reveal(copies_went);
                }
            }
            // A record copies out of one store, so count how many of the next pages are of the
            // first one's store.
            let kind = goes.pages[i].kind;
            let mut run: usize = 1;
            while run < n - i && goes.pages[i + run].kind == kind
                invariant
                    i < n == goes.pages@.len() && 1 <= run <= n - i && forall|j: int|
                        i <= j < i + run ==> (#[trigger] goes.pages@[j]).kind == kind,
                decreases n - i - run,
            {
                run += 1;
            }
            proof {
                self.lemma_engine_inv();
            }
            let table = self.table_of(kind);
            let plan = match self.copying.offload_plans() {
                Some(t) => if kind < t.pages.len() {
                    let o = t.pages[kind].largest_offload_plan(run);
                    assert(o matches Some(o) ==> 0 < o.pages) by {
                        lemma_offload_plan_takes_pages(
                            self.copying.over(),
                            self.copying.plans(),
                            *t,
                            kind as int,
                        );
                    }
                    o
                } else {
                    None
                },
                None => None,
            };
            // The plans of this store name its block table, and it is the one that the request
            // slots have for the store.
            let store = match (self.copying.offload_plans(), table) {
                (Some(t), Some(e)) => if kind < t.pages.len() && t.pages[kind].table == e {
                    proof {
                        lemma_offload_plan_tables(self.copying.over(), self.copying.plans(), *t);
                    }
                    Some(e)
                } else {
                    None
                },
                _ => None,
            };
            let (Some(o), Some(store)) = (plan, store) else {
                self.stop_on_refused_offload(OwnStop::NoOffloadPlan);
                proof {
                    lemma_copies_twice(began, before, *self);
                }
                return no_copy_contents();
            };
            let values = slice_subrange(goes.pages.as_slice(), i, i + o.pages);
            proof {
                reveal(offload_list_valid);
                assert forall|j: int| 0 <= j < values@.len() implies w.page_at(
                    self.handle.pages(),
                    kind as int,
                    (#[trigger] values@[j]).text_position as int,
                    values@[j].device_place,
                    values@[j].step,
                ) && self.handle.pages().settled(kind as int, values@[j].device_place as int) by {
                    assert(values@[j] == goes.pages@[i + j]);
                }
                assert(values_held(
                    self.handle.pages(),
                    offload_in_flight(self.policy.host_cache),
                    values@,
                    kind as int,
                )) by {
                    reveal(values_held);
                    reveal(goes_held);
                    assert forall|j: int|
                        0 <= j < values@.len() implies self.handle.pages().copy_holds().contains(
                        CopyHold {
                            copy: (offload_in_flight(self.policy.host_cache)->0).0,
                            store: kind as int,
                            page: (#[trigger] values@[j]).device_place,
                            alone: false,
                        },
                    ) by {
                        assert(values@[j] == goes.pages@[i + j]);
                    }
                }
            }
            let ok = self.submit_offload_batch(
                o.plan,
                values,
                (kind, CopiedFrom::Pages { store }),
                Ghost(w),
                Ghost(batch),
            );
            proof {
                lemma_copies_twice(began, before, *self);
            }
            if !ok {
                return no_copy_contents();
            }
            i += o.pages;
        }
        let mut recurrent_states: u32 = 0;
        if let Some(s) = goes.recurrent_state {
            let ghost before = *self;
            proof {
                assert(self.holds()) by {
                    reveal(copies_went);
                }
                reveal(offload_list_valid);
                reveal(goes_held);
            }
            #[allow(clippy::manual_map, reason = "a closure would need a specification of its own")]
            let plan = match self.copying.offload_plans() {
                Some(t) => match &t.recurrent_states {
                    // The kind of a state comes after those of all stores of pages.
                    Some((plan, _)) => if s.kind == t.pages.len() {
                        proof {
                            lemma_offload_plan_tables(
                                self.copying.over(),
                                self.copying.plans(),
                                *t,
                            );
                        }
                        Some(*plan)
                    } else {
                        None
                    },
                    None => None,
                },
                None => None,
            };
            let Some(plan) = plan else {
                self.stop_on_refused_offload(OwnStop::NoOffloadPlan);
                proof {
                    lemma_copies_twice(began, before, *self);
                }
                return no_copy_contents();
            };
            let values = [s];
            assert(values@ =~= seq![s]);
            let ok = self.submit_offload_batch(
                plan,
                &values,
                (s.kind, CopiedFrom::States),
                Ghost(w),
                Ghost(batch),
            );
            proof {
                lemma_copies_twice(began, before, *self);
            }
            if !ok {
                return no_copy_contents();
            }
            recurrent_states = 1;
        }
        ExecutionTransferCounts {
            pages: if n < u32::MAX as usize {
                n as u32
            } else {
                u32::MAX
            },
            recurrent_states,
        }
    }
}

} // verus!
