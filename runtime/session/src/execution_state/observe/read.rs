//! **The outputs of a submission that finished**: the host reads every outbox of its last record
//! before anything is counted ([`ExecutionState::read_outboxes`]), and then that record's outputs
//! are taken in ([`ExecutionState::collect_last`]).
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::tables_stay;
#[cfg(verus_keep_ghost)]
use super::super::clauses::own_quiet;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::stores_waited;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::counts_seen::lemma_updates_agree;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::counts_seen;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::outbox_row::lemma_read_asks;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    backed::fact_of_plan,
    host_read::{listed_read, row_grew},
    path::{
        calls::given::lemma_hosts_later,
        calls::waited::{lemma_all_seen, lemma_later_trans, lemma_read_given},
        groups::{lemma_path, lemma_state},
        view::PathView,
    },
    readouts::{
        collect::{comes_as, rows_there, written_for},
        emit::read_bytes,
        lemma_oldest_owed,
    },
    session_run::lemma_records_are,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::proposes;
use coral_runtime_runner::host_units::HostReadContent;
use coral_spec::model::value::WordKindData;
use coral_plan_verifier::output_fact::OutputFact;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorDataV, numel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    events_touch_own_devices, plans_forward, plans_have_contracts,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_associative, lemma_mul_nonnegative};
use coral_spec::serving::request::Served;

verus! {

/// What the token record of a submission left in its outbox: the bytes, and the index of the read
/// in the path's list.
pub(super) struct OutBytes {
    pub(super) bytes: HostReadBytes,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    pub(super) at: Ghost<nat>,
    /// Whether no fact names the bytes: the plan only proposes.
    pub(super) unnamed: bool,
}

/// The bytes of a record's outputs, where the output rows lie in them, and the number format of
/// their tokens.
type CollectedReadout = (HostReadBytes, OutputFact, WordKindData);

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
    /// **`b` is what the host read of record `last` returned**, on a path `p` later than this
    /// session's. It is one of the reads since then. If the record's plan hands the rule's output
    /// over, it is at the unit and host of the plan's output fact.
    #[verifier::opaque]
    pub(super) closed spec fn read_out(&self, p: PathView<B, K>, last: u64, b: OutBytes) -> bool {
        let q = self.path.view().lists.2[last as int].plan as int;
        let (x, at, facts) = (
            p.lists.1[b.at@ as int],
            b.bytes.of().at,
            self.path.startup().spec_step_facts().spec_plan_outputs(),
        );
        &&& self.path.view().lists.1.len() <= b.at@ < p.lists.1.len() && read_here(
            p.sides,
            x,
            b.bytes,
        )
        &&& at.step == last && at.local == 0 && at.unit
            == self.path.view().opened.0.spec_plans()[q].spec_plan_host_reads()[0].0
        &&& q < facts.len() ==> (facts[q].output matches Some(o) ==> at.unit == o.0.unit
            && p.sides.hosts()[x.j as int].host() == DeviceId(
            o.0.host as nat,
        ))
        // Bytes that no fact names are a pass's: an output of a record that serves goes to the
        // readouts alone.
        &&& b.unnamed ==> proposes(self.path.startup().served().raw(), q)
    }

    /// What `read_out` says of where the bytes were read: at read `b.at` of the path, which is the
    /// record's, at the unit of its plan's one read.
    pub(super) proof fn lemma_read_there(&self, p: PathView<B, K>, last: u64, b: OutBytes)
        requires
            self.read_out(p, last, b),
        ensures
            b.at@ < p.lists.1.len() && read_here(p.sides, p.lists.1[b.at@ as int], b.bytes),
            b.bytes.of().at.step == last && b.bytes.of().at.local == 0,
            b.bytes.of().at.unit
                == self.path.view().opened.0.spec_plans()[self.path.view().lists.2[last as int].plan as int].spec_plan_host_reads()[0].0,
    {
        reveal(ExecutionState::read_out);
    }

    /// What `read_out` says of whose bytes they are.
    pub(super) proof fn lemma_read_out(&self, p: PathView<B, K>, last: u64, b: OutBytes)
        requires
            self.read_out(p, last, b),
        ensures
            b.bytes.of().at.step == last,
            b.unnamed ==> proposes(
                self.path.startup().served().raw(),
                self.path.view().lists.2[last as int].plan as int,
            ),
    {
        reveal(ExecutionState::read_out);
    }

    /// The one read of plan `q` brings bytes that no fact names only if the plan only proposes.
    proof fn lemma_unnamed_proposes(&self, q: int)
        requires
            self.path.inv(),
            0 <= q < self.path.view().opened.0.spec_plans().len()
                && self.path.view().opened.0.spec_plans()[q].spec_plan_host_reads().len() > 0,
        ensures
            self.path.view().opened.0.spec_plans()[q].spec_plan_host_reads()[0].1 is Bytes
                ==> proposes(self.path.startup().served().raw(), q),
    {
        let p = self.path.view();
        self.path.lemma_inv_state();
        self.path.lemma_view_opened();
        lemma_state(p, self.path.startup().served().d());
        reveal(opened_ok);
        assert(plan_ok::<B, K>(
            p.opened.0.spec_plans()[q],
            p.opened.1,
            p.host.0,
            p.opened.0.spec_hosts(),
            q,
        ));
        reveal(plan_ok);
        assert(p.opened.0.spec_plans()[q].spec_plan_host_reads()[0].1 is Bytes ==> proposes(
            p.opened.1.raw,
            q,
        ));
    }

    /// The host reads every outbox of record `last`, whose plan is `q`. Returns the bytes of its
    /// one read, or `None` if it has none. `Err`: why the session has to stop.
    pub(super) fn read_outboxes(&mut self, q: usize, last: u64, Ghost(was): Ghost<Self>) -> (r:
        Result<Option<OutBytes>, SessionFault>)
        requires
            old(self).collection_in_progress(was, last, 0),
            old(self).path.view().sides.live(),
            was.path.view().lists.2[last as int].plan == q,
        ensures
            final(self).collection_in_progress(was, last, 0),
            final(self).reads == old(self).reads,
            r is Ok ==> final(self).path.view().landed.len() == 0
                && final(self).path.view().sides.live(),
            r matches Ok(Some(b)) ==> was.read_out(final(self).path.view(), last, b),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let mut kept: Option<OutBytes> = None;
        while self.path.waiting() > 0
            invariant
                self.collection_in_progress(was, last, 0),
                self.path.view().sides.live(),
                was.path.view().lists.2[last as int].plan == q,
                self.reads == old(self).reads,
                kept matches Some(b) ==> was.read_out(self.path.view(), last, b),
            decreases self.path.view().landed.len(),
        {
            proof {
                broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

            }
            let ghost before = *self;
            proof {
                reveal(ExecutionState::collection_in_progress);
                reveal(ExecutionState::going_on);
                self.path.lemma_view_opened();
            }
            self.path.prove_outbox_host();
            let o = self.path.startup_ref();
            let po = o.plans().plan(q);
            let (unit, host) = (po.reads()[0].0, o.plans().hosts()[po.read_rows()[0]]);
            let unnamed = matches!(po.reads()[0].1, HostReadContent::Bytes);
            proof {
                self.lemma_unnamed_proposes(q as int);
            }
            let _right = o.step_facts();
            let j = match self.path.host_row(host) {
                Some(j) => j,
                None => return Err(OwnStop::OutboxHostUnknown.why()),
            };
            // The event of the read, and the code that the plan's launch has there.
            let ghost at = EventRef { step: last as nat, unit: unit as nat, local: 0 };
            let ghost d = self.path.startup().served().d();
            let ghost code = contract_of(d, q as nat, unit as int).events[0].launches[0].digest;
            let ghost place = self.path.view().lists.1.len();
            proof {
                was.lemma_read_premises();
                lemma_read_asks(self.path.view(), d, j, unit);
            }
            let read = self.path.read_outbox(j, Ghost((at, code)));
            proof {
                lemma_read_given(
                    (before.path.view(), self.path.view()),
                    (before.path.table(), self.path.table()),
                    j as int,
                    (at, code),
                    read,
                    d,
                );
                self.lemma_read_on(before, was, last);
            }
            let b = match read {
                Ok(b) => b,
                Err(e) => return Err(stopped_by(e)),
            };
            let out = OutBytes { bytes: b, at: Ghost(place), unnamed };
            proof {
                assert(was.read_out(self.path.view(), last, out)) by {
                    reveal(ExecutionState::read_out);
                    let (o, facts) = (
                        before.path.startup(),
                        before.path.startup().spec_step_facts(),
                    );
                    if q < facts.spec_plan_outputs().len()
                        && facts.spec_plan_outputs()[q as int].output is Some {
                        facts.lemma_output(
                            d,
                            o.served().pe().codecs,
                            before.links(),
                            o.spec_opened_plans(),
                            q as int,
                            facts.spec_plan_outputs()[q as int].output->0,
                        );
                    }
                    lemma_later_parts(was.path.view(), before.path.view());
                    lemma_later_parts(before.path.view(), self.path.view());
                    lemma_hosts_later(before.path.view(), self.path.view());
                    assert(row_grew(before.path.view().sides, self.path.view().sides, j as int));
                }
            }
            kept = Some(out);
        }
        proof {
            reveal(ExecutionState::collection_in_progress);
        }
        Ok(kept)
    }

    /// What `lemma_read_asks` asks of the deployment.
    proof fn lemma_read_premises(&self)
        requires
            self.holds(),
        ensures
            ({
                let (d, raw) = (
                    self.path.startup().served().d(),
                    self.path.startup().served().raw(),
                );
                events_touch_own_devices(d) && plans_forward(d) && plans_have_contracts(d)
                    && input_bounds_ok(raw) && copies_ok(raw)
            }),
    {
        reveal(ExecutionState::state_holds);
    }

    /// **A read keeps the state under way**, after `Ok` and after `Err`. `mid`: the state before
    /// it.
    proof fn lemma_read_on(&self, mid: Self, was: Self, last: u64)
        requires
            mid.collection_in_progress(was, last, 0) && mid.path.view().landed.len() > 0,
            *self == (ExecutionState { path: self.path, ..mid }),
            self.path.inv() && self.path.startup() == mid.path.startup() && tables_stay(
                mid.path.table(),
                self.path.table(),
            ),
            ({
                let (p0, p1) = (mid.path.view(), self.path.view());
                &&& path_later(p0, p1) && p1.next == p0.next && p1.in_flight == p0.in_flight
                    && p1.tables == p0.tables
                &&& p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2 && (!p1.sides.live()
                    ==> p1.finished_records == p0.finished_records)
                &&& p1.sides.live() ==> p1.landed == p0.landed.drop_first() && p1.finished_records
                    == if p1.landed.len() == 0 {
                    p0.landed[0].0.0 + 1
                } else {
                    p0.finished_records
                }
            }),
        ensures
            self.collection_in_progress(was, last, 0),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        reveal(ExecutionState::collection_in_progress);
        reveal(ExecutionState::going_on);
        self.path.lemma_inv_state();
        lemma_later_parts(mid.path.view(), self.path.view());
        lemma_later_trans(was.path.view(), mid.path.view(), self.path.view());
        let (l0, l1) = (mid.path.view().landed, self.path.view().landed);
        if self.path.view().sides.live() {
            assert forall|i: int| 0 <= i < l1.len() implies (#[trigger] l1[i]).0.0 == last by {
                assert(l1[i] == l0[i + 1]);
            }
        }
    }

    /// **Takes the token record `last` in**, the last of its submission: first its outputs, which
    /// are in `read`, then its steps and units count as finished. `Err`, with nothing taken in: why
    /// the session has to stop.
    #[allow(clippy::len_zero, reason = "Verus has no specification for VecDeque::is_empty")]
    pub(super) fn collect_last(
        &mut self,
        last: u64,
        read: Option<OutBytes>,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<(), SessionFault>)
        requires
            was.is_run(w),
            old(self).collection_in_progress(was, last, (last - was.reads.collected()) as nat),
            old(self).path.view().landed.len() == 0 && old(self).path.view().sides.live(),
            old(self).reads.collected() == last < u64::MAX - 1,
            read matches Some(b) ==> was.read_out(old(self).path.view(), last, b),
            was.heard(last, read),
        ensures
            r is Ok ==> exists|b: CameBack| #[trigger]
                submission_collected(
                    SessionTransition { old: was, new: *final(self), w, w2: w },
                    b,
                ),
            r is Ok ==> collected_more(was.reads, final(self).reads),
            r is Err ==> *final(self) == *old(self),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost before = *self;
        let ghost c = (last - was.reads.collected()) as nat;
        proof {
            self.lemma_last_start(was, last);
        }
        if self.reads.on_way() == 0 {
            return Err(OwnStop::NotOnWay.why());
        }
        let f = self.reads.flight(0);
        let (owes, plan) = (f.output_count, f.plan);
        proof {
            assert(was.reads.flights()[c as int] == *f);
            was.lemma_flight_plan(c);
            was.lemma_flight_listed(c);
        }
        // More outputs than there are numbers. No real run gets there.
        if ReadoutCalls::next_number(&self.reads).checked_add(owes as u64).is_none() {
            return Err(OwnStop::OutputNumbers.why());
        }
        let ghost brought_by = read;
        let ghost place: nat = if read is Some {
            read->0.at@
        } else {
            0
        };
        // A record without a batched request that gives an output leaves its outbox too, with
        // nothing in it for anybody.
        let back = if owes > 0 {
            self.outputs_in(last, read, plan, Ghost(was))
        } else {
            None
        };
        if back.is_none() && owes > 0 {
            return Err(OwnStop::NoOutputs.why());
        }
        let ghost given = back;
        if !self.take_last(back, Ghost(w), Ghost(place)) {
            return Err(OwnStop::OtherOutputs.why());
        }
        let ghost n = owes as nat;
        self.handle.note_collected(ReadoutCalls::collected(&self.reads));
        proof {
            before.lemma_last_own(was, last);
        }
        self.own.complete_records_below(ReadoutCalls::collected(&self.reads));
        proof {
            self.lemma_engine_learned_last(before, was, last);
            self.lemma_last_back((was, before), (w, last), n, given, brought_by);
        }
        Ok(())
    }

    /// The readouts take in what the oldest record brought in `back`, the bytes of the read at
    /// index `place` of the path's list. `false`, with nothing changed: the output rows do not lie
    /// in them.
    fn take_last(
        &mut self,
        back: Option<CollectedReadout>,
        Ghost(w): Ghost<Served>,
        Ghost(place): Ghost<nat>,
    ) -> (ok: bool)
        requires
            readouts_holds(old(self).reads) && old(self).reads.flights().len() > 0,
            back is None <==> old(self).reads.flights()[0].output_count == 0,
            back matches Some(x) ==> x.0.of().at == (EventRef {
                step: old(self).reads.collected(),
                unit: x.1.unit as nat,
                local: 0,
            }),
            back matches Some(x) ==> read_here(
                old(self).path.view().sides,
                old(self).path.view().lists.1[place as int],
                x.0,
            ),
            old(self).reads.next_number() + old(self).reads.flights()[0].output_count <= u64::MAX,
        ensures
            *final(self) == (ExecutionState { reads: final(self).reads, ..*old(self) }),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).reads.collected() == old(self).reads.collected() + 1,
            ok ==> readout_collected(
                (old(self).reads, final(self).reads),
                old(self).reads.flights()[0].output_count as nat,
                back,
                (old(self).links().output, w.sem.codecs),
            ),
    {
        let ghost (sides, entry) = (self.path.view().sides, self.path.view().lists.1[place as int]);
        let ok = self.reads.collect::<B>(
            back,
            Ghost((self.links().output, w.sem.codecs, place)),
            Ghost((sides, entry)),
        );
        proof {
            reveal(readout_collected);
        }
        ok
    }

    /// The outputs in the bytes of `read`, which the host read of record `last`: where its plan
    /// `plan` puts the output rows, and the number format of their tokens. `None`: nothing was
    /// read, or the plan hands none over.
    fn outputs_in(
        &self,
        last: u64,
        read: Option<OutBytes>,
        plan: Option<usize>,
        Ghost(was): Ghost<Self>,
    ) -> (r: Option<CollectedReadout>)
        requires
            self.path.startup() == was.path.startup() && last < was.path.view().lists.2.len(),
            plan matches Some(q) ==> was.path.view().lists.2[last as int].plan == q,
            read matches Some(b) ==> was.read_out(self.path.view(), last, b),
        ensures
            r matches Some(x) ==> {
                let p = self.path.view();
                &&& read is Some && was.plan_output_form(last, x) && x.0 == read->0.bytes
                    && read_here(p.sides, p.lists.1[read->0.at@ as int], x.0)
                &&& x.0.of().at == (EventRef { step: last as nat, unit: x.1.unit as nat, local: 0 })
            },
    {
        let (b, q) = (read?, plan?);
        let facts = self.path.startup_ref().step_facts();
        if q >= facts.plan_count() {
            return None;
        }
        let (f, k) = facts.output(q)?;
        proof {
            reveal(ExecutionState::read_out);
            reveal(ExecutionState::plan_output_form);
        }
        Some((b.bytes, *f, *k))
    }

    /// **Each record that a wait took in was seen to agree**: the `c` updates before the last
    /// record have nothing to compare, and the last one, `at.1`, was checked. `y`: the readouts
    /// after the updates.
    proof fn lemma_seen_since(
        &self,
        new: Self,
        at: (Served, u64),
        y: Readouts,
        c: nat,
        read: Option<OutBytes>,
    )
        requires
            self.holds() && self.is_run(at.0),
            empty_collected(self.reads, y, c) && c < self.reads.flights().len() && at.1
                == self.reads.collected() + c,
            path_later(self.path.view(), new.path.view()),
            self.heard(at.1, read),
            read matches Some(b) ==> self.read_out(new.path.view(), at.1, b),
        ensures
            forall|k: int|
                self.reads.collected() <= k <= at.1 ==> #[trigger] counts_seen(
                    new.session(),
                    at.0,
                    k,
                ),
    {
        self.lemma_flight_listed(c);
        lemma_later_parts(self.path.view(), new.path.view());
        lemma_updates_agree(self, &new, at.0, y, c);
        self.lemma_heard(new, at.0, at.1, read);
    }

    /// **The scheduler iteration of a submission that was taken in** (`submission_collected`).
    /// `s.0`: the session before the wait; `s.1`: once the updates were counted; `self`: after the
    /// last record, `at.1`, brought `n` outputs in `back`, out of `read`.
    proof fn lemma_last_back(
        &self,
        s: (Self, Self),
        at: (Served, u64),
        n: nat,
        back: Option<CollectedReadout>,
        read: Option<OutBytes>,
    )
        requires
            s.0.is_run(at.0) && s.1.collection_in_progress(
                s.0,
                at.1,
                (at.1 - s.0.reads.collected()) as nat,
            ),
            s.1.path.view().landed.len() == 0 && s.1.path.view().sides.live()
                && s.1.reads.collected() == at.1,
            *self == (ExecutionState {
                reads: self.reads,
                handle: self.handle,
                own: self.own,
                ..s.1
            }),
            own_quiet(
                s.0.own,
                self.own,
                (s.0.reads.collected() as nat, self.reads.collected() as nat),
            ) && stores_waited(s.0.own, self.own),
            s.1.reads.flights().len() > 0 && s.1.reads.flights()[0].output_count == n,
            readout_collected(
                (s.1.reads, self.reads),
                n,
                back,
                (s.0.links().output, at.0.sem.codecs),
            ),
            back matches Some(x) ==> read is Some && s.0.read_out(self.path.view(), at.1, read->0)
                && s.0.plan_output_form(at.1, x) && x.0 == read->0.bytes,
            self.handle.inv() && engine_learned_collected(
                s.0.handle,
                self.handle,
                self.reads.collected(),
            ) && self.handle.broken() == s.0.handle.broken(),
            read matches Some(b) ==> s.0.read_out(self.path.view(), at.1, b),
            s.0.heard(at.1, read),
        ensures
            submission_collected(
                SessionTransition { old: s.0, new: *self, w: at.0, w2: at.0 },
                read_back((s.0.reads, self.reads), n, back),
            ),
            collected_more(s.0.reads, self.reads),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        let (was, mid) = s;
        let c = (at.1 - was.reads.collected()) as nat;
        let node_cx = (was.links().output, at.0.sem.codecs);
        let (p0, p1) = (was.path.view(), self.path.view());
        // What the wait and the updates left, a group of clauses at a time. The last step unfolds
        // all of `submission_collected`, and finds the clauses here without the rest of the state
        // under way.
        assert(was.holds() && was.fault is None && *self == (ExecutionState {
            path: self.path,
            reads: self.reads,
            handle: self.handle,
            own: self.own,
            ..was
        })) by {
            reveal(ExecutionState::collection_in_progress);
            reveal(ExecutionState::going_on);
        }
        assert(self.path.startup() == was.path.startup() && path_later(p0, p1) && path_state(
            p1,
            self.path.startup().served().d(),
        ) && self.path.inv() && tables_stay(was.path.table(), self.path.table())) by {
            reveal(ExecutionState::collection_in_progress);
            reveal(ExecutionState::going_on);
        }
        assert(p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2 && p1.tables == p0.tables
            && p1.next == p0.next && p0.landed.len() == 0 && p0.in_flight.len() > 0 && p1.in_flight
            == p0.in_flight.drop_first() && p1.finished_records == at.1 + 1) by {
            reveal(ExecutionState::collection_in_progress);
            reveal(ExecutionState::going_on);
        }
        assert(p1.in_flight.len() == 0 ==> p1.finished_records == p1.next) by {
            if p1.in_flight.len() == 0 {
                lemma_all_seen(p1, self.path.startup().served().d());
            }
        }
        assert(empty_collected(was.reads, mid.reads, c) && was.reads.collected() <= at.1
            && readouts_holds(mid.reads) && collected_more(was.reads, mid.reads)) by {
            reveal(ExecutionState::collection_in_progress);
            reveal(ExecutionState::going_on);
        }
        assert(readouts_holds(was.reads)) by {
            reveal(ExecutionState::state_holds);
        }
        let r = (was.reads, mid.reads, self.reads);
        lemma_counts_since(r, c, n, back, node_cx);
        lemma_written_since(r, c, n, back, node_cx);
        lemma_outs_new(r, c, n, back, node_cx);
        lemma_outs_old(r, c, n, back, node_cx);
        lemma_notes_since(r, c, n, back, node_cx);
        lemma_names_since(r, c, n, back, node_cx);
        assert(was.all_read(*self, at.0, read_back((was.reads, self.reads), n, back), n)) by {
            if back is Some {
                was.lemma_outputs_read(*self, at, read->0, mid.reads, c, n, back->0);
            } else {
                reveal(ExecutionState::all_read);
            }
        }
        assert(collected_more(was.reads, self.reads)) by {
            assert(collected_more(mid.reads, self.reads)) by {
                reveal(readout_collected);
            }
            lemma_collected_trans(was.reads, mid.reads, self.reads);
        }
        // Each record that was taken in was seen to agree: the updates have nothing to compare, and
        // the last one was checked.
        assert(forall|k: int|
            was.reads.collected() <= k < self.reads.collected() ==> #[trigger] counts_seen(
                self.session(),
                at.0,
                k,
            )) by {
            assert(self.reads.collected() == at.1 + 1) by {
                reveal(readout_collected);
            }
            was.lemma_seen_since(*self, at, mid.reads, c, read);
        }
        reveal(ExecutionState::all_read);
        reveal(submission_collected);
    }

    /// The plan of record `last` hands its output rows over as `x` says: verified startup found
    /// that.
    #[verifier::opaque]
    closed spec fn plan_output_form(&self, last: u64, x: CollectedReadout) -> bool {
        let (o, l) = (self.path.startup(), self.path.view().lists.2);
        let (q, facts) = (l[last as int].plan as int, o.spec_step_facts());
        &&& last < l.len() && q < facts.spec_plan_outputs().len()
            && facts.spec_plan_outputs()[q].output == Some((x.1, x.2))
        &&& facts.right(o.served().d(), o.served().pe().codecs, self.links(), o.spec_opened_plans())
    }

    /// A record in flight was submitted.
    proof fn lemma_flight_listed(&self, c: nat)
        requires
            self.holds() && c < self.reads.flights().len(),
        ensures
            self.reads.collected() + c < self.path.view().lists.2.len(),
    {
        reveal(ExecutionState::state_holds);
        reveal(owed_right);
        let k = self.reads.collected() + c;
        assert(self.reads.flights()[c as int].steps_through as nat == steps_ran(
            self.path.view().lists.2.take((k + 1) as int),
        ));
    }

    /// What `collect_last` starts from, spelled out: the oldest record in flight is the
    /// submission's last.
    proof fn lemma_last_start(&self, was: Self, last: u64)
        requires
            self.collection_in_progress(was, last, (last - was.reads.collected()) as nat)
                && self.reads.collected() == last,
        ensures
            was.holds() && was.reads.collected() <= last && self.going_on(was) && readouts_holds(
                self.reads,
            ),
            self.reads.flights().len() > 0 ==> {
                let c = (last - was.reads.collected()) as nat;
                c < was.reads.flights().len() && was.reads.flights()[c as int]
                    == self.reads.flights()[0]
            },
            self.path.startup() == was.path.startup() && self.path.view().lists.2
                == was.path.view().lists.2,
            self.handle.inv() && engine_learned_collected(was.handle, self.handle, last as nat)
                && self.handle.broken() == was.handle.broken(),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        reveal(ExecutionState::collection_in_progress);
        reveal(ExecutionState::going_on);
    }

    /// The engine's handle after it was told that record `last` is over.
    proof fn lemma_engine_learned_last(&self, mid: Self, was: Self, last: u64)
        requires
            mid.collection_in_progress(was, last, (last - was.reads.collected()) as nat)
                && mid.reads.collected() == last < u64::MAX - 1,
            self.path == mid.path && self.reads.collected() == last + 1 && self.handle.inv()
                && self.handle.broken() == mid.handle.broken(),
            engine_learned_collected(mid.handle, self.handle, (last + 1) as nat),
        ensures
            engine_learned_collected(was.handle, self.handle, self.reads.collected())
                && self.handle.broken() == was.handle.broken(),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        reveal(ExecutionState::collection_in_progress);
        reveal(ExecutionState::going_on);
        lemma_pages_twice(was.handle.pages(), mid.handle.pages(), self.handle.pages());
    }

    /// The library's own stores are as before the wait, and may be told that every record up to
    /// `last` has ended.
    proof fn lemma_last_own(&self, was: Self, last: u64)
        requires
            self.collection_in_progress(was, last, (last - was.reads.collected()) as nat)
                && self.reads.collected() == last,
        ensures
            self.own == was.own && was.own.right() && was.reads.collected() <= last,
            forall|n: u64| last <= n ==> #[trigger] was.own.drivers().frontiers_at_most(n),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        reveal(ExecutionState::collection_in_progress);
        reveal(ExecutionState::going_on);
        reveal(ExecutionState::state_holds);
    }

    /// **Each output that came back was read as the plan says** (`output_read`): out of `read`,
    /// whose rows are at the plan's output fact `x.1`.
    proof fn lemma_outputs_read(
        &self,
        new: Self,
        at: (Served, u64),
        read: OutBytes,
        mid: Readouts,
        c: nat,
        n: nat,
        x: CollectedReadout,
    )
        requires
            self.holds() && self.is_run(at.0),
            self.read_out(new.path.view(), at.1, read) && self.plan_output_form(at.1, x) && x.0
                == read.bytes,
            three(
                (self.reads, mid, new.reads),
                c,
                n,
                Some(x),
                (self.links().output, at.0.sem.codecs),
            ) && mid.collected() == at.1,
        ensures
            self.all_read(new, at.0, read_back((self.reads, new.reads), n, Some(x)), n),
    {
        reveal(ExecutionState::all_read);
        let (a, y, b) = (self.reads, new.reads, read_back((self.reads, new.reads), n, Some(x)));
        let node_cx = (self.links().output, at.0.sem.codecs);
        assert forall|i: int| 0 <= i < n implies #[trigger] output_read(*self, new, at.0, b, i) && (
        y.output((a.next_number() + i) as u64) matches Some(r) && comes_as(
            a.owed()[i],
            b.outs[i],
            r,
        )) by {
            self.lemma_output_read(new, at, read, mid, n, x, i);
            lemma_out_new((a, mid, y), c, n, Some(x), node_cx, i);
        }
    }

    /// Each of the `n` outputs of `b` was read as the plan says and waits under its number, as
    /// `submission_collected` says it. This has a name of its own because Verus splits a `forall`
    /// in an `ensures`, and a part without the trigger is not found.
    #[verifier::opaque]
    closed spec fn all_read(&self, new: Self, w: Served, b: CameBack, n: nat) -> bool {
        forall|i: int|
            0 <= i < n ==> #[trigger] output_read(*self, new, w, b, i) && (new.reads.output(
                (self.reads.next_number() + i) as u64,
            ) matches Some(r) && comes_as(self.reads.owed()[i], b.outs[i], r))
    }

    /// The same for output `i`.
    proof fn lemma_output_read(
        &self,
        new: Self,
        at: (Served, u64),
        read: OutBytes,
        mid: Readouts,
        n: nat,
        x: CollectedReadout,
        i: int,
    )
        requires
            self.holds() && self.is_run(at.0),
            self.read_out(new.path.view(), at.1, read) && self.plan_output_form(at.1, x) && x.0
                == read.bytes,
            readouts_holds(mid) && mid.flights().len() > 0 && mid.flights()[0].output_count == n
                && mid.collected() == at.1,
            mid.owed() == self.reads.owed() && mid.emitted() == self.reads.emitted(),
            readout_collected((mid, new.reads), n, Some(x), (self.links().output, at.0.sem.codecs)),
            0 <= i < n,
        ensures
            output_read(*self, new, at.0, read_back((self.reads, new.reads), n, Some(x)), i),
    {
        let (w, last) = at;
        let (cx, node) = (w.sem.codecs, self.links().output);
        let b = read_back((self.reads, new.reads), n, Some(x));
        let (t, p1, q) = (read_rows(x.0@, x.1, x.2, n), new.path.view(), read.at@ as int);
        let (e, o, owed) = (b.written[i], b.at[i], self.reads.owed()[i]);
        let (e1, bytes) = (p1.lists.1[q], read_bytes(p1.sides, p1.lists.1[q]));
        // What is written down is that of the output row, under the step that is owed.
        assert(e == new.reads.emitted().skip(mid.emitted().len() as int)[i] && o.output_fact == x.1
            && o.tensor == t && o.output_index == i && b.outs[i] == t.row(i)) by {
            reveal(read_back);
            reveal(readout_collected);
        }
        assert(e.read == x.0.of().at && e.via == x.1.exit && e.invocation == owed.record
            && e.out.len() > 0 && e.value == (ValueId { step: StepId(owed.note.step as nat), node })
            && t.row(i).meaning(cx) == Some(e.out) && t.row(i).wf() && rows_there(
            x.0@,
            x.1,
            x.2,
            n,
            (x.1.n * x.1.width) as nat,
        )) by {
            lemma_row_back((mid, new.reads), n, x, (node, cx), i);
        }
        assert(owed.record == last && owed.place == i) by {
            lemma_oldest_owed(mid, n);
        }
        // The read is the plan's, and so is the place of the output rows.
        assert(self.path.view().lists.1.len() <= q < p1.lists.1.len() && listed_read(p1.sides, e1)
            && e1.at == e.read && e.read.step == e.invocation && e.read.local == 0 && x.1.unit
            == e.read.unit && p1.sides.hosts()[e1.j as int].host() == DeviceId(x.1.host as nat)
            && bytes == x.0@) by {
            self.lemma_entry(p1, last, read, x);
        }
        assert(fact_of_plan(cx, w.d, w.r, e.invocation as int, node, o) && t.shape[0] == n && x.1.at
            + t.bytes.len() <= bytes.len() && t.bytes == bytes.subrange(
            x.1.at as int,
            x.1.at + t.bytes.len(),
        )
            && self.path.view().opened.0.spec_plans()[w.r.invocations[e.invocation as int].plan as int].spec_output()
            == Some(o.output_fact)) by {
            self.lemma_facts_of(at, x, n);
        }
        assert(p1.lists.1[q] == e1);
    }

    /// What the plan gives for an output: record `at.1` of the run is of the plan whose output fact
    /// is `x.1`, and the output rows there are a tensor.
    proof fn lemma_facts_of(&self, at: (Served, u64), x: CollectedReadout, n: nat)
        requires
            self.holds() && self.is_run(at.0) && self.plan_output_form(at.1, x),
            rows_there(x.0@, x.1, x.2, n, (x.1.n * x.1.width) as nat),
        ensures
            ({
                let t = read_rows(x.0@, x.1, x.2, n);
                &&& forall|o: Returned|
                    o.output_fact == x.1 && o.tensor == t ==> #[trigger] fact_of_plan(
                        at.0.sem.codecs,
                        at.0.d,
                        at.0.r,
                        at.1 as int,
                        self.links().output,
                        o,
                    )
                &&& t.shape[0] == n && x.1.at + t.bytes.len() <= x.0@.len() && t.bytes
                    == x.0@.subrange(x.1.at as int, x.1.at + t.bytes.len())
                &&& self.path.view().opened.0.spec_plans()[at.0.r.invocations[at.1 as int].plan as int].spec_output()
                    == Some(x.1)
            }),
    {
        reveal(ExecutionState::plan_output_form);
        self.path.lemma_view_opened();
        let (w, k, o) = (at.0, at.1 as int, self.path.startup());
        let q = self.path.view().lists.2[k].plan as int;
        assert(w.d == o.served().d() && w.sem == sem_of(o.served().pe()) && w.r.invocations[k].plan
            == q) by {
            assert(path_holds(self.path.view(), w.d, w.r)) by {
                reveal(ExecutionState::run_holds);
            }
            lemma_path(self.path.view(), w.d, w.r);
            lemma_records_are(self.path.view().lists.2, w.r);
            reveal(ExecutionState::is_run);
        }
        o.spec_step_facts().lemma_output(
            o.served().d(),
            o.served().pe().codecs,
            self.links(),
            o.spec_opened_plans(),
            q,
            (x.1, x.2),
        );
        lemma_rows_fit(x.0@, x.1, x.2, n);
    }

    /// What the read gives for an output: the entry of the list that `read` names.
    proof fn lemma_entry(&self, p: PathView<B, K>, last: u64, read: OutBytes, x: CollectedReadout)
        requires
            self.read_out(p, last, read) && self.plan_output_form(last, x) && x.0 == read.bytes,
        ensures
            ({
                let (e, at) = (p.lists.1[read.at@ as int], x.0.of().at);
                &&& self.path.view().lists.1.len() <= read.at@ < p.lists.1.len() && listed_read(
                    p.sides,
                    e,
                ) && e.at == at
                &&& at.step == last && at.local == 0 && at.unit == x.1.unit && x.0@ == read_bytes(
                    p.sides,
                    e,
                )
                &&& p.sides.hosts()[e.j as int].host() == DeviceId(x.1.host as nat)
            }),
    {
        reveal(ExecutionState::read_out);
        reveal(ExecutionState::plan_output_form);
        reveal(read_here);
    }
}

// ---------------------------------------------------------------- The rows of a read
/// The output rows that the plan puts at `f` are a tensor of their own, in the bytes read.
proof fn lemma_rows_fit(b: Seq<u8>, f: OutputFact, w: WordKindData, n: nat)
    requires
        rows_there(b, f, w, n, (f.n * f.width) as nat),
    ensures
        ({
            let t = read_rows(b, f, w, n);
            t.wf() && f.at + t.bytes.len() <= b.len() && t.bytes == b.subrange(
                f.at as int,
                f.at + t.bytes.len(),
            )
        }),
{
    let t = read_rows(b, f, w, n);
    let s = seq![n, f.n as nat];
    lemma_mul_is_associative(n as int, f.n as int, f.width as int);
    lemma_mul_nonnegative(n as int, f.n as int);
    lemma_mul_nonnegative(n * f.n, f.width as int);
    assert(numel(s) == n * f.n) by {
        assert(s.drop_last() =~= seq![n]);
        assert(seq![n].drop_last() =~= Seq::<nat>::empty());
        assert(numel(Seq::<nat>::empty()) == 1);
        assert(numel(seq![n]) == numel(seq![n].drop_last()) * n);
        assert(numel(s) == numel(s.drop_last()) * f.n as nat);
    }
}

// ---------------------------------------------------------------- What the readouts took in
/// What `collect` says of the oldest record of `y.0`, which owes `n` outputs, in the terms that the
/// scheduler iteration needs. `at`: the rule's output node, and what the bytes mean.
#[verifier::opaque]
spec fn readout_collected(
    y: (Readouts, Readouts),
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
) -> bool {
    let (a, b) = y;
    let new = b.emitted().skip(a.emitted().len() as int);
    &&& readouts_holds(b) && collected_more(a, b) && b.collected() == a.collected() + 1 && b.owed()
        == a.owed().skip(n as int)
    &&& b.next_number() == a.next_number() + n && a.next_number() + n <= u64::MAX && new.len() == n
        && (back is None ==> n == 0)
    &&& a.ready().is_prefix_of(b.ready()) && b.ready().len() == a.ready().len() + n
    &&& forall|i: int|
        0 <= i < n ==> b.output((a.next_number() + i) as u64) == Some(
            #[trigger] b.ready()[a.ready().len() + i],
        )
    &&& forall|r: u64, p: nat|
        r != a.collected() ==> #[trigger] b.number_at_place(r, p) == a.number_at_place(r, p)
    &&& forall|p: nat| p >= n ==> #[trigger] b.number_at_place(a.collected() as u64, p) is None
    &&& back matches Some(x) ==> {
        let t = read_rows(x.0@, x.1, x.2, n);
        &&& rows_there(x.0@, x.1, x.2, n, (x.1.n * x.1.width) as nat)
        &&& forall|i: int|
            #![trigger new[i]]
            0 <= i < n ==> {
                &&& written_for(a.owed()[i], new[i], x, at.0) && t.row(i).meaning(at.1) == Some(
                    new[i].out,
                )
                &&& b.output((a.next_number() + i) as u64) matches Some(r) && comes_as(
                    a.owed()[i],
                    t.row(i),
                    r,
                )
                &&& b.number_at_place(a.collected() as u64, i as nat) == Some(
                    (a.next_number() + i) as u64,
                )
            }
    }
}

/// **What came back** between `y.0` and `y.1`, whose last record brought `n` outputs in `back`.
#[verifier::opaque]
spec fn read_back(y: (Readouts, Readouts), n: nat, back: Option<CollectedReadout>) -> CameBack {
    let records = (y.1.collected() - y.0.collected()) as nat;
    match back {
        Some(x) => {
            let t = read_rows(x.0@, x.1, x.2, n);
            CameBack {
                records,
                outs: Seq::new(n, |i: int| t.row(i)),
                written: y.1.emitted().skip(y.0.emitted().len() as int),
                // `output_read` reads the fact, the output rows and the index of each; the batch
                // index is part of the names.
                at: Seq::new(n, |i: int| Returned { output_fact: x.1, tensor: t, output_index: i }),
            }
        },
        None => CameBack { records, outs: Seq::empty(), written: Seq::empty(), at: Seq::empty() },
    }
}

/// **What `collect` says of output `i`.**
proof fn lemma_row_back(
    y: (Readouts, Readouts),
    n: nat,
    x: CollectedReadout,
    at: (GraphNodeId, CodecEnv),
    i: int,
)
    requires
        readout_collected(y, n, Some(x), at),
        0 <= i < n,
    ensures
        ({
            let (a, b) = y;
            let (e, t) = (
                b.emitted().skip(a.emitted().len() as int)[i],
                read_rows(x.0@, x.1, x.2, n),
            );
            &&& written_for(a.owed()[i], e, x, at.0) && t.row(i).meaning(at.1) == Some(e.out)
            &&& b.output((a.next_number() + i) as u64) matches Some(r) && comes_as(
                a.owed()[i],
                t.row(i),
                r,
            )
            &&& b.number_at_place(a.collected() as u64, i as nat) == Some(
                (a.next_number() + i) as u64,
            )
        }),
        rows_there(x.0@, x.1, x.2, n, (x.1.n * x.1.width) as nat),
{
    reveal(readout_collected);
}

/// The three states of the readouts in a scheduler iteration: `r.0` before it, `r.1` once the `c`
/// records before the last were counted, which owed nothing, and `r.2` after the last record, which
/// brought `n` outputs in `back`.
spec fn three(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
) -> bool {
    &&& readouts_holds(r.0) && readouts_holds(r.1) && empty_collected(r.0, r.1, c)
    &&& r.1.flights().len() > 0 && r.1.flights()[0].output_count == n && readout_collected(
        (r.1, r.2),
        n,
        back,
        at,
    )
}

/// **The counts and the records after a scheduler iteration**, as `submission_collected` says them.
proof fn lemma_counts_since(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
)
    requires
        three(r, c, n, back, at),
    ensures
        ({
            let (x, y) = (r.0, r.2);
            &&& n <= x.owed().len() && y.collected() == x.collected() + c + 1 && y.next_record()
                == x.next_record() && y.owed() == x.owed().skip(n as int)
            &&& forall|i: int|
                0 <= i < x.owed().len() ==> ((#[trigger] x.owed()[i]).record < y.collected() <==> i
                    < n)
            &&& y.flights() == x.flights().skip((c + 1) as int) && readouts_holds(y) && y.waits()
                == x.waits()
        }),
{
    let (x, a, y) = r;
    lemma_oldest_owed(a, n);
    assert(y.collected() == a.collected() + 1 && y.flights() == a.flights().skip(1) && y.owed()
        == a.owed().skip(n as int) && readouts_holds(y) && y.waits() == a.waits()) by {
        reveal(readout_collected);
    }
    lemma_next_record(x);
    lemma_next_record(a);
    lemma_next_record(y);
    assert(x.flights().skip(c as int).skip(1) =~= x.flights().skip((c + 1) as int));
}

/// **What was written down in a scheduler iteration**, as `submission_collected` says it.
proof fn lemma_written_since(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
)
    requires
        three(r, c, n, back, at),
    ensures
        ({
            let (x, y, b) = (r.0, r.2, read_back((r.0, r.2), n, back));
            &&& b.written.len() == n && b.at.len() == n && b.outs.len() == n && b.records == c + 1
            &&& y.emitted() == x.emitted() + b.written && y.next_number() == x.next_number() + n
                && (back is None ==> n == 0)
        }),
{
    let (x, a, y) = r;
    reveal(read_back);
    let b = read_back((x, y), n, back);
    let new = y.emitted().skip(x.emitted().len() as int);
    assert(a.emitted().is_prefix_of(y.emitted()) && new.len() == n && y.collected() == a.collected()
        + 1 && y.next_number() == a.next_number() + n && (back is None ==> n == 0)) by {
        reveal(readout_collected);
    }
    assert(y.emitted() =~= x.emitted() + new);
    assert(b.written =~= new);
}

/// New output `i` waits under its number, after the older ones.
proof fn lemma_out_new(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
    i: int,
)
    requires
        three(r, c, n, back, at),
        0 <= i < n,
    ensures
        ({
            let (x, y, b) = (r.0, r.2, read_back((r.0, r.2), n, back));
            &&& y.output((x.next_number() + i) as u64) matches Some(o) && comes_as(
                x.owed()[i],
                b.outs[i],
                o,
            )
            &&& comes_as(x.owed()[i], b.outs[i], y.ready()[x.ready().len() + i])
        }),
{
    reveal(read_back);
    let (x, a, y) = r;
    let b = read_back((x, y), n, back);
    assert(back is Some && y.output((a.next_number() + i) as u64) == Some(
        y.ready()[a.ready().len() + i],
    )) by {
        reveal(readout_collected);
    }
    lemma_row_back((a, y), n, back->0, at, i);
    assert(b.outs[i] == read_rows((back->0).0@, (back->0).1, (back->0).2, n).row(i));
}

/// **The new outputs of a scheduler iteration come after the older ones**, as
/// `submission_collected` says it.
proof fn lemma_outs_new(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
)
    requires
        three(r, c, n, back, at),
    ensures
        forall|i: int|
            0 <= i < n ==> comes_as(
                r.0.owed()[i],
                read_back((r.0, r.2), n, back).outs[i],
                #[trigger] r.2.ready()[r.0.ready().len() + i],
            ),
{
    assert forall|i: int| 0 <= i < n implies comes_as(
        r.0.owed()[i],
        read_back((r.0, r.2), n, back).outs[i],
        #[trigger] r.2.ready()[r.0.ready().len() + i],
    ) by {
        lemma_out_new(r, c, n, back, at, i);
    }
}

/// **The outputs that waited before a scheduler iteration wait as they did**, and a number that was
/// not in use names only a new one.
proof fn lemma_outs_old(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
)
    requires
        three(r, c, n, back, at),
    ensures
        ({
            let (x, y) = (r.0, r.2);
            &&& y.ready().len() == x.ready().len() + n && forall|i: int|
                0 <= i < x.ready().len() ==> #[trigger] y.ready()[i] == x.ready()[i]
            &&& forall|m: u64| #[trigger] x.output(m) is Some ==> y.output(m) == x.output(m)
            &&& forall|m: u64|
                m < x.next_number() && x.output(m) is None ==> #[trigger] y.output(m) is None
        }),
{
    let (x, a, y) = r;
    assert(collected_more(a, y) && a.ready().is_prefix_of(y.ready()) && y.ready().len()
        == a.ready().len() + n) by {
        reveal(readout_collected);
    }
    assert forall|i: int| 0 <= i < x.ready().len() implies #[trigger] y.ready()[i]
        == x.ready()[i] by {
        assert(a.ready()[i] == y.ready().subrange(0, a.ready().len() as int)[i]);
    }
    assert forall|m: u64| #[trigger] x.output(m) is Some implies y.output(m) == x.output(m) by {
        assert(a.output(m) == x.output(m));
    }
    assert forall|m: u64| m < x.next_number() && x.output(m) is None implies #[trigger] y.output(
        m,
    ) is None by {
        assert(a.output(m) == x.output(m));
    }
}

/// **The notes after a scheduler iteration**, as `submission_collected` says them: they are of the
/// same steps, and the step of each new output is among them.
proof fn lemma_notes_since(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
)
    requires
        three(r, c, n, back, at),
    ensures
        notes_read(r.0.notes(), r.2.notes()),
        forall|i: int|
            0 <= i < n ==> r.2.notes().contains_key((#[trigger] r.0.owed()[i]).note.step as nat)
                && r.2.notes()[r.0.owed()[i].note.step as nat].place == r.0.owed()[i].place,
{
    let (x, a, y) = r;
    lemma_oldest_owed(a, n);
    assert(notes_read(a.notes(), y.notes())) by {
        reveal(readout_collected);
    }
    let (m0, m1, m2) = (x.notes(), a.notes(), y.notes());
    assert forall|s: nat| #[trigger] m2.contains_key(s) == m0.contains_key(s) by {
        assert(m1.contains_key(s) == m0.contains_key(s));
    }
    assert forall|s: nat| m0.contains_key(s) implies ({
        let (o, m) = (m0[s], #[trigger] m2[s]);
        &&& m.record == o.record && m.req == o.req && m.place == o.place
        &&& o.read is Some ==> m == o
    }) by {
        assert(m1.contains_key(s) && m1[s].record == m0[s].record);
    }
    assert forall|i: int| 0 <= i < n implies m2.contains_key(
        (#[trigger] x.owed()[i]).note.step as nat,
    ) && m2[x.owed()[i].note.step as nat].place == x.owed()[i].place by {
        let s = x.owed()[i].note.step as nat;
        assert(m1.contains_key(s) && m2[s].place == m1[s].place);
    }
}

/// **The names after a scheduler iteration**, as `submission_collected` says them, record by
/// record. Before a record is collected it has none. After the scheduler iteration an update still
/// has none, and the last record has one for each output.
proof fn lemma_names_since(
    r: (Readouts, Readouts, Readouts),
    c: nat,
    n: nat,
    back: Option<CollectedReadout>,
    at: (GraphNodeId, CodecEnv),
)
    requires
        three(r, c, n, back, at),
    ensures
        ({
            let (x, y) = (r.0, r.2);
            forall|k: u64, p: nat|
                (#[trigger] y.number_at_place(k, p)) == if x.collected() <= k < y.collected() {
                    if exists|i: int| 0 <= i < n && #[trigger] owed_at(x.owed(), i, k, p) {
                        Some(
                            (x.next_number() + choose|i: int|
                                0 <= i < n && #[trigger] owed_at(x.owed(), i, k, p)) as u64,
                        )
                    } else {
                        None
                    }
                } else {
                    x.number_at_place(k, p)
                }
        }),
{
    let (x, a, y) = r;
    lemma_seen(a);
    lemma_oldest_owed(a, n);
    reveal(readout_collected);
    assert forall|k: u64, p: nat|
        (#[trigger] y.number_at_place(k, p)) == if x.collected() <= k < y.collected() {
            if exists|i: int| 0 <= i < n && #[trigger] owed_at(x.owed(), i, k, p) {
                Some(
                    (x.next_number() + choose|i: int|
                        0 <= i < n && #[trigger] owed_at(x.owed(), i, k, p)) as u64,
                )
            } else {
                None
            }
        } else {
            x.number_at_place(k, p)
        } by {
        assert(a.number_at_place(k, p) == x.number_at_place(k, p));
        if k == a.collected() {
            assert(a.collected() as u64 == k);
            if p < n {
                lemma_row_back((a, y), n, back->0, at, p as int);
                assert(x.owed()[p as int].record == k && x.owed()[p as int].place == p);
                assert(owed_at(x.owed(), p as int, k, p));
                let i = choose|i: int| 0 <= i < n && #[trigger] owed_at(x.owed(), i, k, p);
                assert(x.owed()[i].place == i);
            } else {
                assert forall|i: int| 0 <= i < n implies !#[trigger] owed_at(x.owed(), i, k, p) by {
                    assert(x.owed()[i].place == i);
                }
            }
        } else if x.collected() <= k < y.collected() {
            if x.number_at_place(k, p) is Some {
                lemma_name_waits(x, k, p);
            }
            assert forall|i: int| 0 <= i < n implies !#[trigger] owed_at(x.owed(), i, k, p) by {
                assert(x.owed()[i].record == a.collected());
            }
        }
    }
}

} // verus!
