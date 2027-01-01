//! **Names and delivers outputs** ([`ExecutionState::readback`], [`ExecutionState::deliver`]), and
//! notes how a request ended. A delivery is one turn (`steps::deliver::handed`). A refused delivery
//! is another kind of turn, and so is naming an output (`readouts_kept`).
#[cfg(verus_keep_ghost)]
use super::proved::handed::lemma_put_back_all;
#[cfg(verus_keep_ghost)]
use super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::calls::{names_apart, indices_name_outputs};
#[cfg(verus_keep_ghost)]
use super::grown::lemma_grew_same;
use super::names::*;
#[cfg(verus_keep_ghost)]
use super::proved::handed::lemma_same_reqs;
#[cfg(verus_keep_ghost)]
use super::steps::{deliver::*, quiet::lemma_small_holds, run::SessionTransition};
use super::*;
use coral_runtime_execution::session::control::deliver::{DeliveryReport, Readout};
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    deliver::{
        candidates::{readout_proved, not_delivered, same_request_and_record},
        places::{each_placed, lemma_placed_part, out_reqs, placed_for, places_cover},
    },
    for_session::{only_outputs, emitter_extended},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::{
    request_end_recorded, next_branches_have_outputs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::Outputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{
    collect::{same_ready, all_distinct},
    emit::outputs_right,
    lemma_given_waits, lemma_name_waits, lemma_next_record, lemma_output_waits,
    lemma_ready_collected,
    notes::ready_reqs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use coral_collections::few::{Few, FewOwned};
use coral_runtime_plugin::plugin::step_rule::Branch;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::Delivered;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;

verus! {

/// The outputs that wait in `y` waited in `x`, if each number that names an output in `y` names the
/// same one in `x`.
proof fn lemma_ready_from(x: Readouts, y: Readouts)
    requires
        readouts_holds(x) && readouts_holds(y),
        forall|n: u64| (#[trigger] y.output(n)) is Some ==> y.output(n) == x.output(n),
    ensures
        forall|i: int| 0 <= i < y.ready().len() ==> x.ready().contains(#[trigger] y.ready()[i]),
{
    assert forall|i: int| 0 <= i < y.ready().len() implies x.ready().contains(
        #[trigger] y.ready()[i],
    ) by {
        lemma_ready_collected(y, i);
        lemma_output_waits(x, y.numbers()[i].0);
    }
}

/// A list with outputs of request `q` alone counts for `q` as many outputs as it has entries.
proof fn lemma_all_of_one(q: ReqId, outs: Seq<Readout>)
    requires
        forall|i: int| 0 <= i < outs.len() ==> (#[trigger] outs[i]).note.req == q,
    ensures
        ready_reqs(outs).count(q) == outs.len(),
    decreases outs.len(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let reqs = Seq::new(outs.len(), |i: int| outs[i].note.req);
    if outs.len() == 0 {
        assert(reqs.to_multiset().len() == 0);
    } else {
        let less = outs.drop_last();
        lemma_all_of_one(q, less);
        assert(reqs =~= Seq::new(less.len(), |i: int| less[i].note.req).push(q));
    }
}

/// The steps of the outputs of a delivery: that of the first one, and a list for the others, which
/// is empty for a delivery of one output.
struct StepList {
    /// The first output's.
    first: usize,
    /// The others', in their order.
    rest: Vec<usize>,
}

impl StepList {
    /// All of them.
    closed spec fn all(&self) -> Seq<usize> {
        seq![self.first] + self.rest@
    }

    /// The step of output `i`.
    fn at(&self, i: usize) -> (s: Option<usize>)
        ensures
            s == if i < self.all().len() {
                Some(self.all()[i as int])
            } else {
                None
            },
    {
        if i == 0 {
            Some(self.first)
        } else if i - 1 < self.rest.len() {
            Some(self.rest[i - 1])
        } else {
            None
        }
    }
}

/// `x` is the number and the step of an output that the request may go on from. The delivery was of
/// the outputs `numbers`, with the steps `steps`, and named it in `next`.
spec fn named_next(
    x: (u64, usize),
    numbers: Seq<u64>,
    steps: Seq<usize>,
    next: Seq<Branch>,
) -> bool {
    exists|j: int|
        0 <= j < next.len() && (#[trigger] next[j]).candidate < numbers.len() && x == (
            numbers[next[j].candidate as int],
            steps[next[j].candidate as int],
        )
}

/// `places` are the indices in `numbers` of the outputs that `g` lists, in order.
spec fn places_match_outputs(places: Seq<u32>, numbers: Seq<u64>, g: Seq<(u64, usize)>) -> bool {
    &&& places.len() == g.len()
    &&& forall|i: int|
        0 <= i < g.len() ==> (#[trigger] places[i]) < numbers.len() && g[i].0
            == numbers[places[i] as int]
}

/// Every entry of `g` is such an output, and there are entries only if the delivery kept a step
/// (`any`).
spec fn all_named_next(
    g: Seq<(u64, usize)>,
    numbers: Seq<u64>,
    steps: Seq<usize>,
    next: Seq<Branch>,
    any: bool,
) -> bool {
    forall|i: int| 0 <= i < g.len() ==> any && named_next(#[trigger] g[i], numbers, steps, next)
}

/// **What is noted of a delivery names what the engine holds**: each entry of `g` is the number of
/// an output that was delivered, with a step that the request goes on from
/// (`next_branches_have_outputs`).
proof fn lemma_next_noted(
    g: Seq<(u64, usize)>,
    numbers: Seq<u64>,
    steps: Seq<usize>,
    outs: Seq<Readout>,
    table: Outputs,
    q: ReqId,
    d: DeliveryReport,
)
    requires
        all_named_next(g, numbers, steps, d.next@, d.kept),
        next_branches_have_outputs(table, q, outs, d) && !d.ended,
        numbers.len() == outs.len() && steps.len() == outs.len(),
        forall|i: int| 0 <= i < outs.len() ==> #[trigger] steps[i] == outs[i].note.step,
    ensures
        forall|i: int|
            0 <= i < g.len() ==> numbers.contains((#[trigger] g[i]).0) && table.of_step(
                q,
                StepId(g[i].1 as nat),
            ) is Some,
{
    assert forall|i: int| 0 <= i < g.len() implies numbers.contains((#[trigger] g[i]).0)
        && table.of_step(q, StepId(g[i].1 as nat)) is Some by {
        assert(named_next(g[i], numbers, steps, d.next@));
        let j = choose|j: int|
            0 <= j < d.next@.len() && (#[trigger] d.next@[j]).candidate < numbers.len() && g[i] == (
                numbers[d.next@[j].candidate as int],
                steps[d.next@[j].candidate as int],
            );
        let k = d.next@[j].candidate as int;
        assert(numbers.contains(numbers[k]) && steps[k] == outs[k].note.step);
    }
}

/// **What `note_end` leaves is right** for request `q`, which ended with `how` and is no longer
/// served.
pub(super) proof fn lemma_end_noted<S, W>(
    ends: (Seq<(u64, End)>, Seq<(u64, End)>),
    begun: (Map<u64, usize>, Map<u64, usize>),
    emit: Emitter<S, W>,
    reads: Readouts,
    q: ReqId,
    how: End,
)
    requires
        ends.1 == ends.0.push((q.0, how)) && begun.1 == begun.0.remove(q.0),
        emit.end_of(q) == Some(how) && !emit.request_is_served(q),
    ensures
        request_ends_updated(ends.0, ends.1, emit, reads, q) && first_output_steps_updated(
            begun.0,
            begun.1,
            emit,
            q,
        ),
{
    let (a, b) = ends;
    assert forall|i: int| 0 <= i < b.len() implies a.contains(#[trigger] b[i]) || b[i].0 == q.0
        && emit.end_of(q) == Some(b[i].1) by {
        if i < a.len() {
            assert(a[i] == b[i]);
        }
    }
    assert forall|i: int| 0 <= i < a.len() implies b.contains(#[trigger] a[i]) by {
        assert(b[i] == a[i]);
    }
    assert(b[a.len() as int].0 == q.0);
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
    /// **The readouts have what they had** (`readouts_kept`): what a refused delivery and the
    /// naming of an output have in common.
    proof fn lemma_put_back_holds(&self, old: Self, w: Served)
        requires
            old.holds() && old.is_run(w),
            readouts_kept(SessionTransition { old, new: *self, w, w2: w }),
        ensures
            self.holds() && self.grew(&old) && self.no_new_step(&old) && self.same_clients(&old),
    {
        let t = SessionTransition { old, new: *self, w, w2: w };
        lemma_put_back_all(t);
        lemma_small_holds::<P, L, R, F, B, K, W>(t);
        reveal(readouts_kept);
    }

    /// **A state that a call left alone** satisfies all that a refusal promises.
    pub(super) proof fn lemma_left_alone(&self)
        requires
            self.holds(),
        ensures
            self.grew(self) && self.unchanged(self) && self.no_new_step(self) && self.same_clients(
                self,
            ),
    {
        lemma_grew_same(*self);
        Emitter::lemma_extends_refl(&self.delivery.emitter());
    }

    /// **Returns the name of the output that `p` names**, once: the name `p` is used up.
    pub(super) fn readback(&mut self, p: PendingOutputName) -> (r: Result<HostOutputName, CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).readback_right(&*old(self), p, r) && final(self).handle == old(self).handle
                && final(self).own == old(self).own,
    {
        proof {
            reveal(ExecutionState::readback_right);
        }
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        proof {
            self.lemma_left_alone();
        }
        self.check_runs()?;
        let other = p.session != self.session_num;
        if other {
            return Err(CallErr::Refused(CallRefusal::OtherSession));
        }
        proof {
            reveal(ExecutionState::state_holds);
            reveal(numbers_right);
        }
        // A record that was never submitted has no output to wait for.
        let never = p.record >= self.path.next_record();
        if never {
            return Err(CallErr::Refused(CallRefusal::NotLive));
        }
        match self.reads.readback(p.record, p.index) {
            Ok(number) => {
                proof {
                    let (x, y, place) = (old.reads, self.reads, p.index as nat);
                    lemma_name_waits(x, p.record, place);
                    lemma_next_record(x);
                    lemma_next_record(y);
                    assert(readouts_kept(SessionTransition { old, new: *self, w, w2: w })) by {
                        reveal(ExecutionState::run_holds);
                        reveal(engine_right);
                        reveal(delivery_right);
                        lemma_ready_from(x, y);
                        reveal(readouts_kept);
                    }
                    self.lemma_put_back_holds(old, w);
                    Emitter::lemma_extends_refl(&old.delivery.emitter());
                    assert(x.number_at_place(p.record, place) == Some(number));
                    reveal(places_named);
                }
                Ok(HostOutputName { session: self.session_num, number })
            },
            Err(why) => {
                assert(*self == old);
                Err(CallErr::Refused(why))
            },
        }
    }

    /// The numbers of `ids`. `None`: one of the names is another session's.
    fn numbers_of(&self, ids: &[HostOutputName]) -> (r: Option<Few<u64>>)
        ensures
            r is None == self.other_ids(ids@),
            r matches Some(v) ==> v@.len() == ids@.len() && forall|i: int|
                0 <= i < ids@.len() ==> #[trigger] v@[i] == ids@[i].number,
    {
        let mut v: Few<u64> = Few::new();
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                i <= ids@.len() && v@.len() == i,
                forall|j: int|
                    0 <= j < i ==> (#[trigger] ids@[j]).session == self.session_num && v@[j]
                        == ids@[j].number,
            decreases ids@.len() - i,
        {
            let other = ids[i].session != self.session_num;
            if other {
                assert(ids@[i as int].session != self.session_num);
                return None;
            }
            v.push(ids[i].number);
            i += 1;
        }
        Some(v)
    }

    /// Notes how request `q` ended, for as long as an output of it is owed or waits. The outputs
    /// that it was given last are no longer names to go on from.
    pub(super) fn note_end(&mut self, q: u64, how: End)
        ensures
            *final(self) == (ExecutionState {
                gave: final(self).gave,
                begun: final(self).begun,
                ends: final(self).ends,
                ..*old(self)
            }),
            final(self).gave@ == old(self).gave@.remove(q) && final(self).begun@ == old(
                self,
            ).begun@.remove(q),
            final(self).ends@ == old(self).ends@.push((q, how)),
    {
        let _ = self.gave.remove(&q);
        let _ = self.begun.remove(&q);
        self.ends.push((q, how));
    }

    /// How request `q` ended. There is always a note for a request that is over and has an output
    /// that waits.
    fn end_noted(&self, q: u64) -> (how: Option<End>)
        ensures
            match how {
                Some(h) => exists|i: int|
                    0 <= i < self.ends@.len() && #[trigger] self.ends@[i] == (q, h),
                None => forall|i: int|
                    0 <= i < self.ends@.len() ==> (#[trigger] self.ends@[i]).0 != q,
            },
    {
        let mut i: usize = 0;
        while i < self.ends.len()
            invariant
                i <= self.ends@.len() && forall|j: int|
                    0 <= j < i ==> (#[trigger] self.ends@[j]).0 != q,
            decreases self.ends@.len() - i,
        {
            if self.ends[i].0 == q {
                return Some(self.ends[i].1);
            }
            i += 1;
        }
        None
    }

    /// Notes what request `q` may go on from: of the outputs `numbers`, with the steps `steps`,
    /// those that the delivery named in `next`. A delivery that kept no step (`any` is false) names
    /// none. Returns their indices in `numbers`.
    fn note_continuation_outputs(
        &mut self,
        q: u64,
        numbers: &[u64],
        steps: &StepList,
        next: &[Branch],
        any: bool,
    ) -> (places: Few<u32>)
        requires
            steps.all().len() == numbers@.len(),
        ensures
            places_match_outputs(places@, numbers@, final(self).gave@[q]@),
            *final(self) == (ExecutionState { gave: final(self).gave, ..*old(self) }),
            final(self).gave@.remove(q) == old(self).gave@.remove(q)
                && final(self).gave@.contains_key(q),
            all_named_next(final(self).gave@[q]@, numbers@, steps.all(), next@, any),
    {
        let ghost before = self.gave@;
        // The request's old list, to be emptied and used again, so a delivery allocates no new one.
        let mut gave: Vec<(u64, usize)> = match self.gave.remove(&q) {
            Some(last) => last,
            None => Vec::with_capacity(next.len()),
        };
        gave.clear();
        let mut places: Few<u32> = Few::new();
        let mut i: usize = 0;
        while any && i < next.len()
            invariant
                i <= next@.len() && steps.all().len() == numbers@.len(),
                all_named_next(gave@, numbers@, steps.all(), next@, any),
                places_match_outputs(places@, numbers@, gave@),
            decreases next@.len() - i,
        {
            let ghost g0 = gave@;
            let j = next[i].candidate as usize;
            if let (true, Some(step)) = (j < numbers.len(), steps.at(j)) {
                gave.push((numbers[j], step));
                places.push(next[i].candidate);
                proof {
                    assert(next@[i as int].candidate == j);
                    assert forall|a: int| 0 <= a < gave@.len() implies any && named_next(
                        #[trigger] gave@[a],
                        numbers@,
                        steps.all(),
                        next@,
                    ) by {
                        if a < g0.len() {
                            assert(gave@[a] == g0[a]);
                        } else {
                            assert(gave@[a] == (
                                numbers@[next@[i as int].candidate as int],
                                steps.all()[next@[i as int].candidate as int],
                            ));
                        }
                    }
                }
            }
            i += 1;
        }
        let ghost g = gave@;
        self.gave.insert(q, gave);
        proof {
            assert(self.gave@.remove(q) =~= before.remove(q));
            assert(self.gave@[q]@ == g);
        }
        places
    }

    /// The steps of `outs`, and whether all are of request `q`.
    fn steps_of(outs: &[Readout], q: u64) -> (r: (StepList, bool))
        requires
            outs@.len() > 0,
        ensures
            r.0.all().len() == outs@.len() && forall|i: int|
                0 <= i < outs@.len() ==> #[trigger] r.0.all()[i] == outs@[i].note.step,
            r.1 == forall|i: int| 0 <= i < outs@.len() ==> (#[trigger] outs@[i]).note.req.0 == q,
    {
        let mut steps = StepList {
            first: outs[0].note.step,
            rest: Vec::with_capacity(outs.len() - 1),
        };
        let mut mine = outs[0].note.req.0 == q;
        let mut i: usize = 1;
        while i < outs.len()
            invariant
                1 <= i <= outs@.len() && steps.all().len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] steps.all()[j] == outs@[j].note.step,
                mine == forall|j: int| 0 <= j < i ==> (#[trigger] outs@[j]).note.req.0 == q,
            decreases outs@.len() - i,
        {
            let ghost before = steps.all();
            let same = outs[i].note.req.0 == q;
            assert(same == (outs@[i as int].note.req.0 == q));
            mine = mine && same;
            steps.rest.push(outs[i].note.step);
            assert(steps.all() =~= before.push(outs@[i as int].note.step));
            i += 1;
        }
        (steps, mine)
    }

    /// Puts the outputs of a refused delivery back. The engine and the emitter are as before.
    fn give_back(
        &mut self,
        numbers: &[u64],
        outs: FewOwned<Readout>,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
    )
        requires
            was.holds() && was.is_run(w) && was.running() && readouts_holds(was.reads),
            *old(self) == (ExecutionState {
                reads: old(self).reads,
                handle: old(self).handle,
                delivery: old(self).delivery,
                ..was
            }),
            old(self).taken_out(was, numbers@, outs@),
            only_outputs(was.handle, old(self).handle),
            old(self).handle.outputs().table() == was.handle.outputs().table(),
            old(self).delivery.emitter() == was.delivery.emitter() && old(self).delivery.history()
                == was.delivery.history(),
            old(self).delivery.inv(
                &old(self).handle.outputs(),
                &old(self).handle.rule(),
                was.handle.steps().schema(),
                was.stitched(w),
            ),
        ensures
            final(self).holds() && final(self).grew(&was) && final(self).unchanged(&was)
                && final(self).no_new_step(&was) && final(self).same_clients(&was),
    {
        self.reads.put_back(numbers, outs, Ghost(was.reads));
        proof {
            let (x, y) = (was.reads, self.reads);
            assert(readouts_holds(x)) by {
                was.lemma_readouts_holds();
            }
            assert(readouts_kept(SessionTransition { old: was, new: *self, w, w2: w })) by {
                lemma_next_record(x);
                lemma_next_record(y);
                lemma_ready_from(x, y);
                reveal(readouts_kept);
            }
            self.lemma_put_back_holds(was, w);
            Emitter::lemma_extends_refl(&was.delivery.emitter());
        }
    }

    /// The outputs `outs`, which waited in `old` under `ids`, are out of the readouts, and nothing
    /// else of those is different (`ReadoutCalls::take`).
    closed spec fn taken_out(&self, old: Self, ids: Seq<u64>, outs: Seq<Readout>) -> bool {
        let (a, b) = (old.reads, self.reads);
        &&& readouts_holds(b) && ids.len() > 0 && all_distinct(ids) && outs.len() == ids.len()
        &&& forall|i: int|
            0 <= i < ids.len() ==> a.given(#[trigger] ids[i]) && a.output(ids[i]) == Some(outs[i])
        &&& forall|i: int|
            0 <= i < outs.len() ==> (#[trigger] outs[i]).note.req == outs[0].note.req
                && outs[i].invocation == outs[0].invocation
        &&& forall|x: u64| #[trigger] b.given(x) == (a.given(x) && !ids.contains(x))
        &&& forall|r: u64, p: nat| #[trigger] b.number_at_place(r, p) == a.number_at_place(r, p)
        &&& forall|x: u64| #[trigger]
            b.output(x) == if ids.contains(x) {
                None
            } else {
                a.output(x)
            }
        &&& a.waits() == b.waits().add(ready_reqs(outs))
        &&& b.collected() == a.collected() && b.flights() == a.flights() && b.owed() == a.owed()
        &&& b.emitted() == a.emitted() && b.notes() == a.notes() && b.next_number()
            == a.next_number()
    }

    /// What a successful delivery of `outs` did to the engine and the queues
    /// (`EngineHandle::deliver_record_outputs`), from the state `old`.
    closed spec fn delivery_applied(&self, old: Self, outs: Seq<Readout>, w: Served) -> bool {
        let (h0, h1, d0, d1, q) = (
            old.handle,
            self.handle,
            old.delivery,
            self.delivery,
            outs[0].note.req,
        );
        &&& only_outputs(h0, h1) && d1.inv(
            &h1.outputs(),
            &h1.rule(),
            h1.steps().schema(),
            old.stitched(w),
        ) && emitter_extended(d0.emitter(), d1.emitter())
        &&& forall|p: ReqId|
            p != q ==> #[trigger] d1.emitter().request_is_served(p)
                == d0.emitter().request_is_served(p)
        &&& d0.history().is_prefix_of(d1.history()) && h1.outputs().table().remove(q.0)
            == h0.outputs().table().remove(q.0)
        &&& forall|m: Multiset<ReqId>| #[trigger]
            each_placed(d0.emitter(), m.add(out_reqs(outs))) ==> each_placed(d1.emitter(), m)
        &&& forall|m: Multiset<ReqId>| #[trigger]
            places_cover(d0.emitter(), m.add(out_reqs(outs))) ==> places_cover(d1.emitter(), m)
    }

    /// The names `ids` have the numbers `v`. The names differ when the numbers do, and a name whose
    /// number was not given out names nothing that waits.
    proof fn lemma_names(&self, ids: Seq<HostOutputName>, v: Seq<u64>)
        requires
            v.len() == ids.len() && !self.other_ids(ids),
            forall|i: int| 0 <= i < ids.len() ==> #[trigger] v[i] == ids[i].number,
        ensures
            names_apart(ids) == all_distinct(v),
            (exists|i: int| 0 <= i < ids.len() && self.waiting(#[trigger] ids[i]) is None) == (
            exists|i: int| 0 <= i < v.len() && !self.reads.given(#[trigger] v[i])),
    {
        assert forall|i: int| 0 <= i < ids.len() implies (self.waiting(#[trigger] ids[i]) is None)
            == !self.reads.given(v[i]) by {
            assert(v[i] == ids[i].number && ids[i].session == self.session_num);
            if self.reads.given(v[i]) {
                lemma_given_waits(self.reads, v[i]);
            }
        }
        if exists|i: int| 0 <= i < v.len() && !self.reads.given(#[trigger] v[i]) {
            let i = choose|i: int| 0 <= i < v.len() && !self.reads.given(#[trigger] v[i]);
            assert(self.waiting(ids[i]) is None);
        }
        if names_apart(ids) {
            assert forall|i: int, j: int| 0 <= i < j < v.len() implies #[trigger] v[i]
                != #[trigger] v[j] by {
                assert(ids[i].number != ids[j].number);
            }
        }
        if all_distinct(v) {
            assert forall|i: int, j: int| 0 <= i < j < ids.len() implies (#[trigger] ids[i]).number
                != (#[trigger] ids[j]).number by {
                assert(v[i] != v[j]);
            }
        }
    }

    /// The outputs that wait under the names `ids` are not all of request `q` and of one record.
    proof fn lemma_mixed(&self, q: ReqName, ids: Seq<HostOutputName>, v: Seq<u64>, i: int)
        requires
            self.running() && q.session == self.session_num && !self.other_ids(ids),
            v.len() == ids.len() && all_distinct(v),
            forall|i: int| 0 <= i < ids.len() ==> #[trigger] v[i] == ids[i].number,
            forall|i: int|
                0 <= i < v.len() ==> self.reads.given(#[trigger] v[i]) && self.reads.output(
                    v[i],
                ) is Some,
            0 <= i < v.len(),
            self.reads.output(v[i])->0.note.req != ReqId(q.number) || self.reads.output(
                v[i],
            )->0.invocation != self.reads.output(v[0])->0.invocation,
        ensures
            self.deliver_refusal(q, ids) == Some(CallRefusal::MixedOutputs),
    {
        self.lemma_names(ids, v);
        assert(ids[i].session == self.session_num && ids[0].session == self.session_num);
        assert(v[i] == ids[i].number && v[0] == ids[0].number);
        assert(self.waiting(ids[i])->0.req != ReqId(q.number) || self.waiting(ids[i])->0.record
            != self.waiting(ids[0])->0.record);
    }

    /// The same for the outputs `outs` that `take` found under the names, if one of them is not of
    /// request `q`.
    proof fn lemma_not_mine(
        &self,
        q: ReqName,
        ids: Seq<HostOutputName>,
        v: Seq<u64>,
        outs: Seq<Readout>,
    )
        requires
            self.running() && q.session == self.session_num && !self.other_ids(ids),
            v.len() == ids.len() && all_distinct(v) && outs.len() == v.len(),
            forall|i: int| 0 <= i < ids.len() ==> #[trigger] v[i] == ids[i].number,
            forall|i: int|
                0 <= i < v.len() ==> self.reads.given(#[trigger] v[i]) && self.reads.output(v[i])
                    == Some(outs[i]),
            exists|i: int| 0 <= i < outs.len() && (#[trigger] outs[i]).note.req.0 != q.number,
        ensures
            self.deliver_refusal(q, ids) == Some(CallRefusal::MixedOutputs),
    {
        let i = choose|i: int| 0 <= i < outs.len() && (#[trigger] outs[i]).note.req.0 != q.number;
        assert(self.reads.output(v[i]) == Some(outs[i]));
        self.lemma_mixed(q, ids, v, i);
    }

    /// What request `q` still waits for when the outputs `outs` were taken out: all that it waited
    /// for but these.
    proof fn lemma_left_over(&self, after: Self, q: ReqId, ids: Seq<u64>, outs: Seq<Readout>)
        requires
            after.taken_out(*self, ids, outs) && outs[0].note.req == q,
        ensures
            self.reads.waits().count(q) == after.reads.waits().count(q) + ids.len(),
    {
        lemma_all_of_one(q, outs);
    }

    /// The outputs `outs` that `take` found under the names `ids` are of request `q` and of one
    /// record. Then the names give at most one reason to refuse: some of the record's outputs are
    /// left out.
    proof fn lemma_fits(
        &self,
        q: ReqName,
        ids: Seq<HostOutputName>,
        v: Seq<u64>,
        outs: Seq<Readout>,
    )
        requires
            self.running() && q.session == self.session_num && !self.other_ids(ids),
            v.len() == ids.len() && v.len() > 0 && all_distinct(v) && outs.len() == v.len(),
            forall|i: int| 0 <= i < ids.len() ==> #[trigger] v[i] == ids[i].number,
            forall|i: int|
                0 <= i < v.len() ==> self.reads.given(#[trigger] v[i]) && self.reads.output(v[i])
                    == Some(outs[i]),
            forall|i: int|
                0 <= i < outs.len() ==> (#[trigger] outs[i]).note.req == ReqId(q.number)
                    && outs[i].invocation == outs[0].invocation,
        ensures
            self.deliver_refusal(q, ids) == if self.handle.rule().width() > 1
                && self.reads.waits().count(ReqId(q.number)) != ids.len() {
                Some(CallRefusal::BadBinding)
            } else {
                None
            },
    {
        self.lemma_names(ids, v);
        assert forall|i: int| 0 <= i < ids.len() implies self.waiting(#[trigger] ids[i])->0.req
            == ReqId(q.number) && self.waiting(ids[i])->0.record == outs[0].invocation.0 by {
            assert(v[i] == ids[i].number && ids[i].session == self.session_num);
            assert(outs[i].note.req == ReqId(q.number));
        }
    }

    /// **`take` refuses for the reason that the names give** (`deliver_refusal`).
    proof fn lemma_take_refused(
        &self,
        q: ReqName,
        ids: Seq<HostOutputName>,
        v: Seq<u64>,
        why: CallRefusal,
    )
        requires
            self.running() && q.session == self.session_num && !self.other_ids(ids),
            v.len() == ids.len(),
            forall|i: int| 0 <= i < ids.len() ==> #[trigger] v[i] == ids[i].number,
            why == if !all_distinct(v) {
                CallRefusal::OutputNamedTwice
            } else if exists|i: int| 0 <= i < v.len() && !self.reads.given(#[trigger] v[i]) {
                CallRefusal::NotLive
            } else if v.len() == 0 {
                CallRefusal::Empty
            } else {
                CallRefusal::MixedOutputs
            },
            why is MixedOutputs ==> exists|i: int|
                0 <= i < v.len() && ((self.reads.output(#[trigger] v[i])->0).note.req != (
                self.reads.output(v[0])->0).note.req || (self.reads.output(v[i])->0).invocation != (
                self.reads.output(v[0])->0).invocation),
        ensures
            self.deliver_refusal(q, ids) == Some(why),
    {
        self.lemma_names(ids, v);
        if why is MixedOutputs {
            let x = self.reads;
            assert forall|i: int| 0 <= i < v.len() implies x.given(#[trigger] v[i]) && x.output(
                v[i],
            ) is Some by {
                lemma_given_waits(x, v[i]);
            }
            let i = choose|i: int|
                0 <= i < v.len() && ((x.output(#[trigger] v[i])->0).note.req != (x.output(
                    v[0],
                )->0).note.req || (x.output(v[i])->0).invocation != (x.output(v[0])->0).invocation);
            if x.output(v[i])->0.note.req != ReqId(q.number) || x.output(v[i])->0.invocation
                != x.output(v[0])->0.invocation {
                self.lemma_mixed(q, ids, v, i);
            } else {
                self.lemma_mixed(q, ids, v, 0);
            }
        }
    }

    /// **What the invariant gives a delivery**, spelled out.
    proof fn lemma_engine_fits(&self, w: Served)
        requires
            self.state_holds() && self.run_holds(w),
        ensures
            only_outputs(self.handle, self.handle) && readouts_holds(self.reads),
            self.delivery.inv(
                &self.handle.outputs(),
                &self.handle.rule(),
                self.handle.steps().schema(),
                self.stitched(w),
            ),
    {
        self.lemma_readouts_holds();
        self.lemma_engine_right();
        reveal(ExecutionState::run_holds);
        reveal(engine_right);
        reveal(delivery_right);
    }

    /// **The outputs taken may be delivered**: each came back from its own step, and its request
    /// has a place for it.
    proof fn lemma_may_deliver(&self, old: Self, ids: Seq<u64>, outs: Seq<Readout>, w: Served)
        requires
            old.state_holds() && old.run_holds(w),
            self.taken_out(old, ids, outs),
        ensures
            forall|j: int|
                0 <= j < outs.len() ==> readout_proved(
                    SeenOutputs {
                        served: old.stitched(w),
                        links: R::links(old.handle.rule().words()),
                        schema: old.handle.steps().schema(),
                    },
                    #[trigger] outs[j],
                ),
            placed_for(old.delivery.emitter(), out_reqs(outs)),
    {
        let v = SeenOutputs {
            served: old.stitched(w),
            links: R::links(old.handle.rule().words()),
            schema: old.handle.steps().schema(),
        };
        old.lemma_readouts_holds();
        old.lemma_engine_right();
        old.lemma_places_right();
        assert(old.handle.rule() == old.path.startup().step_rule()) by {
            reveal(engine_right);
        }
        assert(outputs_right(old.reads, v)) by {
            reveal(ExecutionState::run_holds);
        }
        assert forall|j: int| 0 <= j < outs.len() implies readout_proved(v, #[trigger] outs[j]) by {
            assert(old.reads.output(ids[j]) == Some(outs[j]));
            lemma_output_waits(old.reads, ids[j]);
            let i = choose|i: int|
                0 <= i < old.reads.ready().len() && old.reads.ready()[i] == outs[j];
            assert(readout_proved(v, old.reads.ready()[i])) by {
                reveal(outputs_right);
            }
        }
        lemma_same_reqs(outs);
        assert(places_cover(old.delivery.emitter(), self.reads.waits().add(out_reqs(outs)))) by {
            reveal(places_right);
        }
        lemma_placed_part(old.delivery.emitter(), self.reads.waits(), out_reqs(outs));
    }

    /// **A delivery to a request that was over changes no note**: how the request ended is noted
    /// already, and nothing is noted of what the delivery gave.
    proof fn lemma_late(&self, old: Self, ids: Seq<u64>, outs: Seq<Readout>, w: Served)
        requires
            old.state_holds() && old.run_holds(w),
            self.taken_out(old, ids, outs) && self.delivery_applied(old, outs, w),
            !old.live(outs[0].note.req) && !self.live(outs[0].note.req),
            self.gave == old.gave && self.begun == old.begun && self.ends == old.ends,
        ensures
            old.reads.waits().count(outs[0].note.req) > 0,
            request_ends_updated(
                old.ends@,
                self.ends@,
                self.delivery.emitter(),
                self.reads,
                outs[0].note.req,
            ),
            first_output_steps_updated(
                old.begun@,
                self.begun@,
                self.delivery.emitter(),
                outs[0].note.req,
            ),
            continuation_outputs_updated(
                old.gave@,
                self.gave@,
                ids,
                outs[0].note.req,
                |s: StepId| self.handle.outputs().of_step(outs[0].note.req, s) is Some,
            ),
    {
        broadcast use vstd::seq_lib::group_to_multiset_ensures;

        let (q, x, y, e0) = (outs[0].note.req, old.reads, self.reads, old.delivery.emitter());
        old.lemma_ends_right();
        old.lemma_begun_right();
        old.lemma_gave_right();
        let reqs = Seq::new(outs.len(), |i: int| outs[i].note.req);
        assert(outs.len() > 0 && reqs.len() == outs.len());
        assert(reqs[0] == q);
        assert(reqs.contains(reqs[0]));
        assert(ready_reqs(outs).count(q) > 0);
        assert(x.waits().count(q) == y.waits().count(q) + ready_reqs(outs).count(q));
        assert(exists|i: int| 0 <= i < old.ends@.len() && (#[trigger] old.ends@[i]).0 == q.0) by {
            reveal(ends_right);
        }
        assert(old.begun@.remove(q.0) =~= old.begun@) by {
            reveal(begun_right);
            assert(ReqId(q.0) == q);
        }
        if old.gave@.contains_key(q.0) && old.gave@[q.0]@.len() > 0 {
            let z = old.gave@[q.0]@[0];
            assert(old.handle.outputs().of_step(ReqId(q.0), StepId(z.1 as nat)) is Some) by {
                reveal(gave_right);
            }
            let _ = old.handle.outputs().lemma_branch_of(ReqId(q.0), StepId(z.1 as nat));
            reveal(ExecutionState::run_holds);
            reveal(delivery_right);
            old.delivery.lemma_table_live::<L::Ops, R>(
                &old.handle.outputs(),
                &old.handle.rule(),
                old.handle.steps().schema(),
                old.stitched(w),
                q,
            );
        }
    }

    /// **Notes what a delivery left** of request `q`: how it ended, or what it may go on from. The
    /// answer `d` is for the outputs `numbers`, with the steps `steps`. `seen`: the state before
    /// the delivery, the outputs, and a run of that state.
    fn note_handed(
        &mut self,
        q: u64,
        d: &DeliveryReport,
        numbers: &[u64],
        steps: &StepList,
        Ghost(seen): Ghost<(Self, Seq<Readout>, Served)>,
    ) -> (r: (Option<End>, Few<u32>))
        requires
            seen.0.state_holds() && seen.0.run_holds(seen.2),
            *old(self) == (ExecutionState {
                reads: old(self).reads,
                handle: old(self).handle,
                delivery: old(self).delivery,
                ..seen.0
            }),
            old(self).taken_out(seen.0, numbers@, seen.1) && old(self).delivery_applied(
                seen.0,
                seen.1,
                seen.2,
            ),
            seen.1[0].note.req == ReqId(q),
            steps.all().len() == seen.1.len() && forall|i: int|
                0 <= i < seen.1.len() ==> #[trigger] steps.all()[i] == seen.1[i].note.step,
            old(self).live(ReqId(q)) ==> seen.0.live(ReqId(q)),
            d.ended == !old(self).live(ReqId(q)) && request_end_recorded(
                seen.0.delivery.emitter(),
                old(self).delivery.emitter(),
                ReqId(q),
                *d,
            ),
            next_branches_have_outputs(old(self).handle.outputs(), ReqId(q), seen.1, *d),
        ensures
            *final(self) == (ExecutionState {
                gave: final(self).gave,
                begun: final(self).begun,
                ends: final(self).ends,
                ..*old(self)
            }),
            request_ends_updated(
                seen.0.ends@,
                final(self).ends@,
                old(self).delivery.emitter(),
                old(self).reads,
                ReqId(q),
            ),
            first_output_steps_updated(
                seen.0.begun@,
                final(self).begun@,
                old(self).delivery.emitter(),
                ReqId(q),
            ),
            continuation_outputs_updated(
                seen.0.gave@,
                final(self).gave@,
                numbers@,
                ReqId(q),
                |s: StepId| old(self).handle.outputs().of_step(ReqId(q), s) is Some,
            ),
            r.0 == old(self).end_of(ReqId(q)) && (r.0 is None) == old(self).live(ReqId(q)),
            if r.0 is None {
                final(self).gave@.contains_key(q) && places_match_outputs(
                    r.1@,
                    numbers@,
                    final(self).gave@[q]@,
                )
            } else {
                r.1@.len() == 0
            },
    {
        let ghost mid = *self;
        let ghost (was, outs, w) = seen;
        let ghost id = ReqId(q);
        proof {
            let (h0, h1, e0, e1) = (
                was.handle,
                mid.handle,
                was.delivery.emitter(),
                mid.delivery.emitter(),
            );
            assert(e0.inv(&h0.rule()) && e1.inv(&h1.rule())) by {
                reveal(ExecutionState::run_holds);
                reveal(delivery_right);
                was.delivery.lemma_emit::<L::Ops, R>(
                    &h0.outputs(),
                    &h0.rule(),
                    h0.steps().schema(),
                    was.stitched(w),
                );
                mid.delivery.lemma_emit::<L::Ops, R>(
                    &h1.outputs(),
                    &h1.rule(),
                    h1.steps().schema(),
                    was.stitched(w),
                );
            }
            e0.lemma_ended(&h0.rule(), id);
            e1.lemma_ended(&h1.rule(), id);
            if !was.live(id) {
                mid.lemma_late(was, numbers@, outs, w);
            }
        }
        match d.end {
            // This delivery ended it.
            Some(how) => {
                self.note_end(q, how);
                proof {
                    lemma_end_noted(
                        (was.ends@, self.ends@),
                        (was.begun@, self.begun@),
                        mid.delivery.emitter(),
                        mid.reads,
                        id,
                        how,
                    );
                    assert(self.gave@.remove(id.0) =~= was.gave@.remove(id.0));
                }
                (Some(how), Few::new())
            },
            // It was over before, and its end stays noted as long as an output of it waits.
            None if d.ended => {
                let how = self.end_noted(q);
                proof {
                    was.lemma_ends_right();
                    reveal(ends_right);
                    assert(was.reads.waits().count(id) > 0 && !was.live(id));
                    assert(how is Some && was.end_of(id) == how);
                }
                match how {
                    Some(how) => (Some(how), Few::new()),
                    None => (Some(End::Fault), Few::new()),
                }
            },
            None => {
                let any = d.kept;
                let places = self.note_continuation_outputs(
                    q,
                    numbers,
                    steps,
                    d.next.as_slice(),
                    any,
                );
                proof {
                    lemma_next_noted(
                        self.gave@[id.0]@,
                        numbers@,
                        steps.all(),
                        outs,
                        mid.handle.outputs(),
                        id,
                        *d,
                    );
                }
                (None, places)
            },
        }
    }

    /// **The delivery, in the form that its step lemmas take** (`handed`): `mid` is the state right
    /// after the engine took it, and this state has the notes too.
    proof fn lemma_was_handed(
        &self,
        mid: Self,
        old: Self,
        ids: Seq<u64>,
        outs: Seq<Readout>,
        w: Served,
    )
        requires
            old.running() && readouts_holds(old.reads),
            mid == (ExecutionState {
                reads: mid.reads,
                handle: mid.handle,
                delivery: mid.delivery,
                ..old
            }),
            *self == (ExecutionState {
                gave: self.gave,
                begun: self.begun,
                ends: self.ends,
                own: self.own,
                ..mid
            }),
            own_quiet(
                old.own,
                self.own,
                (old.reads.collected() as nat, mid.reads.collected() as nat),
            ),
            mid.taken_out(old, ids, outs) && mid.delivery_applied(old, outs, w),
            request_ends_updated(
                old.ends@,
                self.ends@,
                mid.delivery.emitter(),
                mid.reads,
                outs[0].note.req,
            ),
            first_output_steps_updated(
                old.begun@,
                self.begun@,
                mid.delivery.emitter(),
                outs[0].note.req,
            ),
            continuation_outputs_updated(
                old.gave@,
                self.gave@,
                ids,
                outs[0].note.req,
                |s: StepId| mid.handle.outputs().of_step(outs[0].note.req, s) is Some,
            ),
        ensures
            handed(SessionTransition { old, new: *self, w, w2: w }, ids, outs),
    {
        let (x, y) = (old.reads, mid.reads);
        lemma_ready_from(x, y);
        lemma_next_record(x);
        lemma_next_record(y);
        assert forall|i: int| 0 <= i < outs.len() implies x.ready().contains(
            #[trigger] outs[i],
        ) by {
            assert(x.output(ids[i]) == Some(outs[i]));
            lemma_output_waits(x, ids[i]);
        }
        assert(same_request_and_record(outs, outs[0].note.req, outs[0].invocation));
        reveal(handed);
    }

    /// **Which outputs wait after a delivery**: those that were not named, as before.
    proof fn lemma_still_waits(
        &self,
        old: Self,
        ids: Seq<HostOutputName>,
        v: Seq<u64>,
        outs: Seq<Readout>,
    )
        requires
            self.session_num == old.session_num && !old.other_ids(ids) && v.len() == ids.len(),
            forall|i: int| 0 <= i < ids.len() ==> #[trigger] v[i] == ids[i].number,
            self.taken_out(old, v, outs),
        ensures
            forall|j: int| 0 <= j < ids.len() ==> self.waiting(#[trigger] ids[j]) is None,
            forall|n: HostOutputName|
                !ids.contains(n) ==> #[trigger] self.waiting(n) == old.waiting(n),
    {
        assert forall|j: int| 0 <= j < ids.len() implies self.waiting(
            #[trigger] ids[j],
        ) is None by {
            assert(v[j] == ids[j].number && v.contains(v[j]));
            assert(self.reads.output(v[j]) is None);
        }
        assert forall|n: HostOutputName| !ids.contains(n) implies #[trigger] self.waiting(n)
            == old.waiting(n) by {
            if n.session == self.session_num && v.contains(n.number) {
                let i = choose|i: int| 0 <= i < v.len() && v[i] == n.number;
                assert(ids[i].session == old.session_num && ids[i].number == n.number);
                assert(ids[i] == n);
            }
        }
    }

    /// **What a refusal promises** (`deliver_right`): the names give this reason, or they give none
    /// and the reason is one of the engine's.
    proof fn lemma_refused_right(
        &self,
        old: Self,
        q: ReqName,
        ids: Seq<HostOutputName>,
        why: CallRefusal,
    )
        requires
            self.holds() && self.grew(&old) && self.unchanged(&old) && self.no_new_step(&old)
                && self.same_clients(&old),
            old.deliver_refusal(q, ids) == Some(why) || old.deliver_refusal(q, ids) is None
                && not_delivered(why),
        ensures
            self.deliver_right(&old, q, ids, Err(CallErr::Refused(why))),
    {
        reveal(ExecutionState::deliver_right);
    }

    /// **What a delivery promises** (`deliver_right`), from what the engine did (`mid`) and what
    /// was noted.
    proof fn lemma_handed_right(
        &self,
        mid: Self,
        old: Self,
        q: ReqName,
        ids: Seq<HostOutputName>,
        outs: Seq<Readout>,
        x: Handed<W>,
    )
        requires
            self.holds() && self.grew(&old) && old.deliver_refusal(q, ids) is None,
            mid == (ExecutionState {
                reads: mid.reads,
                handle: mid.handle,
                delivery: mid.delivery,
                ..old
            }),
            *self == (ExecutionState {
                gave: self.gave,
                begun: self.begun,
                ends: self.ends,
                own: self.own,
                ..mid
            }),
            exists|w: Served| #[trigger] mid.delivery_applied(old, outs, w),
            outs.len() == ids.len() && outs[0].note.req == ReqId(q.number),
            forall|j: int| 0 <= j < ids.len() ==> mid.waiting(#[trigger] ids[j]) is None,
            forall|n: HostOutputName|
                !ids.contains(n) ==> #[trigger] mid.waiting(n) == old.waiting(n),
            x.ended == mid.end_of(ReqId(q.number)) && (x.ended is None) == mid.live(
                ReqId(q.number),
            ),
            if x.ended is None {
                indices_name_outputs(x.next@, ids, self.gave_numbers(ReqId(q.number)))
            } else {
                x.next@.len() == 0
            },
            !old.live(ReqId(q.number)) ==> mid.history() == old.history(),
            mid.history() == old.history() || exists|s: Delivered<R::ReqState>| #[trigger]
                old.history().push(s) == mid.history() && s.req == ReqId(q.number),
        ensures
            self.deliver_right(&old, q, ids, Ok(x)),
    {
        Emitter::lemma_submitted_same(&old.delivery.emitter(), &mid.delivery.emitter());
        assert forall|n: HostOutputName| #[trigger] self.waiting(n) == mid.waiting(n) by {}
        reveal(ExecutionState::deliver_right);
    }

    /// **Takes the outputs `ids` out of the readouts, for a delivery to `q`.** Returns their
    /// numbers, the outputs and their steps. Refused for the first reason that the names give, with
    /// nothing changed. `w`: a run of the state before.
    fn take_for(&mut self, q: ReqName, ids: &[HostOutputName], Ghost(w): Ghost<Served>) -> (r:
        Result<(Few<u64>, FewOwned<Readout>, StepList), CallErr>)
        requires
            old(self).holds() && old(self).is_run(w) && old(self).run_holds(w),
        ensures
            match r {
                Ok((v, outs, steps)) => {
                    &&& old(self).running() && !old(self).other_ids(ids@) && old(
                        self,
                    ).deliver_refusal(q, ids@) is None
                    &&& *final(self) == (ExecutionState { reads: final(self).reads, ..*old(self) })
                        && final(self).taken_out(*old(self), v@, outs@)
                    &&& v@.len() == ids@.len() && forall|i: int|
                        0 <= i < ids@.len() ==> #[trigger] v@[i] == ids@[i].number
                    &&& outs@[0].note.req == ReqId(q.number)
                    &&& steps.all().len() == outs@.len() && forall|i: int|
                        0 <= i < outs@.len() ==> #[trigger] steps.all()[i] == outs@[i].note.step
                },
                Err(e) => final(self).deliver_right(&*old(self), q, ids@, Err(e)),
            },
    {
        let ghost old = *self;
        proof {
            old.lemma_left_alone();
        }
        let stopped = self.fault.is_some();
        if stopped {
            proof {
                old.lemma_refused_right(old, q, ids@, CallRefusal::Faulted);
            }
            return Err(CallErr::Refused(CallRefusal::Faulted));
        }
        let named = q.session == self.session_num;
        let numbers = if named {
            self.numbers_of(ids)
        } else {
            None
        };
        let Some(numbers) = numbers else {
            proof {
                old.lemma_refused_right(old, q, ids@, CallRefusal::OtherSession);
            }
            return Err(CallErr::Refused(CallRefusal::OtherSession));
        };
        let ghost v = numbers@;
        proof {
            old.lemma_engine_fits(w);
        }
        let outs = match self.reads.take(numbers.as_slice()) {
            Ok(outs) => outs,
            Err(why) => {
                proof {
                    assert(*self == old);
                    old.lemma_take_refused(q, ids@, v, why);
                    old.lemma_refused_right(old, q, ids@, why);
                }
                return Err(CallErr::Refused(why));
            },
        };
        let ghost outs0 = outs@;
        let (steps, mine) = Self::steps_of(outs.as_slice(), q.number);
        assert(self.taken_out(old, v, outs0));
        if !mine {
            proof {
                old.lemma_not_mine(q, ids@, v, outs0);
            }
            self.give_back(numbers.as_slice(), outs, Ghost(old), Ghost(w));
            proof {
                self.lemma_refused_right(old, q, ids@, CallRefusal::MixedOutputs);
            }
            return Err(CallErr::Refused(CallRefusal::MixedOutputs));
        }
        proof {
            old.lemma_fits(q, ids@, v, outs0);
            old.lemma_left_over(*self, ReqId(q.number), v, outs0);
        }
        let whole = self.handle.max_candidate_steps() == 1 || !ReadoutCalls::waits_for(
            &self.reads,
            &ReqId(q.number),
        );
        if !whole {
            self.give_back(numbers.as_slice(), outs, Ghost(old), Ghost(w));
            proof {
                self.lemma_refused_right(old, q, ids@, CallRefusal::BadBinding);
            }
            return Err(CallErr::Refused(CallRefusal::BadBinding));
        }
        Ok((numbers, outs, steps))
    }

    /// **What the library's stores are told of a delivery**: that request `q` is over (`over`).
    fn tell_stores(&mut self, q: u64, over: bool, Ghost(c): Ghost<nat>)
        requires
            old(self).own.right() && forall|n: u64|
                c <= n ==> #[trigger] old(self).own.drivers().frontiers_at_most(n),
        ensures
            *final(self) == (ExecutionState { own: final(self).own, ..*old(self) }) && own_quiet(
                old(self).own,
                final(self).own,
                (c, c),
            ),
    {
        proof {
            lemma_own_same(self.own, c);
        }
        // The library's stores know the run and not its client.
        let q = self.run_of(q);
        if over {
            self.release_store_places(q, Ghost(c));
        }
    }

    /// **Delivers** the outputs `ids` of request `q`, of one record, to its client, as the step
    /// rule says.
    pub(super) fn deliver(&mut self, q: ReqName, ids: &[HostOutputName]) -> (r: Result<
        Handed<W>,
        CallErr,
    >)
        requires
            old(self).holds(),
        ensures
            final(self).deliver_right(&*old(self), q, ids@, r),
    {
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        let (numbers, outs, steps) = self.take_for(q, ids, Ghost(w))?;
        let ghost (v, outs0, id) = (numbers@, outs@, ReqId(q.number));
        proof {
            self.lemma_may_deliver(old, v, outs0, w);
            old.lemma_engine_fits(w);
            assert(same_request_and_record(outs0, id, outs0[0].invocation));
        }
        let d = match self.handle.deliver_record_outputs(
            &mut self.delivery,
            outs,
            Ghost(old.stitched(w)),
        ) {
            Ok(d) => d,
            Err(e) => {
                self.give_back(numbers.as_slice(), e.back, Ghost(old), Ghost(w));
                proof {
                    self.lemma_refused_right(old, q, ids@, e.why);
                }
                return Err(CallErr::Refused(e.why));
            },
        };
        let ghost mid = *self;
        proof {
            assert(mid.taken_out(old, v, outs0));
            assert(mid.delivery_applied(old, outs0, w));
        }
        let (ended, next) = self.note_handed(
            q.number,
            &d,
            numbers.as_slice(),
            &steps,
            Ghost((old, outs0, w)),
        );
        proof {
            old.lemma_own_right();
        }
        self.tell_stores(q.number, ended.is_some(), Ghost(old.reads.collected() as nat));
        let x = Handed { ended, wake: None, next };
        proof {
            assert(x.ended is None ==> indices_name_outputs(
                x.next@,
                ids@,
                self.gave_numbers(ReqId(q.number)),
            ));
            self.lemma_was_handed(mid, old, v, outs0, w);
            lemma_handed_holds::<P, L, R, F, B, K, W>(
                SessionTransition { old, new: *self, w, w2: w },
                v,
                outs0,
            );
            assert(self.holds() && self.grew(&old));
            mid.lemma_still_waits(old, ids@, v, outs0);
            self.lemma_handed_right(mid, old, q, ids@, outs0, x);
        }
        Ok(x)
    }
}

} // verus!
