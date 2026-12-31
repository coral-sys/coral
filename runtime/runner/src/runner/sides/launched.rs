//! What one submission changes in the device's handle and in the sides, proved from the backend's
//! `pushed` alone. The calls themselves (`Sides::launch`, `Sides::upload`,
//! `Sides::submit_readback`) use these conclusions and unfold none of the backend's definitions.
//! What the entry sends and stages, its evidence and the call's result are arguments; each call
//! handles its own ticket and slot.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::FaultKind;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Sent;

verus! {

/// A handle after a call that submitted nothing is the same handle, as usable as before.
pub(super) proof fn lemma_kept_names(v0: HandleView, v1: HandleView)
    requires
        kept(v0, v1, true),
    ensures
        v1.usable == v0.usable,
        v1.sid == v0.sid,
        v1.device == v0.device,
        v1.number == v0.number,
{
    reveal(kept);
    reveal(same_handle);
}

/// A call that submits nothing, followed by a submission, is one submission as seen from before the
/// first call.
proof fn lemma_kept_pushed(
    v: (HandleView, HandleView, HandleView),
    entry: spec_fn(nat) -> Submission,
    known: ISet<Know>,
    rk: (bool, Result<Option<ISet<Know>>, FaultKind>),
)
    requires
        kept(v.0, v.1, true),
        pushed(v.1, v.2, entry, known, rk.0, rk.1),
    ensures
        pushed(v.0, v.2, entry, known, rk.0, rk.1),
{
    reveal(pushed);
    reveal(kept);
    reveal(same_handle);
}

/// What `pushed` says of the run log, whatever the entry is: it is one entry longer, or as it was.
proof fn lemma_pushed_log(
    v: (HandleView, HandleView),
    entry: spec_fn(nat) -> Submission,
    known: ISet<Know>,
    rk: (bool, Result<Option<ISet<Know>>, FaultKind>),
)
    requires
        v.0.maybe_in_flight.len() == 0,
        pushed(v.0, v.1, entry, known, rk.0, rk.1),
    ensures
        same(v.0, v.1),
        v.1.usable ==> v.1.maybe_in_flight.len() == 0,
        run_log(v.1) == run_log(v.0) || exists|n: nat| #[trigger]
            num_after(run_log(v.0), known, n) && run_log(v.1) == run_log(v.0).push(entry(n)),
        rk.1 is Ok ==> v.1.usable && v.1.maybe_in_flight == v.0.maybe_in_flight && v.1.log
            == v.0.log.push(v.1.log.last()) && run_log(v.1) == run_log(v.0).push(v.1.log.last())
            && (rk.1->Ok_0 is Some <==> rk.0),
        rk.1 matches Ok(Some(ts)) ==> ts == entry_tokens(v.0.sid, v.0.device, v.1.log.last()),
        rk.1 matches Err(k) ==> v.1.log == v.0.log && (k is NotEnqueued ==> v.1.usable == v.0.usable
            && run_log(v.1) == run_log(v.0)),
{
    reveal(pushed);
    reveal(kept);
    let (v0, v1) = v;
    assert(run_log(v0) =~= v0.log);
    if rk.1 is Ok {
        let n = choose|n: nat| #[trigger]
            num_after(v0.log, known, n) && v1.log == v0.log.push(entry(n));
        assert(v1.log.last() == entry(n));
        assert(run_log(v1) =~= v0.log.push(entry(n)));
    } else if rk.1->Err_0 is NotEnqueued {
        assert(run_log(v1) =~= run_log(v0));
    } else {
        let n = choose|n: nat| #[trigger]
            num_after(v0.log, known, n) && v1.maybe_in_flight == seq![entry(n)];
        assert(run_log(v1) =~= v0.log.push(entry(n)));
    }
}

/// If a log and its run log are one `Op` at `at` longer, or as they were, that is one call at `at`.
proof fn lemma_dev_call(v0: HandleView, v1: HandleView, at: EventRef, ok: bool)
    requires
        ok ==> v1.usable && v1.maybe_in_flight == v0.maybe_in_flight && v1.log == v0.log.push(
            v1.log.last(),
        ) && run_log(v1) == run_log(v0).push(v1.log.last()),
        !ok ==> v1.log == v0.log,
        run_log(v1) == run_log(v0) || (run_log(v1) == run_log(v0).push(run_log(v1).last())
            && run_log(v1).last() is Op && run_log(v1).last()->Op_at == at),
    ensures
        dev_call(v0, v1, at, ok),
        ok ==> run_log(v1) != run_log(v0) && run_log(v1).last() == v1.log.last(),
{
    reveal(dev_call);
    if ok {
        assert(run_log(v1).len() == run_log(v0).len() + 1);
        assert(v1.log.drop_last() =~= v0.log);
    }
}

impl<B: Backend> Sides<B> {
    /// Device `d` answered one submission `call` (its occurrence, what was sent, what was staged,
    /// and the queue that it went to) that holds the evidence `held`. Its handle was at `vp` when
    /// the call began, and `rk` is the answer (whether a ticket was asked for, and the result).
    /// Then the invariant holds, and the log changed by at most that call's entry.
    pub(super) proof fn lemma_submitted(
        &self,
        old_self: Self,
        d: int,
        vp: HandleView,
        call: (EventRef, Seq<Sent>, Option<Mem>, u32),
        held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
        rk: (bool, Result<Option<ISet<Know>>, FaultKind>),
    )
        requires
            old_self.inv() && old_self.live(),
            old_self.next_on_device(d, call.0),
            call.3 == STEPS || (old_self.uses_copy_stream() && call.3 == COPY_QUEUE),
            self.hosts == old_self.hosts && self.arena == old_self.arena,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            self.live == (rk.1 is Ok),
            vp == old_self.devs@[d].view() || kept(old_self.devs@[d].view(), vp, true),
            pushed(
                vp,
                self.devs@[d].view(),
                |n: nat|
                    Submission::Op {
                        at: call.0,
                        num: n,
                        stream: call.3 as nat,
                        sent: call.1,
                        staged: call.2,
                        waits: waits_of(old_self.sid(), held.0, held.1),
                        known: known_of(held.0, held.1),
                    },
                known_of(held.0, held.1),
                rk.0,
                rk.1,
            ),
            tokens_before_event(held.0, call.0) && tokens_before_event(held.1, call.0),
            known_named(old_self.logs(), old_self.sid(), known_of(held.0, held.1)),
            tickets_in(known_of(held.0, held.1), old_self.dev_ids()),
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
            same(old_self.devs@[d].view(), self.devs@[d].view()),
            dev_call(old_self.devs@[d].view(), self.devs@[d].view(), call.0, rk.1 is Ok),
            rk.1 is Ok ==> run_log(self.devs@[d].view()) != run_log(old_self.devs@[d].view())
                && run_log(self.devs@[d].view()).last() == self.devs@[d].view().log.last() && (
            rk.1->Ok_0 is Some <==> rk.0),
            rk.1 matches Ok(Some(ts)) ==> ts == entry_tokens(
                old_self.sid(),
                old_self.devs@[d].view().device,
                self.devs@[d].view().log.last(),
            ),
            rk.1 matches Err(k) ==> (k is NotEnqueued ==> self.devs@[d].view().usable && run_log(
                self.devs@[d].view(),
            ) == run_log(old_self.devs@[d].view())),
            run_log(self.devs@[d].view()) != run_log(old_self.devs@[d].view()) ==> {
                let e = run_log(self.devs@[d].view()).last();
                e->Op_waits == waits_of(old_self.sid(), held.0, held.1) && e->Op_known == known_of(
                    held.0,
                    held.1,
                ) && e->Op_staged == call.2 && e->Op_sent == call.1 && e->Op_stream == call.3
            },
    {
        hide(Sides::inv);
        let (v0, v1) = (old_self.devs@[d].view(), self.devs@[d].view());
        let known = known_of(held.0, held.1);
        let entry = |n: nat|
            Submission::Op {
                at: call.0,
                num: n,
                stream: call.3 as nat,
                sent: call.1,
                staged: call.2,
                waits: waits_of(old_self.sid(), held.0, held.1),
                known: known_of(held.0, held.1),
            };
        old_self.lemma_inv_dev(d);
        if vp != v0 {
            lemma_kept_pushed((v0, vp, v1), entry, known, rk);
        }
        lemma_pushed_log((v0, v1), entry, known, rk);
        let (l0, l1) = (run_log(v0), run_log(v1));
        if l1 != l0 {
            let n = choose|n: nat| #[trigger] num_after(l0, known, n) && l1 == l0.push(entry(n));
            assert(l1.last() == entry(n));
            lemma_appended_of(
                old_self.logs(),
                old_self.sid(),
                old_self.dev_ids(),
                l0,
                entry(n),
                call.0,
                held,
            );
        }
        lemma_dev_call(v0, v1, call.0, rk.1 is Ok);
        self.lemma_device_step(old_self, d, call.0);
    }
}

} // verus!
