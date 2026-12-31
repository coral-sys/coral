//! Controls of `knew_or_later`, the form of `slots_kept` that needs only a slot's latest
//! neighbours: the `Done` of the entry itself or of a LATER entry of its stream stands in; an
//! earlier entry, an entry of another stream, or a stand-in on another log that is not complete
//! does not.
//!
//! GPU 1's log: entry 0 at record 1 and entry 1 at record 2 on stream 0, entry 2 at record 3 on
//! stream 1, entry 3 at record 4 on stream 0 holding the facts (`Know`) under test.
#[cfg(verus_keep_ghost)]
use crate::submit_controls::{at, dev, op_entry, run_of, sid};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// An entry on stream 1.
spec fn op_s1(e: EventRef, num: nat) -> Submission {
    Submission::Op {
        at: e,
        num,
        stream: 1,
        sent: Seq::empty(),
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// GPU 1's log, its last entry holding `known`.
spec fn gpu_log(known: ISet<Know>) -> SubmitLog {
    seq![
        op_entry(at(1, 0), 1, ISet::empty(), ISet::empty()),
        op_entry(at(2, 0), 2, ISet::empty(), ISet::empty()),
        op_s1(at(3, 0), 3),
        op_entry(at(4, 0), 4, ISet::empty(), known),
    ]
}

/// The run of that one log.
spec fn reuse_run(known: ISet<Know>) -> Run {
    run_of(IMap::empty().insert(dev(1), gpu_log(known)))
}

/// The `Done` of entry `num` at occurrence `e` on GPU 1.
spec fn done_on_gpu1(num: nat, e: EventRef) -> Know {
    Know::Done(sid(), num, e, dev(1))
}

/// The entries of the log and what each holds.
proof fn lemma_reuse_log(known: ISet<Know>)
    ensures
        ({
            let r = reuse_run(known);
            &&& r.logs.contains_key(dev(1)) && r.logs[dev(1)].len() == 4
            &&& forall|n: int, e: EventRef| #[trigger]
                logged(r.logs, dev(1), n, e) <==> (0 <= n < 4 && e == at((n + 1) as nat, 0))
            &&& entry_stream(r.logs[dev(1)][0]) == Some(0nat) && entry_stream(r.logs[dev(1)][1])
                == Some(0nat)
            &&& entry_stream(r.logs[dev(1)][2]) == Some(1nat) && entry_stream(r.logs[dev(1)][3])
                == Some(0nat)
            &&& forall|n: int|
                0 <= n < 3 ==> entry_known(#[trigger] r.logs[dev(1)][n]) == ISet::<Know>::empty()
            &&& entry_known(r.logs[dev(1)][3]) == known
        }),
{
    reveal(entry_has);
    let r = reuse_run(known);
    assert forall|n: int, e: EventRef| #[trigger]
        logged(r.logs, dev(1), n, e) <==> (0 <= n < 4 && e == at((n + 1) as nat, 0)) by {
        if 0 <= n < 4 {
            assert(r.logs[dev(1)][n]->Op_at == at((n + 1) as nat, 0));
        }
    }
}

/// **Accepted: a later entry of e's stream stands in.** Entry 3 holds the `Done` of entry 1 (record
/// 2, stream 0), which covers record 1's entry 0 on the same stream.
proof fn witness_later_on_stream()
    ensures
        knew_or_later(
            arbitrary(),
            reuse_run(ISet::empty().insert(done_on_gpu1(2, at(2, 0)))),
            dev(1),
            3,
            at(1, 0),
            dev(1),
        ),
{
    reveal(knew_or_later);
    let r = reuse_run(ISet::empty().insert(done_on_gpu1(2, at(2, 0))));
    lemma_reuse_log(ISet::empty().insert(done_on_gpu1(2, at(2, 0))));
    reveal(knew_done);
    assert(knew(r, dev(1), 3, done_on_gpu1(2, at(2, 0))));
    assert(logged(r.logs, dev(1), 0, at(1, 0)) && logged(r.logs, dev(1), 1, at(2, 0)) && knew_done(
        r,
        dev(1),
        3,
        at(2, 0),
        dev(1),
    ));
}

/// **Refused: an earlier entry does not stand in.** Entry 3 holds only the `Done` of record 1's
/// entry 0, before record 2's entry 1.
proof fn control_earlier_entry()
    ensures
        !knew_or_later(
            arbitrary(),
            reuse_run(ISet::empty().insert(done_on_gpu1(1, at(1, 0)))),
            dev(1),
            3,
            at(2, 0),
            dev(1),
        ),
{
    reveal(knew_or_later);
    let r = reuse_run(ISet::empty().insert(done_on_gpu1(1, at(1, 0))));
    lemma_reuse_log(ISet::empty().insert(done_on_gpu1(1, at(1, 0))));
    reveal(knew_done);
    assert forall|e1: EventRef| #[trigger] knew_done(r, dev(1), 3, e1, dev(1)) implies e1 == at(
        1,
        0,
    ) by {
        let num = choose|num: nat| #[trigger]
            knew(r, dev(1), 3, Know::Done(r.sid, num, e1, dev(1)));
        assert(Know::Done(r.sid, num, e1, dev(1)) == done_on_gpu1(1, at(1, 0)));
    }
}

/// **Refused: a later entry of ANOTHER stream does not stand in.** Entry 3 holds the `Done` of
/// entry 2 (record 3, stream 1), not on record 1's stream 0.
proof fn control_other_stream()
    ensures
        !knew_or_later(
            arbitrary(),
            reuse_run(ISet::empty().insert(done_on_gpu1(3, at(3, 0)))),
            dev(1),
            3,
            at(1, 0),
            dev(1),
        ),
{
    reveal(knew_or_later);
    let r = reuse_run(ISet::empty().insert(done_on_gpu1(3, at(3, 0))));
    lemma_reuse_log(ISet::empty().insert(done_on_gpu1(3, at(3, 0))));
    reveal(knew_done);
    assert forall|e1: EventRef| #[trigger] knew_done(r, dev(1), 3, e1, dev(1)) implies e1 == at(
        3,
        0,
    ) by {
        let num = choose|num: nat| #[trigger]
            knew(r, dev(1), 3, Know::Done(r.sid, num, e1, dev(1)));
        assert(Know::Done(r.sid, num, e1, dev(1)) == done_on_gpu1(3, at(3, 0)));
    }
}

/// The host's log holds one entry with `known`; GPU 1's log is as above.
spec fn host_run(known: ISet<Know>) -> Run {
    run_of(
        IMap::empty().insert(dev(1), gpu_log(ISet::empty())).insert(
            dev(0),
            seq![op_entry(at(5, 0), 5, ISet::empty(), known)],
        ),
    )
}

/// **Refused: a stand-in on another log must be complete.** The host's entry holds the `Done` of
/// GPU 1's later entry 1 only; in this run that occurrence is not an event with all its parts done
/// at the host's entry, so it does not stand in across logs (a collective's `Done` from one device
/// says nothing of its other parts).
proof fn control_incomplete_stand_in(d: Deployment)
    requires
        !complete(
            d,
            host_run(ISet::empty().insert(done_on_gpu1(2, at(2, 0)))),
            sid(),
            done_at(host_run(ISet::empty().insert(done_on_gpu1(2, at(2, 0)))), dev(0), 0),
            at(2, 0),
        ),
    ensures
        !knew_or_later(
            d,
            host_run(ISet::empty().insert(done_on_gpu1(2, at(2, 0)))),
            dev(0),
            0,
            at(1, 0),
            dev(1),
        ),
{
    reveal(knew_or_later);
    let known = ISet::empty().insert(done_on_gpu1(2, at(2, 0)));
    let r = host_run(known);
    reveal(entry_has);
    reveal(knew_done);
    assert(r.logs[dev(0)][0]->Op_known == known);
    assert forall|e1: EventRef| #[trigger] knew_done(r, dev(0), 0, e1, dev(1)) implies e1 == at(
        2,
        0,
    ) by {
        let num = choose|num: nat| #[trigger]
            knew(r, dev(0), 0, Know::Done(r.sid, num, e1, dev(1)));
        assert(Know::Done(r.sid, num, e1, dev(1)) == done_on_gpu1(2, at(2, 0)));
    }
    assert(!knew_done(r, dev(0), 0, at(1, 0), dev(1)));
}

} // verus!
