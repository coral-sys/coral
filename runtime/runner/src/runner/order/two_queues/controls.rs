//! Controls of `records_on_one`, on the log of one GPU. A record with a launch and a copy on two
//! queues is refused. A step, a copy of another record on its own queue and another step are
//! allowed, and the two steps are joined past the copy. Nothing joins the first step to the copy,
//! so a proof that took the order of the log for the order of these two would be false.
#[cfg(verus_keep_ghost)]
use {
    super::records_on_one, crate::runner::order::logs::lemma_queue_path,
    coral_spec::execution::memory::DeviceId, coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// The GPU.
spec fn gpu() -> DeviceId {
    DeviceId(0)
}

/// Unit `u`'s first event in record `k`.
spec fn at(k: nat, u: nat) -> EventRef {
    EventRef { step: k, unit: u, local: 0 }
}

/// An `Op` entry at `e` on queue `stream`, which waits for nothing.
spec fn entry(e: EventRef, stream: nat) -> Submission {
    Submission::Op {
        at: e,
        num: 0,
        stream,
        sent: Seq::empty(),
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// The run whose only log is `log`.
spec fn run_of(r0: Run, log: SubmitLog) -> Run {
    Run { logs: IMap::empty().insert(gpu(), log), ..r0 }
}

/// **Refused: a record with a launch on one queue and a copy on the other.**
proof fn control_record_on_two(r0: Run)
    ensures
        !records_on_one(run_of(r0, seq![entry(at(0, 0), 0), entry(at(0, 1), 1)])),
{
    let r = run_of(r0, seq![entry(at(0, 0), 0), entry(at(0, 1), 1)]);
    reveal(records_on_one);
    reveal(entry_has);
    assert(logged(r.logs, gpu(), 0, at(0, 0)) && logged(r.logs, gpu(), 1, at(0, 1)));
    assert(entry_stream(r.logs[gpu()][0]) != entry_stream(r.logs[gpu()][1]));
}

/// **Allowed: a step, a copy on the other queue, a step.** The later step waits for the earlier one
/// through their queue.
proof fn witness_copy_between_steps(r0: Run)
    ensures
        ({
            let r = run_of(r0, seq![entry(at(0, 0), 0), entry(at(1, 0), 1), entry(at(2, 0), 0)]);
            records_on_one(r) && part_path(r.logs, (at(0, 0), gpu()), (at(2, 0), gpu()))
        }),
{
    let r = run_of(r0, seq![entry(at(0, 0), 0), entry(at(1, 0), 1), entry(at(2, 0), 0)]);
    reveal(records_on_one);
    reveal(entry_has);
    // Entry `n` holds the one event of record `n`, so two entries of one record are one entry.
    assert forall|dev: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, dev, n, e) implies dev == gpu() && 0 <= n < 3 && e.step == n by {}
    assert(logged(r.logs, gpu(), 0, at(0, 0)) && logged(r.logs, gpu(), 2, at(2, 0)));
    lemma_queue_path(r.logs, gpu(), (0, 2), at(0, 0), at(2, 0));
}

/// **Refused: that the order of the log joins a step to a later copy on the other queue.** Nothing
/// waits for the step's part.
proof fn control_two_queues_not_joined(r0: Run)
    ensures
        !part_path(
            run_of(r0, seq![entry(at(0, 0), 0), entry(at(1, 0), 1)]).logs,
            (at(0, 0), gpu()),
            (at(1, 0), gpu()),
        ),
{
    let logs = run_of(r0, seq![entry(at(0, 0), 0), entry(at(1, 0), 1)]).logs;
    let a = (at(0, 0), gpu());
    reveal(entry_has);
    assert forall|dev: DeviceId, n: int, e: EventRef| #[trigger] logged(logs, dev, n, e) implies dev
        == gpu() && 0 <= n < 2 && e.step == n by {}
    assert forall|b: Part| !#[trigger] waits_for(logs, a, b) by {
        reveal(waits_for);
        reveal(wait_kind);
        reveal(stream_wait);
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
        assert(entry_stream(logs[gpu()][0]) != entry_stream(logs[gpu()][1]));
    }
    if part_path(logs, a, (at(1, 0), gpu())) {
        let p = choose|p: Seq<Part>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == a && p.last() == (at(1, 0), gpu()) && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] part_link(logs, p, k);
        assert(part_link(logs, p, 0));
        assert(waits_for(logs, a, p[1]));
    }
}

} // verus!
