//! **What one GPU may do next, decided by verified code** ([`Life`]). The GPU's own code
//! (`device.rs` and the files beside it) makes the driver's calls and says here what it did;
//! whether a call goes through, whether something is freed and whether a communicator ends is asked
//! here.
//!
//! The statement is [`keeps_rules`]: six rules over the log of all that happened. They are `Life`'s
//! type invariant, so they hold of every value that exists, whoever holds it. The log is ghost: a
//! step pays for none of it.
//!
//! **What is not checked yet.** The GPU's code is plain Rust, so nobody checks that it says each
//! thing that it does, nor what a call here `requires` of it: that it says when it hands something
//! to the driver ([`Life::handed`]), and that it shows the wait before a free ([`gpu::Quiet`]).
//! Where a decision has no `requires`, it holds for any caller: a call after a loss is refused, and
//! so is the end of a communicator that a graph may hold.
//!
//! The event slots ([`slots::Slots`]) and the start of a group ([`join_gate::GroupStart`]) are
//! machines of their own beside this one.
//!
//! The rules, over a log that only the proofs have ([`DeviceAct`]):
//!
//! 1. Nothing is freed unless a wait found the device at rest before, and nothing was handed to the
//!    driver since ([`frees_at_rest`]).
//! 2. No call is granted once the device lost work, was given up, or its aborts began
//!    ([`grants_nothing_after_a_failure`]).
//! 3. No communicator ends while a graph may hold it ([`ends_no_held_communicator`]).
//! 4. No communicator ends twice, and no graph is destroyed twice ([`ends_each_once`]).
//! 5. No wait counts as a rest while gathered copies wait to be handed over: they were let through
//!    and will run ([`rests_with_nothing_gathered`]).
//! 6. A collective is recorded without being asked for only inside a capture, which was asked for
//!    as a whole ([`collects_in_a_capture`]).
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use vstd::prelude::*;

pub mod comms;
pub mod gpu;
pub mod graphs;
pub mod health;
pub mod join_gate;
pub mod slots;
#[cfg(test)]
mod tests;

pub use gpu::Life;

verus! {

/// One thing that happened on a device.
pub ghost enum DeviceAct {
    /// A call was let through.
    Granted,
    /// Something was handed to the driver, which may run it from now on: the work of a granted
    /// call, an event's record.
    Handed,
    /// A granted copy was gathered: it waits to be handed over with others.
    Gathered,
    /// The copies that waited were handed to the driver.
    Sent,
    /// The copies that waited were dropped.
    Dropped,
    /// A capture was opened.
    Opened,
    /// A collective was recorded into the capture that is open.
    Collected,
    /// The capture that was open ended without a graph.
    Shut,
    /// A wait came back and found that nothing runs.
    Rested,
    /// Memory was freed.
    Freed,
    /// Graph `graph` was made, and may hold each of `comms`.
    Made { graph: u64, comms: Seq<u64> },
    /// Graph `graph` was destroyed.
    Unmade { graph: u64 },
    /// The end of a capture failed: a graph that nobody can name may hold each of `comms` for good.
    Pinned { comms: Seq<u64> },
    /// Communicator `comm` ended.
    Ended { comm: u64 },
    /// Work that has tickets did not reach the driver.
    Lost,
    /// The device was given up: its work may still run.
    GaveUp,
    /// The aborts of its session began.
    Began,
    /// It entered another session.
    Entered,
}

/// The act gives something back that running work may use.
pub closed spec fn frees(a: DeviceAct) -> bool {
    a is Freed || a is Unmade
}

/// From this act on something runs, or waits to.
pub closed spec fn starts(a: DeviceAct) -> bool {
    a is Handed || a is Gathered || a is Sent
}

/// Nothing was handed to the driver or gathered for it after act `j` and before act `n`.
#[verifier::opaque]
pub open spec fn none_handed(log: Seq<DeviceAct>, j: int, n: int) -> bool {
    forall|k: int| j < k < n ==> !starts(#[trigger] log[k])
}

/// Whether gathered copies wait after act `a`, when they did (`before`) or did not before it.
pub closed spec fn waits_after(before: bool, a: DeviceAct) -> bool {
    match a {
        DeviceAct::Gathered => true,
        DeviceAct::Sent | DeviceAct::Dropped => false,
        _ => before,
    }
}

/// Gathered copies wait at the end of the log.
pub closed spec fn copies_wait(log: Seq<DeviceAct>) -> bool
    decreases log.len(),
{
    log.len() > 0 && waits_after(copies_wait(log.drop_last()), log.last())
}

/// Whether a capture is open after act `a`, when one was (`before`) or was not before it.
pub closed spec fn captures_after(before: bool, a: DeviceAct) -> bool {
    match a {
        DeviceAct::Opened => true,
        DeviceAct::Made { .. } | DeviceAct::Pinned { .. } | DeviceAct::Shut => false,
        _ => before,
    }
}

/// A capture is open at the end of the log.
pub closed spec fn in_capture(log: Seq<DeviceAct>) -> bool
    decreases log.len(),
{
    log.len() > 0 && captures_after(in_capture(log.drop_last()), log.last())
}

/// Before act `n` a wait found the device at rest, and nothing was handed to the driver since.
pub closed spec fn at_rest(log: Seq<DeviceAct>, n: int) -> bool {
    exists|j: int| 0 <= j < n && (#[trigger] log[j]) is Rested && none_handed(log, j, n)
}

/// Rule 1.
#[verifier::opaque]
pub open spec fn frees_at_rest(log: Seq<DeviceAct>) -> bool {
    forall|i: int| 0 <= i < log.len() && frees(#[trigger] log[i]) ==> at_rest(log, i)
}

/// The device did not enter another session after act `j` and before act `n`.
pub closed spec fn same_session(log: Seq<DeviceAct>, j: int, n: int) -> bool {
    forall|k: int| j < k < n ==> !((#[trigger] log[k]) is Entered)
}

/// Before act `n` something happened after which no call is let through. What another session
/// aborted does not count.
pub closed spec fn stopped(log: Seq<DeviceAct>, n: int) -> bool {
    exists|j: int|
        0 <= j < n && ((#[trigger] log[j]) is Lost || log[j] is GaveUp || log[j] is Began
            && same_session(log, j, n))
}

/// Rule 2.
#[verifier::opaque]
pub open spec fn grants_nothing_after_a_failure(log: Seq<DeviceAct>) -> bool {
    forall|i: int| 0 <= i < log.len() && (#[trigger] log[i]) is Granted ==> !stopped(log, i)
}

/// Graph `graph` was destroyed after act `j` and before act `n`.
#[verifier::opaque]
pub open spec fn unmade_since(log: Seq<DeviceAct>, j: int, n: int, graph: u64) -> bool {
    exists|k: int| j < k < n && #[trigger] log[k] == (DeviceAct::Unmade { graph })
}

/// DeviceAct `j` left something that may hold `comm`, and it was not destroyed before act `n`.
pub closed spec fn holds_until(log: Seq<DeviceAct>, j: int, n: int, comm: u64) -> bool {
    match log[j] {
        DeviceAct::Made { graph, comms } => comms.contains(comm) && !unmade_since(log, j, n, graph),
        DeviceAct::Pinned { comms } => comms.contains(comm),
        _ => false,
    }
}

/// Before act `n`, no graph may hold `comm`.
#[verifier::opaque]
pub open spec fn unheld(log: Seq<DeviceAct>, n: int, comm: u64) -> bool {
    forall|j: int| 0 <= j < n ==> !#[trigger] holds_until(log, j, n, comm)
}

/// Rule 3.
#[verifier::opaque]
pub open spec fn ends_no_held_communicator(log: Seq<DeviceAct>) -> bool {
    forall|i: int|
        0 <= i < log.len() ==> ((#[trigger] log[i]) matches DeviceAct::Ended { comm } ==> unheld(
            log,
            i,
            comm,
        ))
}

/// Rule 4.
#[verifier::opaque]
pub open spec fn ends_each_once(log: Seq<DeviceAct>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < log.len() && ((#[trigger] log[i]) is Ended || log[i] is Unmade)
            ==> #[trigger] log[j] != log[i]
}

/// Rule 5.
#[verifier::opaque]
pub open spec fn rests_with_nothing_gathered(log: Seq<DeviceAct>) -> bool {
    forall|i: int| 0 <= i < log.len() && (#[trigger] log[i]) is Rested ==> !copies_wait(log.take(i))
}

/// Rule 6.
#[verifier::opaque]
pub open spec fn collects_in_a_capture(log: Seq<DeviceAct>) -> bool {
    forall|i: int|
        0 <= i < log.len() && (#[trigger] log[i]) is Collected ==> in_capture(log.take(i))
}

/// **The six rules.**
pub closed spec fn keeps_rules(log: Seq<DeviceAct>) -> bool {
    &&& keeps_work_rules(log)
    &&& keeps_end_rules(log)
}

/// The rules on work: 1, 2 and 5.
pub closed spec fn keeps_work_rules(log: Seq<DeviceAct>) -> bool {
    &&& frees_at_rest(log)
    &&& grants_nothing_after_a_failure(log)
    &&& rests_with_nothing_gathered(log)
}

/// The rules on graphs and communicators: 3, 4 and 6.
pub closed spec fn keeps_end_rules(log: Seq<DeviceAct>) -> bool {
    &&& ends_no_held_communicator(log)
    &&& ends_each_once(log)
    &&& collects_in_a_capture(log)
}

/// What act `a` needs of the log before it.
pub closed spec fn may_follow(log: Seq<DeviceAct>, a: DeviceAct) -> bool {
    let n = log.len() as int;
    &&& frees(a) ==> at_rest(log, n)
    &&& a is Granted ==> !stopped(log, n)
    &&& a matches DeviceAct::Ended { comm } ==> unheld(log, n, comm)
    &&& a is Ended || a is Unmade ==> !log.contains(a)
    &&& a is Rested ==> !copies_wait(log)
    &&& a is Collected ==> in_capture(log)
}

/// The log of a device on which nothing happened keeps the rules.
pub proof fn lemma_none()
    ensures
        keeps_rules(Seq::empty()),
{
    reveal(frees_at_rest);
    reveal(grants_nothing_after_a_failure);
    reveal(ends_no_held_communicator);
    reveal(ends_each_once);
    reveal(rests_with_nothing_gathered);
    reveal(collects_in_a_capture);
}

/// Rule 1 after one more act.
proof fn lemma_next_at_rest(log: Seq<DeviceAct>, a: DeviceAct)
    requires
        frees_at_rest(log) && (frees(a) ==> at_rest(log, log.len() as int)),
    ensures
        frees_at_rest(log.push(a)),
{
    reveal(none_handed);
    reveal(frees_at_rest);
    let l = log.push(a);
    assert forall|i: int| 0 <= i < l.len() && frees(#[trigger] l[i]) implies at_rest(l, i) by {
        assert(at_rest(log, i)) by {
            if i < log.len() {
                assert(frees(log[i]));
            }
        }
        let j = choose|j: int|
            0 <= j < i && (#[trigger] log[j]) is Rested && none_handed(log, j, i);
        assert(l[j] is Rested && none_handed(l, j, i));
    }
}

/// What stopped the longer log before act `n` stopped the shorter one.
proof fn lemma_stopped_before(log: Seq<DeviceAct>, a: DeviceAct, n: int)
    requires
        0 <= n <= log.len() && stopped(log.push(a), n),
    ensures
        stopped(log, n),
{
    let l = log.push(a);
    let j = choose|j: int|
        0 <= j < n && ((#[trigger] l[j]) is Lost || l[j] is GaveUp || l[j] is Began && same_session(
            l,
            j,
            n,
        ));
    assert(log[j] == l[j]);
    if l[j] is Began {
        assert forall|k: int| j < k < n implies !((#[trigger] log[k]) is Entered) by {
            assert(l[k] == log[k]);
        }
    }
}

/// Rule 2 after one more act.
proof fn lemma_next_granted(log: Seq<DeviceAct>, a: DeviceAct)
    requires
        grants_nothing_after_a_failure(log) && (a is Granted ==> !stopped(log, log.len() as int)),
    ensures
        grants_nothing_after_a_failure(log.push(a)),
{
    reveal(grants_nothing_after_a_failure);
    let l = log.push(a);
    assert forall|i: int| 0 <= i < l.len() && (#[trigger] l[i]) is Granted implies !stopped(
        l,
        i,
    ) by {
        if stopped(l, i) {
            lemma_stopped_before(log, a, i);
            if i < log.len() {
                assert(log[i] is Granted);
            }
        }
    }
}

/// Whether something holds a communicator before act `n` does not change with a later act.
pub proof fn lemma_holds_before(log: Seq<DeviceAct>, a: DeviceAct, j: int, n: int, comm: u64)
    requires
        0 <= j < n <= log.len(),
    ensures
        holds_until(log.push(a), j, n, comm) == holds_until(log, j, n, comm),
{
    reveal(unmade_since);
    let l = log.push(a);
    assert(l[j] == log[j]);
    if let DeviceAct::Made { graph, comms } = log[j] {
        if unmade_since(l, j, n, graph) {
            let k = choose|k: int| j < k < n && #[trigger] l[k] == (DeviceAct::Unmade { graph });
            assert(log[k] == DeviceAct::Unmade { graph });
        }
        if unmade_since(log, j, n, graph) {
            let k = choose|k: int| j < k < n && #[trigger] log[k] == (DeviceAct::Unmade { graph });
            assert(l[k] == DeviceAct::Unmade { graph });
        }
    }
}

/// Rule 3 after one more act.
proof fn lemma_next_ended(log: Seq<DeviceAct>, a: DeviceAct)
    requires
        ends_no_held_communicator(log),
        a matches DeviceAct::Ended { comm } ==> unheld(log, log.len() as int, comm),
    ensures
        ends_no_held_communicator(log.push(a)),
{
    reveal(unheld);
    reveal(ends_no_held_communicator);
    let l = log.push(a);
    assert forall|i: int| 0 <= i < l.len() implies ((#[trigger] l[i]) matches DeviceAct::Ended {
        comm,
    } ==> unheld(l, i, comm)) by {
        if let DeviceAct::Ended { comm } = l[i] {
            assert(unheld(log, i, comm)) by {
                if i < log.len() {
                    assert(log[i] == l[i]);
                }
            }
            assert forall|j: int| 0 <= j < i implies !#[trigger] holds_until(l, j, i, comm) by {
                lemma_holds_before(log, a, j, i, comm);
                assert(!holds_until(log, j, i, comm));
            }
        }
    }
}

/// Rule 4 after one more act.
proof fn lemma_next_once(log: Seq<DeviceAct>, a: DeviceAct)
    requires
        ends_each_once(log) && (a is Ended || a is Unmade ==> !log.contains(a)),
    ensures
        ends_each_once(log.push(a)),
{
    reveal(ends_each_once);
    let l = log.push(a);
    assert forall|i: int, j: int|
        0 <= i < j < l.len() && ((#[trigger] l[i]) is Ended
            || l[i] is Unmade) implies #[trigger] l[j] != l[i] by {
        assert(l[i] == log[i]);
        if j < log.len() {
            assert(l[j] == log[j]);
        } else if l[j] == l[i] {
            assert(log.contains(a));
        }
    }
}

/// Rules 5 and 6 after one more act, and what waits and what is open then.
proof fn lemma_next_open(log: Seq<DeviceAct>, a: DeviceAct)
    requires
        rests_with_nothing_gathered(log) && collects_in_a_capture(log),
        a is Rested ==> !copies_wait(log),
        a is Collected ==> in_capture(log),
    ensures
        rests_with_nothing_gathered(log.push(a)) && collects_in_a_capture(log.push(a)),
        copies_wait(log.push(a)) == waits_after(copies_wait(log), a),
        in_capture(log.push(a)) == captures_after(in_capture(log), a),
{
    reveal(rests_with_nothing_gathered);
    reveal(collects_in_a_capture);
    let l = log.push(a);
    assert(l.drop_last() =~= log);
    assert(l.take(log.len() as int) =~= log);
    assert forall|i: int| 0 <= i < l.len() && (#[trigger] l[i]) is Rested implies !copies_wait(
        l.take(i),
    ) by {
        if i < log.len() {
            assert(log[i] is Rested && l.take(i) =~= log.take(i));
        }
    }
    assert forall|i: int| 0 <= i < l.len() && (#[trigger] l[i]) is Collected implies in_capture(
        l.take(i),
    ) by {
        if i < log.len() {
            assert(log[i] is Collected && l.take(i) =~= log.take(i));
        }
    }
}

/// **A log goes on keeping the rules when what comes next may follow it.**
pub proof fn lemma_next(log: Seq<DeviceAct>, a: DeviceAct)
    requires
        keeps_rules(log) && may_follow(log, a),
    ensures
        keeps_rules(log.push(a)),
        copies_wait(log.push(a)) == waits_after(copies_wait(log), a),
        in_capture(log.push(a)) == captures_after(in_capture(log), a),
{
    lemma_next_open(log, a);
    lemma_next_at_rest(log, a);
    lemma_next_granted(log, a);
    lemma_next_ended(log, a);
    lemma_next_once(log, a);
}

/// What the flags of the aborts said when they were read before a call.
pub struct AbortFlags {
    /// The session's aborts began.
    pub session: bool,
    /// The aborts of a group that this device joined began.
    pub group: bool,
}

impl AbortFlags {
    /// No abort began.
    pub closed spec fn down(&self) -> bool {
        !self.session && !self.group
    }
}

} // verus!
