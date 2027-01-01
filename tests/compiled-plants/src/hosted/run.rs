//! **The run**: one step of the plan, each unit after the one before it has ended, and every entry
//! made with all earlier ends seen. `given`: whether the weight lay in the host's memory at the
//! start.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::plan::*;
#[cfg(verus_keep_ghost)]
use crate::small::{fresh, lemma_one_array};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Where buffer `b` starts.
pub(crate) open spec fn place(b: nat) -> Addr {
    Addr { device: home(b), offset: 256 * (b + 1) as int }
}

/// Its four bytes.
pub(crate) open spec fn range_of(b: nat) -> MemRange {
    MemRange { device: home(b), base: 256 * (b + 1), len: 4 }
}

/// The step's arguments.
pub(crate) open spec fn args_here() -> Args {
    Args { ints: IMap::empty(), base: IMap::new(|b: BufferId| b.0 < 4, |b: BufferId| place(b.0)) }
}

/// The weight.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn weight() -> Seq<u8> {
    seq![7u8, 11, 13, 17]
}

/// The weight in buffer `b`.
pub(crate) open spec fn copy_in(b: nat) -> Laid {
    Laid { at: range_of(b), bytes: weight() }
}

/// The device's bytes as it was given them.
pub(crate) open spec fn zeros() -> Laid {
    Laid { at: range_of(2), bytes: seq![0u8, 0, 0, 0] }
}

/// What lay there at the start.
pub(crate) open spec fn start(given: bool) -> Seq<Laid> {
    if given {
        seq![zeros(), copy_in(0)]
    } else {
        seq![zeros()]
    }
}

/// What lay there when unit `i` began: the units before it, but the host's read, laid the weight
/// one buffer on each.
pub(crate) open spec fn laid_at(given: bool, i: int) -> Seq<Laid>
    decreases i,
{
    if i <= 0 {
        start(given)
    } else if i <= 3 {
        laid_at(given, i - 1).push(copy_in(i as nat))
    } else {
        laid_at(given, 3)
    }
}

/// The occurrence of unit `i`.
pub(crate) open spec fn at(i: int) -> EventRef {
    EventRef { step: 0, unit: i as nat, local: 0 }
}

/// What unit `i`'s call received.
pub(crate) open spec fn sent_of(i: int) -> Sent {
    Sent {
        code: seq![i as u8],
        words: if i == 1 || i == 2 {
            seq![
                SlotWord::Ptr(Some(place(i as nat))),
                SlotWord::Ptr(Some(place((i + 1) as nat))),
                SlotWord::Scalar(Some(4), 8),
            ]
        } else {
            Seq::empty()
        },
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// The host's note of the fill: it was given the weight, and left it in the slot.
pub(crate) open spec fn fill_note() -> HostWorkEntry {
    HostWorkEntry::Unit { src: range_of(0), from: weight(), dst: range_of(1), after: weight() }
}

/// The host's note of the read: the outbox had the weight.
pub(crate) open spec fn read_note() -> HostWorkEntry {
    HostWorkEntry::Read { src: range_of(3), bytes: weight() }
}

/// The notes, by the entries of the host's log.
pub(crate) open spec fn host_ran() -> IMap<(DeviceId, int), HostWorkEntry> {
    IMap::empty().insert((host(), 0int), fill_note()).insert((host(), 1int), read_note())
}

/// What unit `i` did.
pub(crate) open spec fn effect_of(i: int) -> CallEffect {
    if i == 0 {
        CallEffect::Host(seq![fresh(copy_in(1))], range_of(0).addrs())
    } else if i == 1 {
        CallEffect::Upload(copy_in(2))
    } else if i == 2 {
        CallEffect::Read(copy_in(3))
    } else {
        CallEffect::Host(Seq::empty(), range_of(3).addrs())
    }
}

/// Unit `i` as a call that began and ended.
pub(crate) open spec fn call(given: bool, i: int) -> BegunCall {
    BegunCall {
        at: at(i),
        plan: 0,
        event: event_at(i as nat),
        args: args_here(),
        sent: if i == 1 || i == 2 {
            IMap::<nat, Sent>::empty().insert(0, sent_of(i))
        } else {
            IMap::empty()
        },
        held: laid_at(given, i),
        work: effect_of(i),
        running: ISet::empty(),
    }
}

/// The history.
pub(crate) open spec fn moved_on(given: bool) -> History {
    History { start: start(given), acts: Seq::new(4, |i: int| call(given, i)) }
}

/// The entry of unit `i`, made with the ends of all before it.
pub(crate) open spec fn entry_at(i: int) -> Submission {
    Submission::Op {
        at: at(i),
        num: i as nat,
        stream: 0,
        sent: seq![sent_of(i)],
        staged: if i == 1 {
            Some(mem_of(seq![copy_in(2)]))
        } else {
            None
        },
        waits: ISet::new(
            |w: Wait|
                exists|j: int|
                    0 <= j < i && w == Wait::HostObserved(#[trigger] at(j), runs_on(j as nat)),
        ),
        known: ISet::new(
            |k: Know|
                exists|j: int|
                    0 <= j < i && k == Know::Done(0, j as nat, #[trigger] at(j), runs_on(j as nat)),
        ),
    }
}

/// The unit whose entry stands at place `n` of the log of `x`: the host has the first and the last,
/// the device the two between.
pub(crate) open spec fn stands_at(x: DeviceId, n: int) -> int {
    if x == host() {
        3 * n
    } else {
        n + 1
    }
}

/// The place of unit `i` in its log.
pub(crate) open spec fn place_in_log(i: int) -> int {
    if i < 2 {
        0
    } else {
        1
    }
}

/// The step as an invocation of the plan.
pub(crate) open spec fn step(given: bool) -> PlanInvocation {
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: args_here(),
        names: IMap::empty(),
        units: Seq::new(
            4,
            |u: int|
                UnitEvent {
                    args: args_here(),
                    events: seq![execution_of(moved_on(given), u)],
                    body_values: IMap::empty(),
                },
        ),
    }
}

/// **The run.**
pub(crate) open spec fn run(given: bool) -> Run {
    Run {
        step_graph: arbitrary(),
        invocations: seq![step(given)],
        ingress: IMap::empty(),
        weights: IMap::empty(),
        engine_fed: ISet::empty(),
        emitted: Seq::empty(),
        trace: trace_of(moved_on(given)),
        logs: IMap::new(
            |x: DeviceId| x == host() || x == chip(),
            |x: DeviceId| Seq::new(2, |n: int| entry_at(stands_at(x, n))),
        ),
        sid: 0,
        captured: IMap::empty(),
        given: seq![(chip(), 768int, 256nat)],
    }
}

/// What lay there when unit `i` began is what the history says.
pub(crate) proof fn lemma_laid(given: bool, i: int)
    requires
        0 <= i <= 4,
    ensures
        laid_before(moved_on(given), i) == laid_at(given, i),
    decreases i,
{
    let h = moved_on(given);
    if i > 0 {
        lemma_laid(given, i - 1);
        let p = run_of_act(h.acts[i - 1]);
        assert(h.acts[i - 1] == call(given, i - 1));
        assert(ended(call(given, i - 1)));
        if i <= 3 {
            assert(p.given() =~= seq![copy_in(i as nat)]);
            assert(p.after() =~= laid_at(given, i));
        } else {
            assert(p.after() =~= laid_at(given, 3));
        }
    }
}

/// The names: four events, each on its row, an entry for each, and an op for each in the same
/// order. An entry knows the ends of all before it.
pub(crate) proof fn lemma_names(given: bool)
    ensures
        ({
            let (d, r) = (hosted_plan(), run(given));
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) <==> e.step == 0 && e.unit < 4 && e.local == 0
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) ==> event_of(d, r, e) == event_at(e.unit) && e == at(
                    e.unit as int,
                )
            &&& forall|e: EventRef, x: DeviceId|
                is_event(d, r, e) ==> (#[trigger] parts(d, r, e).contains(x) <==> x == runs_on(
                    e.unit,
                ))
            &&& forall|i: int| 0 <= i < 4 ==> is_event(d, r, #[trigger] at(i))
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> (x == host() || x == chip()) && 0 <= n < 2 && e == at(
                    stands_at(x, n),
                )
            &&& r.trace.ops.len() == 4
            &&& forall|i: int|
                0 <= i < 4 ==> op_ref(#[trigger] r.trace.ops[i]) == at(i) && r.trace.ops[i].plan
                    == 0
            &&& r.invocations.len() == 1 && r.invocations[0] == step(given)
            &&& !is_host(d.devices, chip()) && is_host(d.devices, host()) && chip() != host()
            &&& forall|x: DeviceId| #[trigger] is_host(d.devices, x) ==> x == host()
        }),
{
    reveal(entry_has);
    let (d, r) = (hosted_plan(), run(given));
    lemma_units(0);
    lemma_units(1);
    lemma_units(2);
    lemma_units(3);
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies event_of(d, r, e) == event_at(
        e.unit,
    ) && e == at(e.unit as int) by {
        lemma_units(e.unit as int);
    }
    assert forall|e: EventRef, x: DeviceId| is_event(d, r, e) implies (#[trigger] parts(
        d,
        r,
        e,
    ).contains(x) <==> x == runs_on(e.unit)) by {
        lemma_units(e.unit as int);
        let ls = event_of(d, r, e).launches;
        assert(ls[0].device == runs_on(e.unit));
    }
    assert forall|x: DeviceId, n: int| (x == host() || x == chip()) && 0 <= n < 2 implies (
    #[trigger] r.logs[x][n]) == entry_at(stands_at(x, n)) by {}
    assert forall|i: int| 0 <= i < 4 implies op_ref(#[trigger] r.trace.ops[i]) == at(i)
        && r.trace.ops[i].plan == 0 by {
        assert(moved_on(given).acts[i] == call(given, i));
    }
}

/// Where unit `i` stands.
pub(crate) proof fn lemma_stands(given: bool, i: int)
    requires
        0 <= i < 4,
    ensures
        run(given).logs.contains_key(runs_on(i as nat)),
        0 <= place_in_log(i) < 2 && stands_at(runs_on(i as nat), place_in_log(i)) == i,
        run(given).logs[runs_on(i as nat)][place_in_log(i)] == entry_at(i),
        logged(run(given).logs, runs_on(i as nat), place_in_log(i), at(i)),
{
    reveal(entry_has);
}

/// What an entry knows: the ends of the units before its own.
pub(crate) proof fn lemma_knows(given: bool, x: DeviceId, n: int, k: Know)
    ensures
        knew(run(given), x, n, k) <==> (x == host() || x == chip()) && 0 <= n < 2 && exists|j: int|
            0 <= j < stands_at(x, n) && k == Know::Done(
                0,
                j as nat,
                #[trigger] at(j),
                runs_on(j as nat),
            ),
        forall|e: EventRef, y: DeviceId| #[trigger]
            knew_done(run(given), x, n, e, y) <==> (x == host() || x == chip()) && 0 <= n < 2
                && e.step == 0 && e.local == 0 && e.unit < stands_at(x, n) && y == runs_on(e.unit),
{
    let r = run(given);
    reveal(knew_done);
    if (x == host() || x == chip()) && 0 <= n < 2 {
        assert(r.logs[x][n] == entry_at(stands_at(x, n)));
        assert forall|e: EventRef, y: DeviceId|
            e.step == 0 && e.local == 0 && e.unit < stands_at(x, n) && y == runs_on(
                e.unit,
            ) implies #[trigger] knew_done(r, x, n, e, y) by {
            let j = e.unit as int;
            assert(at(j) == e);
            assert(entry_at(stands_at(x, n))->Op_known.contains(
                Know::Done(0, j as nat, at(j), runs_on(j as nat)),
            ));
            assert(knew(r, x, n, Know::Done(r.sid, j as nat, e, y)));
        }
    }
}

/// What unit `u` reads and writes here, at any memory.
pub(crate) proof fn lemma_moves_here(m: Mem, u: nat)
    requires
        u < 4,
    ensures
        views_footprint(m, args_here(), event_at(u).reads) == range_of(u).addrs(),
        views_write_bytes(m, args_here(), event_at(u).writes) == if u < 3 {
            range_of(u + 1).addrs()
        } else {
            ISet::empty()
        },
{
    lemma_moves(args_here(), m, u);
}

} // verus!
