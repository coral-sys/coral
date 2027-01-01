//! **Two launches on one queue**, as a run of a plan of two units: program 1 updates page 1 of the
//! kept table, program 3 reads it and writes byte 4. The history of that run meets all that is
//! asked (`history_right`), so the theorem about the device's assumptions says something. Each
//! fault breaks one conjunct, and the others are shown to hold beside it.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::kept_rules::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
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

/// Unit `u`'s event.
pub(crate) open spec fn unit_event(u: nat) -> AtomicEvent {
    if u == 0 {
        writes_page_1()
    } else {
        reads_page_1()
    }
}

/// The occurrence of unit `u`.
pub(crate) open spec fn occurrence(u: nat) -> EventRef {
    EventRef { step: 0, unit: u, local: 0 }
}

/// A plan of the two units, on a host (device 0) and the device (device 1).
pub(crate) open spec fn deployment() -> Deployment {
    let unit = |u: nat| Unit { contract: ContractId(u), binding: arbitrary(), stream: 0 };
    let plan = ExecutionPlan {
        units: seq![unit(0), unit(1)],
        streams: 1,
        sync: ISet::empty().insert((0nat, 1nat)),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame: ArgFrame { params: IMap::empty(), allocs: IMap::empty(), buffers: IMap::empty() },
    };
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(|c: ContractId| c.0 < 2, |c: ContractId| contract(unit_event(c.0))),
        plans: seq![plan],
        devices: seq![
            DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
            DeviceInfo { node: 0, kind: DeviceKind::Device { backend: seq!['t'] }, ordinal: 0 },
        ],
    }
}

/// What the call of program `program` received: its digest and the kept table's first byte.
pub(crate) open spec fn received_by(program: u8) -> Sent {
    Sent {
        code: seq![program],
        words: seq![SlotWord::Ptr(Some(byte(0)))],
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// The program of unit `u`.
pub(crate) open spec fn program_of(u: nat) -> u8 {
    if u == 0 {
        1
    } else {
        3
    }
}

/// The entry of unit `u`, made with the evidence `known`.
pub(crate) open spec fn entry_of_unit(u: nat, known: ISet<Know>) -> Submission {
    Submission::Op {
        at: occurrence(u),
        num: u,
        stream: 0,
        sent: seq![received_by(program_of(u))],
        staged: None,
        waits: ISet::empty(),
        known,
    }
}

/// The log of the device: both units, the second made with the evidence `known`.
pub(crate) open spec fn log(known: ISet<Know>) -> SubmitLog {
    seq![entry_of_unit(0, ISet::empty()), entry_of_unit(1, known)]
}

/// The evidence that the first launch has ended.
pub(crate) open spec fn first_ended() -> ISet<Know> {
    ISet::empty().insert(Know::Done(0, 0, occurrence(0), chip()))
}

/// The run that has history `h` and that log.
pub(crate) open spec fn run_with(h: History, known: ISet<Know>) -> Run {
    let unit = UnitEvent {
        args: places(),
        events: seq![execution_of(h, 0)],
        body_values: IMap::empty(),
    };
    Run {
        step_graph: arbitrary(),
        invocations: seq![
            PlanInvocation {
                steps: Seq::empty(),
                plan: 0,
                args: places(),
                names: IMap::empty(),
                units: seq![unit, unit],
            },
        ],
        ingress: IMap::empty(),
        weights: IMap::empty(),
        engine_fed: ISet::empty(),
        emitted: Seq::empty(),
        trace: trace_of(h),
        logs: IMap::empty().insert(chip(), log(known)),
        sid: 0,
        captured: IMap::empty(),
        given: Seq::empty(),
    }
}

/// Unit `u`'s launch, ended, when the backend held the arrays `held`: it took array `taken` of them
/// and gave `a` in its place.
pub(crate) open spec fn launched(u: nat, held: Seq<Laid>, a: Laid, taken: int) -> BegunCall {
    BegunCall {
        at: occurrence(u),
        plan: 0,
        event: unit_event(u),
        args: places(),
        sent: IMap::empty().insert(0, received_by(program_of(u))),
        held,
        work: CallEffect::Program(seq![in_place(a, taken)], ISet::empty().insert(taken)),
        running: ISet::empty(),
    }
}

/// The two launches, the second on the first one's result.
pub(crate) open spec fn in_order() -> History {
    History {
        start: seq![kept()],
        acts: seq![
            launched(0, seq![kept()], kept_with_page_1(), 0),
            launched(1, updated().after(), kept_twice(), 1),
        ],
    }
}

/// How many calls had begun when entry `n` was made: when the second was, the first.
pub(crate) open spec fn begun() -> spec_fn(DeviceId, int) -> int {
    |x: DeviceId, n: int|
        if n <= 0 {
            0
        } else if n == 1 {
            1
        } else {
            2
        }
}

/// The names of the run: its two events, on the device alone, and its two entries.
proof fn lemma_names(h: History, known: ISet<Know>)
    ensures
        ({
            let (d, r) = (deployment(), run_with(h, known));
            &&& !is_host(d.devices, chip())
            &&& forall|e: EventRef| is_event(d, r, e) <==> e == occurrence(0) || e == occurrence(1)
            &&& forall|u: nat| u < 2 ==> event_of(d, r, #[trigger] occurrence(u)) == unit_event(u)
            &&& forall|u: nat, x: DeviceId|
                u < 2 ==> (#[trigger] parts(d, r, occurrence(u)).contains(x) <==> x == chip())
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> x == chip() && ((n == 0 && e == occurrence(0)) || (n
                    == 1 && e == occurrence(1)))
        }),
{
    reveal(entry_has);
    let (d, r) = (deployment(), run_with(h, known));
    assert(d.plans[0].units[0].contract == ContractId(0) && d.plans[0].units[1].contract
        == ContractId(1));
    assert(contract_of(d, 0, 0).events =~= seq![unit_event(0)]);
    assert(contract_of(d, 0, 1).events =~= seq![unit_event(1)]);
    assert forall|e: EventRef| is_event(d, r, e) <==> e == occurrence(0) || e == occurrence(1) by {
        if is_event(d, r, e) {
            assert(e.unit == 0 || e.unit == 1);
            assert(e.local == 0);
        }
    }
    assert forall|u: nat, x: DeviceId| u < 2 implies (#[trigger] parts(
        d,
        r,
        occurrence(u),
    ).contains(x) <==> x == chip()) by {
        assert(event_of(d, r, occurrence(u)) == unit_event(u));
        assert(unit_event(u).launches[0].device == chip());
    }
    assert(r.logs[chip()] == log(known));
}

/// The logs and the plan are of one device.
proof fn lemma_queue(h: History, known: ISet<Know>)
    ensures
        one_queue(deployment(), run_with(h, known), chip()),
{
    reveal(one_queue);
    lemma_names(h, known);
}

/// `launches_on` of an event of one launch on the device.
pub(crate) proof fn lemma_one_launch(e: AtomicEvent)
    requires
        e.launches.len() == 1,
        e.launches[0].device == chip(),
    ensures
        launches_on(e.launches, chip()) == seq![0int],
{
    reveal_with_fuel(Seq::filter, 2);
    let all = Seq::new(e.launches.len(), |i: int| i);
    assert(all =~= seq![0int]);
    assert(all.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(e.launches, chip()) =~= seq![0int]);
}

/// Call `i` of `h` received what entry `n`, that of its unit `u`, says.
proof fn lemma_noted(h: History, known: ISet<Know>, i: int, u: nat)
    requires
        0 <= i < h.acts.len(),
        u < 2,
        h.acts[i].at == occurrence(u),
        h.acts[i].work is Program,
        h.acts[i].sent == IMap::<nat, Sent>::empty().insert(0, received_by(program_of(u))),
    ensures
        logged(run_with(h, known).logs, chip(), u as int, h.acts[i].at),
        entry_ran(deployment(), run_with(h, known), chip(), u as int, op_of(h, i)),
{
    lemma_names(h, known);
    lemma_one_launch(unit_event(u));
    reveal(entry_ran);
    reveal(calls_received);
    let r = run_with(h, known);
    let o = op_of(h, i);
    assert(op_ref(o) == occurrence(u));
    assert(r.logs[chip()][u as int] == if u == 0 {
        entry_of_unit(0, ISet::empty())
    } else {
        entry_of_unit(1, known)
    });
}

/// A history of calls with the names of their units, each of another one, is that of its run.
proof fn lemma_tells(h: History, known: ISet<Know>)
    requires
        forall|i: int|
            0 <= i < h.acts.len() ==> {
                let a = #[trigger] h.acts[i];
                &&& a.at == occurrence(0) || a.at == occurrence(1)
                &&& a.event == unit_event(a.at.unit) && a.plan == 0 && a.args == places()
                &&& a.running.subset_of(ISet::empty().insert(chip())) && a.work is Program
            },
        forall|i: int, j: int|
            0 <= i < j < h.acts.len() ==> (#[trigger] h.acts[i]).at != (#[trigger] h.acts[j]).at,
    ensures
        tells(deployment(), run_with(h, known), h),
{
    reveal(tells);
    reveal(act_named);
    lemma_names(h, known);
    let r = run_with(h, known);
    assert forall|i: int| 0 <= i < h.acts.len() implies act_named(
        deployment(),
        r,
        #[trigger] h.acts[i],
    ) && exists|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, h.acts[i].at) by {
        let a = h.acts[i];
        assert(a.at == occurrence(a.at.unit));
        assert(logged(r.logs, chip(), a.at.unit as int, a.at));
        assert forall|x: DeviceId| a.running.contains(x) implies parts(
            deployment(),
            r,
            a.at,
        ).contains(x) by {
            assert(ISet::empty().insert(chip()).contains(x));
        }
    }
}

/// The arrays under each launch of `in_order`.
proof fn lemma_in_order_arrays()
    ensures
        run_of_act(in_order().acts[0]) == updated(),
        run_of_act(in_order().acts[1]) == second(1),
        held_is_memory(in_order()),
{
    let h = in_order();
    reveal_with_fuel(laid_before, 3);
    reveal(held_is_memory);
    assert(ended(h.acts[0]));
    assert(laid_before(h, 1) == updated().after());
}

/// **The run is right in every word**, and the theorem gives the assumptions about the device for
/// it. The second entry was made with the evidence that the first launch had ended.
pub(crate) proof fn queue_is_taken()
    ensures
        history_right(
            deployment(),
            run_with(in_order(), first_ended()),
            in_order(),
            chip(),
            begun(),
        ),
        device_ran_logged_calls(deployment(), run_with(in_order(), first_ended())),
        device_safe(deployment(), run_with(in_order(), first_ended())),
        knew_done(run_with(in_order(), first_ended()), chip(), 1, occurrence(0), chip()),
{
    let (d, h) = (deployment(), in_order());
    let r = run_with(h, first_ended());
    lemma_names(h, first_ended());
    lemma_queue(h, first_ended());
    lemma_tells(h, first_ended());
    lemma_in_order_arrays();
    in_place_is_taken();
    second_takes_the_first_ones_result();
    assert(acts_keep_events(h)) by {
        reveal(acts_keep_events);
        reveal(act_keeps_event);
    }
    assert(queue_in_order(r, h, chip())) by {
        reveal(queue_in_order);
        assert(h.acts[0].at == occurrence(0) && ended(h.acts[0]));
    }
    assert(log_notes_calls(d, r, h, chip())) by {
        reveal(log_notes_calls);
        lemma_noted(h, first_ended(), 0, 0);
        lemma_noted(h, first_ended(), 1, 1);
    }
    lemma_reported(h);
    assert(knew(r, chip(), 1, Know::Done(r.sid, 0, occurrence(0), chip())));
    assert(knew_done(r, chip(), 1, occurrence(0), chip())) by {
        reveal(knew_done);
    }
    theorem_device_assumptions(d, r, h, chip(), begun());
}

/// What the second entry was made with: the end of the first launch, and nothing else is known
/// anywhere.
proof fn lemma_known(h: History, x: DeviceId, n: int, e: EventRef, y: DeviceId)
    ensures
        knew_done(run_with(h, first_ended()), x, n, e, y) <==> x == chip() && n == 1 && e
            == occurrence(0) && y == chip(),
        !knew_done(run_with(h, ISet::empty()), x, n, e, y),
{
    reveal(knew_done);
    let r = run_with(h, first_ended());
    assert(entry_known(r.logs[chip()][1]) == first_ended());
    assert(entry_known(r.logs[chip()][0]) == ISet::<Know>::empty());
    assert(knew(r, chip(), 1, Know::Done(r.sid, 0, occurrence(0), chip())));
}

/// With the first launch ended and the calls in the order of their entries, that end was reported
/// late enough.
proof fn lemma_reported(h: History)
    requires
        h == in_order(),
    ensures
        ends_reported_late(deployment(), run_with(h, first_ended()), h, chip(), begun()),
{
    reveal(ends_reported_late);
    lemma_names(h, first_ended());
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(run_with(h, first_ended()), x, n, e, y) && !is_host(
            deployment().devices,
            y,
        ) implies y == chip() && exists|i: int|
        0 <= i < h.acts.len() && i < begun()(x, n) && #[trigger] h.acts[i].at == e && ended(
            h.acts[i],
        ) by {
        lemma_known(h, x, n, e, y);
        assert(h.acts[0].at == occurrence(0) && ended(h.acts[0]));
    }
}

// ---------------------------------------------------------------- Faults
/// The kept table with byte 4 changed alone: what the second launch gives when it runs first.
pub(crate) open spec fn kept_with_byte_4() -> Laid {
    array(0, seq![10u8, 11, 12, 13, 94, 15, 16, 17])
}

/// The second entry's launch ran before the first one's.
pub(crate) open spec fn overtaken() -> History {
    History {
        start: seq![kept()],
        acts: seq![
            launched(1, seq![kept()], kept_with_byte_4(), 0),
            launched(0, seq![kept(), kept_with_byte_4()], kept_twice(), 1),
        ],
    }
}

/// **A launch that overtakes the one before it** is refused by `queue_in_order`, while the names,
/// the queue and the notes of the log are right.
pub(crate) proof fn overtaking_is_refused()
    ensures
        !queue_in_order(run_with(overtaken(), ISet::empty()), overtaken(), chip()),
        tells(deployment(), run_with(overtaken(), ISet::empty()), overtaken()),
        one_queue(deployment(), run_with(overtaken(), ISet::empty()), chip()),
        log_notes_calls(deployment(), run_with(overtaken(), ISet::empty()), overtaken(), chip()),
{
    let h = overtaken();
    let r = run_with(h, ISet::empty());
    lemma_names(h, ISet::empty());
    lemma_queue(h, ISet::empty());
    lemma_tells(h, ISet::empty());
    assert(log_notes_calls(deployment(), r, h, chip())) by {
        reveal(log_notes_calls);
        lemma_noted(h, ISet::empty(), 0, 1);
        lemma_noted(h, ISet::empty(), 1, 0);
    }
    reveal(queue_in_order);
    assert(logged(r.logs, chip(), 0, occurrence(0)) && logged(r.logs, chip(), 1, h.acts[0].at));
}

/// The first launch failed in the middle, or still runs: it has the kept table, and gave nothing
/// yet.
pub(crate) open spec fn not_ended() -> BegunCall {
    BegunCall {
        running: ISet::empty().insert(chip()),
        ..launched(0, seq![kept()], kept_with_page_1(), 0)
    }
}

/// The first launch alone, not ended.
pub(crate) open spec fn first_not_ended() -> History {
    History { start: seq![kept()], acts: seq![not_ended()] }
}

/// The second launch began, on the array that the first still has.
pub(crate) open spec fn began_after_a_failure() -> History {
    History {
        start: seq![kept()],
        acts: seq![not_ended(), launched(1, seq![kept()], kept_with_byte_4(), 0)],
    }
}

/// **A launch behind one that did not end, on the array which that one took**, is refused by
/// `queue_in_order` alone: the list of arrays still has the kept table, so `acts_keep_events` takes
/// the second launch.
pub(crate) proof fn launch_behind_a_failed_one_is_refused()
    ensures
        !queue_in_order(
            run_with(began_after_a_failure(), ISet::empty()),
            began_after_a_failure(),
            chip(),
        ),
        tells(
            deployment(),
            run_with(began_after_a_failure(), ISet::empty()),
            began_after_a_failure(),
        ),
        acts_keep_events(began_after_a_failure()),
        held_is_memory(began_after_a_failure()),
{
    let h = began_after_a_failure();
    let r = run_with(h, ISet::empty());
    lemma_names(h, ISet::empty());
    lemma_tells(h, ISet::empty());
    assert(not_ended().running.contains(chip()));
    assert(!ended(h.acts[0]));
    assert(held_is_memory(h)) by {
        reveal(held_is_memory);
        reveal_with_fuel(laid_before, 3);
        assert(laid_before(h, 1) == seq![kept()]);
    }
    assert(acts_keep_events(h)) by {
        reveal(acts_keep_events);
        reveal(act_keeps_event);
        reveal_with_fuel(laid_before, 3);
        let before = seq![kept()];
        assert(laid_before(h, 1) == before);
        assert(run_of_act(h.acts[1]) == gave(before, in_place(kept_with_byte_4(), 0)));
        assert forall|x: Addr| covers(before[0], x) implies #[trigger] newest(before, x) == Some(
            0int,
        ) by {
            lemma_one_array(kept(), x);
        }
        lemma_in_place(before, kept_with_byte_4(), 0);
        lemma_byte_4(mem_of(before));
        lemma_program(reads_page_1(), before, in_place(kept_with_byte_4(), 0));
        reveal(result_keeps);
    }
    reveal(queue_in_order);
    assert(logged(r.logs, chip(), 0, occurrence(0)) && logged(r.logs, chip(), 1, h.acts[1].at));
    assert(h.acts[0].at == occurrence(0));
}

/// The run of that history whose host was then told that the second launch had ended.
pub(crate) open spec fn later_end_reported() -> Run {
    let saw = Submission::Saw {
        refs: ISet::empty(),
        num: 2,
        known: ISet::empty().insert(Know::Done(0, 1, occurrence(1), chip())),
    };
    Run {
        logs: IMap::empty().insert(chip(), log(ISet::empty()).push(saw)),
        ..run_with(began_after_a_failure(), ISet::empty())
    }
}

/// **The end of a later launch reported while an earlier one had failed** is refused by
/// `queue_in_order`; the report itself is a true one, so `ends_reported_late` takes it.
pub(crate) proof fn later_end_behind_a_failed_launch_is_refused()
    ensures
        !queue_in_order(later_end_reported(), began_after_a_failure(), chip()),
        ends_reported_late(
            deployment(),
            later_end_reported(),
            began_after_a_failure(),
            chip(),
            begun(),
        ),
        knew_done(later_end_reported(), chip(), 2, occurrence(1), chip()),
{
    reveal(entry_has);
    let (d, h, r) = (deployment(), began_after_a_failure(), later_end_reported());
    let entries = r.logs[chip()];
    assert(entries.len() == 3 && entries[0] == entry_of_unit(0, ISet::empty()) && entries[1]
        == entry_of_unit(1, ISet::empty()));
    assert(entries[2] is Saw);
    assert(not_ended().running.contains(chip()));
    assert(!ended(h.acts[0]) && ended(h.acts[1]));
    assert(!queue_in_order(r, h, chip())) by {
        reveal(queue_in_order);
        assert(logged(r.logs, chip(), 0, occurrence(0)) && logged(r.logs, chip(), 1, h.acts[1].at));
        assert(h.acts[0].at == occurrence(0));
    }
    reveal(knew_done);
    assert(knew(r, chip(), 2, Know::Done(r.sid, 1, occurrence(1), chip())));
    assert(ends_reported_late(d, r, h, chip(), begun())) by {
        reveal(ends_reported_late);
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
            knew_done(r, x, n, e, y) && !is_host(d.devices, y) implies y == chip() && exists|i: int|

            0 <= i < h.acts.len() && i < begun()(x, n) && #[trigger] h.acts[i].at == e && ended(
                h.acts[i],
            ) by {
            assert(x == chip() && n == 2 && e == occurrence(1) && y == chip());
            assert(h.acts[1].at == e);
        }
    }
}

/// **An end reported before it came** is refused by `ends_reported_late`, however many calls had
/// begun when each entry was made. The same history without that report is right in every word.
pub(crate) proof fn early_end_is_refused()
    ensures
        forall|made: spec_fn(DeviceId, int) -> int|
            !#[trigger] ends_reported_late(
                deployment(),
                run_with(first_not_ended(), first_ended()),
                first_not_ended(),
                chip(),
                made,
            ),
        history_right(
            deployment(),
            run_with(first_not_ended(), ISet::empty()),
            first_not_ended(),
            chip(),
            begun(),
        ),
{
    let (d, h) = (deployment(), first_not_ended());
    assert(not_ended().running.contains(chip()));
    assert(!ended(h.acts[0]));
    assert forall|made: spec_fn(DeviceId, int) -> int|
        !#[trigger] ends_reported_late(d, run_with(h, first_ended()), h, chip(), made) by {
        reveal(ends_reported_late);
        lemma_known(h, chip(), 1, occurrence(0), chip());
        assert(!is_host(d.devices, chip()));
    }
    let r = run_with(h, ISet::empty());
    lemma_names(h, ISet::empty());
    lemma_queue(h, ISet::empty());
    lemma_tells(h, ISet::empty());
    assert(acts_keep_events(h)) by {
        reveal(acts_keep_events);
    }
    assert(held_is_memory(h)) by {
        reveal(held_is_memory);
        reveal_with_fuel(laid_before, 1);
    }
    assert(queue_in_order(r, h, chip())) by {
        reveal(queue_in_order);
    }
    assert(log_notes_calls(d, r, h, chip())) by {
        reveal(log_notes_calls);
        lemma_noted(h, ISet::empty(), 0, 0);
    }
    assert(ends_reported_late(d, r, h, chip(), begun())) by {
        reveal(ends_reported_late);
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
            !#[trigger] knew_done(r, x, n, e, y) by {
            lemma_known(h, x, n, e, y);
        }
    }
}

/// The first launch ran another program than its entry says.
pub(crate) open spec fn other_program_ran() -> History {
    History {
        start: seq![kept()],
        acts: seq![
            BegunCall {
                sent: IMap::empty().insert(0, received_by(9)),
                ..launched(0, seq![kept()], kept_with_page_1(), 0)
            },
        ],
    }
}

/// **A call of another program than the log says** is refused by `log_notes_calls`, while its names
/// are right.
pub(crate) proof fn other_program_is_refused()
    ensures
        !log_notes_calls(
            deployment(),
            run_with(other_program_ran(), ISet::empty()),
            other_program_ran(),
            chip(),
        ),
        tells(deployment(), run_with(other_program_ran(), ISet::empty()), other_program_ran()),
{
    let (d, h) = (deployment(), other_program_ran());
    let r = run_with(h, ISet::empty());
    lemma_names(h, ISet::empty());
    lemma_tells(h, ISet::empty());
    lemma_one_launch(unit_event(0));
    reveal(log_notes_calls);
    reveal(entry_ran);
    reveal(calls_received);
    assert(parts(d, r, h.acts[0].at).contains(chip()));
    if log_notes_calls(d, r, h, chip()) {
        let n = choose|n: int| #[trigger]
            logged(r.logs, chip(), n, h.acts[0].at) && entry_ran(d, r, chip(), n, op_of(h, 0));
        assert(n == 0);
        assert(r.logs[chip()][0] == entry_of_unit(0, ISet::empty()));
        assert(op_ref(op_of(h, 0)) == occurrence(0));
        let sent = seq![received_by(1)];
        assert(sent[0] == op_of(h, 0).sent[0]);
        assert(sent[0].code[0] == 1 && received_by(9).code[0] == 9);
    }
}

/// One launch that ran twice.
pub(crate) open spec fn ran_twice() -> History {
    History {
        start: seq![kept()],
        acts: seq![
            launched(0, seq![kept()], kept_with_page_1(), 0),
            launched(0, updated().after(), kept_with_page_1(), 1),
        ],
    }
}

/// The right run, but a second chip has a log of its own.
pub(crate) open spec fn on_two_chips() -> Run {
    let r = run_with(in_order(), first_ended());
    Run { logs: r.logs.insert(DeviceId(2), log(ISet::empty())), ..r }
}

/// The right run, but the device captured a graph.
pub(crate) open spec fn captured_a_graph() -> Run {
    let graph = RecordedGraph { nodes: Seq::empty(), ..arbitrary() };
    Run {
        captured: IMap::empty().insert((chip(), 0nat), graph),
        ..run_with(in_order(), first_ended())
    }
}

/// **One occurrence that ran twice** is refused by `tells`; **a second device** and **a captured
/// graph** by `one_queue`. The right run differs from each in that alone (`queue_is_taken`).
pub(crate) proof fn twice_and_two_queues_are_refused()
    ensures
        !tells(deployment(), run_with(ran_twice(), ISet::empty()), ran_twice()),
        !one_queue(deployment(), on_two_chips(), chip()),
        !one_queue(deployment(), captured_a_graph(), chip()),
        one_queue(deployment(), run_with(in_order(), first_ended()), chip()),
{
    reveal(tells);
    let h = ran_twice();
    assert(h.acts[0].at == h.acts[1].at);
    lemma_queue(in_order(), first_ended());
    reveal(one_queue);
    assert(on_two_chips().logs.contains_key(DeviceId(2)) && !is_host(
        deployment().devices,
        DeviceId(2),
    ));
    assert(captured_a_graph().captured.contains_key((chip(), 0nat)));
}

} // verus!
