//! What was done: six calls, the arrays that they gave, and that this history is right
//! (`history_right`).
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use crate::example::rules::*;
#[cfg(verus_keep_ghost)]
use crate::queue::lemma_one_launch;
#[cfg(verus_keep_ghost)]
use crate::small::{fresh, in_place, lemma_one_array, range};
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

/// Where buffer `b` starts at step `k`. The three on the device stay, and each step has a slot and
/// an outbox of its own. No number is an address on both devices.
pub(crate) open spec fn place(k: int, b: nat) -> Addr {
    if b == 0 {
        byte(256)
    } else if b == 1 {
        byte(512)
    } else if b == 2 {
        byte(768)
    } else if b == 3 {
        Addr { device: host(), offset: 4096 + 256 * k }
    } else {
        Addr { device: host(), offset: 8192 + 256 * k }
    }
}

/// Step `k`'s arguments.
pub(crate) open spec fn args_of(k: int) -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(|b: BufferId| b.0 < 5, |b: BufferId| place(k, b.0)),
    }
}

/// The occurrence of call `i`: unit `i % 3` of step `i / 3`.
pub(crate) open spec fn at(i: int) -> EventRef {
    EventRef { step: (i / 3) as nat, unit: (i % 3) as nat, local: 0 }
}

/// The kept array after `v` steps: page 1 is the last step's.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn kept_after(v: int) -> Seq<u8> {
    Seq::new(
        8,
        |n: int|
            if v > 0 && 2 <= n < 4 {
                (90 + v) as u8
            } else {
                (10 + n) as u8
            },
    )
}

/// `len` bytes of value `value`.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn same_bytes(len: nat, value: u8) -> Seq<u8> {
    Seq::new(len, |n: int| value)
}

/// Every array in the order in which it was laid: at the start zeros for the table and the result,
/// and the kept array; then what the six calls gave, the second and the fifth two each.
pub(crate) open spec fn array_at(j: int) -> Laid {
    if j == 0 {
        Laid { at: range(768, 8), bytes: same_bytes(8, 0) }
    } else if j == 1 {
        Laid { at: range(512, 4), bytes: same_bytes(4, 0) }
    } else if j == 2 {
        Laid { at: range(256, 8), bytes: kept_after(0) }
    } else if j == 3 {
        Laid { at: range(768, 8), bytes: same_bytes(8, 31) }
    } else if j == 4 {
        Laid { at: range(256, 8), bytes: kept_after(1) }
    } else if j == 5 {
        Laid { at: range(512, 4), bytes: same_bytes(4, 31) }
    } else if j == 6 {
        Laid { at: MemRange { device: host(), base: 8192, len: 4 }, bytes: same_bytes(4, 31) }
    } else if j == 7 {
        Laid { at: range(768, 8), bytes: same_bytes(8, 32) }
    } else if j == 8 {
        Laid { at: range(256, 8), bytes: kept_after(2) }
    } else if j == 9 {
        Laid { at: range(512, 4), bytes: same_bytes(4, 32) }
    } else {
        Laid { at: MemRange { device: host(), base: 8448, len: 4 }, bytes: same_bytes(4, 32) }
    }
}

/// How many arrays had been laid when call `i` began.
pub(crate) open spec fn laid_until(i: int) -> int {
    if i <= 0 {
        3
    } else if i == 1 {
        4
    } else if i == 2 {
        6
    } else if i == 3 {
        7
    } else if i == 4 {
        8
    } else if i == 5 {
        10
    } else {
        11
    }
}

/// The arrays when call `i` began.
pub(crate) open spec fn arrays_before(i: int) -> Seq<Laid> {
    Seq::new(laid_until(i) as nat, |j: int| array_at(j))
}

/// Which array the program of step `k` takes: the kept one, at the second step as the first step
/// gave it back.
pub(crate) open spec fn taken(k: int) -> int {
    if k == 0 {
        2
    } else {
        4
    }
}

/// What call `i` received: the digest of its code, the addresses of its buffers, and of a copy the
/// length.
pub(crate) open spec fn sent_of(i: int) -> Sent {
    Sent {
        code: seq![(i % 3) as u8],
        words: handed((i % 3) as nat).map_values(|b: nat| SlotWord::Ptr(Some(place(i / 3, b))))
            + if i % 3 == 1 {
            Seq::empty()
        } else {
            seq![SlotWord::Scalar(Some(len_of(handed((i % 3) as nat)[1]) as int), 8)]
        },
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// What call `i` did.
pub(crate) open spec fn effect_of(i: int) -> CallEffect {
    let first = array_at(laid_until(i));
    if i % 3 == 0 {
        CallEffect::Upload(first)
    } else if i % 3 == 1 {
        CallEffect::Program(
            seq![in_place(first, taken(i / 3)), fresh(array_at(laid_until(i) + 1))],
            ISet::empty().insert(taken(i / 3)),
        )
    } else {
        CallEffect::Read(first)
    }
}

/// Call `i`, ended.
pub(crate) open spec fn call(i: int) -> BegunCall {
    BegunCall {
        at: at(i),
        plan: 0,
        event: event_at((i % 3) as nat),
        args: args_of(i / 3),
        sent: IMap::empty().insert(0, sent_of(i)),
        held: arrays_before(i),
        work: effect_of(i),
        running: ISet::empty(),
    }
}

/// **The history.**
pub(crate) open spec fn two_steps() -> History {
    History { start: arrays_before(0), acts: Seq::new(6, |i: int| call(i)) }
}

/// What the host had seen when it made the entry of call `i`: at the second step's upload, that the
/// first upload had ended.
pub(crate) open spec fn seen_at(i: int) -> ISet<Know> {
    if i == 3 {
        ISet::empty().insert(Know::Done(0, 0, at(0), chip()))
    } else {
        ISet::empty()
    }
}

/// The entry of call `i`, made with that evidence.
pub(crate) open spec fn entry_at(i: int) -> Submission {
    Submission::Op {
        at: at(i),
        num: i as nat,
        stream: 0,
        sent: seq![sent_of(i)],
        staged: if i % 3 == 0 {
            Some(mem_of(seq![array_at(laid_until(i))]))
        } else {
            None
        },
        waits: ISet::empty(),
        known: seen_at(i),
    }
}

/// Step `k` as an invocation of the plan.
pub(crate) open spec fn step_at(k: int) -> PlanInvocation {
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: args_of(k),
        names: IMap::empty(),
        units: Seq::new(
            3,
            |u: int|
                UnitEvent {
                    args: args_of(k),
                    events: seq![execution_of(two_steps(), 3 * k + u)],
                    body_values: IMap::empty(),
                },
        ),
    }
}

/// **The run.**
pub(crate) open spec fn run() -> Run {
    Run {
        step_graph: arbitrary(),
        invocations: Seq::new(2, |k: int| step_at(k)),
        ingress: IMap::empty(),
        weights: IMap::empty(),
        engine_fed: ISet::empty(),
        emitted: Seq::empty(),
        trace: trace_of(two_steps()),
        logs: IMap::empty().insert(chip(), Seq::new(6, |i: int| entry_at(i))),
        sid: 0,
        captured: IMap::empty(),
        given: seq![(chip(), 256int, 256nat), (chip(), 512int, 256nat), (chip(), 768int, 256nat)],
    }
}

/// What lay there when call `i` began is what the backend held.
pub(crate) proof fn lemma_laid(i: int)
    requires
        0 <= i <= 6,
    ensures
        laid_before(two_steps(), i) == arrays_before(i),
    decreases i,
{
    let h = two_steps();
    reveal_with_fuel(laid_before, 2);
    if i > 0 {
        lemma_laid(i - 1);
        let p = run_of_act(h.acts[i - 1]);
        assert(h.acts[i - 1] == call(i - 1));
        assert(ended(call(i - 1)));
        assert(p.given().len() == laid_until(i) - laid_until(i - 1));
        assert(p.after() =~= arrays_before(i));
    }
}

/// What unit `u` writes at step `k`, in any memory.
pub(crate) proof fn lemma_writes_at(m: Mem, k: int, u: nat)
    requires
        u < 3,
    ensures
        views_write_bytes(m, args_of(k), event_at(u).writes) == if u == 0 {
            byte_range(place(k, 2), 8)
        } else if u == 1 {
            byte_range(byte(258), 2).union(byte_range(place(k, 1), 4))
        } else {
            byte_range(place(k, 4), 4)
        },
{
    let a = args_of(k);
    if u == 0 {
        lemma_one_write(m, a, written(2, 0, 8));
        lemma_piece_writes(m, a, 2, 0, 8);
    } else if u == 1 {
        lemma_two_writes(m, a, written(0, 2, 2), written(1, 0, 4));
        lemma_piece_writes(m, a, 0, 2, 2);
        lemma_piece_writes(m, a, 1, 0, 4);
    } else {
        lemma_one_write(m, a, written(4, 0, 4));
        lemma_piece_writes(m, a, 4, 0, 4);
    }
}

/// An upload covers the table alone, whatever arrays the backend held.
pub(crate) proof fn lemma_upload_stays(i: int, a: BegunCall)
    requires
        i == 0 || i == 3,
        a.event == event_at(0) && a.args == args_of(i / 3) && a.work == effect_of(i),
    ensures
        stays_in_writes(a),
{
    let t = array_at(laid_until(i));
    assert(run_of_act(a).given() =~= seq![t]);
    assert forall|x: Addr| ranges(seq![t]).contains(x) implies t.at.addrs().contains(x) by {
        lemma_one_array(t, x);
    }
    assert forall|m: Mem|
        ranges(run_of_act(a).given()).subset_of(
            #[trigger] views_write_bytes(m, a.args, a.event.writes),
        ) by {
        lemma_writes_at(m, i / 3, 0);
    }
    reveal(stays_in_writes);
}

/// The kept array that a program takes is seen whole: what was laid after it lies elsewhere.
pub(crate) proof fn lemma_taken_seen(k: int)
    requires
        k == 0 || k == 1,
    ensures
        all_seen(arrays_before(3 * k + 1), taken(k)),
{
    reveal(all_seen);
    let laid = arrays_before(3 * k + 1);
    assert forall|x: Addr| covers(laid[taken(k)], x) implies #[trigger] newest(laid, x) == Some(
        taken(k),
    ) by {
        assert forall|j: int| taken(k) < j < laid.len() implies !covers(#[trigger] laid[j], x) by {
            assert(laid[j] == array_at(j));
        }
        lemma_newest_is(laid, x, taken(k));
    }
}

/// A program kept to its event: page 1 of the kept array and the four bytes of the result.
proof fn lemma_program_keeps(k: int)
    requires
        k == 0 || k == 1,
    ensures
        act_keeps_event(two_steps(), 3 * k + 1),
{
    let i = 3 * k + 1;
    let a = call(i);
    let p = run_of_act(a);
    let m0 = mem_of(p.before);
    assert(two_steps().acts[i] == a);
    assert(a.event == event_at(1) && a.args == args_of(k));
    let (kept, new) = (p.gives[0], p.gives[1]);
    assert(kept == in_place(array_at(laid_until(i)), taken(k)) && new == fresh(
        array_at(laid_until(i) + 1),
    ));
    assert(p.before[taken(k)] == array_at(taken(k)));
    lemma_taken_seen(k);
    assert(handed_over(p)) by {
        reveal(handed_over);
    }
    lemma_writes_at(m0, k, 1);
    assert(program_ok(a.event, a.args, p)) by {
        reveal(program_ok);
        reveal(result_keeps);
    }
    reveal(act_keeps_event);
}

/// A read covers the outbox alone, whatever arrays the backend held.
pub(crate) proof fn lemma_read_keeps(h: History, k: int)
    requires
        k == 0 || k == 1,
        h.acts[3 * k + 2].event == event_at(2) && h.acts[3 * k + 2].args == args_of(k),
        h.acts[3 * k + 2].work == effect_of(3 * k + 2),
    ensures
        act_keeps_event(h, 3 * k + 2),
{
    let i = 3 * k + 2;
    let a = h.acts[i];
    let p = run_of_act(a);
    assert(p.gives[0] == fresh(array_at(laid_until(i))));
    lemma_writes_at(mem_of(p.before), k, 2);
    assert(handed_over(p)) by {
        reveal(handed_over);
    }
    assert(program_ok(a.event, a.args, p)) by {
        reveal(program_ok);
        reveal(result_keeps);
    }
    reveal(act_keeps_event);
}

/// Every call kept to what is asked of its kind, over arrays that were the memory.
proof fn lemma_calls_keep()
    ensures
        acts_keep_events(two_steps()),
        held_is_memory(two_steps()),
{
    let h = two_steps();
    assert forall|i: int| 0 <= i < 6 implies #[trigger] h.acts[i] == call(i) by {}
    lemma_upload_stays(0, call(0));
    lemma_upload_stays(3, call(3));
    lemma_program_keeps(0);
    lemma_program_keeps(1);
    lemma_read_keeps(h, 0);
    lemma_read_keeps(h, 1);
    reveal(acts_keep_events);
    assert forall|i: int| 0 <= i < h.acts.len() implies mem_of((#[trigger] h.acts[i]).held)
        == mem_of(laid_before(h, i)) by {
        lemma_laid(i);
    }
    reveal(held_is_memory);
}

/// Call `i` received what its entry says.
proof fn lemma_call_noted(i: int)
    requires
        0 <= i < 6,
    ensures
        entry_ran(sealed_plan(), run(), chip(), i, op_of(two_steps(), i)),
{
    lemma_names();
    let o = op_of(two_steps(), i);
    assert(two_steps().acts[i] == call(i));
    assert(op_ref(o) == at(i));
    lemma_one_launch(event_at((i % 3) as nat));
    assert(run().logs[chip()][i] == entry_at(i));
    reveal(entry_ran);
    reveal(calls_received);
}

/// Call `i` has its names in the run, and stands in the log.
proof fn lemma_call_named(i: int)
    requires
        0 <= i < 6,
    ensures
        act_named(sealed_plan(), run(), call(i)),
        logged(run().logs, chip(), i, call(i).at),
{
    lemma_names();
    assert(is_event(sealed_plan(), run(), at(i)));
    assert(run().invocations[i / 3] == step_at(i / 3));
    reveal(act_named);
}

/// The history is that of the run.
pub(crate) proof fn lemma_told()
    ensures
        tells(sealed_plan(), run(), two_steps()),
        one_queue(sealed_plan(), run(), chip()),
{
    let (d, r, h) = (sealed_plan(), run(), two_steps());
    lemma_names();
    reveal(tells);
    reveal(one_queue);
    assert forall|i: int| 0 <= i < h.acts.len() implies act_named(d, r, #[trigger] h.acts[i])
        && exists|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, h.acts[i].at) by {
        assert(h.acts[i] == call(i));
        lemma_call_named(i);
    }
    assert forall|i: int, j: int| 0 <= i < j < h.acts.len() implies (#[trigger] h.acts[i]).at != (
    #[trigger] h.acts[j]).at by {
        assert(h.acts[i] == call(i) && h.acts[j] == call(j));
    }
}

/// The calls stand in the order of their entries, each received what its entry says, and the one
/// end that was reported had come.
proof fn lemma_logged_in_order()
    ensures
        queue_in_order(run(), two_steps(), chip()),
        log_notes_calls(sealed_plan(), run(), two_steps(), chip()),
        ends_reported_late(sealed_plan(), run(), two_steps(), chip(), |x: DeviceId, n: int| n),
{
    let (d, r, h) = (sealed_plan(), run(), two_steps());
    lemma_names();
    assert forall|i: int| 0 <= i < 6 implies (#[trigger] h.acts[i]).at == at(i) && ended(
        h.acts[i],
    ) by {
        assert(h.acts[i] == call(i));
    }
    assert(queue_in_order(r, h, chip())) by {
        reveal(queue_in_order);
        assert forall|j: int, n: int, n2: int, e: EventRef|
            0 <= j < h.acts.len() && n < n2 && #[trigger] logged(r.logs, chip(), n, e)
                && #[trigger] logged(r.logs, chip(), n2, h.acts[j].at) implies exists|i: int|
            0 <= i < j && #[trigger] h.acts[i].at == e && ended(h.acts[i]) by {
            assert(n2 == j);
            assert(h.acts[n].at == e && ended(h.acts[n]));
        }
    }
    assert(log_notes_calls(d, r, h, chip())) by {
        reveal(log_notes_calls);
        assert forall|i: int|
            0 <= i < h.acts.len() && parts(d, r, (#[trigger] h.acts[i]).at).contains(
                chip(),
            ) implies exists|n: int| #[trigger]
            logged(r.logs, chip(), n, h.acts[i].at) && entry_ran(d, r, chip(), n, op_of(h, i)) by {
            lemma_call_noted(i);
            assert(logged(r.logs, chip(), i, h.acts[i].at));
        }
    }
    assert(ends_reported_late(d, r, h, chip(), |x: DeviceId, n: int| n)) by {
        reveal(ends_reported_late);
        reveal(knew_done);
        assert(h.acts[0].at == at(0) && ended(h.acts[0]));
    }
}

/// **The history is right in every word.**
pub(crate) proof fn lemma_history_right()
    ensures
        history_right(sealed_plan(), run(), two_steps(), chip(), |x: DeviceId, n: int| n),
{
    lemma_told();
    lemma_calls_keep();
    lemma_logged_in_order();
}

} // verus!
