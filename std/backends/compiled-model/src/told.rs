//! **The history that a right story tells** (`follows`). The history is what the claim's trace is
//! written from, and it has the host's own work in it. Its calls of the device are the entries of
//! the story, one for one. So what the story shows by the driver's calls, the history has: each
//! program that ended kept to its event (`theorem_programs`), and each read brought the bytes that
//! the memory had (`theorem_reads`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
#[cfg(verus_keep_ghost)]
use crate::declared::*;
#[cfg(verus_keep_ghost)]
use crate::history::*;
#[cfg(verus_keep_ghost)]
use crate::keeps_events::*;
#[cfg(verus_keep_ghost)]
use crate::laid::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
#[cfg(verus_keep_ghost)]
use crate::story::*;
use coral_spec::execution::memory::DeviceId;
use crate::calls::{CallMade, ProgramData};
use crate::story::Story;
use vstd::prelude::*;

verus! {

/// What a device did: the programs that it has, the calls that its driver got, and the story of its
/// log.
pub ghost struct ToldDevice {
    /// The device.
    pub dev: DeviceId,
    /// Its programs.
    pub table: Seq<ProgramData>,
    /// The driver's calls.
    pub calls: Seq<CallMade>,
    /// The story.
    pub story: Story,
}

/// How many calls of the device stand before call `i` of the history.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn entries_before(h: History, i: int) -> int
    decreases i,
{
    if i <= 0 {
        0
    } else if h.acts[i - 1].work is Host {
        entries_before(h, i - 1)
    } else {
        entries_before(h, i - 1) + 1
    }
}

/// The arrays that the backend held at an entry over the arrays `laid`: beside them, those that a
/// launch hands over.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn held_at(laid: Seq<Laid>, n: EntryNote) -> Seq<Laid> {
    match n {
        EntryNote::Launch(l) => laid + l.takes,
        _ => laid,
    }
}

/// What an entry did, as the history says it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn effect_of(table: Seq<ProgramData>, laid: Seq<Laid>, n: EntryNote) -> CallEffect {
    match n {
        EntryNote::Launch(l) => {
            let run = run_of_launch(table[l.program], laid, l);
            CallEffect::Program(run.gives, run.used_up)
        },
        EntryNote::Upload { to } => CallEffect::Upload(to),
        EntryNote::ReadBack { to, .. } => CallEffect::Read(to),
    }
}

/// Call `i` of the history is entry `n` of the story.
#[verifier::opaque]
pub open spec fn is_entry(t: ToldDevice, h: History, i: int, n: int) -> bool {
    let (a, e) = (h.acts[i], t.story.entries[n]);
    &&& 0 <= n < t.story.entries.len()
    &&& a.sent == IMap::<nat, Sent>::empty().insert(0, e.sent)
    &&& a.held == held_at(laid_before(h, i), e.note)
    &&& a.work == effect_of(t.table, laid_before(h, i), e.note)
    &&& ended(a) ==> entry_over(t.calls, e.note)
}

/// The host's own work `a` lays nothing over the device `dev`.
#[verifier::opaque]
pub open spec fn stays_on_the_host(dev: DeviceId, a: BegunCall) -> bool {
    forall|r: int|
        0 <= r < results_of(a.work).len() ==> (#[trigger] results_of(a.work)[r]).array.at.device
            != dev
}

/// **The history `h` follows the story**: both begin with the same memory of the device (the host's
/// bytes, which come later, stand in the history alone), each call of the device is the entry whose
/// turn it is, and the host's work stays on the host. A call of the device that has not ended is
/// the device's last.
#[verifier::opaque]
pub open spec fn follows(t: ToldDevice, h: History) -> bool {
    &&& same_on(t.dev, mem_of(h.start), mem_of(t.story.start))
    &&& forall|i: int|
        0 <= i < h.acts.len() ==> if (#[trigger] h.acts[i]).work is Host {
            h.acts[i].held == laid_before(h, i) && stays_on_the_host(t.dev, h.acts[i])
        } else {
            is_entry(t, h, i, entries_before(h, i))
        }
    &&& forall|i: int, j: int|
        0 <= i < j < h.acts.len() && !((#[trigger] h.acts[i]).work is Host) && !((
        #[trigger] h.acts[j]).work is Host) ==> ended(h.acts[i])
}

/// The two memories have the same bytes on `dev`.
#[verifier::opaque]
pub open spec fn same_on(dev: DeviceId, m0: Mem, m1: Mem) -> bool {
    forall|x: Addr|
        x.device == dev ==> (#[trigger] m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)) && (
        m0.bytes.contains_key(x) ==> m0.bytes[x] == m1.bytes[x])
}

/// Laying the same arrays over both keeps them the same.
pub proof fn lemma_same_lay(dev: DeviceId, a: Seq<Laid>, b: Seq<Laid>, more: Seq<Laid>)
    requires
        same_on(dev, mem_of(a), mem_of(b)),
    ensures
        same_on(dev, mem_of(a + more), mem_of(b + more)),
{
    reveal(same_on);
    lemma_lay_all(a, more);
    lemma_lay_all(b, more);
    assert forall|x: Addr| x.device == dev implies (#[trigger] mem_of(a + more).bytes.contains_key(
        x,
    ) <==> mem_of(b + more).bytes.contains_key(x)) && (mem_of(a + more).bytes.contains_key(x)
        ==> mem_of(a + more).bytes[x] == mem_of(b + more).bytes[x]) by {
        if !ranges(more).contains(x) {
            assert(ranges(more).complement().contains(x));
            assert(mem_of(a).bytes.contains_key(x) <==> mem_of(b).bytes.contains_key(x));
        }
    }
}

/// Arrays that lie elsewhere change nothing on `dev`.
pub proof fn lemma_same_elsewhere(dev: DeviceId, a: Seq<Laid>, more: Seq<Laid>)
    requires
        forall|r: int| 0 <= r < more.len() ==> (#[trigger] more[r]).at.device != dev,
    ensures
        same_on(dev, mem_of(a + more), mem_of(a)),
{
    reveal(same_on);
    lemma_lay_all(a, more);
    assert forall|x: Addr| x.device == dev implies (#[trigger] mem_of(a + more).bytes.contains_key(
        x,
    ) <==> mem_of(a).bytes.contains_key(x)) && (mem_of(a + more).bytes.contains_key(x) ==> mem_of(
        a + more,
    ).bytes[x] == mem_of(a).bytes[x]) by {
        lemma_newest(more, x);
        assert(ranges(more).complement().contains(x));
    }
}

/// What one ended call of the history left: what lay there, and its results.
proof fn lemma_after(t: ToldDevice, h: History, i: int)
    requires
        follows(t, h),
        0 <= i < h.acts.len(),
        ended(h.acts[i]),
    ensures
        laid_before(h, i + 1) == h.acts[i].held + run_of_act(h.acts[i]).given(),
        !(h.acts[i].work is Host) ==> run_of_act(h.acts[i]).given() == lays(
            t.story.entries[entries_before(h, i)].note,
        ),
{
    reveal(follows);
    reveal(is_entry);
    let a = h.acts[i];
    if !(a.work is Host) {
        let note = t.story.entries[entries_before(h, i)].note;
        assert(run_of_act(a).given() =~= lays(note));
    }
}

/// **At each call the history's memory of the device is the story's.**
pub proof fn lemma_same_memory(t: ToldDevice, h: History, i: int)
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
        0 <= i <= h.acts.len(),
        forall|j: int| 0 <= j < i && !((#[trigger] h.acts[j]).work is Host) ==> ended(h.acts[j]),
    ensures
        0 <= entries_before(h, i) <= i,
        same_on(t.dev, mem_of(laid_before(h, i)), mem_of(laid_at(t.story, entries_before(h, i)))),
    decreases i,
{
    if i == 0 {
        reveal(follows);
    } else {
        let a = h.acts[i - 1];
        let n = entries_before(h, i - 1);
        let (hist, story) = (laid_before(h, i - 1), laid_at(t.story, n));
        lemma_same_memory(t, h, i - 1);
        if !ended(a) {
        } else if a.work is Host {
            lemma_after(t, h, i - 1);
            let more = run_of_act(a).given();
            assert(a.held == hist && stays_on_the_host(t.dev, a)) by {
                reveal(follows);
            }
            reveal(stays_on_the_host);
            assert forall|r: int| 0 <= r < more.len() implies (#[trigger] more[r]).at.device
                != t.dev by {
                assert(more[r] == results_of(a.work)[r].array);
            }
            lemma_same_elsewhere(t.dev, hist, more);
            reveal(same_on);
        } else {
            lemma_after(t, h, i - 1);
            let note = t.story.entries[n].note;
            assert(a.held == held_at(hist, note) && n < t.story.entries.len()) by {
                reveal(follows);
                reveal(is_entry);
            }
            lemma_held(t, h, i - 1);
            assert(same_on(t.dev, mem_of(a.held), mem_of(story)));
            lemma_same_lay(t.dev, a.held, story, lays(note));
            assert(laid_at(t.story, n + 1) == story + lays(note));
        }
    }
}

/// What the backend held at a call of the device was the memory, and the entry is right over it.
proof fn lemma_held(t: ToldDevice, h: History, i: int)
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
        0 <= i < h.acts.len(),
        !(h.acts[i].work is Host),
        0 <= entries_before(h, i),
        same_on(t.dev, mem_of(laid_before(h, i)), mem_of(laid_at(t.story, entries_before(h, i)))),
    ensures
        entries_before(h, i) < t.story.entries.len(),
        is_entry(t, h, i, entries_before(h, i)),
        mem_of(h.acts[i].held) == mem_of(laid_before(h, i)),
        entry_right(
            t.table,
            t.calls,
            t.dev,
            mem_of(laid_before(h, i)),
            t.story.entries[entries_before(h, i)],
        ),
{
    let n = entries_before(h, i);
    let e = t.story.entries[n];
    let (laid, m) = (laid_before(h, i), mem_of(laid_at(t.story, n)));
    assert(is_entry(t, h, i, n)) by {
        reveal(follows);
    }
    reveal(is_entry);
    assert(entry_right(t.table, t.calls, t.dev, m, e)) by {
        reveal(story_right);
    }
    lemma_right_on_the_same(t, m, mem_of(laid), e);
    if let EntryNote::Launch(l) = e.note {
        reveal(entry_right);
        reveal(launch_right);
        reveal(lies_right);
        reveal(dealt);
        let p = t.table[l.program];
        assert forall|k: int| 0 <= k < l.takes.len() implies mem_has(
            mem_of(laid),
            #[trigger] l.takes[k],
        ) by {
            let _ = p.takes[k];
        }
        lemma_lay_all_same(laid, l.takes);
    }
}

/// An entry that is right over one memory is right over another with the same bytes on the device.
proof fn lemma_right_on_the_same(t: ToldDevice, m0: Mem, m1: Mem, e: StoryEntry)
    requires
        entry_right(t.table, t.calls, t.dev, m0, e),
        same_on(t.dev, m1, m0),
    ensures
        entry_right(t.table, t.calls, t.dev, m1, e),
{
    reveal(entry_right);
    reveal(same_on);
    match e.note {
        EntryNote::Launch(l) => {
            reveal(launch_right);
            reveal(lies_right);
            let p = t.table[l.program];
            assert forall|k: int| 0 <= k < p.takes.len() implies at_pointer(
                e.sent,
                t.dev,
                #[trigger] p.takes[k],
                l.takes[k],
            ) && mem_has(m1, l.takes[k]) by {
                assert(at_pointer(e.sent, t.dev, p.takes[k], l.takes[k]));
                assert(mem_has(m0, l.takes[k]));
                reveal(mem_has);
                assert forall|x: Addr| #[trigger]
                    covers(l.takes[k], x) implies m1.bytes.contains_key(x) && m1.bytes[x]
                    == byte_at(l.takes[k], x) by {
                    assert(x.device == t.dev);
                    assert(m0.bytes.contains_key(x));
                    assert(m1.bytes.contains_key(x) <==> m0.bytes.contains_key(x));
                }
            }
        },
        EntryNote::Upload { .. } => {},
        EntryNote::ReadBack { from, to, .. } => {
            reveal(holds_at);
            assert forall|k: int| 0 <= k < to.bytes.len() implies {
                &&& #[trigger] m1.bytes.contains_key(
                    Addr { device: from.device(), offset: from.base() + k },
                )
                &&& m1.bytes[Addr { device: from.device(), offset: from.base() + k }] == to.bytes[k]
            } by {
                let x = Addr { device: from.device(), offset: from.base() + k };
                assert(m0.bytes[x] == to.bytes[k]);
                assert(m1.bytes.contains_key(x) <==> m0.bytes.contains_key(x));
            }
        },
    }
}

/// **The driver's word of an end carries what the file did**: of each call that ended, and ran a
/// program. The driver's `wait` promises it.
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
#[verifier::opaque]
pub open spec fn ends_mean(
    calls: Seq<CallMade>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    forall|c: int|
        0 <= c < calls.len() && #[trigger] call_ended(calls, c) ==> (
        calls[c] matches CallMade::RanFile { file, ran } ==> file_ran(file, ran))
}

/// **Each launch of the history received what its event's launch receives**, at the memory where it
/// began. `pack` shows it at every memory.
#[verifier::opaque]
pub open spec fn launches_received(t: ToldDevice, h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Program ==> receives(
            h.acts[i].event,
            h.acts[i].args,
            LaunchAt {
                dev: t.dev,
                m: mem_of(laid_before(h, i)),
                sent: t.story.entries[entries_before(h, i)].sent,
            },
        )
}

/// **What the backend held at every call was the memory** (`held_is_memory`), by the story alone.
pub proof fn theorem_held(t: ToldDevice, h: History)
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
    ensures
        held_is_memory(h),
{
    reveal(held_is_memory);
    assert forall|i: int| 0 <= i < h.acts.len() implies mem_of((#[trigger] h.acts[i]).held)
        == mem_of(laid_before(h, i)) by {
        if h.acts[i].work is Host {
            reveal(follows);
        } else {
            lemma_before(t, h, i);
            lemma_held(t, h, i);
        }
    }
}

/// Before a call of the device every other one has ended, so the memory there is the story's.
proof fn lemma_before(t: ToldDevice, h: History, i: int)
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
        0 <= i < h.acts.len(),
        !(h.acts[i].work is Host),
    ensures
        0 <= entries_before(h, i),
        same_on(t.dev, mem_of(laid_before(h, i)), mem_of(laid_at(t.story, entries_before(h, i)))),
{
    assert forall|j: int| 0 <= j < i && !((#[trigger] h.acts[j]).work is Host) implies ended(
        h.acts[j],
    ) by {
        reveal(follows);
        let _ = h.acts[i];
    }
    lemma_same_memory(t, h, i);
}

/// **A program of the history that has ended is the driver's call that its entry names**: that call
/// ran the file of the program whose text the launch names, on what the memory had, and the file
/// did it. `on`: where it was launched, over the arrays that lay there.
pub proof fn lemma_launch_of(
    t: ToldDevice,
    h: History,
    i: int,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> (r: (LaunchNote, LaunchAt))
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
        ends_mean(t.calls, file_ran),
        launches_received(t, h),
        0 <= i < h.acts.len(),
        ended(h.acts[i]) && h.acts[i].work is Program,
    ensures
        r.1.dev == t.dev && r.1.m == mem_of(laid_before(h, i)),
        0 <= r.0.program < t.table.len() && launch_right(t.table[r.0.program], t.calls, r.1, r.0),
        receives(h.acts[i].event, h.acts[i].args, r.1),
        r.1.sent.code == t.table[r.0.program].text,
        t.calls[r.0.call] matches CallMade::RanFile { file, ran } ==> file_ran(file, ran),
        run_of_act(h.acts[i]) == run_of_launch(t.table[r.0.program], laid_before(h, i), r.0),
        0 <= entries_before(h, i) < t.story.entries.len(),
        t.story.entries[entries_before(h, i)].note == EntryNote::Launch(r.0),
{
    lemma_before(t, h, i);
    lemma_held(t, h, i);
    let (a, n) = (h.acts[i], entries_before(h, i));
    let e = t.story.entries[n];
    let laid = laid_before(h, i);
    reveal(is_entry);
    let l = e.note->Launch_0;
    assert(e.note == EntryNote::Launch(l));
    let on = LaunchAt { dev: t.dev, m: mem_of(laid), sent: e.sent };
    reveal(entry_right);
    assert(launch_right(t.table[l.program], t.calls, on, l));
    assert(receives(a.event, a.args, on)) by {
        reveal(launches_received);
    }
    assert(e.sent.code == t.table[l.program].text) by {
        reveal(launch_right);
    }
    assert(call_ended(t.calls, l.call)) by {
        reveal(entry_over);
    }
    assert(t.calls[l.call] matches CallMade::RanFile { file, ran } ==> file_ran(file, ran)) by {
        reveal(ends_mean);
        reveal(launch_right);
    }
    assert(run_of_act(a) == run_of_launch(t.table[l.program], laid, l));
    (l, on)
}

/// **Each program that has ended kept to its event** (`programs_keep_events`): shown by the
/// driver's calls and by what is believed of the declared programs.
pub proof fn theorem_programs(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    h: History,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
        ends_mean(t.calls, file_ran),
        tells(d, r, h),
        programs_declared(d, t.table, file_ran),
        invocations_args_ok(d, r),
        launches_received(t, h),
    ensures
        programs_keep_events(h),
{
    reveal(programs_keep_events);
    assert forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i])
            && h.acts[i].work is Program implies act_keeps_event(h, i) by {
        let (a, laid) = (h.acts[i], laid_before(h, i));
        let (l, on) = lemma_launch_of(t, h, i, file_ran);
        lemma_believed(d, t, r, h, i, l, file_ran);
        theorem_launch_keeps_event(
            t.table[l.program],
            a.event,
            allowed_by(d, a.plan),
            file_ran,
            t.calls,
            EndedLaunch { laid, args: a.args, on, note: l },
        );
        reveal(act_keeps_event);
    }
}

/// The program of a launch is believed right for the launch's event and arguments: its text is the
/// one that the event names, and the plan allows them.
proof fn lemma_believed(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    h: History,
    i: int,
    l: LaunchNote,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        tells(d, r, h),
        programs_declared(d, t.table, file_ran),
        invocations_args_ok(d, r),
        0 <= i < h.acts.len(),
        0 <= l.program < t.table.len(),
        h.acts[i].event.launches.len() == 1,
        h.acts[i].event.launches[0].digest == t.table[l.program].text,
    ensures
        program_right(t.table[l.program], h.acts[i].event, allowed_by(d, h.acts[i].plan), file_ran),
        allowed_by(d, h.acts[i].plan)(h.acts[i].args),
{
    let a = h.acts[i];
    assert(act_named(d, r, a)) by {
        reveal(tells);
    }
    reveal(act_named);
    reveal(programs_declared);
    let (q, u, j) = (a.plan, a.at.unit as int, a.at.local as int);
    assert(contract_of(d, q, u).events[j] == a.event);
    assert(invocation_args_ok(d, r.invocations[a.at.step as int]));
    assert(args_ok(d, a.plan, a.args));
    assert(t.table[l.program].text == a.event.launches[0].digest);
}

/// **Each read brought the bytes that the memory had**: call `i` read the range of its entry, and
/// laid just these bytes over the host's.
pub proof fn theorem_reads(t: ToldDevice, h: History, i: int)
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
        0 <= i < h.acts.len(),
        h.acts[i].work is Read,
    ensures
        t.story.entries[entries_before(h, i)].note matches EntryNote::ReadBack { from, to, .. }
            && h.acts[i].work == CallEffect::Read(to) && holds_at(
            mem_of(laid_before(h, i)),
            from,
            to.bytes,
        ),
{
    lemma_before(t, h, i);
    lemma_held(t, h, i);
    reveal(is_entry);
    reveal(entry_right);
}

} // verus!
