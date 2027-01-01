//! **With the weight in the first memory all ten assumptions hold of the run** (`all_ten_hold`),
//! and everything that is believed of its logs is true of it: the driver told of the end that the
//! host knew, and the host read what was last put into its slot.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::duties::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::plan::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::red::lemma_asked;
#[cfg(verus_keep_ghost)]
use crate::hosted::rules::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::run::*;
#[cfg(verus_keep_ghost)]
use crate::small::{fresh, lemma_one_array};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ends::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::keeps_events::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::known::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::{
    brought_by, copy_words, entry_over, entry_right, lemma_one_stretch, may_tell, story_right,
    Story, StoryEntry,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::{
    ends_mean, entries_before, follows, is_entry, launches_received, same_on, stays_on_the_host,
    ToldDevice,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::whole::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The device's side
/// The weight as an array of the one chip.
pub(crate) open spec fn on_chip() -> ChipBytes {
    ChipBytes {
        chip: 0,
        kind: ArrayKind { element: 4, width: 1, dims: seq![4nat] },
        bytes: weight(),
    }
}

/// The driver's calls: the weight goes to the chip, a read of it begins, and both end.
pub(crate) open spec fn driver_calls() -> Seq<CallMade> {
    seq![
        CallMade::Sent { array: on_chip() },
        CallMade::Read { array: on_chip() },
        CallMade::Ended { call: 1 },
        CallMade::Ended { call: 0 },
    ]
}

/// What the device's entry `n` was.
pub(crate) open spec fn note_at(n: int) -> EntryNote {
    if n == 0 {
        EntryNote::Upload { to: copy_in(2) }
    } else {
        EntryNote::ReadBack { from: range_of(2), to: copy_in(3), calls: seq![1int] }
    }
}

/// The story of the device's two entries, over the bytes that it was given: nothing of the host is
/// in it.
pub(crate) open spec fn story() -> Story {
    Story {
        start: seq![zeros()],
        entries: Seq::new(2, |n: int| StoryEntry { sent: sent_of(n + 1), note: note_at(n) }),
    }
}

/// The device's side of the run. It has no program: the four units are copies and the host's work.
pub(crate) open spec fn device_told() -> ToldDevice {
    ToldDevice { dev: chip(), table: Seq::empty(), calls: driver_calls(), story: story() }
}

/// What a file does, of which there is none here.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn no_file() -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists| true
}

/// Both of the device's entries are over by the driver's word.
proof fn lemma_over()
    ensures
        may_tell(driver_calls(), story(), 0) && may_tell(driver_calls(), story(), 1),
        call_ended(driver_calls(), 1),
{
    let calls = driver_calls();
    assert(call_ended(calls, 1)) by {
        reveal(call_ended);
        assert(calls[2] == CallMade::Ended { call: 1 });
    }
    assert(entry_over(calls, story().entries[0].note) && entry_over(calls, story().entries[1].note))
        by {
        reveal(entry_over);
        assert(story().entries[0].note == note_at(0) && story().entries[1].note == note_at(1));
    }
    reveal(may_tell);
}

/// How many ops stand before entry `n` of the device's log.
proof fn lemma_turns(n: int)
    requires
        0 <= n <= 2,
    ensures
        ops_before(run(true).logs[chip()], n) == n,
    decreases n,
{
    if n > 0 {
        lemma_turns(n - 1);
        assert(run(true).logs[chip()][n - 1] == entry_at(n));
    }
}

/// A memory that has every byte of the weight in buffer `b` holds it there.
proof fn lemma_held(m: Mem, b: nat)
    requires
        forall|x: Addr| #[trigger]
            covers(copy_in(b), x) ==> m.bytes.contains_key(x) && m.bytes[x] == byte_at(
                copy_in(b),
                x,
            ),
    ensures
        holds_at(m, range_of(b), weight()),
{
    let (r, w) = (range_of(b), weight());
    assert forall|i: int| 0 <= i < w.len() implies m.bytes.contains_key(
        Addr { device: r.device(), offset: r.base() + i },
    ) && m.bytes[Addr { device: r.device(), offset: r.base() + i }] == #[trigger] w[i] by {
        assert(covers(copy_in(b), Addr { device: r.device(), offset: r.base() + i }));
    }
    reveal(holds_at);
}

/// The story is right by the driver's calls.
proof fn lemma_story()
    ensures
        story_right(Seq::empty(), driver_calls(), chip(), story()),
{
    let (calls, s) = (driver_calls(), story());
    reveal_with_fuel(coral_backend_compiled_model::story::laid_at, 3);
    assert(s.entries[0].note == note_at(0) && s.entries[1].note == note_at(1));
    assert(s.entries[0].sent == sent_of(1) && s.entries[1].sent == sent_of(2));
    let laid = coral_backend_compiled_model::story::laid_at(s, 1);
    assert(laid =~= seq![zeros()].push(copy_in(2)));
    lemma_lay(seq![zeros()], copy_in(2));
    lemma_held(mem_of(laid), 2);
    assert(brought_by(calls, seq![1int], weight())) by {
        assert(weight() =~= weight().subrange(0, 4));
        lemma_one_stretch(calls, 1, weight(), 0);
    }
    assert(sent_of(2).words =~= copy_words(range_of(2), range_of(3))) by {
        assert(range_of(2).addr() == place(2) && range_of(3).addr() == place(3));
    }
    assert(sent_of(1).words[1] == SlotWord::Ptr(Some(range_of(2).addr())));
    reveal(entry_right);
    reveal(story_right);
}

/// **The device kept its story**, and its log tells it.
proof fn lemma_keeps()
    ensures
        run(true).logs.contains_key(chip()),
        keeps_story(device_told(), run(true).logs[chip()], no_file()),
{
    let (t, log) = (device_told(), run(true).logs[chip()]);
    lemma_story();
    assert(log_tells(t, log)) by {
        reveal(log_tells);
        assert forall|n: int| 0 <= n < 2 implies #[trigger] log[n] == entry_at(n + 1) && ops_before(
            log,
            n,
        ) == n && t.story.entries[n].note == note_at(n) && t.story.entries[n].sent == sent_of(
            n + 1,
        ) by {
            lemma_turns(n);
        }
    }
    assert(table_taken(t.table)) by {
        reveal(table_taken);
        reveal(one_text_one_program);
    }
    reveal(ends_mean);
    reveal(keeps_story);
}

// ---------------------------------------------------------------- What is believed of the logs
/// **The host knew the end of the read-back, and the driver had told of it; and it read what was
/// last put into the outbox.**
proof fn lemma_believed()
    ensures
        knew_done(run(true), host(), 1, at(2), chip()),
        known_ends_told(run(true), device_told()),
        reads_give_what_was_put(run(true), device_told(), host_ran()),
{
    let (r, t, ran) = (run(true), device_told(), host_ran());
    lemma_names(true);
    lemma_over();
    lemma_knows(true, host(), 1, Know::Done(0, 2, at(2), chip()));
    assert(known_ends_told(r, t)) by {
        reveal(known_ends_told);
        assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            knew_done(r, x, n, e, t.dev) implies exists|m: int| #[trigger]
            logged(r.logs, t.dev, m, e) && may_tell(
                t.calls,
                t.story,
                ops_before(r.logs[t.dev], m),
            ) by {
            lemma_knows(true, x, n, Know::Done(0, 0, e, t.dev));
            let m = e.unit - 1;
            assert(e == at(m + 1) && stands_at(chip(), m) == m + 1);
            lemma_turns(m);
            assert(logged(r.logs, t.dev, m, e));
        }
    }
    lemma_puts();
    lemma_turns(1);
    let a = copy_in(3);
    assert(r.logs[chip()][1] == entry_at(2) && r.logs[host()][1] == entry_at(3));
    let (read, put) = (InLog { log: host(), n: 1 }, InLog { log: chip(), n: 1 });
    assert(last_put(r, t, ran, read, a, put)) by {
        reveal(last_put);
        assert forall|z: DeviceId, k: int|
            r.logs.contains_key(z) && 0 <= k < r.logs[z].len() && entry_num(r.logs[chip()][1])
                <= entry_num(r.logs[z][k]) <= entry_num(r.logs[host()][1]) && !(z == chip() && k
                == 1) implies match #[trigger] put_on_host(r, t, ran, z, k) {
            Some(b) => b.at.addrs().disjoint(a.at.addrs()),
            None => true,
        } by {
            assert(r.logs[z][k] == entry_at(stands_at(z, k)));
            assert(z == host() && k == 1);
        }
    }
    reveal(reads_give_what_was_put);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && ran.contains_key((x, n)) implies match ran[(x, n)] {
        HostWorkEntry::Read { src, bytes } => exists|put: InLog| #[trigger]
            last_put(r, t, ran, InLog { log: x, n }, Laid { at: src, bytes }, put),
        _ => true,
    } by {
        assert(x == host() && (n == 0 || n == 1));
        if let HostWorkEntry::Read { src, bytes } = ran[(x, n)] {
            assert(n == 1) by {
                assert(ran[(host(), 0int)] == fill_note());
            }
            assert(ran[(host(), 1int)] == read_note());
            assert(Laid { at: src, bytes } == a);
            assert(last_put(r, t, ran, InLog { log: x, n }, Laid { at: src, bytes }, put));
        }
    }
}

/// What the read-back and the host's read put on the host.
proof fn lemma_puts()
    ensures
        put_on_host(run(true), device_told(), host_ran(), chip(), 1) == Some(copy_in(3)),
        put_on_host(run(true), device_told(), host_ran(), host(), 1) is None,
{
    reveal(put_on_host);
    lemma_turns(1);
    assert(run(true).logs[chip()][1] == entry_at(2) && run(true).logs[host()][1] == entry_at(3));
    assert(story().entries[1].note == note_at(1));
}

// ---------------------------------------------------------------- The history is the story's
/// Call `i` has its names in the run.
proof fn lemma_tells()
    ensures
        tells(hosted_plan(), run(true), moved_on(true)),
        one_queue(hosted_plan(), run(true), chip()),
{
    let (d, r, h) = (hosted_plan(), run(true), moved_on(true));
    lemma_names(true);
    assert(one_queue(d, r, chip())) by {
        reveal(one_queue);
        assert forall|e: EventRef, x: DeviceId|
            is_event(d, r, e) && #[trigger] parts(d, r, e).contains(x) && !is_host(
                d.devices,
                x,
            ) implies x == chip() by {
            assert(x == runs_on(e.unit));
        }
    }
    assert forall|i: int| 0 <= i < h.acts.len() implies act_named(d, r, #[trigger] h.acts[i])
        && exists|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, h.acts[i].at) by {
        assert(h.acts[i] == call(true, i));
        assert(is_event(d, r, at(i)));
        lemma_stands(true, i);
        assert(logged(r.logs, runs_on(i as nat), place_in_log(i), h.acts[i].at));
        reveal(act_named);
    }
    assert forall|i: int, j: int| 0 <= i < j < h.acts.len() implies (#[trigger] h.acts[i]).at != (
    #[trigger] h.acts[j]).at by {
        assert(h.acts[i] == call(true, i) && h.acts[j] == call(true, j));
    }
    reveal(tells);
}

/// How many of the device's calls stand before call `i`.
proof fn lemma_entries_before(i: int)
    requires
        0 <= i <= 4,
    ensures
        entries_before(moved_on(true), i) == if i <= 1 {
            0int
        } else if i == 2 {
            1
        } else {
            2
        },
    decreases i,
{
    if i > 0 {
        lemma_entries_before(i - 1);
        assert(moved_on(true).acts[i - 1] == call(true, i - 1));
    }
}

/// **The history is how the story is written down**, with the weight in front of it that the story
/// does not name.
proof fn lemma_written_down()
    ensures
        written_down(hosted_plan(), device_told(), run(true), moved_on(true)),
{
    let (d, t, r, h) = (hosted_plan(), device_told(), run(true), moved_on(true));
    lemma_tells();
    lemma_names(true);
    lemma_over();
    lemma_keeps();
    assert forall|i: int| 0 <= i < 4 implies #[trigger] h.acts[i] == call(true, i) && laid_before(
        h,
        i,
    ) == laid_at(true, i) by {
        lemma_laid(true, i);
    }
    assert(t.story.entries[0].note == note_at(0) && t.story.entries[1].note == note_at(1));
    assert(t.story.entries[0].sent == sent_of(1) && t.story.entries[1].sent == sent_of(2));
    lemma_entries_before(1);
    lemma_entries_before(2);
    assert(same_on(chip(), mem_of(h.start), mem_of(t.story.start))) by {
        reveal(same_on);
        assert(h.start =~= seq![zeros()].push(copy_in(0)));
        lemma_lay(seq![zeros()], copy_in(0));
        assert forall|x: Addr| x.device == chip() implies !#[trigger] copy_in(
            0,
        ).at.addrs().contains(x) by {}
        assert forall|x: Addr| x.device == chip() implies (#[trigger] mem_of(
            h.start,
        ).bytes.contains_key(x) <==> mem_of(t.story.start).bytes.contains_key(x)) && (mem_of(
            h.start,
        ).bytes.contains_key(x) ==> mem_of(h.start).bytes[x] == mem_of(t.story.start).bytes[x]) by {
            assert(copy_in(0).at.addrs().complement().contains(x));
        }
    }
    assert(follows(t, h)) by {
        reveal(is_entry);
        reveal(stays_on_the_host);
        reveal(may_tell);
        assert(h.acts[0].work == effect_of(0) && h.acts[1].work == effect_of(1));
        assert(h.acts[2].work == effect_of(2) && h.acts[3].work == effect_of(3));
        assert(is_entry(t, h, 1, 0) && is_entry(t, h, 2, 1));
        assert(stays_on_the_host(chip(), h.acts[0]) && stays_on_the_host(chip(), h.acts[3]));
        reveal(follows);
    }
    assert(calls_in_log(t, r, h)) by {
        reveal(keeps_story);
        reveal(calls_in_log);
        lemma_turns(0);
        lemma_turns(1);
        lemma_stands(true, 1);
        lemma_stands(true, 2);
        assert(logged(r.logs, chip(), 0, h.acts[1].at) && logged(r.logs, chip(), 1, h.acts[2].at));
    }
    assert(ends_in_time(d, r, h, chip())) by {
        reveal(ends_in_time);
        reveal(begun_from);
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
            knew_done(r, x, n, e, y) && !is_host(d.devices, y) implies y == chip() && exists|i: int|
         #[trigger]
            ended_as(h, i, e) && forall|j: int|
                0 <= j < h.acts.len() && #[trigger] begun_from(r, h, x, n, j) ==> i < j by {
            lemma_knows(true, x, n, Know::Done(0, 0, e, y));
            assert(ended_as(h, e.unit as int, e));
        }
    }
    reveal(written_down);
}

/// The four calls kept to their events.
proof fn lemma_calls_keep()
    ensures
        uploads_stay_in_writes(moved_on(true)),
        reads_keep_events(moved_on(true)),
        host_work_stays_in_writes(moved_on(true)),
{
    let h = moved_on(true);
    assert forall|i: int| 0 <= i < 4 implies #[trigger] h.acts[i] == call(true, i) && (i < 3
        ==> stays_in_writes(call(true, i))) && (i == 3 ==> stays_in_writes(call(true, i))) by {
        let a = call(true, i);
        assert forall|m: Mem|
            ranges(run_of_act(a).given()).subset_of(
                #[trigger] views_write_bytes(m, a.args, a.event.writes),
            ) by {
            lemma_moves_here(m, i as nat);
            if i < 3 {
                let one = copy_in((i + 1) as nat);
                assert(run_of_act(a).given() =~= seq![one]);
                assert forall|x: Addr|
                    ranges(seq![one]).contains(x) implies one.at.addrs().contains(x) by {
                    lemma_one_array(one, x);
                }
            } else {
                assert(run_of_act(a).given() =~= Seq::<Laid>::empty());
            }
        }
        reveal(stays_in_writes);
    }
    assert(act_keeps_event(h, 2)) by {
        let (a, p) = (h.acts[2], run_of_act(h.acts[2]));
        assert(p.gives[0] == fresh(copy_in(3)) && p.gives.len() == 1);
        lemma_moves_here(mem_of(p.before), 2);
        reveal(handed_over);
        reveal(program_ok);
        reveal(result_keeps);
        reveal(act_keeps_event);
    }
    reveal(uploads_stay_in_writes);
    reveal(reads_keep_events);
    reveal(host_work_stays_in_writes);
}

/// The six assumptions about the device.
proof fn lemma_six()
    ensures
        ({
            let (d, r) = (hosted_plan(), run(true));
            &&& device_trace_wf_ok(d, r) && device_ran_logged_calls(d, r) && device_respects_waits(
                d,
                r,
            )
            &&& completion_reports_truthful(d, r) && device_safe(d, r) && device_trace_logged(d, r)
        }),
{
    let (d, t, r, h) = (hosted_plan(), device_told(), run(true), moved_on(true));
    lemma_keeps();
    lemma_written_down();
    lemma_tells();
    lemma_calls_keep();
    lemma_entries(true);
    assert forall|i: int| 0 <= i < 4 implies !((#[trigger] h.acts[i]).work is Program) by {
        assert(h.acts[i] == call(true, i));
    }
    reveal(programs_declared);
    reveal(launches_received);
    lemma_args(true);
    theorem_told_device(d, t, r, h, no_file());
}

// ---------------------------------------------------------------- The host's side, from its own
// words
/// The weight lies in buffer `b` once the unit before it has ended; in buffer 0 from the start.
proof fn lemma_there(i: int, b: nat)
    requires
        0 <= i <= 4,
        b == 0 || (b <= 3 && b <= i),
    ensures
        forall|x: Addr| #[trigger]
            covers(copy_in(b), x) ==> mem_of(laid_at(true, i)).bytes.contains_key(x) && mem_of(
                laid_at(true, i),
            ).bytes[x] == byte_at(copy_in(b), x),
    decreases i,
{
    if i == 0 {
        assert(start(true) =~= seq![zeros()].push(copy_in(0)));
        lemma_lay(seq![zeros()], copy_in(0));
    } else if i <= 3 {
        lemma_lay(laid_at(true, i - 1), copy_in(i as nat));
        if b != i {
            lemma_there(i - 1, b);
            assert forall|x: Addr| #[trigger] covers(copy_in(b), x) implies copy_in(
                i as nat,
            ).at.addrs().complement().contains(x) by {}
        }
    } else {
        lemma_there(3, b);
    }
}

/// **What each of the host's two units did, on its own past.**
proof fn lemma_host_did(i: int)
    requires
        i == 0 || i == 3,
    ensures
        host_work_did(
            host_ran()[(host(), place_in_log(i))],
            past_run(hosted_plan(), run(true)).trace.ops[i],
            true,
        ),
{
    let (d, r, h) = (hosted_plan(), run(true), moved_on(true));
    let p = past_run(d, r);
    lemma_names(true);
    lemma_laid(true, i);
    lemma_laid(true, i + 1);
    let (o, pm) = (r.trace.ops[i], past_mem(d, r, i));
    assert(h.acts[i] == call(true, i));
    assert(p.trace.ops[i] == past_op(d, r, i));
    assert(o.event.m0 == mem_of(laid_at(true, i)));
    reveal(host_work_did);
    if i == 0 {
        assert(pm == r.trace.mem0);
        lemma_there(0, 0);
        lemma_held(pm, 0);
        let one = copy_in(1);
        assert(run_of_act(call(true, 0)).given() =~= seq![one]);
        assert forall|x: Addr| ranges(seq![one]).contains(x) <==> one.at.addrs().contains(x) by {
            lemma_one_array(one, x);
        }
        assert(o.event.stores =~= range_of(1).addrs());
        lemma_there(1, 1);
        lemma_held(apply(pm, o.event), 1);
    } else {
        lemma_past_here();
        lemma_there(3, 3);
        lemma_moves_here(pm, 3);
        assert(ranges(run_of_act(call(true, 3)).given()) =~= ISet::<Addr>::empty()) by {
            assert(run_of_act(call(true, 3)).given() =~= Seq::<Laid>::empty());
        }
        assert(apply(pm, o.event).bytes =~= pm.bytes);
        assert forall|x: Addr| #[trigger] covers(copy_in(3), x) implies pm.bytes.contains_key(x)
            && pm.bytes[x] == byte_at(copy_in(3), x) by {
            assert(contract_consults(d, p, 3).contains(x));
        }
        lemma_held(pm, 3);
    }
}

/// The last unit's own past has the trace's bytes in the outbox.
proof fn lemma_past_here()
    ensures
        agree_on(
            past_mem(hosted_plan(), run(true), 3),
            run(true).trace.ops[3].event.m0,
            contract_consults(hosted_plan(), past_run(hosted_plan(), run(true)), 3),
        ),
        forall|x: Addr| #[trigger]
            covers(copy_in(3), x) ==> contract_consults(
                hosted_plan(),
                past_run(hosted_plan(), run(true)),
                3,
            ).contains(x),
{
    let (d, r, h) = (hosted_plan(), run(true), moved_on(true));
    let p = past_run(d, r);
    lemma_names(true);
    lemma_asked(true);
    lemma_six();
    assert(device_trace_wf(r.trace)) by {
        lemma_trace_whole();
    }
    assert forall|w: int| 0 <= w < 3 implies #[trigger] op_writes(d, r, w).subset_of(
        contract_writes(d, p, w),
    ) by {
        let one = copy_in((w + 1) as nat);
        assert(h.acts[w] == call(true, w));
        assert(p.trace.ops[w] == past_op(d, r, w));
        lemma_units(w);
        lemma_moves_here(past_mem(d, r, w), w as nat);
        lemma_moves_here(mem_of(call(true, w).held), w as nat);
        assert(run_of_act(call(true, w)).given() =~= seq![one]);
        assert forall|x: Addr| ranges(seq![one]).contains(x) implies one.at.addrs().contains(x) by {
            lemma_one_array(one, x);
        }
    }
    assert forall|b: int| #[trigger] hb(d, run_fences(r), r.trace, 3, b) implies 3 < b by {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == 3 && path.last() == b && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|
                k: int,
            |
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    r.trace.ops[path[k]],
                    r.trace.ops[path[k + 1]],
                ));
        assert(0 <= path[path.len() - 1] < 4);
        lemma_order(true, 3, b);
    }
    lemma_past_is_device_trace(d, r, 3, 3);
    assert(p.trace.ops[3] == past_op(d, r, 3) && r.trace.ops[3].unit == 3);
    lemma_units(3);
    lemma_moves_here(past_mem(d, r, 3), 3);
}

/// The ops stand back to back, and each changed memory only where it stored.
proof fn lemma_trace_whole()
    ensures
        device_trace_wf(run(true).trace),
{
    let (r, h) = (run(true), moved_on(true));
    assert forall|i: int| 0 <= i < 4 implies same_outside(
        #[trigger] r.trace.ops[i].event.m0,
        r.trace.ops[i].event.m1,
        r.trace.ops[i].event.stores,
    ) by {
        let a = call(true, i);
        assert(h.acts[i] == a);
        lemma_laid(true, i);
        lemma_laid(true, i + 1);
        if i < 3 {
            let one = copy_in((i + 1) as nat);
            lemma_lay(laid_at(true, i), one);
            assert(run_of_act(a).given() =~= seq![one]);
            assert forall|x: Addr|
                ranges(seq![one]).contains(x) <==> one.at.addrs().contains(x) by {
                lemma_one_array(one, x);
            }
            lemma_moves_here(mem_of(a.held), i as nat);
            assert(r.trace.ops[i].event.stores =~= one.at.addrs());
        } else {
            assert(run_of_act(a).given() =~= Seq::<Laid>::empty());
        }
    }
}

/// The three assumptions about the host.
proof fn lemma_three()
    ensures
        host_thread_logged(hosted_plan(), run(true), host_ran()),
        host_memory_truthful(hosted_plan(), run(true), host_ran()),
        kept_slots_truthful(hosted_plan(), run(true), host_ran()),
{
    let (d, r) = (hosted_plan(), run(true));
    let p = past_run(d, r);
    lemma_names(true);
    lemma_duties(true);
    lemma_trace_whole();
    assert(host_thread_logged(d, r, host_ran())) by {
        reveal(submission_prefix_rules);
        reveal(host_thread_logged);
        assert forall|h: DeviceId, i: int|
            is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
                d,
                r,
                op_ref(r.trace.ops[i]),
            ).contains(h) implies exists|n: int| #[trigger]
            logged(r.logs, h, n, op_ref(r.trace.ops[i])) && host_ran().contains_key((h, n)) by {
            assert(is_event(d, r, at(i)) && op_ref(r.trace.ops[i]) == at(i));
            lemma_stands(true, i);
            assert(logged(r.logs, h, place_in_log(i), at(i)));
        }
        assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies op_ref(
            #[trigger] r.trace.ops[i],
        ) != op_ref(#[trigger] r.trace.ops[i2]) by {
            assert(op_ref(r.trace.ops[i]) == at(i) && op_ref(r.trace.ops[i2]) == at(i2));
        }
    }
    assert(host_memory_truthful(d, r, host_ran())) by {
        reveal(host_memory_truthful);
        reveal(host_back_to_back);
        lemma_host_did(0);
        lemma_host_did(3);
        assert forall|h: DeviceId, e: int, i: int, n: int|
            is_host(d.devices, h) && #[trigger] part_before(d, r, i, h, n) && #[trigger] logged(
                r.logs,
                h,
                e,
                op_ref(r.trace.ops[i]),
            ) && host_ran().contains_key((h, e)) implies host_work_did(
            host_ran()[(h, e)],
            p.trace.ops[i],
            names_honest(host_ran()) && source_contract_unwritten(d, r, host_ran()[(h, e)], i)
                && sources_apart(host_ran()),
        ) by {
            assert(op_ref(r.trace.ops[i]) == at(i) && i == 3 * e && e == place_in_log(i));
            reveal(host_work_did);
        }
    }
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        lemma_never_kept(x, n, e);
    }
    lemma_none_sent_back(d, r, host_ran());
}

/// No upload of the run sends a page back.
proof fn lemma_never_kept(x: DeviceId, n: int, e: EventRef)
    ensures
        !kept_upload(hosted_plan(), run(true), x, n, e),
{
    lemma_none_kept(true);
}

/// **The read-back's unit kept to its event**, and copied no item, since these contracts have none.
proof fn lemma_kernels(sem: Sem)
    ensures
        device_ok(sem, hosted_plan(), run(true)),
{
    let (d, r, h) = (hosted_plan(), run(true), moved_on(true));
    lemma_names(true);
    lemma_trace_whole();
    assert forall|k: int, u: int|
        #![trigger r.invocations[k].units[u]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
            d,
            r,
            k,
            u,
        ) implies meets_frame(
        contract_of(d, r.invocations[k].plan, u),
        sem.codecs,
        r.invocations[k].units[u],
    ) by {
        lemma_units(u);
        let (c, ev) = (contract_of(d, 0, u), r.invocations[k].units[u]);
        assert(h.acts[u] == call(true, u));
        assert(u == 2) by {
            if u == 1 {
                reveal(unit_staged);
                assert(r.trace.ops[1].staged is Some);
            } else if u != 2 {
                assert(is_host(d.devices, c.events[0].launches[0].device));
            }
        }
        assert(ev.events[0] == r.trace.ops[2].event);
        lemma_moves_here(ev.events[0].m0, 2);
        lemma_constant(entry(ev), ev.args, Seq::empty(), 0);
        reveal(meets_frame);
    }
    reveal(kernel_units_ok);
}

/// **All ten assumptions hold of a run whose host loads a weight and reads a slot**, with what they
/// ask first; and what is believed of its logs is true of it. `sem`: whatever the numbers mean.
pub(crate) proof fn all_ten_hold(sem: Sem)
    ensures
        ({
            let (d, r, t) = (hosted_plan(), run(true), device_told());
            &&& engine_duties(d, r) && entry_facts_hold_below(d, past_run(d, r), 4)
                && unordered_ops_apart_before(
                d,
                past_run(d, r),
                4,
            )
            // What is believed, and that the device's story tells the run.
            &&& known_ends_told(r, t) && reads_give_what_was_put(r, t, host_ran())
            &&& keeps_story(t, r.logs[chip()], no_file()) && written_down(
                d,
                t,
                r,
                moved_on(true),
            )
            // The ten.
            &&& device_trace_wf_ok(d, r) && device_ran_logged_calls(d, r) && device_respects_waits(
                d,
                r,
            )
            &&& completion_reports_truthful(d, r) && device_safe(d, r) && device_trace_logged(d, r)
            &&& host_thread_logged(d, r, host_ran()) && host_memory_truthful(d, r, host_ran())
            &&& kept_slots_truthful(d, r, host_ran()) && device_ok(sem, d, r)
        }),
{
    lemma_asked(true);
    lemma_believed();
    lemma_keeps();
    lemma_written_down();
    lemma_six();
    lemma_three();
    lemma_kernels(sem);
}

} // verus!
