//! **What the driver was asked in the two steps, and the story that is told of it**
//! (`keeps_story`).
//!
//! The backend hands the second step over while the first still runs: the second program is call 5,
//! and the end of the first one is told in call 7.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use crate::example::program::*;
#[cfg(verus_keep_ghost)]
use crate::example::rules::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::whole::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Array `a` as the one chip has it.
pub(crate) open spec fn on_chip(a: Laid) -> ChipBytes {
    ChipBytes { chip: 0, kind: port(0, a.bytes.len()).kind, bytes: a.bytes }
}

/// The program of step `k` as an entry: it took the kept array and the table, and gave the kept
/// array and the result.
pub(crate) open spec fn step_note(k: int) -> LaunchNote {
    LaunchNote {
        program: 0,
        call: 2 + 3 * k,
        takes: seq![array_at(taken(k)), array_at(3 + 4 * k)],
        gives: seq![array_at(4 + 4 * k), array_at(5 + 4 * k)],
    }
}

/// These two arrays, as the one chip's list.
pub(crate) open spec fn listed(a: Seq<Laid>) -> Seq<ChipLists> {
    seq![ChipLists { arrays: seq![on_chip(a[0]), on_chip(a[1])] }]
}

/// The driver's call that ran the program of step `k`.
pub(crate) open spec fn ran_at(k: int) -> CallMade {
    CallMade::RanFile {
        file: step_program().file,
        ran: RanLists { takes: listed(step_note(k).takes), gives: listed(step_note(k).gives) },
    }
}

/// **The driver's calls, in order.** The kept array was brought before the first step. Each step
/// brings its table, runs the program and begins to read the result. The host waits for the two
/// steps only after it has handed both over, and last of all, as a drain does, for the three copies
/// to the chip.
pub(crate) open spec fn driver_calls() -> Seq<CallMade> {
    seq![
        CallMade::Sent { array: on_chip(array_at(2)) },
        CallMade::Sent { array: on_chip(array_at(3)) },
        ran_at(0),
        CallMade::Read { array: on_chip(array_at(5)) },
        CallMade::Sent { array: on_chip(array_at(7)) },
        ran_at(1),
        CallMade::Read { array: on_chip(array_at(9)) },
        CallMade::Ended { call: 2 },
        CallMade::Ended { call: 3 },
        CallMade::Ended { call: 5 },
        CallMade::Ended { call: 6 },
        CallMade::Ended { call: 0 },
        CallMade::Ended { call: 1 },
        CallMade::Ended { call: 4 },
    ]
}

/// What entry `i` of the log was.
pub(crate) open spec fn note_at(i: int) -> EntryNote {
    let k = i / 3;
    if i % 3 == 0 {
        EntryNote::Upload { to: array_at(3 + 4 * k) }
    } else if i % 3 == 1 {
        EntryNote::Launch(step_note(k))
    } else {
        EntryNote::ReadBack {
            from: array_at(5 + 4 * k).at,
            to: array_at(6 + 4 * k),
            calls: seq![3 + 3 * k],
        }
    }
}

/// The story of the six entries.
pub(crate) open spec fn story_of_two() -> Story {
    Story {
        start: arrays_before(0),
        entries: Seq::new(6, |i: int| StoryEntry { sent: sent_of(i), note: note_at(i) }),
    }
}

/// The device's side of the run.
pub(crate) open spec fn device_told() -> ToldDevice {
    ToldDevice {
        dev: chip(),
        table: seq![step_program()],
        calls: driver_calls(),
        story: story_of_two(),
    }
}

/// Each entry lays the arrays that its call gave.
pub(crate) proof fn lemma_entry_lays(i: int)
    requires
        0 <= i < 6,
    ensures
        arrays_before(i + 1) == arrays_before(i) + lays(note_at(i)),
{
    assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5);
    assert(arrays_before(i + 1) =~= arrays_before(i) + lays(note_at(i)));
}

/// So the story's arrays are those that lay there.
proof fn lemma_story_laid(i: int)
    requires
        0 <= i <= 6,
    ensures
        laid_at(story_of_two(), i) == arrays_before(i),
    decreases i,
{
    if i > 0 {
        lemma_story_laid(i - 1);
        lemma_entry_lays(i - 1);
        assert(story_of_two().entries[i - 1].note == note_at(i - 1));
    }
}

/// The memory has the bytes of an array that is seen whole.
proof fn lemma_seen_is_had(laid: Seq<Laid>, j: int)
    requires
        0 <= j < laid.len(),
        all_seen(laid, j),
    ensures
        mem_has(mem_of(laid), laid[j]),
{
    reveal(all_seen);
    reveal(mem_has);
    assert forall|x: Addr| #[trigger] covers(laid[j], x) implies mem_of(laid).bytes.contains_key(x)
        && mem_of(laid).bytes[x] == byte_at(laid[j], x) by {
        assert(newest(laid, x) == Some(j));
    }
}

/// The last array is seen whole.
proof fn lemma_last_is_had(laid: Seq<Laid>)
    requires
        laid.len() > 0,
    ensures
        mem_has(mem_of(laid), laid.last()),
{
    assert(all_seen(laid, laid.len() - 1)) by {
        reveal(all_seen);
    }
    lemma_seen_is_had(laid, laid.len() - 1);
}

/// What the program of step `k` took was the memory's.
pub(crate) proof fn lemma_takes_had(k: int)
    requires
        k == 0 || k == 1,
    ensures
        forall|j: int|
            0 <= j < 2 ==> mem_has(
                mem_of(arrays_before(3 * k + 1)),
                #[trigger] step_note(k).takes[j],
            ),
{
    let laid = arrays_before(3 * k + 1);
    lemma_taken_seen(k);
    lemma_seen_is_had(laid, taken(k));
    lemma_last_is_had(laid);
    assert(laid[taken(k)] == array_at(taken(k)) && laid.last() == array_at(3 + 4 * k));
}

/// The two arrays of a list are what the ports say.
proof fn lemma_listed(ports: Seq<ProgramPort>, a: Seq<Laid>)
    requires
        ports.len() == 2 && a.len() == 2,
        forall|i: int| 0 <= i < 2 ==> (#[trigger] ports[i]).chips == ISet::empty().insert(0int),
        forall|i: int| 0 <= i < 2 ==> #[trigger] ports[i].kind == on_chip(a[i]).kind,
    ensures
        dealt(ports, 1, a, listed(a)),
{
    reveal(dealt);
    reveal_with_fuel(place_on, 3);
    assert(ports[0].chips.contains(0) && ports[1].chips.contains(0));
}

/// The launch of step `k` is the driver's call that it names, over what the memory had.
pub(crate) proof fn lemma_step_launch(k: int)
    requires
        k == 0 || k == 1,
    ensures
        launch_right(
            step_program(),
            driver_calls(),
            LaunchAt { dev: chip(), m: mem_of(arrays_before(3 * k + 1)), sent: sent_of(3 * k + 1) },
            step_note(k),
        ),
{
    let (p, l, i) = (step_program(), step_note(k), 3 * k + 1);
    let on = LaunchAt { dev: chip(), m: mem_of(arrays_before(i)), sent: sent_of(i) };
    let ran = RanLists { takes: listed(l.takes), gives: listed(l.gives) };
    assert(i / 3 == k && i % 3 == 1);
    lemma_takes_had(k);
    lemma_listed(p.takes, l.takes);
    lemma_listed(p.gives, l.gives);
    assert(on.sent.words =~= seq![
        SlotWord::Ptr(Some(byte(256))),
        SlotWord::Ptr(Some(byte(768))),
        SlotWord::Ptr(Some(byte(512))),
    ]);
    assert(lies_right(p, on, l, ran)) by {
        reveal(lies_right);
    }
    assert(driver_calls()[l.call] == ran_at(k));
    reveal(launch_right);
}

/// Entry `i` is what the driver was asked.
pub(crate) proof fn lemma_entry_told(i: int)
    requires
        0 <= i < 6,
    ensures
        entry_right(
            seq![step_program()],
            driver_calls(),
            chip(),
            mem_of(arrays_before(i)),
            story_of_two().entries[i],
        ),
{
    let (k, laid) = (i / 3, arrays_before(i));
    let e = story_of_two().entries[i];
    assert(e.sent == sent_of(i) && e.note == note_at(i));
    if i % 3 == 0 {
        assert(e.sent.words[1] == SlotWord::Ptr(Some(place(k, 2))));
    } else if i % 3 == 1 {
        lemma_step_launch(k);
    } else {
        let a = array_at(5 + 4 * k);
        lemma_last_is_had(laid);
        assert(laid.last() == a);
        assert(holds_at(mem_of(laid), a.at, a.bytes)) by {
            reveal(mem_has);
            reveal(holds_at);
            let m = mem_of(laid);
            assert forall|n: int| 0 <= n < a.bytes.len() implies m.bytes.contains_key(
                Addr { device: a.at.device(), offset: a.at.base() + n },
            ) && #[trigger] m.bytes[Addr { device: a.at.device(), offset: a.at.base() + n }]
                == a.bytes[n] by {
                assert(covers(a, Addr { device: a.at.device(), offset: a.at.base() + n }));
            }
        }
        assert(e.sent.words[0] == SlotWord::Ptr(Some(place(k, 1))));
        assert(e.sent.words[1] == SlotWord::Ptr(Some(place(k, 4))));
        assert(e.sent.words =~= copy_words(a.at, array_at(6 + 4 * k).at));
        assert(array_at(6 + 4 * k).bytes == a.bytes);
        assert(driver_calls()[3 + 3 * k] == (CallMade::Read { array: on_chip(a) }));
        assert(a.bytes =~= a.bytes.subrange(0, a.bytes.len() as int));
        lemma_one_stretch(driver_calls(), 3 + 3 * k, a.bytes, 0);
    }
    reveal(entry_right);
}

/// **The story is right by the driver's calls**: each entry is what the driver was asked, and each
/// of the two programs that it ran is one entry.
proof fn lemma_story_right()
    ensures
        story_right(seq![step_program()], driver_calls(), chip(), story_of_two()),
{
    let (calls, s) = (driver_calls(), story_of_two());
    reveal(story_right);
    assert forall|n: int| 0 <= n < 6 implies entry_right(
        seq![step_program()],
        calls,
        chip(),
        mem_of(laid_at(s, n)),
        #[trigger] s.entries[n],
    ) by {
        lemma_story_laid(n);
        lemma_entry_told(n);
    }
    assert forall|n: int, c: int| 0 <= n < 6 && #[trigger] is_call(s, n, c) implies (n == 1 && c
        == 2) || (n == 4 && c == 5) by {
        assert(s.entries[n].note == note_at(n));
    }
    assert(is_call(s, 1, 2) && is_call(s, 4, 5));
    assert forall|c: int| 0 <= c < calls.len() && #[trigger] calls[c] is RanFile implies exists|
        n: int,
    |
        0 <= n < s.entries.len() && #[trigger] is_call(s, n, c) by {
        assert(c == 2 || c == 5);
    }
}

/// Both runs are ones that the file may do: the arrays that came back are those that it makes from
/// what went in.
pub(crate) proof fn lemma_file_ran(k: int)
    requires
        k == 0 || k == 1,
    ensures
        ran_at(k) matches CallMade::RanFile { file, ran } && file_does()(file, ran),
{
    let l = step_note(k);
    assert(l.gives[0].bytes =~= page_1_made(l.takes[0].bytes, l.takes[1].bytes));
    assert(l.gives[1].bytes =~= result_made(l.takes[1].bytes));
}

/// Which calls the driver told the end of, and what of the entries is over by it.
pub(crate) proof fn lemma_ends_told()
    ensures
        ends_mean(driver_calls(), file_does()),
        forall|i: int| 0 <= i < 6 ==> entry_over(driver_calls(), #[trigger] note_at(i)),
        may_tell(driver_calls(), story_of_two(), 5),
        at_rest(driver_calls()),
        !call_ended(driver_calls().take(6), 2) && driver_calls().take(6)[5] == ran_at(1),
{
    let calls = driver_calls();
    reveal(call_ended);
    assert(calls[7] == CallMade::Ended { call: 2 } && calls[8] == CallMade::Ended { call: 3 });
    assert(calls[9] == CallMade::Ended { call: 5 } && calls[10] == CallMade::Ended { call: 6 });
    assert(call_ended(calls, 2) && call_ended(calls, 3));
    assert(call_ended(calls, 5) && call_ended(calls, 6));
    assert(calls[11] == CallMade::Ended { call: 0 } && calls[12] == CallMade::Ended { call: 1 });
    assert(calls[13] == CallMade::Ended { call: 4 });
    assert(call_ended(calls, 0) && call_ended(calls, 1) && call_ended(calls, 4));
    assert(ends_mean(calls, file_does())) by {
        lemma_file_ran(0);
        lemma_file_ran(1);
        reveal(ends_mean);
    }
    assert forall|i: int| 0 <= i < 6 implies entry_over(calls, #[trigger] note_at(i)) by {
        reveal(entry_over);
    }
    assert(may_tell(calls, story_of_two(), 5)) by {
        reveal(may_tell);
        assert forall|n: int| 0 <= n <= 5 implies entry_over(
            calls,
            #[trigger] story_of_two().entries[n].note,
        ) by {
            assert(story_of_two().entries[n].note == note_at(n));
        }
    }
    assert(at_rest(calls)) by {
        reveal(at_rest);
    }
}

/// Every entry of the log is an op.
pub(crate) proof fn lemma_turns(n: int)
    requires
        0 <= n <= 6,
    ensures
        ops_before(run().logs[chip()], n) == n,
    decreases n,
{
    if n > 0 {
        lemma_turns(n - 1);
        assert(run().logs[chip()][n - 1] == entry_at(n - 1));
    }
}

/// The log is the story.
pub(crate) proof fn lemma_log_tells()
    ensures
        run().logs.contains_key(chip()),
        log_tells(device_told(), run().logs[chip()]),
{
    let log = run().logs[chip()];
    reveal(log_tells);
    assert forall|n: int| 0 <= n < log.len() implies #[trigger] log[n] == entry_at(n) && ops_before(
        log,
        n,
    ) == n && story_of_two().entries[n].sent == sent_of(n) && staged_by(
        story_of_two().entries[n].note,
    ) == entry_at(n)->Op_staged by {
        lemma_turns(n);
        assert(story_of_two().entries[n].note == note_at(n));
    }
}

/// **The backend's side of the theorem**: it kept its story.
pub(crate) proof fn lemma_keeps_story()
    ensures
        run().logs.contains_key(chip()),
        keeps_story(device_told(), run().logs[chip()], file_does()),
{
    lemma_story_right();
    lemma_ends_told();
    lemma_log_tells();
    assert(table_taken(seq![step_program()])) by {
        reveal(table_taken);
        reveal(one_text_one_program);
        reveal(one_chip_each);
    }
    reveal(keeps_story);
}

} // verus!
