//! **The same run by its driver's calls** (`example_told`): all that `theorem_told_device` asks is
//! true of it together, and so the six assumptions follow from the calls.
//!
//! `follows` writes a history down in one form: at a launch the backend holds what lay there and
//! behind it the launch's arguments. The history of `history` holds the arrays alone. So this is a
//! second one of the same run, and both tell one trace (`lemma_one_trace`): laying an array whose
//! bytes are there changes nothing.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::duties::lemma_args;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use crate::example::program::*;
#[cfg(verus_keep_ghost)]
use crate::example::rules::*;
#[cfg(verus_keep_ghost)]
use crate::example::story::*;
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
use coral_backend_compiled_model::known::known_ends_told;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::{
    entries_before, follows, held_at, is_entry, launches_received, same_on, ToldDevice,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::whole::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::UnitEvent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The arrays when call `i` began, with the arguments of each launch before it laid once more.
pub(crate) open spec fn told_before(i: int) -> Seq<Laid>
    decreases i,
{
    if i <= 0 {
        arrays_before(0)
    } else {
        held_at(told_before(i - 1), note_at(i - 1)) + lays(note_at(i - 1))
    }
}

/// Call `i`, as the story has it.
pub(crate) open spec fn told_call(i: int) -> BegunCall {
    BegunCall {
        held: held_at(told_before(i), note_at(i)),
        work: coral_backend_compiled_model::told::effect_of(
            seq![step_program()],
            told_before(i),
            note_at(i),
        ),
        ..call(i)
    }
}

/// **The history that follows the story.**
pub(crate) open spec fn steps_told() -> History {
    History { start: arrays_before(0), acts: Seq::new(6, |i: int| told_call(i)) }
}

/// What lay there when call `i` began.
proof fn lemma_told_laid(i: int)
    requires
        0 <= i <= 6,
    ensures
        laid_before(steps_told(), i) == told_before(i),
        entries_before(steps_told(), i) == i,
    decreases i,
{
    if i > 0 {
        lemma_told_laid(i - 1);
        let a = steps_told().acts[i - 1];
        assert(a == told_call(i - 1));
        assert(run_of_act(a).given() =~= lays(note_at(i - 1)));
    }
}

/// Over two lists that are one memory, the same arrays make one memory.
proof fn lemma_lay_over(a: Seq<Laid>, b: Seq<Laid>, more: Seq<Laid>)
    requires
        mem_of(a) == mem_of(b),
    ensures
        mem_of(a + more) == mem_of(b + more),
{
    lemma_lay_all(a, more);
    lemma_lay_all(b, more);
    let (m, m2) = (mem_of(a + more), mem_of(b + more));
    assert forall|x: Addr|
        (#[trigger] m.bytes.contains_key(x) <==> m2.bytes.contains_key(x)) && (m.bytes.contains_key(
            x,
        ) ==> m.bytes[x] == m2.bytes[x]) by {
        assert(ranges(more).contains(x) || ranges(more).complement().contains(x));
    }
    assert(m.bytes =~= m2.bytes);
}

/// **The arguments that are laid once more change nothing**: at each call the memory is that of the
/// first history.
proof fn lemma_told_memory(i: int)
    requires
        0 <= i <= 6,
    ensures
        mem_of(told_before(i)) == mem_of(arrays_before(i)),
        i < 6 ==> mem_of(told_call(i).held) == mem_of(arrays_before(i)),
    decreases i,
{
    if i > 0 {
        lemma_told_memory(i - 1);
        lemma_entry_lays(i - 1);
        lemma_lay_over(told_call(i - 1).held, arrays_before(i - 1), lays(note_at(i - 1)));
    }
    if i % 3 == 1 {
        let l = step_note(i / 3);
        lemma_takes_had(i / 3);
        assert forall|j: int| 0 <= j < l.takes.len() implies mem_has(
            mem_of(told_before(i)),
            #[trigger] l.takes[j],
        ) by {}
        lemma_lay_all_same(told_before(i), l.takes);
    }
}

/// Call `i` gave the same arrays in both histories, and the kinds of its work agree.
proof fn lemma_one_work(i: int)
    requires
        0 <= i < 6,
    ensures
        run_of_act(call(i)).given() == run_of_act(told_call(i)).given(),
        i % 3 != 1 ==> told_call(i).work == call(i).work,
        (told_call(i).work is Program) == (call(i).work is Program),
        !(call(i).work is Host) && !(told_call(i).work is Host),
{
    assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5);
    assert(run_of_act(call(i)).given() =~= lays(note_at(i)));
    assert(run_of_act(told_call(i)).given() =~= lays(note_at(i)));
}

/// Call `i` began at one memory in both histories, and so did the one behind it.
proof fn lemma_one_memory(i: int)
    requires
        0 <= i < 6,
    ensures
        mem_of(laid_before(steps_told(), i)) == mem_of(laid_before(two_steps(), i)),
        mem_of(laid_before(steps_told(), i + 1)) == mem_of(laid_before(two_steps(), i + 1)),
        mem_of(told_call(i).held) == mem_of(call(i).held),
{
    lemma_laid(i);
    lemma_laid(i + 1);
    lemma_told_laid(i);
    lemma_told_laid(i + 1);
    lemma_told_memory(i);
    lemma_told_memory(i + 1);
}

/// Call `i` of both histories is one op.
proof fn lemma_one_op(i: int)
    requires
        0 <= i < 6,
    ensures
        op_of(steps_told(), i) == op_of(two_steps(), i),
{
    let (h, h2) = (two_steps(), steps_told());
    let (a, a2) = (call(i), told_call(i));
    assert(h.acts[i] == a && h2.acts[i] == a2);
    lemma_one_memory(i);
    lemma_one_work(i);
    assert(staged_of(a.work) == staged_of(a2.work));
    assert(stores_of(a) == stores_of(a2));
    assert(execution_of(h, i) == execution_of(h2, i));
}

/// **The program's event at the first step of the run is its launch as the story has it**: the run
/// of the program over the arrays that lay there, as an execution of the event.
pub(crate) proof fn lemma_first_event()
    ensures
        run().invocations[0].units[1] == (UnitEvent {
            args: args_of(0),
            events: seq![
                event_of_program(
                    event_at(1),
                    args_of(0),
                    run_of_launch(step_program(), arrays_before(1), step_note(0)),
                ),
            ],
            body_values: IMap::empty(),
        }),
{
    let (h, a, note) = (steps_told(), told_call(1), step_note(0));
    let launched = run_of_launch(step_program(), arrays_before(1), note);
    lemma_one_op(1);
    lemma_told_laid(1);
    lemma_told_laid(2);
    lemma_told_memory(1);
    lemma_entry_lays(0);
    assert(note_at(1) == EntryNote::Launch(note) && h.acts[1] == a);
    assert(told_before(1) =~= arrays_before(1)) by {
        assert(note_at(0) is Upload);
        assert(told_before(0) == arrays_before(0));
    }
    assert(run_of_act(a) == launched) by {
        assert(run_of_act(a).before =~= launched.before);
        assert(run_of_act(a).gives =~= launched.gives);
        assert(run_of_act(a).used_up =~= launched.used_up);
    }
    assert(ended(a));
    let (e, own) = (event_of_program(event_at(1), args_of(0), launched), execution_of(h, 1));
    assert(own.m0 == e.m0 && own.m1 == e.m1 && own.loads == e.loads && own.stores == e.stores);
    assert(execution_of(two_steps(), 1) == e);
    assert(run().invocations[0].units[1].events =~= seq![e]);
}

/// **Both histories tell one trace**, that of the run.
proof fn lemma_one_trace()
    ensures
        trace_of(steps_told()) == trace_of(two_steps()),
        run().trace == trace_of(steps_told()),
{
    assert forall|i: int| 0 <= i < 6 implies #[trigger] op_of(steps_told(), i) == op_of(
        two_steps(),
        i,
    ) by {
        lemma_one_op(i);
    }
    assert(trace_of(steps_told()).ops =~= trace_of(two_steps()).ops);
}

/// The history follows the story.
proof fn lemma_follows()
    ensures
        follows(device_told(), steps_told()),
{
    let (t, h) = (device_told(), steps_told());
    lemma_ends_told();
    assert forall|i: int| 0 <= i < h.acts.len() implies !((#[trigger] h.acts[i]).work is Host)
        && is_entry(t, h, i, entries_before(h, i)) && ended(h.acts[i]) by {
        lemma_told_laid(i);
        assert(h.acts[i] == told_call(i));
        assert(t.story.entries[i].note == note_at(i) && t.story.entries[i].sent == sent_of(i));
        assert(entry_over(t.calls, note_at(i)));
        reveal(is_entry);
    }
    reveal(same_on);
    reveal(follows);
}

/// The names of call `i` in both histories.
proof fn lemma_one_name(i: int)
    requires
        0 <= i < 6,
        act_named(sealed_plan(), run(), call(i)),
    ensures
        act_named(sealed_plan(), run(), told_call(i)),
{
    lemma_one_work(i);
    reveal(act_named);
}

/// The names in the run are those of the first history: the two differ in the arrays that were
/// held, and in nothing that a name says.
proof fn lemma_told_named()
    ensures
        tells(sealed_plan(), run(), steps_told()),
{
    let (d, r, h, h2) = (sealed_plan(), run(), two_steps(), steps_told());
    lemma_told();
    lemma_one_trace();
    reveal(tells);
    assert forall|i: int| 0 <= i < 6 implies act_named(d, r, #[trigger] h2.acts[i]) && h2.acts[i].at
        == h.acts[i].at && exists|x: DeviceId, n: int| #[trigger]
        logged(r.logs, x, n, h2.acts[i].at) by {
        assert(h.acts[i] == call(i) && h2.acts[i] == told_call(i));
        assert(act_named(d, r, h.acts[i]));
        lemma_one_name(i);
    }
    assert forall|i: int, j: int| 0 <= i < j < h2.acts.len() implies (#[trigger] h2.acts[i]).at != (
    #[trigger] h2.acts[j]).at by {
        assert(h.acts[i].at != h.acts[j].at);
    }
}

/// Each launch received what its event's launch receives there.
proof fn lemma_received()
    ensures
        launches_received(device_told(), steps_told()),
{
    let (t, h) = (device_told(), steps_told());
    reveal(launches_received);
    assert forall|i: int| 0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Program implies {
        let sent = t.story.entries[entries_before(h, i)].sent;
        receives(
            h.acts[i].event,
            h.acts[i].args,
            LaunchAt { dev: t.dev, m: mem_of(laid_before(h, i)), sent },
        )
    } by {
        assert(h.acts[i] == told_call(i));
        lemma_told_laid(i);
        lemma_words(mem_of(laid_before(h, i)), i / 3, 1);
        assert(i % 3 == 1 && 3 * (i / 3) + 1 == i);
        assert(t.story.entries[i].sent == sent_of(i));
    }
}

/// The calls stand in the log, and the one end that was known had come.
proof fn lemma_told_logged()
    ensures
        calls_in_log(device_told(), run(), steps_told()),
        ends_in_time(sealed_plan(), run(), steps_told(), chip()),
{
    let (d, t, r, h) = (sealed_plan(), device_told(), run(), steps_told());
    lemma_names();
    lemma_log_tells();
    assert forall|i: int| 0 <= i < 6 implies (#[trigger] h.acts[i]).at == at(i) && ended(h.acts[i])
        && !(h.acts[i].work is Host) by {
        assert(h.acts[i] == told_call(i));
    }
    assert(calls_in_log(t, r, h)) by {
        reveal(calls_in_log);
        assert forall|i: int| 0 <= i < 6 && !((#[trigger] h.acts[i]).work is Host) implies exists|
            n: int,
        | #[trigger]
            logged(r.logs, t.dev, n, h.acts[i].at) && ops_before(r.logs[t.dev], n)
                == entries_before(h, i) by {
            lemma_turns(i);
            lemma_told_laid(i);
            assert(logged(r.logs, chip(), i, h.acts[i].at));
        }
    }
    assert(ends_in_time(d, r, h, chip())) by {
        reveal(ends_in_time);
        reveal(knew_done);
        assert(ended_as(h, 0, at(0)));
        assert forall|j: int| 0 <= j < 6 && #[trigger] begun_from(r, h, chip(), 3, j) implies 0
            < j by {
            reveal(begun_from);
        }
    }
}

/// The copies stay in what their events write, and the host did no work of its own.
proof fn lemma_told_copies()
    ensures
        uploads_stay_in_writes(steps_told()),
        reads_keep_events(steps_told()),
        host_work_stays_in_writes(steps_told()),
{
    let h = steps_told();
    assert forall|i: int| 0 <= i < 6 implies #[trigger] h.acts[i] == told_call(i) && (i % 3 != 1
        ==> h.acts[i].work == call(i).work) && !(h.acts[i].work is Host) by {
        lemma_one_work(i);
    }
    lemma_upload_stays(0, h.acts[0]);
    lemma_upload_stays(3, h.acts[3]);
    lemma_read_keeps(h, 0);
    lemma_read_keeps(h, 1);
    assert(uploads_stay_in_writes(h)) by {
        reveal(uploads_stay_in_writes);
        assert(!(h.acts[2].work is Upload) && !(h.acts[5].work is Upload));
    }
    assert(reads_keep_events(h)) by {
        reveal(reads_keep_events);
        assert(!(h.acts[0].work is Read) && !(h.acts[3].work is Read));
    }
    reveal(host_work_stays_in_writes);
}

/// The device as it is told while the first copy to the chip alone has been asked for: no call, and
/// no entry.
pub(crate) open spec fn nothing_told() -> ToldDevice {
    ToldDevice {
        calls: Seq::empty(),
        story: Story { entries: Seq::empty(), ..story_of_two() },
        ..device_told()
    }
}

/// **What is believed of the evidence of an end is true of this run** (`known_ends_told`): its
/// device's log knows one end, that of the first upload, and it may be told. Beside a driver that
/// was asked for nothing, **the same log knows an end that nobody told, and is refused**.
pub(crate) proof fn known_ends_are_told()
    ensures
        knew_done(run(), chip(), 3, at(0), chip()),
        known_ends_told(run(), device_told()),
        !known_ends_told(run(), nothing_told()),
{
    lemma_names();
    lemma_ends_told();
    lemma_turns(0);
    assert(knew(run(), chip(), 3, Know::Done(run().sid, 0, at(0), chip())));
    reveal(knew_done);
    reveal(known_ends_told);
    assert(may_tell(driver_calls(), story_of_two(), 0)) by {
        reveal(may_tell);
    }
    assert(logged(run().logs, chip(), 0, at(0)));
    let none = nothing_told();
    if known_ends_told(run(), none) {
        assert(knew_done(run(), chip(), 3, at(0), none.dev));
        let m = choose|m: int| #[trigger]
            logged(run().logs, none.dev, m, at(0)) && may_tell(
                none.calls,
                none.story,
                ops_before(run().logs[none.dev], m),
            );
        // Its story has no entry, so the end of none may be told.
        reveal(may_tell);
        assert(none.story.entries.len() == 0);
        assert(false);
    }
}

/// **All that `theorem_told_device` asks can be true of one run together, and this is one.** The
/// driver's calls are fourteen. The backend handed the second program over before the first had
/// ended, kept its story, and may tell the end of every entry. What is believed of the program is
/// true of it for all places and contents of its arrays. The engine's part is `engine_duties`,
/// which `lemma_duties` shows of the same run.
pub(crate) proof fn example_told()
    ensures
        ({
            let (d, t, r, h) = (sealed_plan(), device_told(), run(), steps_told());
            &&& r.logs.contains_key(t.dev) && keeps_story(t, r.logs[t.dev], file_does())
            &&& program_right(step_program(), event_at(1), any_args(), file_does())
            &&& programs_declared(d, t.table, file_does())
            &&& invocations_args_ok(d, r) && launches_received(t, h) && written_down(d, t, r, h)
                && one_queue(d, r, t.dev)
            &&& submissions_at_most_once(r) && uploads_stay_in_writes(h) && reads_keep_events(h)
                && host_work_stays_in_writes(h)
            &&& trace_of(h) == trace_of(two_steps())
            &&& !call_ended(t.calls.take(6), 2) && t.calls.take(6)[5] is RanFile
            &&& may_tell(t.calls, t.story, 5) && at_rest(t.calls)
        }),
        device_trace_wf_ok(sealed_plan(), run()),
        device_ran_logged_calls(sealed_plan(), run()),
        device_respects_waits(sealed_plan(), run()),
        completion_reports_truthful(sealed_plan(), run()),
        device_safe(sealed_plan(), run()),
        device_trace_logged(sealed_plan(), run()),
{
    lemma_keeps_story();
    lemma_ends_told();
    lemma_declared();
    lemma_received();
    lemma_told_named();
    lemma_follows();
    lemma_told_logged();
    assert(written_down(sealed_plan(), device_told(), run(), steps_told())) by {
        reveal(written_down);
    }
    lemma_told();
    lemma_entries();
    lemma_told_copies();
    lemma_one_trace();
    lemma_args();
    theorem_told_device(sealed_plan(), device_told(), run(), steps_told(), file_does());
}

} // verus!
