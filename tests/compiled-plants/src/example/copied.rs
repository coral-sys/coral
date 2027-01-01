//! **The copy in the example is one of which something is believed** (`lemma_first_step`): the
//! program's run at the first step meets every condition of `copies_right`. So that belief has a
//! case here and does not hold for want of one.
//!
//! The conditions are the driver's call and what the file did, where the launch pointed, that the
//! run is the contract's event, and that the copy is of whole numbers and found by bytes that the
//! event names (`is_whole_copy`). The event is the run's own, and no other that is made for this
//! (`first_step`; `told::lemma_first_event` says that it is the launch of the story).
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use crate::example::program::*;
#[cfg(verus_keep_ghost)]
use crate::example::rules::lemma_words;
#[cfg(verus_keep_ghost)]
use crate::example::story::*;
#[cfg(verus_keep_ghost)]
use crate::example::together::*;
#[cfg(verus_keep_ghost)]
use crate::example::told::lemma_first_event;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The first step's launch as a run of the program, by the device's story.
pub(crate) open spec fn first_run() -> ProgramRun {
    run_of_launch(step_program(), arrays_before(1), step_note(0))
}

/// The program's unit at the first step, **as the written run has it**.
pub(crate) open spec fn first_step() -> UnitEvent {
    run().invocations[0].units[1]
}

/// What the file took and gave at the first step.
pub(crate) open spec fn first_lists() -> RanLists {
    RanLists { takes: listed(step_note(0).takes), gives: listed(step_note(0).gives) }
}

/// **The first step meets all that `copies_right` asks** before it promises the copy under contract
/// `k`: the driver ran the file so, the launch pointed there, the run is the contract's event,
/// there is an item, and its output is a copy in whole numbers whose bytes the event names.
pub(crate) open spec fn is_case_of_a_copy(k: KernelContract) -> bool {
    let (p, l, ran, ev) = (step_program(), step_note(0), first_lists(), first_step());
    let on = LaunchAt { dev: chip(), m: mem_of(arrays_before(1)), sent: sent_of(1) };
    &&& device_told().calls[l.call] == (CallMade::RanFile { file: p.file, ran })
    &&& file_does()(p.file, ran) && lies_right(p, on, l, ran)
    &&& receives(k.events[0], ev.args, on) && ran_as(k, ev, first_run())
    &&& item_count(entry(ev), ev.args, k) == 1 && is_whole_copy(p, k, ev, 0)
}

/// The bytes of the one element of `one_word(b)` are the first four of the buffer.
proof fn lemma_word_bytes(m: Mem, a: Args, b: nat, pt: Point, x: Addr)
    requires
        a.base.contains_key(BufferId(b)),
        cells_bytes(m, a, pt, one_word(b).cells).contains(x),
    ensures
        byte_range(a.base[BufferId(b)], 4).contains(x),
{
    let v = one_word(b);
    lemma_constant(m, a, pt, 0);
    assert(addr_plus(a.base[BufferId(b)], 0) == a.base[BufferId(b)]);
    assert(cell_bytes(m, a, pt, v.cells[0]).contains(x));
}

/// Neither a view of one word nor a constant count is found by a word of memory.
proof fn lemma_no_word(a: Args, b: nat)
    ensures
        forall|x: Addr| !#[trigger] view_index_words(a, one_word(b)).contains(x),
        forall|pt: Point, x: Addr| !#[trigger] affine_reads(a, pt, constant(1)).contains(x),
{
    let v = one_word(b);
    assert(constant(1).words.len() == 0 && constant(0).words.len() == 0);
    assert(v.write_units[0].offset == constant(0) && v.cells[0].offset == constant(0));
}

/// The event names the four bytes of the table that are copied, and the four of the result.
proof fn lemma_copy_named()
    ensures
        copy_is_named(copying(), first_step(), 0),
{
    let (k, ev) = (copying(), first_step());
    let (a, m0, m1, e) = (ev.args, entry(ev), exit(ev), event_at(1));
    let (table, result) = (a.base[BufferId(2)], a.base[BufferId(1)]);
    assert(k.events[0] == e && copy_source(k, 0) == 0);
    assert(k.inputs[0].view == one_word(2) && k.outputs[0].view == one_word(1));
    assert(e.reads == seq![read(2, 0, 8), read(0, 0, 8)]);
    assert(e.writes == seq![written(0, 2, 2), written(1, 0, 4)]);
    lemma_two_reads(m0, a, read(2, 0, 8), read(0, 0, 8));
    lemma_piece_reads(m0, a, 2, 0, 8);
    lemma_two_writes(m0, a, written(0, 2, 2), written(1, 0, 4));
    lemma_piece_writes(m0, a, 1, 0, 4);
    assert(addr_plus(table, 0) == table && addr_plus(result, 0) == result);
    assert forall|pt: Point, x: Addr| #[trigger]
        point_ok(m0, a, one_word(2), pt) && #[trigger] cells_bytes(
            m0,
            a,
            pt,
            one_word(2).cells,
        ).contains(x) implies views_footprint(m0, a, e.reads).contains(x) by {
        lemma_word_bytes(m0, a, 2, pt, x);
        assert(byte_range(table, 8).contains(x));
    }
    assert forall|pt: Point, x: Addr| #[trigger]
        point_ok(m1, a, one_word(1), pt) && #[trigger] cells_bytes(
            m1,
            a,
            pt,
            one_word(1).cells,
        ).contains(x) implies views_write_bytes(m0, a, e.writes).contains(x) by {
        lemma_word_bytes(m1, a, 1, pt, x);
    }
    assert(copy_is_found(k, ev, 0)) by {
        lemma_no_word(a, 1);
        lemma_no_word(a, 2);
        lemma_no_pin();
        assert(k.inputs[0].zero.len() == 0 && k.inputs[0].members == constant(1));
        assert(k.items == constant(1));
        reveal(copy_is_found);
    }
    reveal(copy_is_named);
}

/// What the event left is what it stored, over the memory that it began with.
proof fn lemma_left_as_applied(ran: RanLists, on: LaunchAt)
    requires
        file_does()(step_program().file, ran),
        on.m == mem_of(arrays_before(1)),
        receives(event_at(1), args_of(0), on),
        lies_right(step_program(), on, step_note(0), ran),
    ensures
        ({
            let e = event_of_program(event_at(1), args_of(0), first_run());
            apply(e.m0, e) == e.m1
        }),
{
    let (p, l) = (step_program(), step_note(0));
    let e = event_of_program(event_at(1), args_of(0), first_run());
    lemma_launch_hands_over(p, arrays_before(1), on, l, ran);
    lemma_declared();
    assert(program_ok(event_at(1), args_of(0), first_run())) by {
        reveal(program_right);
        assert(any_args()(args_of(0)));
    }
    lemma_program_frame(event_at(1), args_of(0), first_run());
    assert forall|x: Addr| #[trigger]
        e.stores.contains(x) || e.stores.complement().contains(x) by {}
    assert(apply(e.m0, e).bytes =~= e.m1.bytes);
}

/// **It does.**
pub(crate) proof fn lemma_first_step()
    ensures
        is_case_of_a_copy(copying()),
{
    let (p, k, l, ev) = (step_program(), copying(), step_note(0), first_step());
    let on = LaunchAt { dev: chip(), m: mem_of(arrays_before(1)), sent: sent_of(1) };
    let e = event_at(1);
    assert(k.events == seq![e]);
    assert(device_told().calls[l.call] == ran_at(0));
    lemma_file_ran(0);
    lemma_step_launch(0);
    assert(lies_right(p, on, l, first_lists())) by {
        reveal(launch_right);
    }
    lemma_words(on.m, 0, 1);
    assert(e.launches[0] == call_of(1) && on.sent.code == e.launches[0].digest);
    lemma_first_event();
    assert(ran_as(k, ev, first_run())) by {
        lemma_left_as_applied(first_lists(), on);
        reveal(ran_as);
    }
    lemma_constant(entry(ev), ev.args, Seq::empty(), 1);
    lemma_copy_named();
    assert(hands_on_whole(p, k, 0)) by {
        reveal(hands_on_whole);
        reveal(whole_in);
        assert(k.events[0].launches[0] == call_of(1));
    }
}

} // verus!
