//! **What the backend holds makes up the memory**, though it need not hold the arrays that the
//! calls gave one by one. An upload lays two bytes on page 1 of the kept table and counts at once;
//! the backend patches its copy of the table on the host and sends the whole later. A backend that
//! lost its copy, or went on with the array that the chip had before, is refused.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::kept_rules::*;
#[cfg(verus_keep_ghost)]
use crate::queue::*;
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
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The two bytes that the upload brought.
pub(crate) open spec fn part() -> Laid {
    array(2, seq![92u8, 93])
}

/// The upload of page 1.
pub(crate) open spec fn page_1_uploaded() -> BegunCall {
    BegunCall { work: CallEffect::Upload(part()), ..launched(0, seq![kept()], part(), 0) }
}

/// The upload, and then a launch made while the backend held `held`: a program that gives a new
/// result and reads the table.
pub(crate) open spec fn then_result(held: Seq<Laid>) -> History {
    let next = BegunCall {
        event: writes_result(),
        work: CallEffect::Program(seq![fresh(rows())], ISet::empty()),
        ..launched(1, held, rows(), 0)
    };
    History { start: seq![kept()], acts: seq![page_1_uploaded(), next] }
}

/// The upload, and then program 3 on the table, put together on the host and sent as one array.
pub(crate) open spec fn then_in_place() -> History {
    History {
        start: seq![kept()],
        acts: seq![page_1_uploaded(), launched(1, seq![kept_with_page_1()], kept_twice(), 0)],
    }
}

/// The memory after the upload is that of the table put together.
proof fn lemma_put_together()
    ensures
        mem_of(seq![kept_with_page_1()]) == mem_of(seq![kept(), part()]),
{
    let (whole, parts) = (seq![kept_with_page_1()], seq![kept(), part()]);
    assert forall|x: Addr|
        (#[trigger] mem_of(whole).bytes.contains_key(x) <==> mem_of(parts).bytes.contains_key(x))
            && (mem_of(whole).bytes.contains_key(x) ==> mem_of(whole).bytes[x] == mem_of(
            parts,
        ).bytes[x]) by {
        lemma_one_array(kept_with_page_1(), x);
        lemma_two_arrays(kept(), part(), x);
    }
    assert(mem_of(whole).bytes =~= mem_of(parts).bytes);
}

/// The upload kept to its event, and left the table with the part over it.
proof fn lemma_uploaded(h: History)
    requires
        h.start == seq![kept()],
        h.acts.len() == 2,
        h.acts[0] == page_1_uploaded(),
    ensures
        ended(h.acts[0]) && stays_in_writes(h.acts[0]),
        laid_before(h, 0) == seq![kept()],
        laid_before(h, 1) == seq![kept(), part()],
{
    let (a, g) = (h.acts[0], fresh(part()));
    assert(run_of_act(a) == gave(a.held, g));
    lemma_after(a.held, g);
    assert forall|x: Addr| ranges(seq![part()]).contains(x) <==> covers(part(), x) by {
        lemma_one_array(part(), x);
    }
    assert forall|m: Mem|
        ranges(run_of_act(a).given()).subset_of(
            #[trigger] views_write_bytes(m, a.args, a.event.writes),
        ) by {
        lemma_page_1(m);
    }
    reveal(stays_in_writes);
    reveal_with_fuel(laid_before, 2);
    assert(seq![kept()].push(part()) =~= seq![kept(), part()]);
}

/// The launch after the upload keeps to its event whatever was held, and the held arrays are the
/// memory just when they have the bytes that the upload left.
proof fn lemma_then_result(held: Seq<Laid>)
    ensures
        acts_keep_events(then_result(held)),
        held_is_memory(then_result(held)) <==> mem_of(held) == mem_of(seq![kept(), part()]),
{
    let h = then_result(held);
    lemma_uploaded(h);
    assert(run_of_act(h.acts[1]) == gave(held, fresh(rows())));
    lemma_new(held, rows());
    lemma_result(mem_of(held));
    lemma_program(writes_result(), held, fresh(rows()));
    reveal(result_keeps);
    reveal(acts_keep_events);
    reveal(held_is_memory);
    assert(act_keeps_event(h, 1)) by {
        reveal(act_keeps_event);
    }
    assert(h.acts[0].held == seq![kept()] && h.acts[1].held == held);
}

/// **An upload into a part that is sent later** is taken: the held table is one array, no call gave
/// it, and it is the memory. A program may take it in place too.
pub(crate) proof fn sent_later_is_taken()
    ensures
        acts_keep_events(then_result(seq![kept_with_page_1()])) && held_is_memory(
            then_result(seq![kept_with_page_1()]),
        ),
        acts_keep_events(then_in_place()) && held_is_memory(then_in_place()),
{
    lemma_put_together();
    lemma_then_result(seq![kept_with_page_1()]);
    let h = then_in_place();
    let held = seq![kept_with_page_1()];
    lemma_uploaded(h);
    assert(run_of_act(h.acts[1]) == gave(held, in_place(kept_twice(), 0)));
    assert forall|x: Addr| covers(held[0], x) implies #[trigger] newest(held, x) == Some(0int) by {
        lemma_one_array(kept_with_page_1(), x);
    }
    lemma_in_place(held, kept_twice(), 0);
    lemma_byte_4(mem_of(held));
    lemma_program(reads_page_1(), held, in_place(kept_twice(), 0));
    reveal(result_keeps);
    reveal(acts_keep_events);
    reveal(held_is_memory);
    assert(act_keeps_event(h, 1)) by {
        reveal(act_keeps_event);
    }
    assert(h.acts[0].held == seq![kept()] && h.acts[1].held == held);
}

/// **A host copy dropped while no chip has the array**, and **a launch over the array from before
/// the upload**: `held_is_memory` refuses both, and `acts_keep_events` takes both. With the table
/// put together the same launch is taken.
pub(crate) proof fn lost_copy_is_refused()
    ensures
        !held_is_memory(then_result(Seq::empty())),
        acts_keep_events(then_result(Seq::empty())),
        !held_is_memory(then_result(seq![kept()])),
        acts_keep_events(then_result(seq![kept()])),
{
    let x = byte(2);
    lemma_then_result(Seq::empty());
    lemma_then_result(seq![kept()]);
    lemma_two_arrays(kept(), part(), x);
    lemma_one_array(kept(), x);
    assert(covers(part(), x));
    assert(mem_of(seq![kept(), part()]).bytes.contains_key(x) && mem_of(
        seq![kept(), part()],
    ).bytes[x] == 92);
    assert(!mem_of(Seq::empty()).bytes.contains_key(x));
    assert(mem_of(seq![kept()]).bytes[x] == 12);
}

} // verus!
