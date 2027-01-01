//! Runs that keep the rules, one for each kind of result and each way that arrays lie over each
//! other. So no rule is false of every run.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The kept table, updated in place on page 1.
pub(crate) open spec fn updated() -> ProgramRun {
    gave(seq![kept()], in_place(kept_with_page_1(), 0))
}

/// **A kept array updated in place at two of its bytes** is taken: the two have their new values,
/// and a byte beside them its old one.
pub(crate) proof fn in_place_is_taken()
    ensures
        handed_over(updated()),
        program_ok(writes_page_1(), places(), updated()),
        event_ok(writes_page_1(), places(), event_of_program(writes_page_1(), places(), updated())),
        mem_of(updated().after()).bytes[byte(3)] == 93,
        mem_of(updated().after()).bytes[byte(4)] == 14,
{
    let p = updated();
    assert forall|x: Addr| covers(p.before[0], x) implies #[trigger] newest(p.before, x) == Some(
        0int,
    ) by {
        lemma_one_array(kept(), x);
    }
    lemma_in_place(p.before, kept_with_page_1(), 0);
    lemma_page_1(mem_of(p.before));
    lemma_program(writes_page_1(), p.before, p.gives[0]);
    reveal(result_keeps);
    theorem_program_event(writes_page_1(), places(), p);
    lemma_after(p.before, p.gives[0]);
    lemma_lay(p.before, kept_with_page_1());
    assert(covers(kept_with_page_1(), byte(3)) && covers(kept_with_page_1(), byte(4)));
}

/// The four rows of a result: two live, two that padding rows gave.
pub(crate) open spec fn rows() -> Laid {
    array(256, seq![1u8, 2, 0, 0])
}

/// A new result beside the kept table.
pub(crate) open spec fn resulted() -> ProgramRun {
    gave(seq![kept()], fresh(rows()))
}

/// **A fresh result that covers its write view** is taken, and the kept table beside it stays.
pub(crate) proof fn fresh_is_taken()
    ensures
        handed_over(resulted()),
        program_ok(writes_result(), places(), resulted()),
        event_ok(
            writes_result(),
            places(),
            event_of_program(writes_result(), places(), resulted()),
        ),
        mem_of(resulted().after()).bytes[byte(257)] == 2,
        mem_of(resulted().after()).bytes[byte(4)] == 14,
{
    let p = resulted();
    lemma_new(p.before, rows());
    lemma_result(mem_of(p.before));
    lemma_program(writes_result(), p.before, p.gives[0]);
    reveal(result_keeps);
    theorem_program_event(writes_result(), places(), p);
    lemma_after(p.before, p.gives[0]);
    lemma_lay(p.before, rows());
    lemma_one_array(kept(), byte(4));
    assert(covers(rows(), byte(257)));
    assert(rows().at.addrs().complement().contains(byte(4)));
}

/// An array of 8 bytes.
pub(crate) open spec fn long() -> Laid {
    array(512, seq![20u8, 21, 22, 23, 24, 25, 26, 27])
}

/// An array of 3 bytes, from the same first byte on.
pub(crate) open spec fn short() -> Laid {
    array(512, seq![90u8, 91, 92])
}

/// **A short array laid over a long one**: the front has the short one's bytes and the tail still
/// the long one's, so the long one is kept.
pub(crate) proof fn tail_of_the_long_one_is_read()
    ensures
        laid_whole(long()) && laid_whole(short()),
        mem_of(seq![long(), short()]).bytes[byte(512)] == 90,
        mem_of(seq![long(), short()]).bytes[byte(514)] == 92,
        mem_of(seq![long(), short()]).bytes[byte(515)] == 23,
        mem_of(seq![long(), short()]).bytes[byte(519)] == 27,
{
    lemma_two_arrays(long(), short(), byte(512));
    lemma_two_arrays(long(), short(), byte(514));
    lemma_two_arrays(long(), short(), byte(515));
    lemma_two_arrays(long(), short(), byte(519));
}

/// **An array that a newer one covers whole** can be dropped: the memory stays.
pub(crate) proof fn covered_whole_is_dropped()
    ensures
        unseen(seq![short(), long()], 0),
        mem_of(seq![long()]) == mem_of(seq![short(), long()]),
{
    reveal(unseen);
    let laid = seq![short(), long()];
    assert forall|x: Addr| #[trigger] newest(laid, x) != Some(0int) by {
        lemma_two_arrays(short(), long(), x);
    }
    lemma_drop_unseen(laid, 0);
    assert(laid.remove(0) =~= seq![long()]);
}

/// Program 3's event: it reads page 1 of the kept table and may write its byte 4.
pub(crate) open spec fn reads_page_1() -> AtomicEvent {
    event(3, 1, seq![read(0, 2, 2)], seq![written(0, 4, 1)])
}

/// The kept table after the second launch.
pub(crate) open spec fn kept_twice() -> Laid {
    array(0, seq![10u8, 11, 92, 93, 94, 15, 16, 17])
}

/// The second launch, over what the first left; it is given array `taken`.
pub(crate) open spec fn second(taken: int) -> ProgramRun {
    gave(updated().after(), in_place(kept_twice(), taken))
}

/// What program 3 may write, whatever the memory holds.
pub(crate) proof fn lemma_byte_4(m: Mem)
    ensures
        views_write_bytes(m, places(), reads_page_1().writes) == byte_range(byte(4), 1),
{
    lemma_one_write(m, places(), written(0, 4, 1));
    lemma_piece_writes(m, places(), 0, 4, 1);
}

/// **Two launches, the second takes the first one's result**: both are taken, the second begins at
/// the memory that the first left, and both updates stand at the end.
pub(crate) proof fn second_takes_the_first_ones_result()
    ensures
        handed_over(second(1)),
        program_ok(reads_page_1(), places(), second(1)),
        event_of_program(reads_page_1(), places(), second(1)).m0 == event_of_program(
            writes_page_1(),
            places(),
            updated(),
        ).m1,
        event_ok(reads_page_1(), places(), event_of_program(reads_page_1(), places(), second(1))),
        mem_of(second(1).after()).bytes[byte(2)] == 92,
        mem_of(second(1).after()).bytes[byte(4)] == 94,
{
    let p = second(1);
    lemma_after(updated().before, updated().gives[0]);
    assert(p.before =~= seq![kept(), kept_with_page_1()]);
    assert forall|x: Addr| covers(p.before[1], x) implies #[trigger] newest(p.before, x) == Some(
        1int,
    ) by {
        lemma_two_arrays(kept(), kept_with_page_1(), x);
    }
    lemma_in_place(p.before, kept_twice(), 1);
    lemma_byte_4(mem_of(p.before));
    lemma_program(reads_page_1(), p.before, p.gives[0]);
    reveal(result_keeps);
    theorem_program_event(reads_page_1(), places(), p);
    lemma_after(p.before, p.gives[0]);
    lemma_lay(p.before, kept_twice());
    assert(covers(kept_twice(), byte(2)) && covers(kept_twice(), byte(4)));
}

/// The kept table before anything was laid over it: zeros, as an array of its own.
pub(crate) open spec fn zeros() -> Laid {
    array(0, seq![0u8, 0, 0, 0, 0, 0, 0, 0])
}

/// The first update of the table, over the arrays `before`.
pub(crate) open spec fn first_update(before: Seq<Laid>) -> ProgramRun {
    gave(before, in_place(array(0, seq![0u8, 0, 92, 93, 0, 0, 0, 0]), 0))
}

/// **A range that nothing was laid over yet**: it stands as zeros, so the first program may take it
/// in place, and what it did not write is a zero that the memory had. Without those zeros in the
/// list `handed_over` refuses the same run.
pub(crate) proof fn first_update_takes_zeros()
    ensures
        handed_over(first_update(seq![zeros()])),
        program_ok(writes_page_1(), places(), first_update(seq![zeros()])),
        mem_of(seq![zeros()]).bytes[byte(4)] == 0,
        mem_of(first_update(seq![zeros()]).after()).bytes[byte(4)] == 0,
        !handed_over(first_update(Seq::empty())),
{
    let p = first_update(seq![zeros()]);
    assert forall|x: Addr| covers(p.before[0], x) implies #[trigger] newest(p.before, x) == Some(
        0int,
    ) by {
        lemma_one_array(zeros(), x);
    }
    lemma_in_place(p.before, p.gives[0].array, 0);
    lemma_page_1(mem_of(p.before));
    lemma_program(writes_page_1(), p.before, p.gives[0]);
    reveal(result_keeps);
    lemma_after(p.before, p.gives[0]);
    lemma_lay(p.before, p.gives[0].array);
    lemma_one_array(zeros(), byte(4));
    assert(covers(p.gives[0].array, byte(4)));
    reveal(handed_over);
    assert(first_update(Seq::empty()).gives[0].from == ResultFrom::InPlace(0));
}

} // verus!
