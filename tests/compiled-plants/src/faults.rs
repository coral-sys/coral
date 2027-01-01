//! Runs that break one rule each, and are refused. The run beside each differs in the fault alone
//! and is taken.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::declared::*;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::program::step_program;
#[cfg(verus_keep_ghost)]
use crate::example::story::*;
#[cfg(verus_keep_ghost)]
use crate::kept_rules::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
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

// ---------------------------------------------------------------- 1. a program of another contract
/// The kept table with other bytes on page 2: what a program that has the shapes of program 1 and
/// another contract gave.
pub(crate) open spec fn kept_with_page_2() -> Laid {
    array(0, seq![10u8, 11, 12, 13, 94, 95, 16, 17])
}

/// The run of the wrong program.
pub(crate) open spec fn updated_elsewhere() -> ProgramRun {
    gave(seq![kept()], in_place(kept_with_page_2(), 0))
}

/// The event of the program that it is.
pub(crate) open spec fn writes_page_2() -> AtomicEvent {
    event(1, 1, seq![read(0, 0, 8)], seq![written(0, 4, 2)])
}

/// **A program of another contract**, right in every shape, is refused by `program_ok`; under its
/// own contract the same run is taken.
pub(crate) proof fn another_contract_is_refused()
    ensures
        handed_over(updated_elsewhere()),
        !program_ok(writes_page_1(), places(), updated_elsewhere()),
        program_ok(writes_page_2(), places(), updated_elsewhere()),
{
    let p = updated_elsewhere();
    let m0 = mem_of(p.before);
    assert forall|x: Addr| covers(p.before[0], x) implies #[trigger] newest(p.before, x) == Some(
        0int,
    ) by {
        lemma_one_array(kept(), x);
    }
    lemma_in_place(p.before, kept_with_page_2(), 0);
    lemma_program(writes_page_2(), p.before, p.gives[0]);
    reveal(result_keeps);
    lemma_page_1(m0);
    lemma_one_write(m0, places(), written(0, 4, 2));
    lemma_piece_writes(m0, places(), 0, 4, 2);
    lemma_refused_at(writes_page_1(), p, byte(4));
}

/// A run whose one result came in place and has another byte at `x`, which the event may not write,
/// is refused.
proof fn lemma_refused_at(e: AtomicEvent, p: ProgramRun, x: Addr)
    requires
        e.int_pre.len() == 0,
        p.gives.len() == 1,
        p.gives[0].from is InPlace,
        covers(p.gives[0].array, x),
        !views_write_bytes(mem_of(p.before), places(), e.writes).contains(x),
        byte_at(p.gives[0].array, x) != byte_at(p.before[p.gives[0].from->InPlace_0], x),
    ensures
        !program_ok(e, places(), p),
{
    reveal(program_ok);
    reveal(result_keeps);
    assert(ints_hold(e.int_pre, mem_of(p.before), places()));
    assert(!result_keeps(
        p.before,
        p.gives[0],
        views_write_bytes(mem_of(p.before), places(), e.writes),
    ));
}

// ---------------------------------------------------------------- 2. an array that an earlier
// launch took away
/// **A launch that is given an array which an earlier launch used up** is refused by `handed_over`;
/// given that launch's result, it is taken (`second_takes_the_first_ones_result`).
pub(crate) proof fn used_up_is_refused()
    ensures
        !handed_over(second(0)),
        handed_over(second(1)),
{
    reveal(all_seen);
    reveal(handed_over);
    let p = second(0);
    second_takes_the_first_ones_result();
    lemma_after(updated().before, updated().gives[0]);
    assert(p.before =~= seq![kept(), kept_with_page_1()]);
    lemma_two_arrays(kept(), kept_with_page_1(), byte(0));
    assert(covers(p.before[0], byte(0)));
    assert(p.gives[0].from == ResultFrom::InPlace(0));
}

/// A run that used the kept table up and gave a new result alone.
pub(crate) open spec fn used_up_for_good() -> ProgramRun {
    ProgramRun { used_up: ISet::empty().insert(0), ..resulted() }
}

/// **A program that uses an argument up and does not give it back** is refused by `handed_over`:
/// the record would go on naming the table's bytes. The same run that only read the table is taken.
pub(crate) proof fn used_up_and_not_back_is_refused()
    ensures
        !handed_over(used_up_for_good()),
        handed_over(resulted()),
{
    let p = used_up_for_good();
    lemma_new(resulted().before, rows());
    reveal(handed_over);
    assert(p.used_up.contains(0));
    assert(p.gives[0].from == ResultFrom::Fresh);
}

// ---------------------------------------------------------------- 4. fresh results of the wrong
// extent
/// Program 4's event: its write view names the two live rows of the result alone.
pub(crate) open spec fn writes_live_rows() -> AtomicEvent {
    event(4, 2, seq![read(0, 0, 8)], seq![written(1, 0, 2)])
}

/// **A fresh result of four rows, under an event whose write view names the two live ones**, is
/// refused by `program_ok`; under the event that names all four it is taken (`fresh_is_taken`).
pub(crate) proof fn live_rows_alone_are_refused()
    ensures
        !program_ok(writes_live_rows(), places(), resulted()),
        program_ok(writes_result(), places(), resulted()),
{
    let p = resulted();
    let m0 = mem_of(p.before);
    fresh_is_taken();
    lemma_one_write(m0, places(), written(1, 0, 2));
    lemma_piece_writes(m0, places(), 1, 0, 2);
    lemma_program(writes_live_rows(), p.before, p.gives[0]);
    reveal(result_keeps);
    assert(rows().at.addrs().contains(byte(258)));
    assert(!result_keeps(
        p.before,
        p.gives[0],
        views_write_bytes(m0, places(), writes_live_rows().writes),
    ));
}

// ---------------------------------------------------------------- 5. an in-place result that
// changed a byte outside the write view
/// Page 1 is updated as it should be, and byte 7, which nobody names, is another.
pub(crate) open spec fn updated_and_more() -> ProgramRun {
    gave(seq![kept()], in_place(array(0, seq![10u8, 11, 92, 93, 14, 15, 16, 99]), 0))
}

/// **An in-place result with one more byte changed** is refused by `program_ok`; with that byte as
/// it was, it is taken (`in_place_is_taken`).
pub(crate) proof fn one_more_byte_is_refused()
    ensures
        !program_ok(writes_page_1(), places(), updated_and_more()),
        program_ok(writes_page_1(), places(), updated()),
{
    in_place_is_taken();
    lemma_page_1(mem_of(updated_and_more().before));
    lemma_refused_at(writes_page_1(), updated_and_more(), byte(7));
}

// ---------------------------------------------------------------- 6. the overlay rule left out
/// **The long array dropped under the short one**: `unseen` does not hold of it, and the memory
/// without it has lost the tail, which the record would call unchanged. An array that is covered
/// whole can go (`covered_whole_is_dropped`).
pub(crate) proof fn dropped_tail_is_refused()
    ensures
        !unseen(seq![long(), short()], 0),
        mem_of(seq![long(), short()]).bytes.contains_key(byte(515)),
        !mem_of(seq![short()]).bytes.contains_key(byte(515)),
        !same_outside(mem_of(seq![long()]), mem_of(seq![short()]), short().at.addrs()),
        same_outside(mem_of(seq![long()]), mem_of(seq![long(), short()]), short().at.addrs()),
        unseen(seq![short(), long()], 0),
{
    reveal(unseen);
    lemma_two_arrays(long(), short(), byte(515));
    lemma_one_array(short(), byte(515));
    lemma_one_array(long(), byte(515));
    assert(short().at.addrs().complement().contains(byte(515)));
    lemma_lay(seq![long()], short());
    assert(seq![long()].push(short()) =~= seq![long(), short()]);
    covered_whole_is_dropped();
}

/// The long array handed over in place, when `other` was laid after it.
pub(crate) open spec fn long_handed_over(other: Laid) -> ProgramRun {
    gave(seq![long(), other], in_place(long(), 0))
}

/// **The long array handed over while the short one lies on its front** is refused by
/// `handed_over`: its front is no longer what the record says. With the newer array elsewhere it is
/// taken.
pub(crate) proof fn covered_argument_is_refused()
    ensures
        !handed_over(long_handed_over(short())),
        handed_over(long_handed_over(kept())),
{
    reveal(all_seen);
    let (bad, good) = (long_handed_over(short()), long_handed_over(kept()));
    reveal(handed_over);
    lemma_two_arrays(long(), short(), byte(512));
    assert(covers(bad.before[0], byte(512)));
    assert(bad.gives[0].from == ResultFrom::InPlace(0));
    assert forall|x: Addr| covers(good.before[0], x) implies #[trigger] newest(good.before, x)
        == Some(0int) by {
        lemma_two_arrays(long(), kept(), x);
    }
    lemma_in_place(good.before, long(), 0);
}

// ---------------------------------------------------------------- 7. an array with fewer bytes
// than its range
/// Two bytes over a range of four.
pub(crate) open spec fn lacking() -> Laid {
    Laid { at: range(256, 4), bytes: seq![7u8, 8] }
}

/// A program that reads the kept table and gives a new result of four bytes.
pub(crate) open spec fn gives_rows() -> ProgramData {
    ProgramData {
        gives: seq![ProgramPort { slot: 1, len: 4, ..table_port() }],
        in_place: seq![None],
        ..stores_page_1()
    }
}

/// Its launch, which gave `new` where the second word points, lies right.
pub(crate) open spec fn rows_lie_right(new: Laid) -> bool {
    let words = seq![SlotWord::Ptr(Some(byte(0))), SlotWord::Ptr(Some(byte(256)))];
    let sent = Sent { code: seq![1u8], words, grid: Seq::empty(), block: Seq::empty(), comm: None };
    lies_right(
        gives_rows(),
        LaunchAt { dev: chip(), m: mem_of(seq![kept()]), sent },
        LaunchNote { program: 0, call: 0, takes: seq![kept()], gives: seq![new] },
        RanLists { takes: one_list(kept().bytes), gives: one_list(new.bytes) },
    )
}

/// **A result with fewer bytes than its range** is refused by `lies_right`, although the chip gave
/// just these bytes: the memory would have a byte where the array has none. Neither `handed_over`
/// nor `program_ok` sees it. With a byte for each address it is taken.
pub(crate) proof fn lacking_result_is_refused()
    ensures
        !rows_lie_right(lacking()),
        handed_over(gave(seq![kept()], fresh(lacking()))),
        program_ok(writes_result(), places(), gave(seq![kept()], fresh(lacking()))),
        rows_lie_right(rows()),
{
    let p = gave(seq![kept()], fresh(lacking()));
    lemma_new(p.before, p.gives[0].array);
    lemma_result(mem_of(p.before));
    lemma_program(writes_result(), p.before, p.gives[0]);
    assert(result_keeps(p.before, p.gives[0], byte_range(byte(256), 4))) by {
        reveal(result_keeps);
    }
    lemma_kept_had();
    let port = gives_rows().gives[0];
    assert(port.len == 4 && !laid_whole(lacking()));
    assert(gives_rows().in_place[0] == None::<int>);
    reveal(lies_right);
    reveal(dealt);
    reveal_with_fuel(place_on, 2);
}

// ---------------------------------------------------------------- A read-back by the read of
// another array
/// The read of the second step's result, told as the driver's call 3, which read the first step's.
pub(crate) open spec fn names_another_read() -> StoryEntry {
    let (from, to) = (array_at(9).at, array_at(10));
    StoryEntry { sent: sent_of(5), note: EntryNote::ReadBack { from, to, calls: seq![3] } }
}

/// **A read-back that names the driver's read of another array** is refused, though its bytes are
/// the memory's: that read held other bytes. Its end would be told when that other one ended,
/// before its own read is over. The entry that names its own read is taken (`lemma_entry_told`).
pub(crate) proof fn another_read_is_refused()
    ensures
        !entry_right(
            seq![step_program()],
            driver_calls(),
            chip(),
            mem_of(arrays_before(5)),
            names_another_read(),
        ),
{
    reveal(entry_right);
    let bytes = array_at(10).bytes;
    assert(driver_calls()[3] == (CallMade::Read { array: on_chip(array_at(5)) }));
    if brought_by(driver_calls(), seq![3], bytes) {
        reveal(brought_by);
        reveal(cut_from);
        let (run, from) = choose|run: int, from: int|
            0 < run && 0 <= from && #[trigger] cut_from(driver_calls(), seq![3], bytes, run, from);
        assert(byte_dealt(driver_calls(), seq![3], bytes, run, from, 0));
        let d = dealt_to(1, run, from + 0);
        assert(d.0 == 0) by {
            reveal(dealt_to);
        }
        assert(seq![3int].len() == 1 && seq![3int][d.0] == 3);
        assert(bytes[0] == 32 && bytes[0] == array_at(5).bytes[d.1]);
    }
}

} // verus!
