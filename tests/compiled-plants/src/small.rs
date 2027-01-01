//! The device of the cases and its runs. Buffer 0 is a kept table of 8 bytes, four pages of two;
//! buffer 1 is the result of a step, four rows of one byte; buffer 2 is a list of four page
//! numbers.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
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

/// The range of `len` bytes from byte `base` on.
pub(crate) open spec fn range(base: nat, len: nat) -> MemRange {
    MemRange { device: chip(), base, len }
}

/// `bytes`, laid over the range that starts at byte `base` and is as long as they are.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn array(base: nat, bytes: Seq<u8>) -> Laid {
    Laid { at: range(base, bytes.len()), bytes }
}

/// Where the buffers start: 0, 1 and 2 on the device, 3 on the host.
pub(crate) open spec fn places() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId|
                if b.0 == 0 {
                    byte(0)
                } else if b.0 == 1 {
                    byte(256)
                } else if b.0 == 2 {
                    byte(1024)
                } else {
                    Addr { device: host(), offset: 0 }
                },
        ),
    }
}

/// The kept table as it is before.
pub(crate) open spec fn kept() -> Laid {
    array(0, seq![10u8, 11, 12, 13, 14, 15, 16, 17])
}

/// The kept table with other bytes on page 1, bytes 2 and 3.
pub(crate) open spec fn kept_with_page_1() -> Laid {
    array(0, seq![10u8, 11, 92, 93, 14, 15, 16, 17])
}

/// Program 1's event: it may write page 1 of the kept table, and no other byte.
pub(crate) open spec fn writes_page_1() -> AtomicEvent {
    event(1, 1, seq![read(0, 0, 8)], seq![written(0, 2, 2)])
}

/// Program 2's event: it may write the four rows of the result.
pub(crate) open spec fn writes_result() -> AtomicEvent {
    event(2, 2, seq![read(0, 0, 8)], seq![written(1, 0, 4)])
}

/// Result `array` in the place of array `i`.
pub(crate) open spec fn in_place(array: Laid, i: int) -> ProgramResult {
    ProgramResult { array, from: ResultFrom::InPlace(i) }
}

/// Result `array`, new.
pub(crate) open spec fn fresh(array: Laid) -> ProgramResult {
    ProgramResult { array, from: ResultFrom::Fresh }
}

/// A run over the arrays `before` that gave one result, and used up the argument that came back in
/// place.
pub(crate) open spec fn gave(before: Seq<Laid>, g: ProgramResult) -> ProgramRun {
    let used_up = match g.from {
        ResultFrom::InPlace(i) => ISet::empty().insert(i),
        ResultFrom::Fresh => ISet::empty(),
    };
    ProgramRun { before, gives: seq![g], used_up }
}

/// A result in the place of an array of which all bytes are visible may be asked for.
pub(crate) proof fn lemma_in_place(before: Seq<Laid>, a: Laid, i: int)
    requires
        0 <= i < before.len(),
        before[i].at == a.at,
        forall|x: Addr| covers(before[i], x) ==> #[trigger] newest(before, x) == Some(i),
    ensures
        handed_over(gave(before, in_place(a, i))),
{
    reveal(all_seen);
    reveal(handed_over);
    assert(gave(before, in_place(a, i)).gives[0].from == ResultFrom::InPlace(i));
}

/// A new result may always be asked for.
pub(crate) proof fn lemma_new(before: Seq<Laid>, a: Laid)
    ensures
        handed_over(gave(before, fresh(a))),
{
    reveal(handed_over);
}

/// Of a run of one result, for an event that asks and leaves no fact, all that is believed is
/// `result_keeps`.
pub(crate) proof fn lemma_program(e: AtomicEvent, before: Seq<Laid>, g: ProgramResult)
    requires
        e.int_pre.len() == 0,
        e.int_post.len() == 0,
    ensures
        program_ok(e, places(), gave(before, g)) <==> result_keeps(
            before,
            g,
            views_write_bytes(mem_of(before), places(), e.writes),
        ),
{
    reveal(program_ok);
    let p = gave(before, g);
    assert(p.gives[0] == g);
    assert(ints_hold(e.int_pre, mem_of(before), places()));
}

/// What program 1 may write, whatever the memory holds.
pub(crate) proof fn lemma_page_1(m: Mem)
    ensures
        views_write_bytes(m, places(), writes_page_1().writes) == byte_range(byte(2), 2),
{
    lemma_one_write(m, places(), written(0, 2, 2));
    lemma_piece_writes(m, places(), 0, 2, 2);
}

/// What program 2 may write, whatever the memory holds.
pub(crate) proof fn lemma_result(m: Mem)
    ensures
        views_write_bytes(m, places(), writes_result().writes) == byte_range(byte(256), 4),
{
    lemma_one_write(m, places(), written(1, 0, 4));
    lemma_piece_writes(m, places(), 1, 0, 4);
}

/// The arrays after a run of one result.
pub(crate) proof fn lemma_after(before: Seq<Laid>, g: ProgramResult)
    ensures
        gave(before, g).given() == seq![g.array],
        gave(before, g).after() == before.push(g.array),
{
    assert(gave(before, g).given() =~= seq![g.array]);
    assert(gave(before, g).after() =~= before.push(g.array));
}

/// Which of one array is the newest.
pub(crate) proof fn lemma_one_array(a: Laid, x: Addr)
    ensures
        newest(seq![a], x) == if covers(a, x) {
            Some(0int)
        } else {
            None
        },
{
    let laid = seq![a];
    assert(laid.last() == a && laid.drop_last().len() == 0);
    reveal_with_fuel(newest, 2);
}

/// Which of two arrays is the newest.
pub(crate) proof fn lemma_two_arrays(a: Laid, b: Laid, x: Addr)
    ensures
        newest(seq![a, b], x) == if covers(b, x) {
            Some(1int)
        } else if covers(a, x) {
            Some(0int)
        } else {
            None
        },
{
    let laid = seq![a, b];
    assert(laid.last() == b);
    assert(laid.drop_last() =~= seq![a]);
    lemma_one_array(a, x);
}

} // verus!
