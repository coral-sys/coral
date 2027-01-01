//! **The one trusted statement about programs can be true** (`declared::program_right` of the
//! model), and is false of a program that writes elsewhere.
//!
//! The program takes a table of 8 bytes for good, writes bytes 2 and 3, and gives it back in place:
//! a store of keys and values in small. The statement is proved of it for every place of the table,
//! every memory and every bytes, as a target would have to believe it.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::pointer;
#[cfg(verus_keep_ghost)]
use crate::kept_rules::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::kinds::*;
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

/// The table, as the program takes it and gives it back: on chip 0.
pub(crate) open spec fn table_port() -> ProgramPort {
    ProgramPort {
        slot: 0,
        kind: ArrayKind { element: 5, width: 2, dims: seq![4nat] },
        len: 8,
        chips: ISet::empty().insert(0int),
    }
}

/// The program that writes page 1 of the table.
pub(crate) open spec fn stores_page_1() -> ProgramData {
    ProgramData {
        text: seq![1u8],
        file: seq![7u8],
        chips: 1,
        takes: seq![table_port()],
        gives: seq![table_port()],
        in_place: seq![Some(0int)],
    }
}

/// What its file does: the table comes back with other bytes at 2 and 3 alone.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn writes_two_bytes(file: Seq<u8>, ran: RanLists) -> bool {
    let (took, gave) = (ran.takes[0].arrays[0].bytes, ran.gives[0].arrays[0].bytes);
    file == seq![7u8] ==> gave.len() == took.len() && forall|k: int|
        0 <= k < took.len() && k != 2 && k != 3 ==> #[trigger] gave[k] == took[k]
}

/// **The statement is true of a program that keeps to its event**, wherever the table lies and
/// whatever it holds.
pub(crate) proof fn a_right_program_is_believed()
    ensures
        program_right(
            stores_page_1(),
            writes_page_1(),
            any_args(),
            |file: Seq<u8>, ran: RanLists| writes_two_bytes(file, ran),
        ),
{
    let (p, e) = (stores_page_1(), writes_page_1());
    let does = |file: Seq<u8>, ran: RanLists| writes_two_bytes(file, ran);
    assert forall|ran: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote|
        does(p.file, ran) && on.m == mem_of(laid) && #[trigger] receives(e, args, on)
            && #[trigger] lies_right(p, on, l, ran) implies #[trigger] program_ok(
        e,
        args,
        run_of_launch(p, laid, l),
    ) by {
        lemma_keeps(ran, args, laid, on, l);
    }
    reveal(program_right);
}

/// One run of it, wherever the table lies.
proof fn lemma_keeps(ran: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote)
    requires
        writes_two_bytes(stores_page_1().file, ran),
        on.m == mem_of(laid),
        receives(writes_page_1(), args, on),
        lies_right(stores_page_1(), on, l, ran),
    ensures
        program_ok(writes_page_1(), args, run_of_launch(stores_page_1(), laid, l)),
{
    let (p, e) = (stores_page_1(), writes_page_1());
    let run = run_of_launch(p, laid, l);
    let m0 = mem_of(run.before);
    lemma_table(ran, on, l);
    lemma_constant(on.m, args, Seq::empty(), 0);
    let slot = ArgSlot::Ptr { buffer: BufferId(0), offset: constant(0) };
    assert(e.launches[0].slots[0] == slot);
    reveal(received);
    assert(on.sent.words[0] == SlotWord::Ptr(Some(l.takes[0].at.addr())));
    assert(args.base.contains_key(BufferId(0)));
    assert(args.base[BufferId(0)] == l.takes[0].at.addr());
    lemma_one_write(m0, args, written(0, 2, 2));
    lemma_piece_writes(m0, args, 0, 2, 2);
    let writes = views_write_bytes(m0, args, e.writes);
    let (took, back) = (l.takes[0], l.gives[0]);
    assert(run.before[laid.len() as int] == took);
    assert(result_keeps(run.before, run.gives[0], writes)) by {
        reveal(result_keeps);
        assert forall|x: Addr| #[trigger] covers(back, x) && !writes.contains(x) implies byte_at(
            back,
            x,
        ) == byte_at(took, x) by {
            let k = x.offset - took.at.base;
            assert(k != 2 && k != 3);
            assert(back.bytes[k] == took.bytes[k]);
        }
    }
    reveal(program_ok);
}

/// The table's one array on its one chip, in and out.
pub(crate) proof fn lemma_table(ran: RanLists, on: LaunchAt, l: LaunchNote)
    requires
        lies_right(stores_page_1(), on, l, ran),
    ensures
        l.takes.len() == 1 && l.gives.len() == 1 && l.gives[0].at == l.takes[0].at,
        l.takes[0].bytes == ran.takes[0].arrays[0].bytes && l.gives[0].bytes
            == ran.gives[0].arrays[0].bytes,
        l.takes[0].bytes.len() == 8 && l.takes[0].at.len == 8,
        on.sent.words.len() > 0 && on.sent.words[0] == SlotWord::Ptr(Some(l.takes[0].at.addr())),
{
    let p = stores_page_1();
    reveal(lies_right);
    reveal(dealt);
    assert(p.takes[0].chips.contains(0) && p.gives[0].chips.contains(0));
    reveal_with_fuel(place_on, 2);
    assert(at_pointer(on.sent, on.dev, p.takes[0], l.takes[0]));
    assert(p.in_place[0] == Some(0int));
}

/// The one array of `bytes` on chip 0, as the program's list of it.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn one_list(bytes: Seq<u8>) -> Seq<ChipLists> {
    seq![ChipLists { arrays: seq![ChipBytes { chip: 0, kind: table_port().kind, bytes }] }]
}

/// A memory of the table alone has the table.
pub(crate) proof fn lemma_kept_had()
    ensures
        mem_has(mem_of(seq![kept()]), kept()),
{
    reveal(mem_has);
    assert forall|x: Addr| #[trigger] covers(kept(), x) implies mem_of(
        seq![kept()],
    ).bytes.contains_key(x) && mem_of(seq![kept()]).bytes[x] == byte_at(kept(), x) by {
        lemma_one_array(kept(), x);
    }
}

/// The run that changed byte 4, which the event does not name.
pub(crate) open spec fn wrote_page_2() -> RanLists {
    RanLists { takes: one_list(kept().bytes), gives: one_list(kept_with_byte_4().bytes) }
}

/// The table with another byte 4.
pub(crate) open spec fn kept_with_byte_4() -> Laid {
    array(0, seq![10u8, 11, 12, 13, 94, 15, 16, 17])
}

/// Where that run was launched: over a memory of the table alone.
pub(crate) open spec fn wrong_on() -> LaunchAt {
    let m = mem_of(seq![kept()]);
    let words = received(writes_page_1().launches[0], places(), m);
    let sent = Sent { code: seq![1u8], words, grid: Seq::empty(), block: Seq::empty(), comm: None };
    LaunchAt { dev: chip(), m, sent }
}

/// What it took and gave.
pub(crate) open spec fn wrong_note() -> LaunchNote {
    LaunchNote { program: 0, call: 0, takes: seq![kept()], gives: seq![kept_with_byte_4()] }
}

/// It received one word: where the table starts.
pub(crate) proof fn lemma_wrong_words()
    ensures
        wrong_on().sent.words == seq![SlotWord::Ptr(Some(byte(0)))],
{
    let l = writes_page_1().launches[0];
    lemma_constant(wrong_on().m, places(), Seq::empty(), 0);
    assert(l.slots.len() == 1 && l.slots[0] == pointer(0));
    reveal(received);
    assert(places().base[BufferId(0)] == byte(0));
    assert(wrong_on().sent.words =~= seq![SlotWord::Ptr(Some(byte(0)))]);
}

/// The one table of a launch, as the one chip has it.
proof fn lemma_one_dealt(a: Laid)
    requires
        a.bytes.len() == 8,
    ensures
        dealt(seq![table_port()], 1, seq![a], one_list(a.bytes)),
{
    reveal(dealt);
    reveal_with_fuel(place_on, 2);
}

/// The launch itself is right in every way: the arrays lie where it points, over the memory.
pub(crate) proof fn lemma_wrong_lies()
    ensures
        lies_right(stores_page_1(), wrong_on(), wrong_note(), wrote_page_2()),
{
    lemma_wrong_words();
    lemma_kept_had();
    lemma_one_dealt(kept());
    lemma_one_dealt(kept_with_byte_4());
    reveal(lies_right);
}

/// Its run breaks the event: byte 4 is another, and the event may write bytes 2 and 3 alone.
proof fn lemma_wrong_run()
    ensures
        !program_ok(
            writes_page_1(),
            places(),
            run_of_launch(stores_page_1(), seq![kept()], wrong_note()),
        ),
{
    let run = run_of_launch(stores_page_1(), seq![kept()], wrong_note());
    let m0 = mem_of(run.before);
    lemma_page_1(m0);
    assert(stores_page_1().in_place[0] == Some(0int));
    assert(run.before[1] == kept() && run.gives[0].from == ResultFrom::InPlace(1));
    assert(covers(run.gives[0].array, byte(4)));
    assert(!result_keeps(run.before, run.gives[0], byte_range(byte(2), 2))) by {
        reveal(result_keeps);
    }
    reveal(program_ok);
}

/// **The statement is false of a program that writes elsewhere**: of any relation that lets the
/// file give the table back with another byte 4, as soon as one place of the table is allowed.
pub(crate) proof fn a_wrong_program_is_not(
    allowed: spec_fn(Args) -> bool,
    does: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        does(stores_page_1().file, wrote_page_2()) && allowed(places()),
    ensures
        !program_right(stores_page_1(), writes_page_1(), allowed, does),
{
    lemma_wrong_lies();
    lemma_wrong_run();
    assert(receives(writes_page_1(), places(), wrong_on()));
    reveal(program_right);
}

/// A program that reads the table and gives a new one of 8 bytes.
pub(crate) open spec fn gives_a_new_table() -> ProgramData {
    ProgramData {
        in_place: seq![None],
        gives: seq![ProgramPort { slot: 1, ..table_port() }],
        ..stores_page_1()
    }
}

/// **A new result that is laid over an argument is no launch of which anything is believed**,
/// whatever ran. Its twin, laid behind the table, is one.
pub(crate) proof fn a_result_over_an_argument_is_refused(at: nat)
    ensures
        at < 8 ==> !new_table_at(at),
        at >= 8 ==> new_table_at(at),
{
    let p = gives_a_new_table();
    let (on, l) = (new_table_on(at), new_table_note(at));
    reveal(lies_right);
    assert(p.in_place[0] == None::<int>);
    if at < 8 {
        assert(covers(l.gives[0], byte(at as int)) && covers(l.takes[0], byte(at as int)));
        assert(!apart(l.gives[0], l.takes[0]));
    } else {
        lemma_kept_had();
        reveal(dealt);
        reveal_with_fuel(place_on, 2);
    }
}

/// The launch: the table at byte 0, the new one at byte `at`.
pub(crate) open spec fn new_table_on(at: nat) -> LaunchAt {
    let words = seq![SlotWord::Ptr(Some(byte(0))), SlotWord::Ptr(Some(byte(at as int)))];
    let sent = Sent { code: seq![1u8], words, grid: Seq::empty(), block: Seq::empty(), comm: None };
    LaunchAt { dev: chip(), m: mem_of(seq![kept()]), sent }
}

/// What it took and gave.
pub(crate) open spec fn new_table_note(at: nat) -> LaunchNote {
    LaunchNote {
        program: 0,
        call: 0,
        takes: seq![kept()],
        gives: seq![array(at, kept_with_byte_4().bytes)],
    }
}

/// It lies right.
pub(crate) open spec fn new_table_at(at: nat) -> bool {
    lies_right(gives_a_new_table(), new_table_on(at), new_table_note(at), wrote_page_2())
}

/// The kinds of a file that takes one table of the size of `table_port`, whatever the file is.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn takes_a_table(file: Seq<u8>) -> Seq<ArrayKind> {
    seq![table_port().kind]
}

/// Those of one that takes the same bytes as numbers of one byte.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn takes_small_numbers(file: Seq<u8>) -> Seq<ArrayKind> {
    seq![ArrayKind { element: 2, width: 1, dims: seq![8nat] }]
}

/// **That the data name the file's kinds** (`kinds_true`) is true of a file that takes the table,
/// and false of one that takes the same bytes as other numbers. With it the program is right by the
/// driver's word too, which speaks only of arrays of the file's kinds.
pub(crate) proof fn kinds_are_told_apart()
    ensures
        kinds_true(stores_page_1(), |file: Seq<u8>| takes_a_table(file)),
        !kinds_true(stores_page_1(), |file: Seq<u8>| takes_small_numbers(file)),
        program_right(
            stores_page_1(),
            writes_page_1(),
            any_args(),
            did_by(
                |file: Seq<u8>| takes_a_table(file),
                |file: Seq<u8>, ran: RanLists| writes_two_bytes(file, ran),
            ),
        ),
{
    let p = stores_page_1();
    reveal(kinds_true);
    reveal_with_fuel(kinds_on, 2);
    assert(p.takes[0].chips.contains(0));
    assert(kinds_on(p.takes, 0, 1) =~= seq![table_port().kind]);
    assert(kinds_on(p.takes, 0, p.takes.len() as int)[0] == table_port().kind);
    assert(takes_small_numbers(p.file)[0].width == 1);
    a_right_program_is_believed();
    lemma_right_by_did(
        p,
        writes_page_1(),
        any_args(),
        |file: Seq<u8>| takes_a_table(file),
        |file: Seq<u8>, ran: RanLists| writes_two_bytes(file, ran),
    );
}

/// The program, on no chip.
pub(crate) open spec fn on_no_chip() -> ProgramData {
    ProgramData { chips: 0, ..stores_page_1() }
}

/// **A program that runs on no chip is refused by the start** (`table_taken`): of it any kinds
/// would be true, also those that no file of its size takes. On one chip the same program is taken.
pub(crate) proof fn a_program_on_no_chip_is_refused()
    ensures
        kinds_true(on_no_chip(), |file: Seq<u8>| takes_small_numbers(file)),
        !table_taken(seq![on_no_chip()]),
        table_taken(seq![stores_page_1()]),
{
    reveal(kinds_true);
    reveal(table_taken);
    reveal(one_text_one_program);
    reveal(one_chip_each);
    assert(seq![on_no_chip()][0].chips == 0);
}

} // verus!
