//! **The program of the two steps, as a target declares it**: what goes in, what comes back, what
//! its file does, and that this is right for the program's event (`programs_declared`).
//!
//! The file takes the kept array and the table. It gives the kept array back with page 1 made from
//! the table's first two bytes, and a new result: the table's first four, handed on as they are.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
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
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// `len` numbers of one byte each, whole on the one chip, where slot `slot` of the launch points.
pub(crate) open spec fn port(slot: int, len: nat) -> ProgramPort {
    ProgramPort {
        slot,
        kind: ArrayKind { element: 2, width: 1, dims: seq![len] },
        len,
        chips: ISet::empty().insert(0int),
    }
}

/// The program: the kept array and the table go in; the kept array comes back in its place, and the
/// result is new.
pub(crate) open spec fn step_program() -> ProgramData {
    ProgramData {
        text: seq![1u8],
        file: seq![201u8],
        chips: 1,
        takes: seq![port(0, 8), port(1, 8)],
        gives: seq![port(0, 8), port(2, 4)],
        in_place: seq![Some(0int), None],
    }
}

/// The kept array with page 1 made from the table.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn page_1_made(kept: Seq<u8>, table: Seq<u8>) -> Seq<u8> {
    Seq::new(
        kept.len(),
        |n: int|
            if 2 <= n < 4 {
                (table[n - 2] + 60) as u8
            } else {
                kept[n]
            },
    )
}

/// The result: the first four bytes of the table.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn result_made(table: Seq<u8>) -> Seq<u8> {
    Seq::new(4, |n: int| table[n])
}

/// **What the file does.** There is no other file, and this one gives for each two arrays the one
/// answer that is made from them.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn makes_page_and_result(file: Seq<u8>, ran: RanLists) -> bool {
    let (took, gave) = (ran.takes[0].arrays, ran.gives[0].arrays);
    &&& file == step_program().file
    &&& gave[0].bytes == page_1_made(took[0].bytes, took[1].bytes)
    &&& gave[1].bytes == result_made(took[1].bytes)
}

/// The same, as the statements about programs take it.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn file_does() -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists| makes_page_and_result(file, ran)
}

/// What a launch of the program that lies right says of its arrays, one by one.
pub(crate) proof fn lemma_ports(ran: RanLists, on: LaunchAt, l: LaunchNote)
    requires
        lies_right(step_program(), on, l, ran),
    ensures
        l.takes.len() == 2 && l.gives.len() == 2 && l.gives[0].at == l.takes[0].at,
        l.takes[0].bytes == ran.takes[0].arrays[0].bytes,
        l.takes[1].bytes == ran.takes[0].arrays[1].bytes,
        l.gives[0].bytes == ran.gives[0].arrays[0].bytes,
        l.gives[1].bytes == ran.gives[0].arrays[1].bytes,
        l.takes[0].bytes.len() == 8 && l.takes[0].at.len == 8 && l.gives[1].at.len == 4,
        on.sent.words.len() > 2,
        l.takes[1].at.len == 8 && l.takes[1].bytes.len() == 8,
        on.sent.words[0] == SlotWord::Ptr(Some(l.takes[0].at.addr())),
        on.sent.words[1] == SlotWord::Ptr(Some(l.takes[1].at.addr())),
        on.sent.words[2] == SlotWord::Ptr(Some(l.gives[1].at.addr())),
{
    let p = step_program();
    reveal(lies_right);
    reveal(dealt);
    assert(p.takes[0].chips.contains(0) && p.takes[1].chips.contains(0));
    assert(p.gives[0].chips.contains(0) && p.gives[1].chips.contains(0));
    reveal_with_fuel(place_on, 3);
    assert(at_pointer(on.sent, on.dev, p.takes[0], l.takes[0]));
    assert(at_pointer(on.sent, on.dev, p.takes[1], l.takes[1]));
    assert(at_pointer(on.sent, on.dev, p.gives[1], l.gives[1]));
    assert(p.in_place[0] == Some(0int));
}

/// Where the launch points, the arguments of the event have their buffers: so what the event may
/// write is page 1 of the kept array and the whole result.
proof fn lemma_event_writes(args: Args, on: LaunchAt, m: Mem, kept: Laid, new: Laid)
    requires
        receives(event_at(1), args, on),
        on.sent.words[0] == SlotWord::Ptr(Some(kept.at.addr())),
        on.sent.words[2] == SlotWord::Ptr(Some(new.at.addr())),
    ensures
        views_write_bytes(m, args, event_at(1).writes) == byte_range(
            addr_plus(kept.at.addr(), 2),
            2,
        ).union(byte_range(new.at.addr(), 4)),
{
    let l = event_at(1).launches[0];
    lemma_constant(on.m, args, Seq::empty(), 0);
    assert(l.slots[0] == pointer(0) && l.slots[2] == pointer(1));
    reveal(received);
    assert(args.base.contains_key(BufferId(0)) && args.base.contains_key(BufferId(1)));
    assert(args.base[BufferId(0)] == kept.at.addr() && args.base[BufferId(1)] == new.at.addr());
    lemma_two_writes(m, args, written(0, 2, 2), written(1, 0, 4));
    lemma_piece_writes(m, args, 0, 2, 2);
    lemma_piece_writes(m, args, 1, 0, 4);
    assert(addr_plus(new.at.addr(), 0) == new.at.addr());
}

/// One run of the file, wherever its arrays lie and whatever they hold.
proof fn lemma_run_keeps(ran: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote)
    requires
        makes_page_and_result(step_program().file, ran),
        receives(event_at(1), args, on),
        lies_right(step_program(), on, l, ran),
    ensures
        program_ok(event_at(1), args, run_of_launch(step_program(), laid, l)),
{
    let (p, e) = (step_program(), event_at(1));
    let run = run_of_launch(p, laid, l);
    lemma_ports(ran, on, l);
    let (kept, back, new) = (l.takes[0], l.gives[0], l.gives[1]);
    lemma_event_writes(args, on, mem_of(run.before), kept, new);
    let writes = views_write_bytes(mem_of(run.before), args, e.writes);
    assert(run.before[laid.len() as int] == kept);
    assert(p.in_place[0] == Some(0int) && p.in_place[1] == None::<int>);
    assert(run.gives[0].from == ResultFrom::InPlace(laid.len() as int));
    assert(run.gives[1].from == ResultFrom::Fresh);
    reveal(result_keeps);
    assert(result_keeps(run.before, run.gives[0], writes)) by {
        assert forall|x: Addr| #[trigger] covers(back, x) && !writes.contains(x) implies byte_at(
            back,
            x,
        ) == byte_at(kept, x) by {
            let n = x.offset - kept.at.base;
            assert(!byte_range(addr_plus(kept.at.addr(), 2), 2).contains(x));
            assert(0 <= n < 8 && !(2 <= n < 4));
        }
    }
    assert(result_keeps(run.before, run.gives[1], writes));
    reveal(program_ok);
}

/// **What is believed of the programs is true of this one**, for every place and every content of
/// its arrays; and it is a belief about something, since the plan has an event that launches it.
pub(crate) proof fn lemma_declared()
    ensures
        program_right(step_program(), event_at(1), any_args(), file_does()),
        programs_declared(sealed_plan(), seq![step_program()], file_does()),
        contract_of(sealed_plan(), 0, 1).events[0].launches[0].digest == step_program().text,
{
    let (d, p, e) = (sealed_plan(), step_program(), event_at(1));
    assert(program_right(p, e, any_args(), file_does())) by {
        reveal(program_right);
        assert forall|ran: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote|
            file_does()(p.file, ran) && on.m == mem_of(laid) && #[trigger] receives(e, args, on)
                && #[trigger] lies_right(p, on, l, ran) implies #[trigger] program_ok(
            e,
            args,
            run_of_launch(p, laid, l),
        ) by {
            lemma_run_keeps(ran, args, laid, on, l);
        }
    }
    lemma_units(1);
    reveal(programs_declared);
    assert forall|q: nat, u: int, j: int, k: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(
            d,
            q,
            u,
        ).events.len() && 0 <= k < seq![p].len() && (#[trigger] contract_of(
            d,
            q,
            u,
        ).events[j]).launches.len() == 1 && contract_of(d, q, u).events[j].launches[0].digest == (
        #[trigger] seq![p][k]).text implies program_right(
        seq![p][k],
        contract_of(d, q, u).events[j],
        allowed_by(d, q),
        file_does(),
    ) by {
        lemma_right_for_fewer(p, e, any_args(), allowed_by(d, q), file_does());
        lemma_units(u);
        assert(event_at(u as nat).launches[0].digest[0] == u as u8);
        assert(p.text[0] == 1u8);
    }
}

} // verus!
