//! **The premises of `theorem_launched` can be met together**: one launch of a small program that
//! gives its pool back in place meets all of them. And a program whose two pointers are exchanged
//! is not the same program.
#[cfg(verus_keep_ghost)]
use crate::launch::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::receives;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::ir::{Element, Module, Ty, Val};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::meaning::{
    border::*, num::*, ops::*, unit::*, values, HloMeaning, RunStart,
};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::module::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramResultWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::{head, said_by, text_says};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// `rows` rows of one byte.
spec fn bytes_in_rows(rows: u64) -> Ty {
    Ty { element: Element::U8, shape: seq![rows, 1u64] }
}

/// The program as the emitter means it, on one chip: it takes a pool of two rows and one row more,
/// and gives the pool back in place.
spec fn small_text() -> Program {
    let pool = Array { ty: bytes_in_rows(2), place: ChipPlace::On(0) };
    let row = Array { ty: bytes_in_rows(1), place: ChipPlace::On(0) };
    let out: HloMeaning = |w: RunStart| made(w, bytes_in_rows(2), w.inputs[0]);
    Program {
        chips: 1,
        takes: seq![ProgramTaken { array: pool, slot: 0 }, ProgramTaken { array: row, slot: 1 }],
        outputs: seq![out],
        gives: seq![ProgramGiven { array: pool, into: ResultPlace::InPlace(0) }],
    }
}

/// A port of `rows` such rows under slot `slot`, on the one chip. Format 4 is `U8` in the backend's
/// numbers.
spec fn port_under(slot: int, rows: nat) -> ProgramPort {
    ProgramPort {
        slot,
        kind: ArrayKind { element: 4, width: 1, dims: seq![rows, 1] },
        len: rows,
        chips: iset![0int],
    }
}

/// The same program as the backend knows it, with the pool under slot `pool` and the row under slot
/// `row`.
spec fn small_data(pool: int, row: int) -> ProgramData {
    ProgramData {
        text: Seq::empty(),
        file: Seq::empty(),
        chips: 1,
        takes: seq![port_under(pool, 2), port_under(row, 1)],
        gives: seq![port_under(pool, 2)],
        in_place: seq![Some(0int)],
    }
}

/// The launch of the unit: a pointer to buffer 0, the pool, and one to buffer 1, the row.
#[verifier::opaque]
spec fn small_call() -> Launch {
    let none = Affine {
        linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    };
    Launch {
        kernel: KernelId(0),
        rank: RankId(0),
        device: DeviceId(0),
        digest: Seq::empty(),
        grid: Seq::empty(),
        block: Seq::empty(),
        peer: None,
        slots: seq![
            ArgSlot::Ptr { buffer: BufferId(0), offset: none },
            ArgSlot::Ptr { buffer: BufferId(1), offset: none },
        ],
        comm: None,
    }
}

/// A unit of that launch alone.
spec fn small_contract() -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![small_call()],
                preds: Seq::empty(),
                reads: Seq::empty(),
                writes: Seq::empty(),
                int_pre: seq![at_most_one()],
                int_post: Seq::empty(),
            },
        ],
        items: Affine {
            linear: Linear { constant: 1, terms: Seq::empty(), stride_terms: Seq::empty() },
            words: Seq::empty(),
        },
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// The fact that the launch's own number is 1 or less: 1 less the number is not negative.
spec fn at_most_one() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: Affine {
            linear: Linear {
                constant: 1,
                terms: seq![(-1int, Var::Param(ParamId(0)))],
                stride_terms: Seq::empty(),
            },
            words: Seq::empty(),
        },
    }
}

/// The contract's fact holds of the launch.
proof fn lemma_facts()
    ensures
        ints_hold(small_contract().events[0].int_pre, small_place().m, placed_so()),
{
    let (args, none) = (placed_so(), Seq::<Linear>::empty());
    assert forall|pt: Point| #[trigger] in_box(args, pt, 0, none) implies pt == Seq::<
        int,
    >::empty() by {
        assert(pt =~= Seq::<int>::empty());
    }
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// One row is live, and buffer `b` begins at byte `16 b`.
spec fn placed_so() -> Args {
    Args {
        ints: IMap::empty().insert(ParamId(0), 1),
        base: IMap::new(
            |b: BufferId| true,
            |b: BufferId| Addr { device: DeviceId(0), offset: 16 * b.0 as int },
        ),
    }
}

/// `n` bytes `x` from the start of buffer `b`.
spec fn lies_at(b: nat, n: nat, x: u8) -> Laid {
    Laid {
        at: MemRange { device: DeviceId(0), base: 16 * b, len: n },
        bytes: Seq::new(n, |k: int| x),
    }
}

/// What had been laid on the device before: the pool and the row, of bytes 5.
spec fn small_laid() -> Seq<Laid> {
    seq![lies_at(0, 2, 5), lies_at(1, 1, 5)]
}

/// Where the launch was made: over the memory of what had been laid, and with the words that the
/// contract says.
spec fn small_place() -> LaunchAt {
    let m = mem_of(small_laid());
    LaunchAt {
        dev: DeviceId(0),
        m,
        sent: Sent {
            code: small_call().digest,
            words: received(small_call(), placed_so(), m),
            grid: Seq::empty(),
            block: Seq::empty(),
            comm: None,
        },
    }
}

/// What it took, and gave: the pool with other bytes.
spec fn small_note() -> LaunchNote {
    LaunchNote {
        program: 0,
        call: 0,
        takes: seq![lies_at(0, 2, 5), lies_at(1, 1, 5)],
        gives: seq![lies_at(0, 2, 7)],
    }
}

/// The same, as the chip has it.
spec fn small_run() -> RanLists {
    let on_chip = |rows: nat, x: u8|
        ChipBytes { chip: 0, kind: port_under(0, rows).kind, bytes: Seq::new(rows, |k: int| x) };
    RanLists {
        takes: seq![ChipLists { arrays: seq![on_chip(2, 5), on_chip(1, 5)] }],
        gives: seq![ChipLists { arrays: seq![on_chip(2, 7)] }],
    }
}

/// The elements of such rows. Each product is stated, so that no solver has to find it.
proof fn lemma_rows(rows: u64)
    ensures
        volume(bytes_in_rows(rows).shape) == rows,
{
    let (s, one, none) = (bytes_in_rows(rows).shape, seq![rows], Seq::<u64>::empty());
    reveal_with_fuel(volume, 1);
    lemma_mul_basics(rows as int);
    assert(volume(none) == 1);
    assert(one.drop_last() =~= none && one.last() == rows);
    assert(volume(one) == volume(one.drop_last()) * one.last());
    assert(volume(one) == 1 * (rows as int));
    assert(s.drop_last() =~= one && s.last() == 1);
    assert(volume(s) == volume(s.drop_last()) * s.last());
    assert(volume(s) == (rows as int) * 1);
}

/// Both words are the same program.
proof fn lemma_same_program()
    ensures
        one_program(small_data(0, 1), small_text()),
{
    let (d, p) = (small_data(0, 1), small_text());
    assert(one_memory(d, p)) by {
        reveal(one_memory);
        lemma_rows(1);
        lemma_rows(2);
    }
    assert(same_arrays(d, p)) by {
        reveal(same_arrays);
        lemma_same_array(0, 2);
        lemma_same_array(1, 1);
    }
}

/// A port of such rows is their array.
proof fn lemma_same_array(slot: int, rows: u64)
    ensures
        is_array(
            port_under(slot, rows as nat),
            Array { ty: bytes_in_rows(rows), place: ChipPlace::On(0) },
            1,
        ),
{
    reveal(is_array);
    assert(kind_in(bytes_in_rows(rows)).dims =~= seq![rows as nat, 1nat]);
}

/// What the launch received.
proof fn lemma_words()
    ensures
        small_place().sent.words.len() == 2,
        small_place().sent.words[0] == SlotWord::Ptr(Some(Addr { device: DeviceId(0), offset: 0 })),
        small_place().sent.words[1] == SlotWord::Ptr(
            Some(Addr { device: DeviceId(0), offset: 16 }),
        ),
{
    reveal(small_call);
    reveal(received);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The chip had what the launch points to.
proof fn lemma_dealt()
    ensures
        dealt(small_data(0, 1).takes, 1, small_note().takes, small_run().takes),
        dealt(small_data(0, 1).gives, 1, small_note().gives, small_run().gives),
{
    reveal(dealt);
    let d = small_data(0, 1);
    reveal_with_fuel(place_on, 3);
    assert(place_on(d.takes, 0, 0) == 0 && place_on(d.takes, 0, 1) == 1 && place_on(d.takes, 0, 2)
        == 2);
    assert(place_on(d.gives, 0, 0) == 0 && place_on(d.gives, 0, 1) == 1);
}

/// The values lie where the launch points, over the memory, and the result over its own argument
/// alone.
proof fn lemma_lies(d: ProgramData)
    requires
        d.takes == small_data(0, 1).takes && d.gives == small_data(0, 1).gives,
        d.in_place == small_data(0, 1).in_place && d.chips == 1,
    ensures
        lies_right(d, small_place(), small_note(), small_run()),
{
    let (on, l) = (small_place(), small_note());
    lemma_words();
    lemma_dealt();
    assert(at_pointer(on.sent, on.dev, d.takes[0], l.takes[0]));
    assert(at_pointer(on.sent, on.dev, d.takes[1], l.takes[1]));
    assert(at_pointer(on.sent, on.dev, d.gives[0], l.gives[0]));
    assert(mem_has(on.m, l.takes[0]) && mem_has(on.m, l.takes[1])) by {
        reveal(mem_has);
        let laid = small_laid();
        assert forall|i: int, x: Addr| 0 <= i < 2 && #[trigger] covers(laid[i], x) implies newest(
            laid,
            x,
        ) == Some(i) by {
            assert(i == 0 ==> !covers(laid[1], x));
            lemma_newest_is(laid, x, i);
        }
    }
    assert(apart(l.gives[0], l.takes[1]));
    reveal(lies_right);
}

/// **All premises of [`crate::launch::theorem_launched`] hold of one launch**, so it is no theorem
/// about nothing.
proof fn the_premises_meet()
    ensures
        one_program(small_data(0, 1), small_text()),
        one_launch(small_contract()),
        receives(small_contract().events[0], placed_so(), small_place()),
        lies_right(small_data(0, 1), small_place(), small_note(), small_run()),
        ints_hold(small_contract().events[0].int_pre, small_place().m, placed_so()),
        launched(small_text(), small_contract(), placed_so(), small_place().m),
{
    lemma_same_program();
    lemma_lies(small_data(0, 1));
    lemma_facts();
    theorem_launched(
        small_data(0, 1),
        small_text(),
        small_contract(),
        MadeLaunch {
            args: placed_so(),
            on: small_place(),
            note: small_note(),
            ran: small_run(),
            laid: small_laid(),
        },
    );
}

/// **The premise about the facts is met from the other end too**: of this launch, made over what
/// had been laid, `program_ok` asks something, since its event's fact holds where the run begins;
/// and so it is a launch of the statement's.
proof fn the_facts_come_from_what_is_asked()
    ensures
        ({
            let run = run_of_launch(small_data(0, 1), small_laid(), small_note());
            &&& ints_hold(small_contract().events[0].int_pre, mem_of(run.before), placed_so())
            &&& launched(small_text(), small_contract(), placed_so(), small_place().m)
        }),
{
    let d = small_data(0, 1);
    let made = MadeLaunch {
        args: placed_so(),
        on: small_place(),
        note: small_note(),
        ran: small_run(),
        laid: small_laid(),
    };
    lemma_same_program();
    lemma_lies(d);
    lemma_facts();
    lemma_launch_hands_over(d, small_laid(), made.on, made.note, made.ran);
    theorem_asked_where_launched(d, small_text(), small_contract(), made);
}

/// **Two pointers exchanged are another program**: the backend would lay the row where the text has
/// the pool.
proof fn exchanged_pointers_are_refused()
    ensures
        !one_program(small_data(1, 0), small_text()),
{
    reveal(one_memory);
    assert(small_data(1, 0).takes[0].slot != small_text().takes[0].slot);
}

// ---------------------------------------------------------------- A finished module of that
// program
/// The plan's data of `rows` such rows on the one chip.
spec fn are_rows(a: ProgramArrayWire, rows: u64) -> bool {
    a.element is U8 && a.shape@ == seq![rows, 1u64] && a.place == ProgramPlaceWire::OnChip(0)
}

/// The plan's data of the program: the pool under slot 0, given for good and back, and the row
/// under slot 1.
spec fn small_wire(wire: ProgramWire) -> bool {
    let (takes, gives) = (wire.takes@, wire.gives@);
    &&& wire.mesh == 1 && takes.len() == 2 && gives.len() == 1
    &&& are_rows(takes[0].array, 2) && takes[0].slot == 0 && takes[0].donated
    &&& are_rows(takes[1].array, 1) && takes[1].slot == 1 && !takes[1].donated
    &&& are_rows(gives[0].array, 2) && gives[0].into == ProgramResultWire::InPlace(0)
}

/// The module that hands the pool on, of these data.
spec fn small_module(module: Module, wire: ProgramWire) -> bool {
    &&& module.chips == 1 && module.takes@ == wire.takes@ && module.gives@ == wire.gives@
    &&& specs(module.inputs@) == seq![bytes_in_rows(2), bytes_in_rows(1)]
    &&& module.steps@.len() == 0 && module.outputs@ == seq![Val(0)]
    &&& module.in_place@ == seq![Some(0usize)]
}

/// The one chip has both arguments and the result.
proof fn lemma_whose(wire: ProgramWire)
    requires
        small_wire(wire),
    ensures
        those_on(arrays_taken(wire.takes@), 0) == seq![0int, 1int],
        those_on(arrays_given(wire.gives@), 0) == seq![0int],
        arrays_taken(wire.takes@)[0].ty == bytes_in_rows(2),
        arrays_taken(wire.takes@)[1].ty == bytes_in_rows(1),
        arrays_given(wire.gives@)[0].ty == bytes_in_rows(2),
{
    let (all, left) = (arrays_taken(wire.takes@), arrays_given(wire.gives@));
    reveal_with_fuel(those_on, 3);
    assert(all.drop_last().drop_last() =~= Seq::<Array>::empty());
    assert(all.drop_last().last() == all[0]);
    assert(left.drop_last() =~= Seq::<Array>::empty());
    assert(those_on(all, 0) =~= seq![0int, 1int]);
    assert(those_on(left, 0) =~= seq![0int]);
}

/// The pool is given back, and nothing else was given for good.
proof fn lemma_back(wire: ProgramWire)
    requires
        small_wire(wire),
    ensures
        gives_back(wire.takes@, wire.gives@),
{
    let (takes, gives) = (wire.takes@, wire.gives@);
    assert(array_of(takes[0].array) == array_of(gives[0].array));
    assert(goes_back(takes, gives, 0));
    assert(comes_back(gives, 0)) by {
        reveal(comes_back);
        assert(result_place(gives[0].into) == ResultPlace::InPlace(0));
    }
    assert(go_apart(gives)) by {
        reveal(go_apart);
    }
    reveal(gives_back);
}

/// The border of the text is the plan's.
proof fn lemma_border(wire: ProgramWire)
    requires
        small_wire(wire),
    ensures
        border_is(
            1,
            wire.takes@,
            wire.gives@,
            seq![bytes_in_rows(2), bytes_in_rows(1)],
            seq![bytes_in_rows(2)],
            seq![Some(0usize)],
        ),
{
    let (takes, gives) = (wire.takes@, wire.gives@);
    lemma_whose(wire);
    lemma_back(wire);
    assert(all_fit(arrays_taken(takes), 1) && all_fit(arrays_given(gives), 1)) by {
        reveal(all_fit);
    }
    assert(own_types_are(arrays_taken(takes), 0, seq![bytes_in_rows(2), bytes_in_rows(1)])
        && own_types_are(arrays_given(gives), 0, seq![bytes_in_rows(2)])) by {
        reveal(own_types_are);
    }
    reveal(types_on_all);
    assert(all_go_into(takes, gives, 0, seq![Some(0usize)])) by {
        reveal(all_go_into);
    }
    reveal(border_is);
}

/// Such a module is a right one.
proof fn lemma_small_right(module: Module, wire: ProgramWire)
    requires
        small_wire(wire),
        small_module(module, wire),
    ensures
        module.right(),
{
    lemma_border(wire);
    assert forall|w: RunStart| #[trigger] module.right_in(w) by {
        reveal(values);
        let all = module.all_values(w);
        assert(all.len() == 2 && all[0].ty == bytes_in_rows(2));
        assert(module.outputs@.map_values(|v: Val| module.m(v)(w).ty) =~= seq![bytes_in_rows(2)]);
        reveal(Module::right_in);
    }
    reveal(Module::right);
}

/// The backend's words for these data are the program of the first example.
proof fn lemma_small_data(wire: ProgramWire)
    requires
        small_wire(wire),
    ensures
        ported(wire),
        data_of(wire, Seq::empty()).takes == small_data(0, 1).takes,
        data_of(wire, Seq::empty()).gives == small_data(0, 1).gives,
        data_of(wire, Seq::empty()).in_place == small_data(0, 1).in_place,
{
    let d = data_of(wire, Seq::empty());
    reveal(ported);
    lemma_port(0, wire.takes@[0].array, 2);
    lemma_port(1, wire.takes@[1].array, 1);
    lemma_port(0, wire.gives@[0].array, 2);
    assert(d.takes =~= small_data(0, 1).takes);
    assert(d.gives =~= small_data(0, 1).gives);
    assert(d.in_place =~= small_data(0, 1).in_place);
}

/// The port of such rows.
proof fn lemma_port(slot: int, a: ProgramArrayWire, rows: u64)
    requires
        are_rows(a, rows),
    ensures
        port_of(slot, a, 1) == port_under(slot, rows as nat),
{
    let p = port_of(slot, a, 1);
    lemma_as_long(slot, a, 1);
    lemma_rows(rows);
    assert(array_of(a).ty == bytes_in_rows(rows));
    assert(p.kind.dims =~= seq![rows as nat, 1nat]);
    assert(p.chips =~= iset![0int]);
}

/// **All premises of [`crate::program::theorem_module_launched`] hold together** for a finished
/// module and the plan's data that it took and gave, `ported` among them, and for the text that is
/// the head of these data alone: whatever module and data are as `small_module` and `small_wire`
/// say.
proof fn the_premises_of_a_module_meet(wire: ProgramWire, module: Module)
    requires
        small_wire(wire),
        small_module(module, wire),
    ensures
        module.right() && ported(wire),
        text_says(head(said_by(wire), Seq::empty()), wire),
        module.says(head(said_by(wire), Seq::empty())),
        one_program(data_of(wire, Seq::empty()), module.program()),
        launched(module.program(), small_contract(), placed_so(), small_place().m),
{
    let d = data_of(wire, Seq::empty());
    lemma_small_right(module, wire);
    lemma_small_data(wire);
    lemma_lies(d);
    let text = head(said_by(wire), Seq::empty());
    assert(text_says(text, wire)) by {
        reveal(text_says);
    }
    assert(module.has_data(wire));
    reveal(Module::says);
    lemma_one_program(wire, wire, Seq::empty(), module);
    lemma_facts();
    theorem_module_launched(
        text,
        wire,
        Seq::empty(),
        module,
        small_contract(),
        MadeLaunch {
            args: placed_so(),
            on: small_place(),
            note: small_note(),
            ran: small_run(),
            laid: small_laid(),
        },
    );
}

} // verus!
