//! **All that is believed of a device and of its session's logs is true together of one run**
//! (`the_believed_together`): the run of `history` with the host's read of the first result
//! (`with_read`). Its program copies a port in whole numbers, its device's log knows an end, and
//! its host reads a slot, so none of the five formulas holds here for want of a case.
//!
//! Each would be false of another program, driver or log. What this shows it by:
//!
//! | Formula | Refused |
//! | --- | --- |
//! | `programs_declared` | a program that writes one byte more (`declared::a_wrong_program_is_not`) |
//! | `copies_declared` | a run that stored another number than the one it was to copy (`another_number_is_no_copy`): what is believed of a program is `output_exact` of each run of it |
//! | `all_kinds_true` | data that name other kinds than the file takes (`declared::kinds_are_told_apart`) |
//! | `known_ends_told` | a driver that told of no end (`told::known_ends_are_told`) |
//! | `reads_give_what_was_put` | a read of other bytes, and one made too early (`slots::a_read_gives_what_was_put`) |
//!
//! It is a run that is written down. No session is shown to have it. Its plan (`copying_plan`) is
//! the example's own, whose program's contract says besides that the result is a copy. That the
//! plan with the copy is sealed is not shown; that of the same launches without it is
//! (`lemma_sealed`), and nothing that is believed asks whether a plan is.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::copied::*;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use crate::example::program::*;
#[cfg(verus_keep_ghost)]
use crate::example::rules::lemma_names;
#[cfg(verus_keep_ghost)]
use crate::example::slots::*;
#[cfg(verus_keep_ghost)]
use crate::example::story::*;
#[cfg(verus_keep_ghost)]
use crate::example::told::known_ends_are_told;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::kinds::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::known::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::contract_reads;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The first four bytes of buffer `b` as one element: one item, one member.
pub(crate) open spec fn one_word(b: nat) -> View {
    View {
        rank: 3,
        bounds: seq![linear(1), linear(1), linear(1)],
        cells: piece_cells(b, 0, 4),
        write_units: piece_cells(b, 0, 4),
        ..at_origin(Seq::empty(), Seq::empty())
    }
}

/// The program's contract, which says of the result that it is a copy: of the first four bytes of
/// the table, as one element.
pub(crate) open spec fn copying() -> KernelContract {
    KernelContract {
        items: constant(1),
        inputs: seq![coral_spec::execution::kernel_contract::port(one_word(2), constant(1))],
        outputs: seq![
            Output {
                view: one_word(1),
                source: Operand::Input(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
        ..contract(event_at(1))
    }
}

/// The example's plan, with that contract at the program's unit.
pub(crate) open spec fn copying_plan() -> Deployment {
    let d = sealed_plan();
    Deployment { contracts: d.contracts.insert(ContractId(1), copying()), ..d }
}

/// It launches what the example's plan launches.
proof fn lemma_same_launches(u: int)
    requires
        0 <= u < 3,
    ensures
        contract_of(copying_plan(), 0, u) == (if u == 1 {
            copying()
        } else {
            contract(event_at(u as nat))
        }),
        contract_of(copying_plan(), 0, u).events == contract_of(sealed_plan(), 0, u).events,
        contract_of(copying_plan(), 0, u).events == seq![event_at(u as nat)],
{
    lemma_units(u);
    assert(copying_plan().plans[0].units[u].contract == ContractId(u as nat));
}

/// The one element of `one_word(b)` is decoded from the four bytes at the start of the buffer.
pub(crate) proof fn lemma_one_word(cx: CodecEnv, m: Mem, a: Args, b: nat, pt: Point, word: Seq<u8>)
    requires
        a.base.contains_key(BufferId(b)),
        word.len() == 4,
        forall|k: int|
            0 <= k < 4 ==> m.bytes.contains_key(#[trigger] addr_plus(a.base[BufferId(b)], k))
                && m.bytes[addr_plus(a.base[BufferId(b)], k)] == word[k],
    ensures
        view_scalar(cx, m, a, one_word(b), pt) == Some((cx.decode)(CodecId(0), 0, seq![word])),
{
    let v = one_word(b);
    let at = a.base[BufferId(b)];
    lemma_constant(m, a, pt, 0);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(a, pt, v.lane) == Some(0int));
    assert(addr_plus(at, 0) == at);
    assert(cell_addr(m, a, pt, v.cells[0]) == Some(at));
    assert(read_bytes(m, at, 4)->0 =~= word);
    assert(cell_value(m, a, pt, v.cells[0]) == Some(word));
    assert(Seq::new(v.cells.len(), |k: int| cell_value(m, a, pt, v.cells[k]).unwrap()) =~= seq![
        word,
    ]);
}

/// Where the arrays of a launch lie that is received at `args`: the table and the new result.
proof fn lemma_bases(args: Args, on: LaunchAt, table: Laid, new: Laid)
    requires
        receives(event_at(1), args, on),
        on.sent.words[1] == SlotWord::Ptr(Some(table.at.addr())),
        on.sent.words[2] == SlotWord::Ptr(Some(new.at.addr())),
    ensures
        args.base.contains_key(BufferId(2)) && args.base[BufferId(2)] == table.at.addr(),
        args.base.contains_key(BufferId(1)) && args.base[BufferId(1)] == new.at.addr(),
{
    let l = event_at(1).launches[0];
    lemma_constant(on.m, args, Seq::empty(), 0);
    assert(l.slots[1] == pointer(2) && l.slots[2] == pointer(1));
    reveal(received);
    assert(args.base.contains_key(BufferId(2)) && args.base.contains_key(BufferId(1)));
    assert(addr_plus(args.base[BufferId(2)], 0) == args.base[BufferId(2)]);
    assert(addr_plus(args.base[BufferId(1)], 0) == args.base[BufferId(1)]);
}

/// A launch of the program, received at the event's arguments: where its table and its new result
/// lie.
spec fn launched_there(ev: UnitEvent, laid: Seq<Laid>, l: LaunchNote) -> bool {
    &&& l.takes.len() == 2 && l.gives.len() == 2
    &&& l.takes[1].at.len == 8 && l.gives[1].at.len == 4
    &&& ev.args.base.contains_key(BufferId(2)) && ev.args.base[BufferId(2)] == l.takes[1].at.addr()
    &&& ev.args.base.contains_key(BufferId(1)) && ev.args.base[BufferId(1)] == l.gives[1].at.addr()
    &&& ran_as(copying(), ev, run_of_launch(step_program(), laid, l))
}

/// Before a run as the program's event the table's bytes are those of its array, which was laid
/// last.
proof fn lemma_table_before(ev: UnitEvent, laid: Seq<Laid>, l: LaunchNote, k: int)
    requires
        launched_there(ev, laid, l),
        0 <= k < 4,
    ensures
        entry(ev).bytes.contains_key(addr_plus(l.takes[1].at.addr(), k)),
        entry(ev).bytes[addr_plus(l.takes[1].at.addr(), k)] == l.takes[1].bytes[k],
{
    let (e, a, run) = (event_at(1), ev.args, run_of_launch(step_program(), laid, l));
    let table = l.takes[1];
    let (m0, m1) = (mem_of(run.before), mem_of(run.after()));
    let x = addr_plus(table.at.addr(), k);
    let n = laid.len() as int;
    assert(run.before[n + 1] == table && run.before.len() == n + 2);
    lemma_newest_is(run.before, x, n + 1);
    assert(m0.bytes.contains_key(x) && m0.bytes[x] == table.bytes[k]);
    assert(contract_reads(e, a, m0, m1).contains(x)) by {
        lemma_piece_reads(m0, a, 2, 0, 8);
        assert(addr_plus(table.at.addr(), 0) == table.at.addr());
        assert(e.reads[0] == read(2, 0, 8));
        assert(view_footprint(m0, a, e.reads[0]).contains(x));
        assert(views_footprint(m0, a, e.reads).contains(x));
    }
    assert(copying().events[0] == e);
    reveal(ran_as);
}

/// Behind it the result's bytes are those of the new array, which was laid last.
proof fn lemma_result_behind(ev: UnitEvent, laid: Seq<Laid>, l: LaunchNote, k: int)
    requires
        launched_there(ev, laid, l),
        0 <= k < 4,
    ensures
        exit(ev).bytes.contains_key(addr_plus(l.gives[1].at.addr(), k)),
        exit(ev).bytes[addr_plus(l.gives[1].at.addr(), k)] == l.gives[1].bytes[k],
{
    let (e, a, run) = (event_at(1), ev.args, run_of_launch(step_program(), laid, l));
    let new = l.gives[1];
    let (m0, m1, after) = (mem_of(run.before), mem_of(run.after()), run.after());
    let y = addr_plus(new.at.addr(), k);
    let n = laid.len() as int;
    assert(run.given()[1] == new && run.given().len() == 2);
    assert(after[n + 3] == new && after.len() == n + 4);
    lemma_newest_is(after, y, n + 3);
    assert(m1.bytes.contains_key(y) && m1.bytes[y] == new.bytes[k]);
    assert(stored_by(e, a, run).contains(y)) by {
        lemma_newest_is(run.given(), y, 1);
        assert(ranges(run.given()).contains(y));
        lemma_piece_writes(m0, a, 1, 0, 4);
        assert(addr_plus(new.at.addr(), 0) == new.at.addr());
        assert(e.writes[1] == written(1, 0, 4));
        assert(view_write_bytes(m0, a, e.writes[1]).contains(y));
        assert(views_write_bytes(m0, a, e.writes).contains(y));
    }
    assert(copying().events[0] == e);
    reveal(ran_as);
}

/// **What the program hands on it hands on exactly**, wherever its arrays lie and whatever they
/// hold: the four bytes of the result are those of the table, so they are one number.
proof fn lemma_handed_on(cx: CodecEnv)
    ensures
        copies_right(step_program(), copying(), cx, file_does()),
{
    let (p, k) = (step_program(), copying());
    assert(k.events[0] == event_at(1));
    reveal(copies_right);
    assert forall|
        ran: RanLists,
        laid: Seq<Laid>,
        on: LaunchAt,
        l: LaunchNote,
        ev: UnitEvent,
        i: int,
        o: int,
    |
        file_does()(p.file, ran) && on.m == mem_of(laid) && #[trigger] receives(
            k.events[0],
            ev.args,
            on,
        ) && #[trigger] lies_right(p, on, l, ran) && #[trigger] ran_as(
            k,
            ev,
            run_of_launch(p, laid, l),
        ) && 0 <= i < item_count(entry(ev), ev.args, k) && 0 <= o < k.outputs.len()
            && is_whole_copy(p, k, ev, o) implies #[trigger] output_exact(cx, k, ev, i, o) by {
        lemma_ports(ran, on, l);
        lemma_bases(ev.args, on, l.takes[1], l.gives[1]);
        let word = l.gives[1].bytes;
        assert(word.len() == 4 && forall|n: int| 0 <= n < 4 ==> word[n] == l.takes[1].bytes[n]);
        assert forall|n: int| 0 <= n < 4 implies entry(ev).bytes.contains_key(
            #[trigger] addr_plus(ev.args.base[BufferId(2)], n),
        ) && entry(ev).bytes[addr_plus(ev.args.base[BufferId(2)], n)] == word[n] by {
            lemma_table_before(ev, laid, l, n);
        }
        assert forall|n: int| 0 <= n < 4 implies exit(ev).bytes.contains_key(
            #[trigger] addr_plus(ev.args.base[BufferId(1)], n),
        ) && exit(ev).bytes[addr_plus(ev.args.base[BufferId(1)], n)] == word[n] by {
            lemma_result_behind(ev, laid, l, n);
        }
        lemma_same_number(cx, ev, i, word);
    }
}

/// The table and the result hold the bytes `word`, so the output has the port's number.
proof fn lemma_same_number(cx: CodecEnv, ev: UnitEvent, i: int, word: Seq<u8>)
    requires
        word.len() == 4,
        ev.args.base.contains_key(BufferId(2)) && ev.args.base.contains_key(BufferId(1)),
        forall|n: int|
            0 <= n < 4 ==> entry(ev).bytes.contains_key(
                #[trigger] addr_plus(ev.args.base[BufferId(2)], n),
            ) && entry(ev).bytes[addr_plus(ev.args.base[BufferId(2)], n)] == word[n],
        forall|n: int|
            0 <= n < 4 ==> exit(ev).bytes.contains_key(
                #[trigger] addr_plus(ev.args.base[BufferId(1)], n),
            ) && exit(ev).bytes[addr_plus(ev.args.base[BufferId(1)], n)] == word[n],
    ensures
        output_exact(cx, copying(), ev, i, 0),
{
    let (k, a) = (copying(), ev.args);
    let (from, to) = (k.inputs[0], k.outputs[0].view);
    assert(copy_source(k, 0) == 0 && from == table_port() && to == one_word(1));
    assert(holds_word(entry(ev), a, 2, word));
    let number = (cx.decode)(CodecId(0), 0, seq![word]);
    reveal(output_exact);
    assert forall|pt: Point|
        #![trigger point_ok(exit(ev), a, to, pt)]
        point_ok(exit(ev), a, to, pt) && pt.len() >= 3 && pt[0] == i && 0 <= pt[1] < member_count(
            entry(ev),
            a,
            from,
            i,
        ) && member_tensor(cx, entry(ev), a, from, i, pt[1]) is Some implies {
        let t = member_tensor(cx, entry(ev), a, from, i, pt[1]).unwrap();
        &&& 0 <= pt[2] < t.len()
        &&& view_scalar(cx, exit(ev), a, to, pt) == Some(Scalar::Finite(t[pt[2]]))
    } by {
        lemma_the_point(exit(ev), a, 1, pt);
        lemma_one_word(cx, exit(ev), a, 1, pt, word);
        lemma_port_element(cx, entry(ev), a, word);
        lemma_one_point(entry(ev), a, 2);
        assert(elem_at(cx, entry(ev), a, from, 0, 0, 0) == Some(number));
    }
}

/// Each point of a view of one word is its one point.
pub(crate) proof fn lemma_the_point(m: Mem, a: Args, b: nat, pt: Point)
    requires
        point_ok(m, a, one_word(b), pt),
    ensures
        pt == seq![0int, 0, 0],
{
    let v = one_word(b);
    lemma_constant(m, a, pt, 1);
    assert(v.bounds[0] == linear(1) && v.bounds[1] == linear(1) && v.bounds[2] == linear(1));
    assert(eval_linear(a, pt, v.bounds[0]) == Some(1int));
    assert(eval_linear(a, pt, v.bounds[1]) == Some(1int));
    assert(eval_linear(a, pt, v.bounds[2]) == Some(1int));
    assert(pt =~= seq![0int, 0, 0]);
}

/// The program's data name the two arrays that its file takes on the one chip.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn file_takes_two() -> spec_fn(Seq<u8>) -> Seq<ArrayKind> {
    |file: Seq<u8>| seq![step_program().takes[0].kind, step_program().takes[1].kind]
}

/// They do.
proof fn lemma_kinds_named()
    ensures
        kinds_true(step_program(), file_takes_two()),
{
    let p = step_program();
    reveal(kinds_true);
    reveal_with_fuel(kinds_on, 3);
    assert(p.takes[0].chips.contains(0) && p.takes[1].chips.contains(0));
    assert(kinds_on(p.takes, 0, 2) =~= file_takes_two()(p.file));
}

/// Memory in which the table's first four bytes are 31, and the result's `result`.
pub(crate) open spec fn with_result(result: u8) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| x.device == chip() && (512 <= x.offset < 516 || 768 <= x.offset < 776),
            |x: Addr|
                if x.offset < 768 {
                    result
                } else {
                    31u8
                },
        ),
    }
}

/// A run of the program's event that left `result` in each byte of the result.
pub(crate) open spec fn left(result: u8) -> UnitEvent {
    UnitEvent {
        args: Args {
            ints: IMap::empty(),
            base: IMap::empty().insert(BufferId(1), byte(512)).insert(BufferId(2), byte(768)),
        },
        events: seq![
            EventExecution {
                m0: with_result(0),
                m1: with_result(result),
                loads: ISet::empty(),
                stores: ISet::empty(),
            },
        ],
        body_values: IMap::empty(),
    }
}

/// A format that reads the first byte as a number.
pub(crate) open spec fn first_byte() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>|
            Scalar::Finite(cells[0][0] as int as real),
        float: ISet::empty(),
    }
}

/// The bytes of `word` at the start of buffer `b`.
// verus-lint: allow(bytes): the four bytes of one element of an array
spec fn holds_word(m: Mem, a: Args, b: nat, word: Seq<u8>) -> bool {
    a.base.contains_key(BufferId(b)) && forall|k: int|
        0 <= k < 4 ==> m.bytes.contains_key(#[trigger] addr_plus(a.base[BufferId(b)], k))
            && m.bytes[addr_plus(a.base[BufferId(b)], k)] == word[k]
}

/// The port that the program copies.
spec fn table_port() -> Port {
    coral_spec::execution::kernel_contract::port(one_word(2), constant(1))
}

/// A view of one word has its one point, and no other.
pub(crate) proof fn lemma_one_point(m: Mem, a: Args, b: nat)
    ensures
        point_ok(m, a, one_word(b), seq![0int, 0, 0]),
        member_len(a, one_word(b), 0, 0) == 1,
{
    let v = one_word(b);
    let pt = seq![0int, 0, 0];
    lemma_constant(m, a, pt, 1);
    lemma_constant(m, a, seq![0int, 0], 1);
    assert(v.bounds[0] == linear(1) && v.bounds[1] == linear(1) && v.bounds[2] == linear(1));
    assert(in_box(a, pt, v.rank, v.bounds));
}

/// Element 0 of the port is the number of the table's bytes.
proof fn lemma_port_element(cx: CodecEnv, m: Mem, a: Args, word: Seq<u8>)
    requires
        word.len() == 4,
        holds_word(m, a, 2, word),
    ensures
        elem_at(cx, m, a, table_port(), 0, 0, 0) == Some((cx.decode)(CodecId(0), 0, seq![word])),
{
    let v = one_word(2);
    lemma_one_point(m, a, 2);
    assert(at_ije(m, a, v, 0, 0, 0, seq![0int, 0, 0]));
    lemma_elem_point(m, a, v, 0, 0, 0);
    let there = elem_point(m, a, v, 0, 0, 0)->0;
    lemma_one_word(cx, m, a, 2, there, word);
}

/// So the port's one member is that number alone.
proof fn lemma_port_member(cx: CodecEnv, m: Mem, a: Args, word: Seq<u8>, r: real)
    requires
        word.len() == 4,
        holds_word(m, a, 2, word),
        (cx.decode)(CodecId(0), 0, seq![word]) == Scalar::Finite(r),
    ensures
        member_count(m, a, table_port(), 0) == 1,
        member_tensor(cx, m, a, table_port(), 0, 0) == Some(seq![r]),
{
    let p = table_port();
    lemma_port_element(cx, m, a, word);
    lemma_one_point(m, a, 2);
    lemma_constant(m, a, seq![0int], 1);
    lemma_no_pin();
    assert(p.view == one_word(2));
    assert(Seq::new(1, |e: int| finite_val(elem_at(cx, m, a, p, 0, 0, e))) =~= seq![r]);
}

/// An exact copy of a table that is the number `r` leaves a result that is `r`.
proof fn lemma_exact_is_same(cx: CodecEnv, ev: UnitEvent, table: Seq<u8>, result: Seq<u8>, r: real)
    requires
        table.len() == 4 && result.len() == 4,
        holds_word(entry(ev), ev.args, 2, table) && holds_word(exit(ev), ev.args, 1, result),
        (cx.decode)(CodecId(0), 0, seq![table]) == Scalar::Finite(r),
        output_exact(cx, copying(), ev, 0, 0),
    ensures
        (cx.decode)(CodecId(0), 0, seq![result]) == Scalar::Finite(r),
{
    hide(member_tensor);
    hide(member_count);
    hide(view_scalar);
    let (k, a, pt) = (copying(), ev.args, seq![0int, 0, 0]);
    let to = k.outputs[0].view;
    assert(k.inputs[0] == table_port() && to == one_word(1) && copy_source(k, 0) == 0);
    lemma_port_member(cx, entry(ev), a, table, r);
    lemma_one_point(exit(ev), a, 1);
    lemma_one_word(cx, exit(ev), a, 1, pt, result);
    reveal(output_exact);
    assert(point_ok(exit(ev), a, to, pt));
    assert(seq![r][0] == r);
}

/// The two runs of the plant hold what they say.
proof fn lemma_left(result: u8)
    ensures
        holds_word(entry(left(result)), left(result).args, 2, same_bytes(4, 31)),
        holds_word(exit(left(result)), left(result).args, 1, same_bytes(4, result)),
{
}

/// **A run that stored another number than the table's is no exact copy**, and one that stored the
/// table's is: so what `copies_right` promises of each run can be false.
pub(crate) proof fn another_number_is_no_copy()
    ensures
        output_exact(first_byte(), copying(), left(31), 0, 0),
        !output_exact(first_byte(), copying(), left(32), 0, 0),
{
    let cx = first_byte();
    lemma_left(31);
    lemma_same_number(cx, left(31), 0, same_bytes(4, 31));
    if output_exact(cx, copying(), left(32), 0, 0) {
        lemma_left(32);
        assert((cx.decode)(CodecId(0), 0, seq![same_bytes(4, 31)]) == Scalar::Finite(31real));
        assert((cx.decode)(CodecId(0), 0, seq![same_bytes(4, 32)]) == Scalar::Finite(32real));
        lemma_exact_is_same(cx, left(32), same_bytes(4, 31), same_bytes(4, 32), 31real);
        assert(false);
    }
}

/// **All five formulas of what is believed are true of one run**: of its programs that they keep to
/// their events, hand whole numbers on exactly and take the arrays that their data name; of its
/// logs that the driver told of every end that they know, and that the host read what was last put
/// into its slot. And there is a case of each: the plan launches the program, whose result is a
/// copy in whole numbers that the event names, and at the first step it was exact; the device's log
/// knows an end; and the host's log has a read.
pub(crate) proof fn the_believed_together(cx: CodecEnv)
    ensures
        ({
            let (d, t, r) = (copying_plan(), device_told(), with_read(6));
            let ran = read_note(array_at(6).bytes);
            &&& programs_declared(d, t.table, file_does())
            &&& copies_declared(d, t.table, cx, file_does())
            &&& all_kinds_true(t.table, file_takes_two())
            &&& known_ends_told(r, t)
            &&& reads_give_what_was_put(r, t, ran)
            // A case of each.
            &&& first_step() == r.invocations[0].units[1]
            &&& launched_by(d, t.table, 0, 1, 0) && is_case_of_a_copy(contract_of(d, 0, 1))
                && output_exact(cx, contract_of(d, 0, 1), first_step(), 0, 0)
            &&& knew_done(r, chip(), 3, at(0), chip())
            &&& logged(r.logs, host(), 0, at(2)) && ran.contains_key((host(), 0int))
        }),
{
    let (d, t, r) = (copying_plan(), device_told(), with_read(6));
    assert(t.table == seq![step_program()]);
    lemma_same_launches(1);
    lemma_declared();
    assert(programs_declared(d, t.table, file_does())) by {
        reveal(programs_declared);
        assert forall|q: nat, u: int, j: int, n: int|
            0 <= q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j
                < contract_of(d, q, u).events.len() && 0 <= n < t.table.len() && (
            #[trigger] contract_of(d, q, u).events[j]).launches.len() == 1 && contract_of(
                d,
                q,
                u,
            ).events[j].launches[0].digest == (#[trigger] t.table[n]).text implies program_right(
            t.table[n],
            contract_of(d, q, u).events[j],
            allowed_by(d, q),
            file_does(),
        ) by {
            lemma_same_launches(u);
            assert(contract_of(sealed_plan(), q, u).events[j] == contract_of(d, q, u).events[j]);
            assert(event_at(u as nat).launches[0].digest[0] == u as u8);
            assert(t.table[n].text[0] == 1u8);
            lemma_right_for_fewer(
                step_program(),
                event_at(1),
                any_args(),
                allowed_by(d, q),
                file_does(),
            );
        }
    }
    assert(launched_by(d, t.table, 0, 1, 0)) by {
        reveal(launched_by);
        assert(contract_of(d, 0, 1).events[0] == event_at(1));
    }
    lemma_handed_on(cx);
    assert(copies_declared(d, t.table, cx, file_does())) by {
        reveal(copies_declared);
        assert forall|q: nat, u: int, n: int| #[trigger]
            launched_by(d, t.table, q, u, n) implies copies_right(
            t.table[n],
            contract_of(d, q, u),
            cx,
            file_does(),
        ) by {
            reveal(launched_by);
            lemma_same_launches(u);
            assert(event_at(u as nat).launches[0].digest[0] == u as u8);
            assert(t.table[n].text[0] == 1u8);
        }
    }
    lemma_kinds_named();
    reveal(all_kinds_true);
    a_read_gives_what_was_put();
    known_ends_are_told();
    lemma_ends_known();
    lemma_first_is_exact(cx);
    assert(logged(r.logs, host(), 0, at(2))) by {
        reveal(entry_has);
    }
}

/// The first step's run is a case of the belief on copies, so its result is the table's number.
proof fn lemma_first_is_exact(cx: CodecEnv)
    ensures
        is_case_of_a_copy(copying()),
        output_exact(cx, copying(), first_step(), 0, 0),
{
    lemma_handed_on(cx);
    lemma_first_step();
    reveal(copies_right);
}

/// The host's read knows of no end, so the log with it knows what it knew without.
proof fn lemma_ends_known()
    ensures
        known_ends_told(with_read(6), device_told()),
        knew_done(with_read(6), chip(), 3, at(0), chip()),
{
    let (r, was, t) = (with_read(6), run(), device_told());
    known_ends_are_told();
    reveal(knew_done);
    reveal(known_ends_told);
    assert(r.logs[chip()] == was.logs[chip()] && r.sid == was.sid);
    lemma_names();
    lemma_turns(0);
    assert(knew(was, chip(), 3, Know::Done(was.sid, 0, at(0), chip())));
    assert(knew(r, chip(), 3, Know::Done(r.sid, 0, at(0), chip())));
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        knew_done(r, x, n, e, t.dev) implies exists|m: int| #[trigger]
        logged(r.logs, t.dev, m, e) && may_tell(
            t.calls,
            t.story,
            coral_backend_compiled_model::noted::ops_before(r.logs[t.dev], m),
        ) by {
        if x == host() {
            assert(r.logs[host()][0] == read_entry(6));
            assert(false);
        }
        assert(knew_done(was, x, n, e, t.dev));
        let m = choose|m: int| #[trigger]
            logged(was.logs, t.dev, m, e) && may_tell(
                t.calls,
                t.story,
                coral_backend_compiled_model::noted::ops_before(was.logs[t.dev], m),
            );
        assert(logged(r.logs, t.dev, m, e));
    }
}

} // verus!
