//! A wrong read. `program_ok` speaks of bytes written and of none that was read, so it takes a
//! program that read page 0 for a live row. What refuses it is the contract's half on values,
//! `copies_exact` of the core: here a program that hands on the first byte of a row's page.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::kept_rules::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// One byte is a number.
pub(crate) open spec fn byte_codec() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>| Scalar::Finite(cells[0][0] as real),
        float: ISet::empty(),
    }
}

/// The view of one item, one member and one element over `view`'s cells.
pub(crate) open spec fn one_element(view: View) -> View {
    View { rank: 3, bounds: seq![linear(1), linear(1), linear(1)], ..view }
}

/// The live row's page is page 1, bytes 2 and 3. It reads the first of them.
pub(crate) open spec fn page_byte() -> View {
    one_element(read(0, 2, 1))
}

/// The one row of the result, a byte. The view names the byte both as what is written and as what
/// an element is.
pub(crate) open spec fn result_byte() -> View {
    one_element(at_origin(piece_cells(1, 0, 1), piece_cells(1, 0, 1)))
}

/// Program 6's contract: the result is the first byte of page 1.
pub(crate) open spec fn hands_page_1_on() -> KernelContract {
    KernelContract {
        items: constant(1),
        inputs: seq![port(page_byte(), constant(1))],
        outputs: seq![out(result_byte(), Operand::Input(0))],
        ..contract(event(6, 2, seq![page_byte()], seq![result_byte()]))
    }
}

/// The run that gave `value` as its result.
pub(crate) open spec fn handed_on(before: Seq<Laid>, value: u8) -> ProgramRun {
    gave(before, fresh(array(256, seq![value])))
}

/// The unit of that run.
pub(crate) open spec fn unit(before: Seq<Laid>, value: u8) -> UnitEvent {
    UnitEvent {
        args: places(),
        events: seq![
            event_of_program(hands_page_1_on().events[0], places(), handed_on(before, value)),
        ],
        body_values: IMap::empty(),
    }
}

/// The one point of the views.
pub(crate) open spec fn first() -> Point {
    seq![0int, 0, 0]
}

/// The views have that point alone, in any memory.
proof fn lemma_one_point(m: Mem, v: View, pt: Point)
    requires
        v.rank == 3,
        v.bounds == seq![linear(1), linear(1), linear(1)],
        v.guards.len() == 0,
    ensures
        point_ok(m, places(), v, pt) <==> pt == first(),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    let a = places();
    assert(forall|k: int| 0 <= k < 3 ==> eval_linear(a, pt, #[trigger] v.bounds[k]) == Some(1int));
    if point_ok(m, a, v, pt) {
        assert(eval_linear(a, pt, v.bounds[0]) is Some);
        assert(eval_linear(a, pt, v.bounds[1]) is Some);
        assert(eval_linear(a, pt, v.bounds[2]) is Some);
        assert(pt =~= first());
    }
}

/// What a view of one byte decodes, at its point.
proof fn lemma_byte_read(m: Mem, v: View, b: nat, from: int)
    requires
        b < 3,
        v.cells == piece_cells(b, from, 1),
        v.lane == linear(0),
        m.bytes.contains_key(byte(places().base[BufferId(b)].offset + from)),
    ensures
        view_scalar(byte_codec(), m, places(), v, first()) == Some(
            Scalar::Finite(m.bytes[byte(places().base[BufferId(b)].offset + from)] as real),
        ),
{
    let (a, at) = (places(), byte(places().base[BufferId(b)].offset + from));
    lemma_constant(m, a, first(), from);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(cell_addr(m, a, first(), v.cells[0]) == Some(at));
    assert(addr_plus(at, 0) == at);
    assert(cell_value(m, a, first(), v.cells[0]) is Some);
}

/// The one element of the port is read at that point.
proof fn lemma_read_at(m: Mem)
    ensures
        elem_point(m, places(), page_byte(), 0, 0, 0) == Some(first()),
        member_len(places(), page_byte(), 0, 0) == 1,
{
    lemma_one_point(m, page_byte(), first());
    reveal(elem_point);
    reveal_with_fuel(first_point, 1);
    assert(seq![0int, 0, 0] == first());
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The row's input is byte 2 of the memory before, whatever the run gave.
proof fn lemma_input(before: Seq<Laid>, value: u8, there: u8)
    requires
        mem_of(before).bytes.contains_key(byte(2)),
        mem_of(before).bytes[byte(2)] == there,
    ensures
        member_tensor(
            byte_codec(),
            entry(unit(before, value)),
            places(),
            hands_page_1_on().inputs[0],
            0,
            0,
        ) == Some(seq![there as real]),
        member_count(entry(unit(before, value)), places(), hands_page_1_on().inputs[0], 0) == 1,
{
    let (m, a, p) = (entry(unit(before, value)), places(), hands_page_1_on().inputs[0]);
    assert(m == mem_of(before));
    assert(p == port(page_byte(), constant(1)));
    lemma_input_there(m, there);
    lemma_no_pin();
    lemma_constant(m, a, seq![0int], 1);
}

/// The port's one member, in a memory that has `there` at byte 2.
proof fn lemma_input_there(m: Mem, there: u8)
    requires
        m.bytes.contains_key(byte(2)),
        m.bytes[byte(2)] == there,
    ensures
        member_tensor(byte_codec(), m, places(), port(page_byte(), constant(1)), 0, 0) == Some(
            seq![there as real],
        ),
{
    let (a, p) = (places(), port(page_byte(), constant(1)));
    lemma_read_at(m);
    lemma_byte_read(m, p.view, 0, 2);
    assert(elem_at(byte_codec(), m, a, p, 0, 0, 0) == Some(Scalar::Finite(there as real)));
    assert(member_tensor(byte_codec(), m, a, p, 0, 0)->0 =~= seq![there as real]);
}

/// What the result decodes to after the run.
proof fn lemma_output(before: Seq<Laid>, value: u8)
    ensures
        view_scalar(byte_codec(), exit(unit(before, value)), places(), result_byte(), first())
            == Some(Scalar::Finite(value as real)),
{
    let p = handed_on(before, value);
    lemma_after(p.before, p.gives[0]);
    lemma_lay(p.before, p.gives[0].array);
    assert(covers(p.gives[0].array, byte(256)));
    lemma_byte_read(exit(unit(before, value)), result_byte(), 1, 0);
}

/// What the event may write is the one byte of the result.
proof fn lemma_result_byte(m: Mem)
    ensures
        views_write_bytes(m, places(), hands_page_1_on().events[0].writes).contains(byte(256)),
{
    let (a, v) = (places(), result_byte());
    lemma_one_write(m, a, v);
    lemma_one_point(m, v, first());
    lemma_constant(m, a, first(), 0);
    assert(cell_bytes(m, a, first(), v.write_units[0]).contains(byte(256)));
    assert(cells_bytes(m, a, first(), v.write_units).contains(byte(256)));
}

/// The bytes half takes every run of this program, whatever it gave.
proof fn lemma_bytes_half_takes(before: Seq<Laid>, value: u8)
    ensures
        handed_over(handed_on(before, value)),
        program_ok(hands_page_1_on().events[0], places(), handed_on(before, value)),
        event_ok(hands_page_1_on().events[0], places(), unit(before, value).events[0]),
{
    let (e, p) = (hands_page_1_on().events[0], handed_on(before, value));
    lemma_new(before, p.gives[0].array);
    lemma_result_byte(mem_of(before));
    lemma_program(e, before, p.gives[0]);
    reveal(result_keeps);
    assert forall|x: Addr| p.gives[0].array.at.addrs().contains(x) implies x == byte(256) by {}
    theorem_program_event(e, places(), p);
}

/// `copies_exact` takes the run that gave the byte that is there, and no other.
proof fn lemma_values_half(before: Seq<Laid>, value: u8, there: u8)
    requires
        mem_of(before).bytes.contains_key(byte(2)),
        mem_of(before).bytes[byte(2)] == there,
    ensures
        copies_exact(byte_codec(), hands_page_1_on(), unit(before, value), 0) <==> value == there,
{
    let (k, ev) = (hands_page_1_on(), unit(before, value));
    lemma_input(before, value, there);
    lemma_output(before, value);
    lemma_one_point(exit(ev), k.outputs[0].view, first());
    assert(first()[1] == 0 && first()[2] == 0);
    assert(copy_source(k, 0) == 0);
    assert forall|pt: Point| #[trigger]
        point_ok(exit(ev), places(), k.outputs[0].view, pt) implies pt == first() by {
        lemma_one_point(exit(ev), k.outputs[0].view, pt);
    }
    if value != there {
        assert(value as real != there as real);
        assert(point_ok(exit(ev), ev.args, k.outputs[0].view, first()));
    }
}

/// **Page 0 read as a live page**: the program gave 10, the first byte of page 0, for 12, that of
/// page 1. `handed_over`, `program_ok` and `event_ok` take it; `copies_exact` refuses it, and takes
/// the right run.
pub(crate) proof fn page_0_read_as_live()
    ensures
        handed_over(handed_on(seq![kept()], 10)),
        program_ok(hands_page_1_on().events[0], places(), handed_on(seq![kept()], 10)),
        event_ok(hands_page_1_on().events[0], places(), unit(seq![kept()], 10).events[0]),
        !copies_exact(byte_codec(), hands_page_1_on(), unit(seq![kept()], 10), 0),
        copies_exact(byte_codec(), hands_page_1_on(), unit(seq![kept()], 12), 0),
{
    lemma_one_array(kept(), byte(2));
    lemma_bytes_half_takes(seq![kept()], 10);
    lemma_values_half(seq![kept()], 10, 12);
    lemma_values_half(seq![kept()], 12, 12);
}

/// **A used-up array read by a later launch**: page 1 was updated to 92 in place, and the program
/// gave the 12 of the array that the update took. The bytes half takes it; `copies_exact` refuses
/// it, and takes the run that gave 92.
pub(crate) proof fn used_up_array_read()
    ensures
        handed_over(handed_on(updated().after(), 12)),
        program_ok(hands_page_1_on().events[0], places(), handed_on(updated().after(), 12)),
        event_ok(hands_page_1_on().events[0], places(), unit(updated().after(), 12).events[0]),
        !copies_exact(byte_codec(), hands_page_1_on(), unit(updated().after(), 12), 0),
        copies_exact(byte_codec(), hands_page_1_on(), unit(updated().after(), 92), 0),
{
    let before = updated().after();
    lemma_after(updated().before, updated().gives[0]);
    assert(before =~= seq![kept(), kept_with_page_1()]);
    lemma_two_arrays(kept(), kept_with_page_1(), byte(2));
    assert(covers(kept_with_page_1(), byte(2)));
    lemma_bytes_half_takes(before, 12);
    lemma_values_half(before, 12, 92);
    lemma_values_half(before, 92, 92);
}

} // verus!
