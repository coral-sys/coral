//! **A program that reads a pool before it stores the step's rows there** (`Operand::Extended`).
//! What it takes for its own row's key is what the place's last user left, which may be another
//! request. No theorem reads this file.
//!
//! The call has one row. It stores the row's key, byte 0 of buffer 1, and goes on from the keys of
//! its request: those from before the call, of which there are none, and its own. The read view
//! names the key's place, and no port does. So only `under_a_value_gone_on_from` says that the
//! call needs nothing of what lay there.
//!
//! - [`control_reads_before_it_stores`]: item isolation is false of a kernel that gives the old
//!   number of that place.
//! - [`witness_goes_on_from_its_own`]: what a kernel gives that never looks there stays.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::up_to_reader;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::lemma_up_to_reader_form;
use super::*;

verus! {

// ---------------------------------------------------------------- The contract
/// The place of the row's key in the pool, which is buffer 1.
spec fn key_place() -> View {
    into(items_view(1), 1)
}

/// The keys from before the call: the port shows none, and names no place of the pool.
spec fn no_old_keys() -> Port {
    let none = constant_affine(0).linear;
    port(
        View { bounds: seq![constant_affine(1).linear, none, none], ..key_place() },
        constant_affine(0),
    )
}

/// The keys of the row's request, up to its own.
spec fn keys_up_to_its_own() -> Operand {
    Operand::Extended { init: 1, body: 0, count: constant_affine(1), own: up_to_reader() }
}

/// Node 0 is the key and is stored; node 1 is the result, over the keys.
spec fn stores_and_goes_on() -> KernelContract {
    let one = constant_affine(1);
    let e = AtomicEvent {
        launches: Seq::empty(),
        preds: Seq::empty(),
        reads: seq![items_view(1), key_place()],
        writes: seq![key_place()],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    };
    KernelContract {
        events: seq![e],
        items: one,
        inputs: seq![port(items_view(1), one), no_old_keys()],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0)], len: one },
            BodyNode { op: OpId(1), args: seq![keys_up_to_its_own()], len: one },
        ],
        outputs: seq![out(key_place(), Operand::Body(0))],
    }
}

/// The row, whose own number is 3, where the key's place still has 5.
spec fn row_over_an_old_key() -> CallItem {
    CallItem { c: stores_and_goes_on(), args: two_args(), m: holds_two(3, 5), i: 0 }
}

// ---------------------------------------------------------------- What the row needs
/// No term of the view loads a word.
spec fn loads_no_word(v: View) -> bool {
    &&& v.guards.len() == 0
    &&& forall|k: int| 0 <= k < v.cells.len() ==> (#[trigger] v.cells[k]).offset.words.len() == 0
    &&& forall|k: int|
        0 <= k < v.write_units.len() ==> (#[trigger] v.write_units[k]).offset.words.len() == 0
}

/// So it has no index word.
proof fn lemma_no_index_word(v: View, x: Addr)
    requires
        loads_no_word(v),
    ensures
        !view_index_words(two_args(), v).contains(x),
        forall|j: int| !#[trigger] item_index_words(two_args(), v, j).contains(x),
{
    reveal(item_index_words);
    assert forall|pt: Point|
        #![auto]
        !guards_reads(two_args(), pt, v.guards).contains(x) && !cells_reads(
            two_args(),
            pt,
            v.cells,
        ).contains(x) && !cells_reads(two_args(), pt, v.write_units).contains(x) by {}
}

/// The views of the call load no word.
proof fn lemma_views_load_no_word()
    ensures
        loads_no_word(items_view(1)) && loads_no_word(key_place()) && loads_no_word(
            no_old_keys().view,
        ),
{
}

/// A term without a word reads none, whatever port is pinned with it.
proof fn lemma_constant_reads_none(n: int, j: int, x: Addr)
    ensures
        !pin_reads(two_args(), no_pin(), j, constant_affine(n)).contains(x),
        !item_reads(two_args(), constant_affine(n), j).contains(x),
        !affine_reads(two_args(), Seq::empty(), constant_affine(n)).contains(x),
{
    lemma_no_pin();
    assert(constant_affine(n).words.len() == 0);
}

/// No operand of the call reads a word.
proof fn lemma_no_operand_word(j: int, x: Addr)
    ensures
        forall|b: int, a: int|
            0 <= b < stores_and_goes_on().body.len() && 0 <= a
                < stores_and_goes_on().body[b].args.len() ==> !#[trigger] operand_words(
                two_args(),
                stores_and_goes_on(),
                stores_and_goes_on().body[b].args[a],
                j,
            ).contains(x),
{
    reveal(operand_words);
    let c = stores_and_goes_on();
    lemma_constant_reads_none(1, j, x);
    lemma_up_to_reader_form();
    lemma_no_pin();
    assert(c.inputs[1].pin == no_pin());
    assert forall|b: int, a: int|
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() implies !#[trigger] operand_words(
        two_args(),
        c,
        c.body[b].args[a],
        j,
    ).contains(x) by {
        assert(a == 0 && (b == 0 || b == 1));
        assert(c.body[0].args[0] == Operand::Input(0) && c.body[1].args[0] == keys_up_to_its_own());
    }
}

/// The words that say what an item is: there are none.
proof fn lemma_no_item_word(j: int, x: Addr)
    ensures
        !item_index_words_all(stores_and_goes_on(), two_args(), j).contains(x),
        !affine_reads(two_args(), Seq::empty(), stores_and_goes_on().items).contains(x),
{
    let c = stores_and_goes_on();
    lemma_views_load_no_word();
    lemma_no_index_word(items_view(1), x);
    lemma_no_index_word(key_place(), x);
    lemma_no_index_word(no_old_keys().view, x);
    lemma_constant_reads_none(0, j, x);
    lemma_constant_reads_none(1, j, x);
    lemma_no_operand_word(j, x);
    assert(c.inputs.len() == 2 && c.inputs[0] == port(items_view(1), constant_affine(1))
        && c.inputs[1] == no_old_keys());
    assert(c.outputs.len() == 1 && c.outputs[0] == out(key_place(), Operand::Body(0)));
    assert(c.body.len() == 2 && c.body[0].len == constant_affine(1) && c.body[1].len
        == constant_affine(1));
    reveal(item_index_words_all);
}

/// The one point of the key's place, and its byte.
proof fn lemma_key_place(m: Mem)
    ensures
        point_ok(m, two_args(), key_place(), seq![0int, 0int, 0int]),
        cells_bytes(m, two_args(), seq![0int, 0int, 0int], key_place().cells).contains(
            item_byte_addr(1),
        ),
{
    let (args, v, pt) = (two_args(), key_place(), seq![0int, 0int, 0int]);
    lemma_two_bounds(m, 1, pt);
    assert(point_ok(m, args, items_view(1), pt));
    lemma_two_item_terms(m, args, pt);
    let cell = v.cells[0];
    assert(cell.offset == item_byte_view().cells[0].offset && cell.buffer == BufferId(1));
    assert(args.base[BufferId(1)] == item_byte_addr(1));
    assert(cell_bytes(m, args, pt, cell).contains(item_byte_addr(1)));
}

/// No port names the key's place, for any item.
proof fn lemma_no_port_names_it(m: Mem, ps: ISet<int>, j: int)
    ensures
        !port_cells(stores_and_goes_on(), two_args(), m, ps, j).contains(item_byte_addr(1)),
{
    let (c, args) = (stores_and_goes_on(), two_args());
    reveal(port_cells);
    assert(c.inputs[0].view == items_view(1) && c.inputs[1].view == no_old_keys().view);
    assert forall|p: int, pt: Point|
        0 <= p < 2 && pt.len() >= 1 && #[trigger] point_ok(
            m,
            args,
            c.inputs[p].view,
            pt,
        ) implies !cells_bytes(m, args, pt, c.inputs[p].view.cells).contains(item_byte_addr(1)) by {
        if p == 0 {
            if cells_bytes(m, args, pt, items_view(1).cells).contains(item_byte_addr(1)) {
                lemma_two_point_only(m, 1, pt[0], pt, item_byte_addr(1));
            }
        } else {
            lemma_two_item_terms(m, args, pt);
            assert(no_old_keys().view.bounds[1] == constant_affine(0).linear);
            assert(eval_linear(args, pt, no_old_keys().view.bounds[1]) == Some(0int));
        }
    }
}

/// **What lay at the key's place is no table of the call**: the row stores a value there that the
/// call goes on from.
proof fn lemma_old_key_not_held(m: Mem)
    ensures
        !unnamed_reads(stores_and_goes_on(), two_args(), m).contains(item_byte_addr(1)),
{
    let (c, args, pt) = (stores_and_goes_on(), two_args(), seq![0int, 0int, 0int]);
    lemma_two_item_terms(m, args, Seq::empty());
    lemma_key_place(m);
    assert(under_a_value_gone_on_from(c, args, m, item_byte_addr(1))) by {
        reveal(under_a_value_gone_on_from);
        assert(c.body[1].args[0] == keys_up_to_its_own());
        assert(c.outputs[0].source == Operand::Body(0) && c.outputs[0].view == key_place());
        assert(point_ok(m, args, c.outputs[0].view, pt));
    }
    reveal(unnamed_reads);
}

/// The event's views have no index word.
proof fn lemma_event_loads_no_word(x: Addr)
    ensures
        !views_index_words(two_args(), stores_and_goes_on().events[0].reads).contains(x),
        !views_index_words(two_args(), stores_and_goes_on().events[0].writes).contains(x),
{
    let e = stores_and_goes_on().events[0];
    lemma_views_load_no_word();
    lemma_no_index_word(items_view(1), x);
    lemma_no_index_word(key_place(), x);
    assert(e.reads == seq![items_view(1), key_place()] && e.writes == seq![key_place()]);
}

/// So it is in no table of the call.
proof fn lemma_old_key_in_no_table(m: Mem)
    ensures
        !table_words(stores_and_goes_on(), two_args(), m).contains(item_byte_addr(1)),
{
    let (c, args, x) = (stores_and_goes_on(), two_args(), item_byte_addr(1));
    assert forall|j: int| !#[trigger] item_index_words_all(c, args, j).contains(x) by {
        lemma_no_item_word(j, x);
    }
    lemma_views_load_no_word();
    lemma_no_index_word(items_view(1), x);
    lemma_no_index_word(key_place(), x);
    lemma_no_index_word(no_old_keys().view, x);
    lemma_old_key_not_held(m);
    lemma_event_loads_no_word(x);
    assert(c.events.len() == 1 && c.events[0].int_pre.len() == 0);
    assert(c.inputs.len() == 2 && c.inputs[0].view == items_view(1) && c.inputs[1].view
        == no_old_keys().view);
    assert(c.inputs[0].zero.len() == 0 && c.inputs[1].zero.len() == 0);
    assert(c.outputs.len() == 1 && c.outputs[0].view == key_place());
    reveal(table_words);
}

/// And the row does not need it.
proof fn lemma_old_key_not_needed(m: Mem)
    ensures
        !needs(stores_and_goes_on(), two_args(), m, nothing_places(), 0).contains(
            item_byte_addr(1),
        ),
{
    let (c, args, x) = (stores_and_goes_on(), two_args(), item_byte_addr(1));
    assert forall|ps: ISet<int>, j: int| !#[trigger] port_cells(c, args, m, ps, j).contains(x) by {
        lemma_no_port_names_it(m, ps, j);
    }
    assert forall|j: int| !#[trigger] item_index_words_all(c, args, j).contains(x) by {
        lemma_no_item_word(j, x);
    }
    lemma_no_item_word(0, x);
    assert(!own_cells(c, args, m, 0).contains(x)) by {
        reveal(own_cells);
    }
    assert(!own_index_words(c, args, m, 0).contains(x)) by {
        reveal(own_index_words);
    }
    assert(!placing_cells(c, args, m, nothing_places()).contains(x)) by {
        reveal(placing_cells);
    }
    lemma_old_key_in_no_table(m);
    reveal(needs);
}

/// The row needs its own number.
proof fn lemma_own_number_needed(m: Mem)
    ensures
        needs(stores_and_goes_on(), two_args(), m, nothing_places(), 0).contains(item_byte_addr(0)),
{
    reveal(in_item_chain);
    let (c, args, pt) = (stores_and_goes_on(), two_args(), seq![0int, 0int, 0int]);
    lemma_two_bounds(m, 1, pt);
    lemma_two_byte(m, 0, item_byte_addr(0));
    assert(c.inputs[0].view == items_view(1));
    assert(port_cells(c, args, m, all_ports(c), 0).contains(item_byte_addr(0))) by {
        reveal(port_cells);
        assert(point_ok(m, args, c.inputs[0].view, pt));
    }
    assert(in_item_chain(c, args, m, 0, 0));
    reveal(own_cells);
    reveal(needs);
}

/// The row's inputs are there: its own number, and no old key.
proof fn lemma_row_inputs(a: u8, b: u8)
    ensures
        item_inputs(byte_codecs(), holds_two(a, b), two_args(), stores_and_goes_on(), 0) is Some,
        item_count(holds_two(a, b), two_args(), stores_and_goes_on()) == 1,
{
    let (cx, m, args, c) = (byte_codecs(), holds_two(a, b), two_args(), stores_and_goes_on());
    lemma_no_pin();
    lemma_two_item_terms(m, args, Seq::empty());
    lemma_two_item_terms(m, args, seq![0int]);
    lemma_two_member(a, b, 1, 0, 0);
    assert(c.inputs[0] == two_item_call(1, 0).inputs[0] && c.inputs[1] == no_old_keys());
    assert(member_count(m, args, c.inputs[0], 0) == 1);
    assert(member_count(m, args, c.inputs[1], 0) == 0);
    lemma_one_member(cx, m, args, c.inputs[0], 0);
    assert forall|p: int| 0 <= p < c.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        args,
        c.inputs[p],
        0,
    )) is Some by {
        assert(p == 0 || p == 1);
    }
}

/// The two memories agree on every set without the old key.
proof fn lemma_agree_but_there(s: ISet<Addr>)
    requires
        !s.contains(item_byte_addr(1)),
    ensures
        agree_on(holds_two(3, 5), holds_two(3, 6), s),
        holds_two(3, 6).bytes.dom() == holds_two(3, 5).bytes.dom(),
{
    let (m, m2) = (holds_two(3, 5), holds_two(3, 6));
    assert(m2.bytes.dom() =~= m.bytes.dom());
    assert forall|a: Addr| m.bytes.contains_key(a) && s.contains(a) implies m.bytes[a]
        == m2.bytes[a] by {
        assert(a == item_byte_addr(0) || a == item_byte_addr(1));
    }
}

/// Every byte that is there is a finite number.
proof fn lemma_bytes_are_finite(m: Mem, args: Args, v: View, pt: Point)
    ensures
        view_scalar(byte_codecs(), m, args, v, pt) matches Some(n) ==> n is Finite,
{
}

/// The call asks no fact at its start.
proof fn lemma_asks_no_fact(m: Mem)
    ensures
        entry_int_pre_holds(stores_and_goes_on(), two_args(), m),
{
    assert(stores_and_goes_on().events[0].int_pre.len() == 0);
    reveal(entry_int_pre_holds);
}

/// Two memories that differ in the old key alone are the same for the row.
proof fn lemma_same_but_the_old_key()
    ensures
        same_for_item(
            byte_codecs(),
            stores_and_goes_on(),
            two_args(),
            holds_two(3, 5),
            holds_two(3, 6),
            nothing_places(),
            0,
        ),
{
    let (c, args, m, m2) = (stores_and_goes_on(), two_args(), holds_two(3, 5), holds_two(3, 6));
    lemma_row_inputs(3, 5);
    lemma_row_inputs(3, 6);
    lemma_old_key_not_needed(m);
    lemma_agree_but_there(needs(c, args, m, nothing_places(), 0));
    lemma_asks_no_fact(m2);
    assert forall|j: int| 0 <= j < item_count(m, args, c) implies (#[trigger] item_inputs(
        byte_codecs(),
        m2,
        args,
        c,
        j,
    )) is Some by {
        assert(j == 0);
    }
    assert forall|p: int, pt: Point| #[trigger]
        stale_place(c, args, m, nothing_places(), p, pt) implies (view_scalar(
        byte_codecs(),
        m2,
        args,
        c.inputs[p].view,
        pt,
    ) matches Some(n) ==> n is Finite) by {
        lemma_bytes_are_finite(m2, args, c.inputs[p].view, pt);
    }
    reveal(same_for_item);
}

// ---------------------------------------------------------------- What the premise says
/// A kernel that gives the old number of the key's place gives 5, and with 6 there it would not.
proof fn lemma_old_key_taken()
    ensures
        takes_the_other()(
            stores_and_goes_on(),
            two_args(),
            holds_two(3, 5),
            0,
            one_value(0, 5real),
        ),
        !stays(
            byte_codecs(),
            takes_the_other(),
            nothing_places(),
            row_over_an_old_key(),
            one_value(0, 5real),
        ),
{
    let (r, m2) = (row_over_an_old_key(), holds_two(3, 6));
    lemma_same_but_the_old_key();
    assert(same_for_item(byte_codecs(), r.c, r.args, r.m, m2, nothing_places(), r.i));
    assert(number_at_item(m2, 1) == 6real && number_at_item(r.m, 1) == 5real);
    lemma_gives(takes_the_other(), r.c, r.args, m2, 0, one_value(0, number_at_item(m2, 1)));
    reveal(stays);
    assert(!takes_the_other()(r.c, r.args, m2, 0, one_value(0, 5real))) by {
        assert(one_value(0, 5real)[(0int, 0int)][0] == 5real);
        assert(one_value(0, 6real)[(0int, 0int)][0] == 6real);
    }
}

/// Control: **a kernel that reads the pool before it stores the row there.** Contract `at.1` of
/// plan `at.0` is the call above: it is declared, a unit of the plan runs it, and its code gives
/// what the key's place had before the call. Item isolation is false of it.
proof fn control_reads_before_it_stores(t: SessionTrace, at: (nat, ContractId))
    requires
        contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(at),
        placing_of(t.opened, at) == nothing_places(),
        t.opened.d.contracts[at.1] == stores_and_goes_on(),
        run_can_call(t.opened.d, at, two_args(), holds_two(3, 5), 0),
        t.opened.sem.codecs == byte_codecs(),
        pinned_gives(launch_digests_of(stores_and_goes_on())) == takes_the_other(),
    ensures
        !kernel_items_isolated(t),
{
    lemma_old_key_taken();
    reveal(kernel_items_isolated);
    reveal(contract_items_isolated);
    assert(kernel_may_compute(
        t.opened.d.contracts[at.1],
        two_args(),
        holds_two(3, 5),
        0,
        one_value(0, 5real),
    )) by {
        reveal(kernel_may_compute);
    }
}

/// Witness: **a kernel that goes on from the key that it computed** gives the same from every
/// memory that is the same for the row, whatever lay at the key's place.
proof fn witness_goes_on_from_its_own()
    ensures
        ({
            let (r, vals) = (row_over_an_old_key(), one_value(0, 4real));
            &&& rounds_by_place()(r.c, r.args, r.m, r.i, vals)
            &&& stays(byte_codecs(), rounds_by_place(), nothing_places(), r, vals)
        }),
{
    let (r, cx) = (row_over_an_old_key(), byte_codecs());
    lemma_row_inputs(3, 5);
    lemma_own_number_needed(r.m);
    assert(number_at_item(r.m, 0) + 0int as real + 1int as real == 4real);
    lemma_asks_no_fact(r.m);
    reveal(stays);
    assert forall|m2: Mem| #[trigger]
        same_for_item(cx, r.c, r.args, r.m, m2, nothing_places(), r.i) implies rounds_by_place()(
        r.c,
        r.args,
        m2,
        r.i,
        one_value(0, 4real),
    ) by {
        reveal(same_for_item);
        assert(r.m.bytes.contains_key(item_byte_addr(0)) && m2.bytes[item_byte_addr(0)]
            == r.m.bytes[item_byte_addr(0)]);
    }
}

} // verus!
