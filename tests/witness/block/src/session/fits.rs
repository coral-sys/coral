//! **The run is one of the deployment's** (`plans::runs_on` of `deploy::one_d`): each of its events
//! is its plan's, with the call that was made and the bytes that were read and written, and every
//! buffer has its slot.
//!
//! The deployment has three kinds of events: copies, rounds, and the reading host's reads. Each
//! kind's event is shown to have four parts (`call_right`, `ints_right`, `bytes_right`,
//! `buffers_right`), which together are `event_right`. A round's facts name its numbers alone, so
//! all four hold at any memory. Both rounds have one contract: how many blocks a round reads is its
//! number `before`.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::View,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    crate::args::lemma_span,
    crate::bytes::{
        is_num, lemma_flat, lemma_num, lemma_offset, lemma_param_term_value, lemma_words,
        at_first_buffer_part,
    },
    crate::plans::{
        as_written, buffer_at, buffers_of, contract_at, copy_at, copy_contract, copy_launch,
        event_of_call, flat, frame_at, input_plan, launch, lemma_block_deployment, lemma_units,
        lin, load_plan, num, p_before, p_rows, p_words, par, param_bound, part_terms, plain,
        ptr_to, read_contract, round_bounds, round_contract, round_event, round_launch, round_plan,
        round_reads, round_writes, words_view, BlockForm, BlockPart, CopyOf,
    },
    super::deploy::*,
    super::plans::*,
    super::run::*,
    super::world::*,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What `event_right` asks of an
// event, in four parts
/// `e` is one launch, whose call is the one that event `j` made. It waits for no event of its unit
/// and states nothing after it.
#[verifier::opaque]
pub open spec fn call_right(e: AtomicEvent, j: nat) -> bool {
    e.launches.len() == 1 && calls_as(e.launches[0], j) && e.preds.len() == 0 && e.int_post.len()
        == 0
}

/// Its integer facts hold of the record's arguments, whatever the memory.
#[verifier::opaque]
pub open spec fn ints_right(e: AtomicEvent, j: nat) -> bool {
    &&& forall|m: Mem| #[trigger] ints_hold(e.int_pre, m, run_args(record_of(j)))
    &&& forall|i: int| 0 <= i < e.int_pre.len() ==> !((#[trigger] e.int_pre[i]) is Apart)
}

/// It reads and writes the slots that the run says, at any memory.
#[verifier::opaque]
pub open spec fn bytes_right(e: AtomicEvent, j: nat) -> bool {
    &&& forall|m: Mem| #[trigger]
        views_footprint(m, run_args(record_of(j)), e.reads) == stated_reads(j)
    &&& forall|m: Mem| #[trigger]
        views_write_bytes(m, run_args(record_of(j)), e.writes) == stores_of(j)
}

/// It names the buffers that the run says.
#[verifier::opaque]
pub open spec fn buffers_right(e: AtomicEvent, j: nat) -> bool {
    &&& forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0)
    &&& forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) ==> b.0
            == written_buffer(j)
    &&& !is_read_at(j) ==> e.writes.len() > 0 && cells_in(
        e.writes[0].write_units,
        BufferId(written_buffer(j)),
    )
}

/// An event that states nothing before it.
proof fn lemma_no_ints(e: AtomicEvent, j: nat)
    requires
        e.int_pre.len() == 0,
    ensures
        ints_right(e, j),
{
    reveal(ints_right);
}

/// The contract of event `j`: its number.
pub open spec fn contract_no(j: nat) -> nat {
    if record_of(j) == 0 {
        5 + unit_of(j)
    } else if record_of(j) == 1 {
        unit_of(j)
    } else {
        2 + unit_of(j)
    }
}

/// Its unit's contract is that one.
pub proof fn lemma_contract_no(j: nat)
    requires
        j < n_events(),
    ensures
        contract_of(one_d(), plan_of(record_of(j)), unit_of(j) as int) == contract_at(
            contract_no(j),
        ),
        one_d().contracts.contains_key(
            plan_unit(one_d(), plan_of(record_of(j)), unit_of(j) as int).contract,
        ),
{
    lemma_event_at(j);
    lemma_block_deployment();
    lemma_units();
    let (q, u) = (plan_of(record_of(j)), unit_of(j) as int);
    assert(one_d().plans[0] == input_plan() && one_d().plans[1] == round_plan() && one_d().plans[2]
        == load_plan());
    assert(plan_unit(one_d(), q, u) == one_d().plans[q as int].units[u]);
    assert(plan_unit(one_d(), q, u).contract == ContractId(contract_no(j)));
}

/// **An event of the run is its plan's**, once its four parts are shown of its contract's one
/// event.
proof fn lemma_event_right(j: nat, e: AtomicEvent)
    requires
        j < n_events(),
        contract_at(contract_no(j)).events == seq![e],
        call_right(e, j) && ints_right(e, j) && bytes_right(e, j) && buffers_right(e, j),
    ensures
        event_right(one_d(), j),
{
    lemma_contract_no(j);
    assert(event_in(one_d(), j) == e);
    reveal(call_right);
    reveal(ints_right);
    reveal(bytes_right);
    reveal(buffers_right);
    assert forall|m: Mem| #[trigger] ints_hold(e.int_post, m, run_args(record_of(j))) by {
        reveal(ints_hold);
    }
    reveal(event_right);
}

// ---------------------------------------------------------------- Calls
/// A value has no part, or the record is a request's, whose request slot is 0.
proof fn lemma_at_first_buffer_part(k: nat, part: BlockPart)
    requires
        k < n_records() && (k == 0 ==> part is Whole),
    ensures
        at_first_buffer_part(run_args(k), part),
{
    lemma_run_args(k);
}

/// A pointer to where a value starts is the address of its slot.
proof fn lemma_pointer(l: Launch, a: Args, m: Mem, i: int, b: nat, part: BlockPart, s: nat)
    requires
        0 <= i < l.slots.len() && l.slots[i] == ptr_to(b, part),
        a.base.contains_key(BufferId(b)) && a.base[BufferId(b)] == slot_addr(s),
        at_first_buffer_part(a, part),
    ensures
        received(l, a, m)[i] == at_slot(s),
{
    let none = Seq::<(int, Var)>::empty();
    assert(none + part_terms(part) =~= part_terms(part));
    assert(sum_terms(a, Seq::empty(), none, none.len()) == Some(0int)) by {
        reveal_with_fuel(sum_terms, 1);
    }
    lemma_offset(m, a, Seq::empty(), none, part);
    reveal(received);
}

/// A number's word is its value.
proof fn lemma_scalar(l: Launch, a: Args, m: Mem, i: int, value: Linear, width: nat, c: int)
    requires
        0 <= i < l.slots.len() && l.slots[i] == (ArgSlot::Scalar { value: plain(value), width }),
        is_num(a, value, c),
    ensures
        received(l, a, m)[i] == SlotWord::Scalar(Some(c), width),
{
    assert(eval_linear(a, Seq::empty(), value) == Some(c));
    reveal_with_fuel(sum_words, 1);
    assert(eval_affine(m, a, Seq::empty(), plain(value)) == Some(c));
    reveal(received);
}

/// There is a word for each slot.
proof fn lemma_as_many(l: Launch, a: Args, m: Mem)
    ensures
        received(l, a, m).len() == l.slots.len(),
{
    reveal(received);
}

// ---------------------------------------------------------------- Bytes and buffers of a view
/// A slot is the bytes from its first on.
proof fn lemma_slot_range(s: nat)
    requires
        is_slot(s),
    ensures
        slot_bytes(s) == byte_range(slot_addr(s), slot_size(s)),
{
    assert(slot_bytes(s) =~= byte_range(slot_addr(s), slot_size(s)));
}

/// A flat view of a whole slot.
proof fn lemma_flat_slot(m: Mem, a: Args, b: nat, part: BlockPart, written: bool, s: nat)
    requires
        at_first_buffer_part(a, part) && a.base.contains_key(BufferId(b)) && a.base[BufferId(b)]
            == slot_addr(s) && is_slot(s),
    ensures
        view_footprint(m, a, flat(b, part, slot_size(s) as int, written)) == slot_bytes(s),
        written ==> view_write_bytes(m, a, flat(b, part, slot_size(s) as int, written))
            == slot_bytes(s),
{
    lemma_flat(m, a, b, part, slot_size(s) as int, written);
    lemma_slot_range(s);
}

/// It touches its buffer alone.
proof fn lemma_flat_touches(b: nat, part: BlockPart, n: int, written: bool, x: BufferId)
    ensures
        view_touches(flat(b, part, n, written), x) <==> x == BufferId(b),
        cells_in(flat(b, part, n, written).write_units, x) <==> written && x == BufferId(b),
{
    let v = flat(b, part, n, written);
    assert(v.cells.len() == 1 && v.cells[0].buffer == BufferId(b) && v.cells[0].offset.words.len()
        == 0);
    if written {
        assert(v.write_units.len() == 1 && v.write_units[0] == v.cells[0]);
    }
}

/// So does a view of a value, read or written.
proof fn lemma_words_touches(
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    x: BufferId,
)
    ensures
        view_touches(words_view(b, bounds, form, part), x) <==> x == BufferId(b),
        view_touches(as_written(words_view(b, bounds, form, part)), x) <==> x == BufferId(b),
        cells_in(as_written(words_view(b, bounds, form, part)).write_units, x) <==> x == BufferId(
            b,
        ),
{
    let v = words_view(b, bounds, form, part);
    assert(v.cells.len() == 1 && v.cells[0].buffer == BufferId(b) && v.cells[0].offset.words.len()
        == 0);
    assert(as_written(v).write_units == v.cells && as_written(v).cells == v.cells);
}

/// One view reads what the list of it reads.
proof fn lemma_one_read(m: Mem, a: Args, v: View)
    ensures
        views_footprint(m, a, seq![v]) == view_footprint(m, a, v),
{
    let vs = seq![v];
    assert(vs.len() == 1 && vs[0] == v);
    assert forall|x: Addr| view_footprint(m, a, v).contains(x) implies views_footprint(
        m,
        a,
        vs,
    ).contains(x) by {
        assert(view_footprint(m, a, vs[0]).contains(x));
    }
    assert(views_footprint(m, a, vs) =~= view_footprint(m, a, v));
}

/// And writes what it writes.
proof fn lemma_one_write(m: Mem, a: Args, v: View)
    ensures
        views_write_bytes(m, a, seq![v]) == view_write_bytes(m, a, v),
{
    let vs = seq![v];
    assert(vs.len() == 1 && vs[0] == v);
    assert forall|x: Addr| view_write_bytes(m, a, v).contains(x) implies views_write_bytes(
        m,
        a,
        vs,
    ).contains(x) by {
        assert(view_write_bytes(m, a, vs[0]).contains(x));
    }
    assert(views_write_bytes(m, a, vs) =~= view_write_bytes(m, a, v));
}

/// Three views read what each reads.
proof fn lemma_three_reads(m: Mem, a: Args, vs: Seq<View>, s: (ISet<Addr>, ISet<Addr>, ISet<Addr>))
    requires
        vs.len() == 3,
        view_footprint(m, a, vs[0]) == s.0 && view_footprint(m, a, vs[1]) == s.1 && view_footprint(
            m,
            a,
            vs[2],
        ) == s.2,
    ensures
        views_footprint(m, a, vs) == s.0.union(s.1).union(s.2),
{
    let all = s.0.union(s.1).union(s.2);
    assert forall|x: Addr| all.contains(x) implies views_footprint(m, a, vs).contains(x) by {
        if s.0.contains(x) {
            assert(view_footprint(m, a, vs[0]).contains(x));
        } else if s.1.contains(x) {
            assert(view_footprint(m, a, vs[1]).contains(x));
        } else {
            assert(view_footprint(m, a, vs[2]).contains(x));
        }
    }
    assert forall|x: Addr| views_footprint(m, a, vs).contains(x) implies all.contains(x) by {
        let i = choose|i: int|
            0 <= i < vs.len() && #[trigger] view_footprint(m, a, vs[i]).contains(x);
        assert(i == 0 || i == 1 || i == 2);
    }
    assert(views_footprint(m, a, vs) =~= all);
}

// ---------------------------------------------------------------- Copies
/// Event `j` is a round's.
pub open spec fn is_round_at(j: nat) -> bool {
    j == 4 || j == 7
}

/// Event `j` is a copy: a fill, an upload, or a block to the outbox.
pub open spec fn is_copy_at(j: nat) -> bool {
    j < n_events() && !is_round_at(j) && !is_read_at(j)
}

/// The copy that it is.
pub open spec fn copy_of(j: nat) -> CopyOf {
    copy_at(contract_no(j))
}

/// The event of a copy.
pub open spec fn copy_event(x: CopyOf) -> AtomicEvent {
    event_of_call(
        copy_launch(x.by, x.src, x.dst, x.n),
        seq![flat(x.src.0, x.src.1, x.n, false)],
        seq![flat(x.dst.0, x.dst.1, x.n, true)],
    )
}

/// Its contract has that one event.
proof fn lemma_copy_contract(j: nat)
    requires
        is_copy_at(j),
    ensures
        contract_at(contract_no(j)).events == seq![copy_event(copy_of(j))],
{
    let c = contract_no(j);
    assert(c != 2 && c != 4);
    let x = copy_at(c);
    assert(contract_at(c) == copy_contract(x.by, x.src, x.dst, x.n, x.from, x.to));
}

/// The slots and the record's buffers that a copy goes between.
#[verifier::opaque]
pub open spec fn copy_lies(j: nat) -> bool {
    let (x, a, s, t) = (copy_of(j), run_args(record_of(j)), copies_from(j), writes_slot(j)->0);
    &&& a.base.contains_key(BufferId(x.src.0)) && a.base[BufferId(x.src.0)] == slot_addr(s)
        && is_slot(s) && at_first_buffer_part(a, x.src.1)
    &&& a.base.contains_key(BufferId(x.dst.0)) && a.base[BufferId(x.dst.0)] == slot_addr(t)
        && is_slot(t) && at_first_buffer_part(a, x.dst.1)
    &&& x.n == slot_size(s) && x.n == slot_size(t)
}

/// A copy goes from the slot to the slot that the run says.
proof fn lemma_copy_lies(j: nat)
    requires
        is_copy_at(j),
    ensures
        copy_lies(j),
{
    let (x, k) = (copy_of(j), record_of(j));
    lemma_event_at(j);
    lemma_run_args(k);
    lemma_at_first_buffer_part(k, BlockPart::Whole);
    if k > 0 {
        lemma_at_first_buffer_part(k, x.src.1);
        lemma_at_first_buffer_part(k, x.dst.1);
    }
    reveal(copy_lies);
}

/// Its row, its other row and its code.
proof fn lemma_copy_by(j: nat)
    requires
        is_copy_at(j),
    ensures
        ({
            let (x, s) = (copy_of(j), sent_of(j));
            let l = copy_launch(x.by, x.src, x.dst, x.n);
            &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None && l.digest
                == s.code
            &&& l.grid.len() == 0 && l.block.len() == 0 && s.grid.len() == 0 && s.block.len() == 0
            &&& s.words == seq![
                at_slot(copies_from(j)),
                at_slot(writes_slot(j)->0),
                SlotWord::Scalar(Some(slot_size(writes_slot(j)->0) as int), 8),
            ]
        }),
{
}

/// Its call.
proof fn lemma_copy_calls(j: nat)
    requires
        is_copy_at(j),
    ensures
        call_right(copy_event(copy_of(j)), j),
{
    let (x, a) = (copy_of(j), run_args(record_of(j)));
    let l = copy_launch(x.by, x.src, x.dst, x.n);
    lemma_copy_lies(j);
    lemma_copy_by(j);
    reveal(copy_lies);
    assert forall|m: Mem| #[trigger]
        received(l, a, m) == sent_of(j).words && dims_eval(m, a, l.grid, sent_of(j).grid)
            && dims_eval(m, a, l.block, sent_of(j).block) by {
        lemma_as_many(l, a, m);
        lemma_pointer(l, a, m, 0, x.src.0, x.src.1, copies_from(j));
        lemma_pointer(l, a, m, 1, x.dst.0, x.dst.1, writes_slot(j)->0);
        lemma_num(a, x.n);
        lemma_scalar(l, a, m, 2, num(x.n), 8, x.n);
        assert(received(l, a, m) =~= sent_of(j).words);
    }
    reveal(call_right);
}

/// What it reads and writes, by the run: the two slots.
proof fn lemma_copy_slots(j: nat)
    requires
        is_copy_at(j),
    ensures
        stated_reads(j) == slot_bytes(copies_from(j)) && stores_of(j) == slot_bytes(
            writes_slot(j)->0,
        ),
{
    lemma_event_at(j);
    if !is_upload_at(j) {
        assert(loads_of(j) =~= slot_bytes(copies_from(j)));
    }
}

/// Its bytes.
proof fn lemma_copy_bytes(j: nat)
    requires
        is_copy_at(j),
    ensures
        bytes_right(copy_event(copy_of(j)), j),
{
    let (x, a) = (copy_of(j), run_args(record_of(j)));
    let e = copy_event(x);
    lemma_copy_lies(j);
    lemma_copy_slots(j);
    reveal(copy_lies);
    assert forall|m: Mem| #[trigger] views_footprint(m, a, e.reads) == stated_reads(j) by {
        lemma_flat_slot(m, a, x.src.0, x.src.1, false, copies_from(j));
        lemma_one_read(m, a, flat(x.src.0, x.src.1, x.n, false));
    }
    assert forall|m: Mem| #[trigger] views_write_bytes(m, a, e.writes) == stores_of(j) by {
        lemma_flat_slot(m, a, x.dst.0, x.dst.1, true, writes_slot(j)->0);
        lemma_one_write(m, a, flat(x.dst.0, x.dst.1, x.n, true));
    }
    reveal(bytes_right);
}

/// Its buffers.
proof fn lemma_copy_buffers(j: nat)
    requires
        is_copy_at(j),
    ensures
        buffers_right(copy_event(copy_of(j)), j),
{
    let x = copy_of(j);
    let e = copy_event(x);
    let (v, w) = (flat(x.src.0, x.src.1, x.n, false), flat(x.dst.0, x.dst.1, x.n, true));
    assert(e.reads == seq![v] && e.writes == seq![w]);
    assert(x.dst.0 == written_buffer(j) && forall|b: nat|
        names_buffer(j, b) <==> b == x.src.0 || b == x.dst.0);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_flat_touches(x.src.0, x.src.1, x.n, false, b);
        lemma_flat_touches(x.dst.0, x.dst.1, x.n, true, b);
        assert(e.reads[0] == v && e.writes[0] == w);
        if b.0 == x.src.0 {
            assert(view_touches(e.reads[0], b));
        }
        if b.0 == x.dst.0 {
            assert(view_touches(e.writes[0], b));
        }
    }
    assert forall|i: int, b: BufferId|
        0 <= i < e.writes.len() && #[trigger] cells_in(e.writes[i].write_units, b) implies b.0
        == written_buffer(j) by {
        lemma_flat_touches(x.dst.0, x.dst.1, x.n, true, b);
    }
    lemma_flat_touches(x.dst.0, x.dst.1, x.n, true, BufferId(x.dst.0));
    reveal(buffers_right);
}

/// **A copy of the run is its plan's event.**
proof fn lemma_copy_right(j: nat)
    requires
        is_copy_at(j),
    ensures
        event_right(one_d(), j),
{
    let e = copy_event(copy_of(j));
    lemma_copy_contract(j);
    lemma_copy_calls(j);
    lemma_copy_bytes(j);
    lemma_copy_buffers(j);
    lemma_no_ints(e, j);
    lemma_event_right(j, e);
}

// ---------------------------------------------------------------- Rounds
/// The numbers of a round: one row, one prompt word, the rounds before it that it reads, request
/// slot 0.
proof fn lemma_round_ints(j: nat)
    requires
        is_round_at(j),
    ensures
        ({
            let (a, k) = (run_args(record_of(j)), record_of(j));
            &&& (j == 4 ==> k == 2) && (j == 7 ==> k == 3) && unit_of(j) == 0
            &&& a.ints.contains_key(ParamId(0)) && a.ints[ParamId(0)] == 1 && a.ints.contains_key(
                ParamId(1),
            ) && a.ints[ParamId(1)] == 1
            &&& a.ints.contains_key(ParamId(2)) && a.ints[ParamId(2)] == k - 2
                && a.ints.contains_key(ParamId(3)) && a.ints[ParamId(3)] == 0
        }),
{
    lemma_run_args(record_of(j));
}

/// Where its three values lie: the weight, the prompt and the block.
proof fn lemma_round_lies(j: nat)
    requires
        is_round_at(j),
    ensures
        ({
            let a = run_args(record_of(j));
            &&& a.base.contains_key(BufferId(0)) && a.base[BufferId(0)] == slot_addr(16)
            &&& a.base.contains_key(BufferId(1)) && a.base[BufferId(1)] == slot_addr(17)
            &&& a.base.contains_key(BufferId(2)) && a.base[BufferId(2)] == slot_addr(18)
            &&& at_first_buffer_part(a, BlockPart::Whole) && at_first_buffer_part(
                a,
                BlockPart::RequestPart,
            )
        }),
{
    lemma_round_ints(j);
    lemma_run_args(record_of(j));
}

/// The words of its call.
proof fn lemma_round_words(j: nat, m: Mem)
    requires
        is_round_at(j),
    ensures
        received(round_launch(), run_args(record_of(j)), m) == sent_of(j).words,
{
    let (l, a) = (round_launch(), run_args(record_of(j)));
    lemma_round_ints(j);
    lemma_round_lies(j);
    lemma_as_many(l, a, m);
    lemma_pointer(l, a, m, 0, 0, BlockPart::Whole, 16);
    lemma_pointer(l, a, m, 1, 1, BlockPart::RequestPart, 17);
    lemma_pointer(l, a, m, 2, 2, BlockPart::RequestPart, 18);
    lemma_param_term_value(a, p_words());
    lemma_param_term_value(a, p_before());
    lemma_scalar(l, a, m, 3, par(p_words()), 4, 1);
    lemma_scalar(l, a, m, 4, par(p_before()), 4, record_of(j) - 2);
    assert(received(l, a, m) =~= sent_of(j).words);
}

/// A shape of three ones.
proof fn lemma_ones(m: Mem, a: Args)
    ensures
        dims_eval(m, a, seq![plain(num(1)), plain(num(1)), plain(num(1))], unit_shape()),
{
    lemma_num(a, 1);
    assert(eval_linear(a, Seq::empty(), num(1)) == Some(1int));
    reveal_with_fuel(sum_words, 1);
    assert(eval_affine(m, a, Seq::empty(), plain(num(1))) == Some(1int));
}

/// Its row, its code and its shape.
proof fn lemma_round_by(j: nat)
    requires
        is_round_at(j),
    ensures
        ({
            let (l, s, one) = (round_launch(), sent_of(j), plain(num(1)));
            &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None && l.digest
                == s.code
            &&& l.grid == seq![one, one, one] && l.block == seq![one, one, one] && s.grid
                == unit_shape() && s.block == unit_shape()
        }),
{
    hide(crate::plans::digest_of);
    lemma_round_ints(j);
}

/// A launch of one work group whose words are those of event `j`'s call makes that call.
proof fn lemma_calls_as(l: Launch, j: nat)
    requires
        ({
            let (s, one) = (sent_of(j), plain(num(1)));
            &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None && l.digest
                == s.code
            &&& l.grid == seq![one, one, one] && l.block == seq![one, one, one] && s.grid
                == unit_shape() && s.block == unit_shape()
        }),
        forall|m: Mem| #[trigger] received(l, run_args(record_of(j)), m) == sent_of(j).words,
    ensures
        calls_as(l, j),
{
    let a = run_args(record_of(j));
    assert forall|m: Mem| #[trigger]
        received(l, a, m) == sent_of(j).words && dims_eval(m, a, l.grid, sent_of(j).grid)
            && dims_eval(m, a, l.block, sent_of(j).block) by {
        lemma_ones(m, a);
    }
}

/// The round's one launch makes the call that event `j` made.
proof fn lemma_round_call_as(j: nat)
    requires
        is_round_at(j),
    ensures
        calls_as(round_launch(), j),
{
    lemma_round_by(j);
    assert forall|m: Mem| #[trigger]
        received(round_launch(), run_args(record_of(j)), m) == sent_of(j).words by {
        lemma_round_words(j, m);
    }
    lemma_calls_as(round_launch(), j);
}

/// Its call.
proof fn lemma_round_calls(j: nat)
    requires
        is_round_at(j),
    ensures
        call_right(round_event(), j),
{
    let e = round_event();
    assert(e.launches.len() == 1 && e.launches[0] == round_launch() && e.preds.len() == 0
        && e.int_post.len() == 0);
    lemma_round_call_as(j);
    reveal(call_right);
}

/// A bound on one number holds, whatever the memory, and says of no two places that they lie apart.
proof fn lemma_bound(a: Args, c: int, n: int, p: nat, x: int)
    requires
        a.ints.contains_key(ParamId(p)) && a.ints[ParamId(p)] == x,
        c + n * x >= 0,
    ensures
        bound_right(param_bound(c, n, p), a),
{
    let l = lin(c, seq![(n, Var::Param(ParamId(p)))]);
    assert forall|pt: Point, m: Mem| #[trigger]
        eval_affine(m, a, pt, plain(l)) == Some(c + n * x) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        assert(l.terms.len() == 1 && l.terms[0] == (n, Var::Param(ParamId(p))));
    }
    reveal(bound_right);
}

/// The fact is an integer fact about no two places, and holds at any memory.
#[verifier::opaque]
pub open spec fn bound_right(f: MemAssert, a: Args) -> bool {
    f is AllHold && forall|m: Mem| #[trigger]
        holds(no_codecs(), m, a, IMap::empty(), f, IMap::empty())
}

/// A list of such facts holds.
proof fn lemma_bounds_right(s: Seq<MemAssert>, a: Args)
    requires
        forall|i: int| 0 <= i < s.len() ==> bound_right(#[trigger] s[i], a),
    ensures
        forall|m: Mem| #[trigger] ints_hold(s, m, a),
        forall|i: int| 0 <= i < s.len() ==> !((#[trigger] s[i]) is Apart),
{
    reveal(bound_right);
}

/// The eight bounds, one by one.
proof fn lemma_eight()
    ensures
        round_bounds().len() == 8,
        round_bounds()[0] == param_bound(1, -1, 0) && round_bounds()[1] == param_bound(-1, 1, 0),
        round_bounds()[2] == param_bound(1, -1, 1) && round_bounds()[3] == param_bound(-1, 1, 1),
        round_bounds()[4] == param_bound(1, -1, 2) && round_bounds()[5] == param_bound(0, 1, 2),
        round_bounds()[6] == param_bound(0, -1, 3) && round_bounds()[7] == param_bound(0, 1, 3),
{
    reveal(round_bounds);
}

/// **A round's facts before it hold**: each number is in the range that the kernel is declared for.
proof fn lemma_round_facts(j: nat)
    requires
        is_round_at(j),
    ensures
        ints_right(round_event(), j),
{
    let (a, b) = (run_args(record_of(j)), record_of(j) - 2);
    lemma_round_ints(j);
    lemma_eight();
    lemma_bound(a, 1, -1, 0, 1);
    lemma_bound(a, -1, 1, 0, 1);
    lemma_bound(a, 1, -1, 1, 1);
    lemma_bound(a, -1, 1, 1, 1);
    lemma_bound(a, 1, -1, 2, b);
    lemma_bound(a, 0, 1, 2, b);
    lemma_bound(a, 0, -1, 3, 0);
    lemma_bound(a, 0, 1, 3, 0);
    let s = round_bounds();
    assert forall|i: int| 0 <= i < s.len() implies bound_right(#[trigger] s[i], a) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6 || i == 7);
    }
    lemma_bounds_right(s, a);
    reveal(ints_right);
}

/// Its three reads, as views of values.
proof fn lemma_round_views()
    ensures
        round_reads().len() == 3,
        round_reads()[0] == words_view(
            1,
            (par(p_rows()), par(p_words()), 1),
            BlockForm::Words,
            BlockPart::RequestPart,
        ),
        round_reads()[1] == words_view(
            2,
            (par(p_rows()), par(p_before()), 2),
            BlockForm::Rows,
            BlockPart::RequestPart,
        ),
        round_reads()[2] == words_view(
            0,
            (par(p_rows()), num(1), 6),
            BlockForm::Weight,
            BlockPart::Whole,
        ),
        round_writes() == as_written(
            words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
        ),
{
}

/// The bytes that the run says a round reads: the prompt, the block of the round before if there is
/// one, the weight.
proof fn lemma_round_slots(j: nat)
    requires
        is_round_at(j),
    ensures
        stated_reads(j) == slot_bytes(17).union(
            byte_range(slot_addr(18), (8 * (record_of(j) - 2)) as nat),
        ).union(slot_bytes(16)),
        stores_of(j) == slot_bytes(18),
{
    lemma_round_ints(j);
    lemma_slot_range(18);
    assert(reads_slot(j, 17) && reads_slot(j, 16) && (j == 7 ==> reads_slot(j, 18)));
    assert(loads_of(j) =~= slot_bytes(17).union(
        byte_range(slot_addr(18), (8 * (record_of(j) - 2)) as nat),
    ).union(slot_bytes(16)));
}

/// What it reads at any memory.
proof fn lemma_round_reads(j: nat, m: Mem)
    requires
        is_round_at(j),
    ensures
        views_footprint(m, run_args(record_of(j)), round_reads()) == stated_reads(j),
{
    let (a, b) = (run_args(record_of(j)), record_of(j) - 2);
    lemma_round_ints(j);
    lemma_round_lies(j);
    lemma_round_views();
    lemma_round_slots(j);
    lemma_param_term_value(a, p_rows());
    lemma_param_term_value(a, p_words());
    lemma_param_term_value(a, p_before());
    lemma_num(a, 1);
    lemma_slot_range(17);
    lemma_slot_range(16);
    lemma_words(
        m,
        a,
        1,
        (par(p_rows()), par(p_words()), 1),
        1,
        BlockForm::Words,
        BlockPart::RequestPart,
    );
    lemma_words(
        m,
        a,
        2,
        (par(p_rows()), par(p_before()), 2),
        b,
        BlockForm::Rows,
        BlockPart::RequestPart,
    );
    lemma_words(m, a, 0, (par(p_rows()), num(1), 6), 1, BlockForm::Weight, BlockPart::Whole);
    lemma_three_reads(
        m,
        a,
        round_reads(),
        (slot_bytes(17), byte_range(slot_addr(18), (8 * b) as nat), slot_bytes(16)),
    );
}

/// And what it writes.
proof fn lemma_round_wrote(j: nat, m: Mem)
    requires
        is_round_at(j),
    ensures
        views_write_bytes(m, run_args(record_of(j)), seq![round_writes()]) == stores_of(j),
{
    let a = run_args(record_of(j));
    lemma_round_ints(j);
    lemma_round_lies(j);
    lemma_round_views();
    lemma_round_slots(j);
    lemma_param_term_value(a, p_rows());
    lemma_num(a, 1);
    lemma_slot_range(18);
    lemma_words(m, a, 2, (par(p_rows()), num(1), 2), 1, BlockForm::Rows, BlockPart::RequestPart);
    lemma_one_write(m, a, round_writes());
}

/// Its bytes.
proof fn lemma_round_bytes(j: nat)
    requires
        is_round_at(j),
    ensures
        bytes_right(round_event(), j),
{
    let (a, e) = (run_args(record_of(j)), round_event());
    assert(e.reads == round_reads() && e.writes == seq![round_writes()]);
    assert forall|m: Mem| #[trigger] views_footprint(m, a, e.reads) == stated_reads(j) by {
        lemma_round_reads(j, m);
    }
    assert forall|m: Mem| #[trigger] views_write_bytes(m, a, e.writes) == stores_of(j) by {
        lemma_round_wrote(j, m);
    }
    reveal(bytes_right);
}

/// Its buffers: the weight's, the prompt's and the block's.
proof fn lemma_round_buffers(j: nat)
    requires
        is_round_at(j),
    ensures
        buffers_right(round_event(), j),
{
    let e = round_event();
    let (r, n, o) = (par(p_rows()), par(p_before()), num(1));
    lemma_round_views();
    lemma_round_ints(j);
    assert(e.reads == round_reads() && e.writes.len() == 1 && e.writes[0] == round_writes());
    assert(written_buffer(j) == 2 && forall|b: nat|
        names_buffer(j, b) <==> b == 0 || b == 1 || b == 2);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_words_touches(1, (r, par(p_words()), 1), BlockForm::Words, BlockPart::RequestPart, b);
        lemma_words_touches(2, (r, n, 2), BlockForm::Rows, BlockPart::RequestPart, b);
        lemma_words_touches(0, (r, o, 6), BlockForm::Weight, BlockPart::Whole, b);
        lemma_words_touches(2, (r, o, 2), BlockForm::Rows, BlockPart::RequestPart, b);
        assert(view_touches(e.reads[0], b) <==> b.0 == 1);
        assert(view_touches(e.reads[1], b) <==> b.0 == 2);
        assert(view_touches(e.reads[2], b) <==> b.0 == 0);
        assert(view_touches(e.writes[0], b) <==> b.0 == 2);
    }
    assert forall|i: int, b: BufferId|
        0 <= i < e.writes.len() && #[trigger] cells_in(e.writes[i].write_units, b) implies b.0
        == written_buffer(j) by {
        lemma_words_touches(2, (r, o, 2), BlockForm::Rows, BlockPart::RequestPart, b);
    }
    lemma_words_touches(2, (r, o, 2), BlockForm::Rows, BlockPart::RequestPart, BufferId(2));
    reveal(buffers_right);
}

/// **A round of the run is its plan's event.**
proof fn lemma_round_right(j: nat)
    requires
        is_round_at(j),
    ensures
        event_right(one_d(), j),
{
    let e = round_event();
    lemma_round_ints(j);
    assert(contract_no(j) == 2 && contract_at(2) == round_contract() && round_contract().events
        == seq![e]);
    lemma_round_calls(j);
    lemma_round_facts(j);
    lemma_round_bytes(j);
    lemma_round_buffers(j);
    lemma_event_right(j, e);
}

// ---------------------------------------------------------------- The host's reads
/// The event of a host's read.
pub open spec fn read_event_of() -> AtomicEvent {
    event_of_call(launch(3, 2, None, seq![]), seq![flat(3, BlockPart::Moved, 8, false)], seq![])
}

/// It is one call without a word, which reads the outbox and writes nothing.
proof fn lemma_read_calls(j: nat)
    requires
        is_read_at(j),
    ensures
        call_right(read_event_of(), j),
{
    let (e, a) = (read_event_of(), run_args(record_of(j)));
    let l = e.launches[0];
    assert(l == launch(3, 2, None, seq![]) && l.slots.len() == 0);
    assert forall|m: Mem| #[trigger] received(l, a, m) == sent_of(j).words by {
        lemma_as_many(l, a, m);
        assert(received(l, a, m) =~= sent_of(j).words);
    }
    reveal(call_right);
}

/// Its bytes and its one buffer.
proof fn lemma_read_bytes(j: nat)
    requires
        is_read_at(j),
    ensures
        bytes_right(read_event_of(), j) && buffers_right(read_event_of(), j),
{
    let (e, k) = (read_event_of(), record_of(j));
    let (a, o, v) = (run_args(k), outbox_of(k), flat(3, BlockPart::Moved, 8, false));
    lemma_event_at(j);
    lemma_run_args(k);
    lemma_at_first_buffer_part(k, BlockPart::Moved);
    assert(loads_of(j) =~= slot_bytes(o));
    assert forall|m: Mem| #[trigger] views_footprint(m, a, e.reads) == stated_reads(j) by {
        lemma_flat_slot(m, a, 3, BlockPart::Moved, false, o);
        lemma_one_read(m, a, v);
    }
    assert forall|m: Mem| #[trigger] views_write_bytes(m, a, e.writes) == stores_of(j) by {
        assert(views_write_bytes(m, a, e.writes) =~= ISet::<Addr>::empty());
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_flat_touches(3, BlockPart::Moved, 8, false, b);
        assert(e.reads.len() == 1 && e.reads[0] == v);
        assert(view_touches(e.reads[0], b) <==> b.0 == 3);
    }
    reveal(bytes_right);
    reveal(buffers_right);
}

/// **The host's read is the plan's.**
proof fn lemma_read_right(j: nat)
    requires
        is_read_at(j),
    ensures
        event_right(one_d(), j),
{
    let e = read_event_of();
    assert(contract_no(j) == 4 && contract_at(4) == read_contract() && read_contract().events
        == seq![e]);
    lemma_read_calls(j);
    lemma_read_bytes(j);
    lemma_no_ints(e, j);
    lemma_event_right(j, e);
}

// ---------------------------------------------------------------- Frames
/// **Every buffer of every record has its slot**: at its first byte, and as long as the buffer is
/// or shorter.
proof fn lemma_frame_right(k: nat)
    requires
        k < n_records(),
    ensures
        frame_right(one_d(), k),
{
    let (q, a) = (plan_of(k), run_args(k));
    let f = one_d().plans[q as int].frame;
    lemma_block_deployment();
    lemma_run_args(k);
    assert(f == frame_at(q) && n_buffers(k) == buffers_of(q));
    assert forall|b: BufferId| b.0 < n_buffers(k) implies #[trigger] slot_bytes(
        slot_at(k, b.0),
    ).subset_of(buffer_bytes(a, f, b)) && buffer_device(f, b) == slot_row(slot_at(k, b.0)) by {
        let s = slot_at(k, b.0);
        lemma_span(a, q, b.0);
        assert(b.0 == 0 || b.0 == 1 || b.0 == 2 || b.0 == 3 || b.0 == 4);
        assert(slot_size(s) <= buffer_at(q, b.0).1 && slot_row(s) == DeviceId(buffer_at(q, b.0).0));
        assert(a.base[b] == slot_addr(s));
        assert(buffer_bytes(a, f, b) == byte_range(slot_addr(s), buffer_at(q, b.0).1 as nat));
    }
    reveal(frame_right);
}

/// **The run is one of the deployment's.**
pub proof fn lemma_runs_on()
    ensures
        runs_on(one_d()),
{
    lemma_block_deployment();
    lemma_units();
    let d = one_d();
    assert forall|x: DeviceId| #[trigger] is_host(d.devices, x) <==> x.0 == 0 || x.0 == 2 by {
        assert(x.0 < 3 ==> x.0 == 0 || x.0 == 1 || x.0 == 2);
    }
    assert forall|k: nat| k < n_records() implies d.plans[#[trigger] plan_of(k) as int].units.len()
        == n_units(k) by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
    }
    assert forall|j: nat| j < n_events() implies #[trigger] event_right(d, j) by {
        if is_round_at(j) {
            lemma_round_right(j);
        } else if is_read_at(j) {
            lemma_read_right(j);
        } else {
            lemma_copy_right(j);
        }
    }
    assert forall|k: nat| k < n_records() implies #[trigger] frame_right(d, k) by {
        lemma_frame_right(k);
    }
    assert forall|q: int, a: nat, b: nat|
        0 <= q < n_plans() && #[trigger] d.plans[q].sync.contains((a, b)) implies a < b by {
        assert(q == 0 || q == 1 || q == 2);
    }
}

} // verus!
