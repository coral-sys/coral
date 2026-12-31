//! **The run is one of the deployment's** (`plans::runs_on` of `deploy::one_d`): each of its events
//! is its plan's, with the call that was made and the bytes that were read and written, and every
//! buffer lies in its slot, whole.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::*,
    coral_spec::execution::memory::View,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::plans::*,
    super::run::*,
    super::size::*,
    super::world::*,
    vstd::arithmetic::div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound},
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
    vstd::view::View as _,
};
#[cfg(verus_keep_ghost)]
pub use super::{copies::*, copy_forms::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms and blocks
/// A number has its value at any point, arguments and memory.
pub proof fn lemma_num(m: Mem, a: Args, pt: Point, c: int)
    ensures
        eval_linear(a, pt, num(c)) == Some(c),
        eval_affine(m, a, pt, plain(num(c))) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// Number `e` of `n`, of `w` bytes each, lies inside them.
pub(crate) proof fn lemma_number_in(e: int, w: int, n: int)
    requires
        0 <= e < n && 0 < w,
    ensures
        0 <= w * e && w * e + w <= n * w,
{
    lemma_mul_nonnegative(w, e);
    lemma_mul_inequality(e + 1, n, w);
    lemma_mul_is_distributive_add_other_way(w, e, 1);
    lemma_mul_is_commutative(w, e);
    lemma_mul_basics(w);
}

/// Byte `d` of `n` numbers of `w` bytes each is in number `d / w`.
pub(crate) proof fn lemma_number_of(d: int, w: int, n: int)
    requires
        0 <= d < n * w && 0 < w,
    ensures
        0 <= d / w < n && w * (d / w) <= d < w * (d / w) + w,
{
    let q = d / w;
    lemma_div_pos_is_pos(d, w);
    lemma_fundamental_div_mod(d, w);
    lemma_mod_bound(d, w);
    if n <= q {
        lemma_mul_inequality(n, q, w);
        lemma_mul_is_commutative(w, q);
    }
}

/// The offset of a block's cell: the coordinate times the width.
pub(crate) proof fn lemma_block_offset(m: Mem, a: Args, pt: Point, width: nat)
    requires
        pt.len() == 1,
    ensures
        eval_affine(m, a, pt, plain(term(0, width as int, dim(0)))) == Some(width as int * pt[0]),
{
    let l = term(0, width as int, dim(0));
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(l.terms[0] == (width as int, dim(0)));
    assert(var_val(a, pt, dim(0)) == Some(pt[0]));
}

/// The bytes of the block's one cell at a point.
pub(crate) proof fn lemma_block_cell(m: Mem, a: Args, pt: Point, buffer: nat, width: nat, x: Addr)
    requires
        a.base.contains_key(BufferId(buffer)),
        pt.len() == 1,
    ensures
        cells_bytes(m, a, pt, seq![block_cell(buffer, width)]).contains(x) <==> x.device
            == a.base[BufferId(buffer)].device && a.base[BufferId(buffer)].offset + width as int
            * pt[0] <= x.offset < a.base[BufferId(buffer)].offset + width as int * pt[0] + width,
        !cells_reads(a, pt, seq![block_cell(buffer, width)]).contains(x),
{
    let cs = seq![block_cell(buffer, width)];
    lemma_block_offset(m, a, pt, width);
    assert(cs[0] == block_cell(buffer, width) && cs.len() == 1);
    let base = a.base[BufferId(buffer)];
    assert(cell_addr(m, a, pt, cs[0]) == Some(addr_plus(base, width as int * pt[0])));
    assert(cell_bytes(m, a, pt, cs[0]).contains(x) <==> x.device == base.device && base.offset
        + width as int * pt[0] <= x.offset < base.offset + width as int * pt[0] + width);
    if cells_bytes(m, a, pt, cs).contains(x) {
        let k = choose|k: int|
            0 <= k < cs.len() && #[trigger] cell_bytes(m, a, pt, cs[k]).contains(x);
        assert(k == 0);
    }
}

// ---------------------------------------------------------------- Calls
/// A scalar's word is its value, and there is a word for each slot.
pub(crate) proof fn lemma_scalar(
    l: Launch,
    a: Args,
    m: Mem,
    i: int,
    value: Affine,
    width: nat,
    c: int,
)
    requires
        0 <= i < l.slots.len() && l.slots[i] == (ArgSlot::Scalar { value, width }),
        eval_affine(m, a, Seq::empty(), value) == Some(c),
    ensures
        received(l, a, m).len() == l.slots.len() && received(l, a, m)[i] == SlotWord::Scalar(
            Some(c),
            width,
        ),
{
    reveal(received);
}

// ---------------------------------------------------------------- Lists of views
/// One view reads what the list of it reads.
pub(crate) proof fn lemma_one_read(m: Mem, a: Args, v: View, s: ISet<Addr>)
    requires
        view_footprint(m, a, v) == s,
    ensures
        views_footprint(m, a, seq![v]) == s,
{
    let vs = seq![v];
    assert(vs.len() == 1 && vs[0] == v);
    assert forall|x: Addr| s.contains(x) implies views_footprint(m, a, vs).contains(x) by {
        assert(view_footprint(m, a, vs[0]).contains(x));
    }
    assert(views_footprint(m, a, vs) =~= s);
}

/// Two views read what each reads.
pub(crate) proof fn lemma_two_reads(
    m: Mem,
    a: Args,
    v: View,
    v2: View,
    s: ISet<Addr>,
    s2: ISet<Addr>,
)
    requires
        view_footprint(m, a, v) == s && view_footprint(m, a, v2) == s2,
    ensures
        views_footprint(m, a, seq![v, v2]) == s.union(s2),
{
    let vs = seq![v, v2];
    assert(vs.len() == 2 && vs[0] == v && vs[1] == v2);
    assert forall|x: Addr| s.union(s2).contains(x) implies views_footprint(m, a, vs).contains(
        x,
    ) by {
        if s.contains(x) {
            assert(view_footprint(m, a, vs[0]).contains(x));
        } else {
            assert(view_footprint(m, a, vs[1]).contains(x));
        }
    }
    assert(views_footprint(m, a, vs) =~= s.union(s2));
}

/// One view writes what the list of it writes.
pub(crate) proof fn lemma_one_write(m: Mem, a: Args, v: View, s: ISet<Addr>)
    requires
        view_write_bytes(m, a, v) == s,
    ensures
        views_write_bytes(m, a, seq![v]) == s,
{
    let vs = seq![v];
    assert(vs.len() == 1 && vs[0] == v);
    assert forall|x: Addr| s.contains(x) implies views_write_bytes(m, a, vs).contains(x) by {
        assert(view_write_bytes(m, a, vs[0]).contains(x));
    }
    assert(views_write_bytes(m, a, vs) =~= s);
}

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

// ---------------------------------------------------------------- Events
/// The contract of event `j`: its number.
pub open spec fn contract_at(j: nat) -> nat {
    if j < 2 {
        j
    } else {
        2 + unit_of(j)
    }
}

/// The event of contract `c`.
pub open spec fn event_of_contract(c: nat) -> AtomicEvent {
    if c == 0 {
        fill(4)
    } else if c == 1 {
        upload(0, 4)
    } else if c == 2 {
        fill(BLOCK_WORDS as int)
    } else if c == 3 {
        upload(3, BLOCK_WORDS as int)
    } else if c == 4 {
        look_event()
    } else if c == 5 {
        pick_event()
    } else if c == 6 {
        back_contract().events[0]
    } else {
        read_contract().events[0]
    }
}

/// An event with the four parts is the run's.
proof fn lemma_event_of_parts(d: Deployment, e: AtomicEvent, j: nat)
    requires
        event_in(d, j) == e && contract_of(d, plan_of(record_of(j)), unit_of(j) as int).events.len()
            == 1,
        d.contracts.contains_key(plan_unit(d, plan_of(record_of(j)), unit_of(j) as int).contract),
        call_right(e, j) && ints_right(e, j) && bytes_right(e, j) && buffers_right(e, j),
    ensures
        event_right(d, j),
{
    reveal(call_right);
    reveal(ints_right);
    reveal(bytes_right);
    reveal(buffers_right);
    assert forall|m: Mem| #[trigger] ints_hold(e.int_post, m, run_args(record_of(j))) by {
        reveal(ints_hold);
    }
    reveal(event_right);
}

/// **An event of the run is its plan's**, once its four parts are shown of the contract's event.
proof fn lemma_event_right(j: nat)
    requires
        j < n_events(),
        call_right(event_of_contract(contract_at(j)), j) && ints_right(
            event_of_contract(contract_at(j)),
            j,
        ),
        bytes_right(event_of_contract(contract_at(j)), j) && buffers_right(
            event_of_contract(contract_at(j)),
            j,
        ),
    ensures
        event_right(one_d(), j),
{
    lemma_event_at(j);
    lemma_contract_at(j);
    lemma_contract_event(contract_at(j));
    lemma_event_of_parts(one_d(), event_of_contract(contract_at(j)), j);
}

/// `e` is a copy of one block as event `j` makes it, with its own launch.
pub open spec fn copies_as(e: AtomicEvent, j: nat) -> bool {
    let x = copy_shape(j);
    let l = e.launches[0];
    &&& e == copy_of_block(
        l,
        block_view(x.0, x.2, x.3, x.4, false),
        block_view(x.1, x.2, x.3, x.4, true),
    )
    &&& e.launches.len() == 1 && l.slots == copy_slots(x.0, x.1, copy_bytes(j))
    &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None
    &&& l.digest == sent_of(j).code && l.grid.len() == 0 && l.block.len() == 0
}

/// Event `j` is a copy: a fill, an upload or a copy to the outbox.
pub open spec fn is_copy_at(j: nat) -> bool {
    j < n_events() && unit_of(j) != 2 && unit_of(j) != 3 && unit_of(j) != 5
}

/// A copy of the blocks that `copy_shape` says, by a launch of its own, is one as event `j` makes
/// it.
pub(crate) proof fn lemma_copies_as(l: Launch, j: nat)
    requires
        ({
            let x = copy_shape(j);
            &&& l.slots == copy_slots(x.0, x.1, copy_bytes(j))
            &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None
            &&& l.digest == sent_of(j).code && l.grid.len() == 0 && l.block.len() == 0
        }),
    ensures
        ({
            let x = copy_shape(j);
            copies_as(
                copy_of_block(
                    l,
                    block_view(x.0, x.2, x.3, x.4, false),
                    block_view(x.1, x.2, x.3, x.4, true),
                ),
                j,
            )
        }),
{
    let x = copy_shape(j);
    let e = copy_of_block(
        l,
        block_view(x.0, x.2, x.3, x.4, false),
        block_view(x.1, x.2, x.3, x.4, true),
    );
    assert(e.launches.len() == 1 && e.launches[0] == l);
}

/// A fill, by its number of words: 4 for the table, `BLOCK_WORDS` for a client's block.
proof fn lemma_fill_event(j: nat, words: int)
    requires
        j == 0 && words == 4 || 2 <= j < n_events() && unit_of(j) == 0 && words == BLOCK_WORDS,
    ensures
        copies_as(fill(words), j),
{
    // Hidden: 125,446 with it, 143,186 without (dearest of four seeds).
    hide(code);
    assert(copy_shape(j) == (2nat, 1nat, words, 4nat, 0nat) && copy_bytes(j) == 4 * words);
    assert(row_of(j) == DeviceId(0) && peer_of(j) is None && sent_of(j).code == code(0xc1));
    lemma_copies_as(bare_launch(0, 0, code(0xc1), None, copy_slots(2, 1, 4 * words)), j);
}

/// An upload, to the table or to the client's block.
proof fn lemma_upload_event(j: nat, to: nat, words: int)
    requires
        j == 1 && to == 0 && words == 4 || 2 <= j < n_events() && unit_of(j) == 1 && to == 3
            && words == BLOCK_WORDS,
    ensures
        copies_as(upload(to, words), j),
{
    // Hidden: 124,465 with it, 153,828 without (dearest of four seeds).
    hide(code);
    assert(copy_shape(j) == (1nat, to, words, 4nat, 0nat) && copy_bytes(j) == 4 * words);
    assert(row_of(j) == DeviceId(1) && peer_of(j) == Some(DeviceId(0)) && sent_of(j).code == code(
        0xc0,
    ));
    lemma_copies_as(
        bare_launch(1, 1, code(0xc0), Some(DeviceId(0)), copy_slots(1, to, 4 * words)),
        j,
    );
}

/// The contract's event of a copy `j` of the run copies one block, with the event's own launch.
proof fn lemma_copy_event(j: nat)
    requires
        is_copy_at(j),
    ensures
        copies_as(event_of_contract(contract_at(j)), j),
{
    hide(copies_as);
    if unit_of(j) == 0 {
        lemma_fill_event(
            j,
            if j == 0 {
                4
            } else {
                BLOCK_WORDS as int
            },
        );
    } else if unit_of(j) == 1 {
        lemma_upload_event(
            j,
            if j == 1 {
                0
            } else {
                3
            },
            if j == 1 {
                4
            } else {
                BLOCK_WORDS as int
            },
        );
    } else {
        lemma_back_event(j);
    }
}

/// **A copy of the run is its plan's event.**
pub(crate) proof fn lemma_copy_right(j: nat)
    requires
        is_copy_at(j),
    ensures
        event_right(one_d(), j),
{
    let e = event_of_contract(contract_at(j));
    lemma_copy_event(j);
    lemma_copy_calls(e, j);
    lemma_copy_all_bytes(e, j);
    lemma_copy_buffers(e, j);
    lemma_no_ints(e, j);
    lemma_event_right(j);
}

/// The row count, or its negative, and a number.
pub(crate) proof fn lemma_row_count(a: Args, pt: Point, c: int, k: int, m: Mem)
    requires
        a.ints.contains_key(ParamId(0)),
        k == 1 || k == -1,
    ensures
        eval_affine(m, a, pt, plain(term(c, k, Var::Param(ParamId(0))))) == Some(
            if k == 1 {
                c + a.ints[ParamId(0)]
            } else {
                c - a.ints[ParamId(0)]
            },
        ),
{
    let (l, n) = (term(c, k, Var::Param(ParamId(0))), a.ints[ParamId(0)]);
    reveal_with_fuel(sum_terms, 2);
    assert(l.terms.len() == 1 && l.terms[0] == (k, Var::Param(ParamId(0))));
    assert(var_val(a, pt, Var::Param(ParamId(0))) == Some(n));
    assert(k * n == if k == 1 {
        n
    } else {
        -n
    }) by {
        lemma_mul_basics(n);
        lemma_mul_is_commutative(-1, n);
    }
    assert(sum_terms(a, pt, l.terms, 1) == Some(k * n));
    assert(sum_strides(a, pt, l.stride_terms, 0) == Some(0int));
    assert(sum_words(m, a, pt, plain(l).words, 0) == Some(0int));
}

/// A kernel's event has these parts: the buffer that it reads beside the block, with its count and
/// slot; and the buffer that it writes, with its count, width, format and slot.
pub struct KernelShape {
    /// Buffer that it reads beside the block.
    pub from: nat,
    /// How many words of 4 bytes it reads there.
    pub words: int,
    /// That buffer's slot.
    pub from_slot: nat,
    /// Buffer that it writes.
    pub to: nat,
    /// How many numbers it writes.
    pub count: int,
    /// Their width in bytes.
    pub width: nat,
    /// Their format.
    pub codec: nat,
    /// The written buffer's slot.
    pub to_slot: nat,
}

/// The lookup reads the table and writes the logits; the sampler reads the logits and writes the
/// token.
pub open spec fn kernel_shape(j: nat) -> KernelShape {
    if unit_of(j) == 2 {
        KernelShape {
            from: 0,
            words: 4,
            from_slot: 16,
            to: 6,
            count: 2 * ROWS,
            width: 4,
            codec: 0,
            to_slot: 19,
        }
    } else {
        KernelShape {
            from: 6,
            words: 2 * ROWS,
            from_slot: 19,
            to: 4,
            count: ROWS as int,
            width: 8,
            codec: 1,
            to_slot: 18,
        }
    }
}

/// Event `j` is a kernel's.
pub open spec fn is_kernel_at(j: nat) -> bool {
    j < n_events() && (unit_of(j) == 2 || unit_of(j) == 3)
}

/// `e` has the parts of event `j`'s kernel.
pub open spec fn kernel_as(e: AtomicEvent, j: nat) -> bool {
    let x = kernel_shape(j);
    let one = plain(num(1));
    let l = e.launches[0];
    &&& e.launches.len() == 1 && l.slots == seq![start_of(x.from), start_of(3), start_of(x.to)]
    &&& l.device == DeviceId(1) && l.peer is None && l.comm is None && l.digest == sent_of(j).code
    &&& l.grid == seq![one, one, one] && l.block == seq![one, one, one]
    &&& e.preds.len() == 0 && e.int_post.len() == 0 && e.int_pre == seq![
        rows_bounded(ROWS as int, -1),
        rows_bounded(-1, 1),
    ]
    &&& e.reads == seq![
        block_view(x.from, x.words, 4, 0, false),
        block_view(3, BLOCK_WORDS as int, 4, 0, false),
    ]
    &&& e.writes == seq![block_view(x.to, x.count, x.width, x.codec, true)]
}

/// The lookup's event has the parts of unit 2.
proof fn lemma_look_as(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 2,
    ensures
        kernel_as(look_event(), j),
{
}

/// The sampler's event has the parts of unit 3.
proof fn lemma_pick_as(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 3,
    ensures
        kernel_as(pick_event(), j),
{
}

/// So the kernel's event has them.
proof fn lemma_kernel_event(j: nat)
    requires
        is_kernel_at(j),
    ensures
        kernel_as(event_of_contract(contract_at(j)), j),
{
    if unit_of(j) == 2 {
        lemma_look_as(j);
    } else {
        lemma_pick_as(j);
    }
}

/// **The kernel's facts before it hold**: the record has a step at least, and no more than there is
/// room for.
proof fn lemma_rows_fit(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        ints_right(e, j),
{
    lemma_run_args(record_of(j));
    lemma_event_at(j);
    lemma_bounds_hold(run_args(record_of(j)), e.int_pre);
    reveal(ints_right);
}

/// The three buffers of the kernel lie at the slots that the run says.
proof fn lemma_kernel_places(j: nat)
    requires
        is_kernel_at(j),
    ensures
        ({
            let (a, x) = (run_args(record_of(j)), kernel_shape(j));
            &&& a.base.contains_key(BufferId(x.from)) && a.base[BufferId(x.from)] == slot_addr(
                x.from_slot,
            )
            &&& a.base.contains_key(BufferId(3)) && a.base[BufferId(3)] == slot_addr(17)
            &&& a.base.contains_key(BufferId(x.to)) && a.base[BufferId(x.to)] == slot_addr(
                x.to_slot,
            )
            &&& a.ints.contains_key(ParamId(0)) && 1 <= a.ints[ParamId(0)] <= ROWS
        }),
        stated_reads(j) == slot_bytes(kernel_shape(j).from_slot).union(slot_bytes(17)) && stores_of(
            j,
        ) == slot_bytes(kernel_shape(j).to_slot),
{
    lemma_event_at(j);
    lemma_run_args(record_of(j));
    assert(loads_of(j) =~= slot_bytes(kernel_shape(j).from_slot).union(slot_bytes(17)));
}

/// A shape of three ones.
pub(crate) proof fn lemma_ones(m: Mem, a: Args)
    ensures
        dims_eval(m, a, seq![plain(num(1)), plain(num(1)), plain(num(1))], unit_shape()),
{
    hide(eval_affine);
    lemma_num(m, a, Seq::empty(), 1);
}

/// The words of the kernel's call.
proof fn lemma_kernel_words(e: AtomicEvent, j: nat, m: Mem)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        received(e.launches[0], run_args(record_of(j)), m) == sent_of(j).words,
{
    // Hidden: 462,034 with it, 441,692 without (dearest of four seeds).
    hide(eval_affine);
    let (l, a, x) = (e.launches[0], run_args(record_of(j)), kernel_shape(j));
    lemma_kernel_places(j);
    lemma_pointer(l, a, m, 0, x.from, x.from_slot);
    lemma_pointer(l, a, m, 1, 3, 17);
    lemma_pointer(l, a, m, 2, x.to, x.to_slot);
    assert(received(l, a, m).len() == 3) by {
        reveal(received);
    }
    assert(received(l, a, m) =~= sent_of(j).words);
}

/// The kernel's call.
proof fn lemma_kernel_calls(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        call_right(e, j),
{
    let a = run_args(record_of(j));
    let l = e.launches[0];
    assert forall|m: Mem| #[trigger]
        received(l, a, m) == sent_of(j).words && dims_eval(m, a, l.grid, sent_of(j).grid)
            && dims_eval(m, a, l.block, sent_of(j).block) by {
        lemma_kernel_words(e, j, m);
        lemma_ones(m, a);
    }
    reveal(call_right);
}

/// The kernel's bytes: it reads its first buffer and the client's block, and writes its last.
proof fn lemma_kernel_bytes(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        bytes_right(e, j),
{
    let (a, x) = (run_args(record_of(j)), kernel_shape(j));
    lemma_kernel_places(j);
    let (v, v2, v3) = (
        block_view(x.from, x.words, 4, 0, false),
        block_view(3, BLOCK_WORDS as int, 4, 0, false),
        block_view(x.to, x.count, x.width, x.codec, true),
    );
    assert forall|m: Mem|
        views_footprint(m, a, e.reads) == stated_reads(j) && views_write_bytes(m, a, e.writes)
            == stores_of(j) by {
        lemma_block(m, a, x.from, x.words, 4, 0, false, x.from_slot);
        lemma_block(m, a, 3, BLOCK_WORDS as int, 4, 0, false, 17);
        lemma_block(m, a, x.to, x.count, x.width, x.codec, true, x.to_slot);
        lemma_two_reads(m, a, v, v2, slot_bytes(x.from_slot), slot_bytes(17));
        lemma_one_write(m, a, v3, slot_bytes(x.to_slot));
    }
    reveal(bytes_right);
}

/// The kernel's buffers.
proof fn lemma_kernel_buffers(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        buffers_right(e, j),
{
    let x = kernel_shape(j);
    let (v, v2, v3) = (
        block_view(x.from, x.words, 4, 0, false),
        block_view(3, BLOCK_WORDS as int, 4, 0, false),
        block_view(x.to, x.count, x.width, x.codec, true),
    );
    assert(written_buffer(j) == x.to && forall|b: nat|
        names_buffer(j, b) <==> b == x.from || b == 3 || b == x.to);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_block_touches(x.from, x.words, 4, 0, false, b);
        lemma_block_touches(3, BLOCK_WORDS as int, 4, 0, false, b);
        lemma_block_touches(x.to, x.count, x.width, x.codec, true, b);
        assert(e.reads[0] == v && e.reads[1] == v2 && e.writes[0] == v3);
        if b.0 == x.from {
            assert(view_touches(e.reads[0], b));
        }
        if b.0 == 3 {
            assert(view_touches(e.reads[1], b));
        }
        if b.0 == x.to {
            assert(view_touches(e.writes[0], b));
        }
    }
    assert forall|i: int, b: BufferId|
        0 <= i < e.writes.len() && #[trigger] cells_in(e.writes[i].write_units, b) implies b.0
        == written_buffer(j) by {
        lemma_block_touches(x.to, x.count, x.width, x.codec, true, b);
    }
    lemma_block_touches(x.to, x.count, x.width, x.codec, true, BufferId(x.to));
    reveal(buffers_right);
}

/// **The kernel's event is the plan's.**
pub(crate) proof fn lemma_kernel_right(j: nat)
    requires
        is_kernel_at(j),
    ensures
        event_right(one_d(), j),
{
    let e = event_of_contract(contract_at(j));
    lemma_kernel_event(j);
    lemma_kernel_calls(e, j);
    lemma_kernel_bytes(e, j);
    lemma_kernel_buffers(e, j);
    lemma_rows_fit(e, j);
    lemma_event_right(j);
}

/// **The host's read is the plan's**: it names no memory in its call, reads the outbox and writes
/// nothing.
pub(crate) proof fn lemma_read_right(j: nat)
    requires
        j < n_events(),
        unit_of(j) == 5,
    ensures
        event_right(one_d(), j),
{
    lemma_read_is_event(j);
    lemma_read_calls(j);
    lemma_read_bytes(j);
    lemma_no_ints(read_contract().events[0], j);
    lemma_event_right(j);
}

// ---------------------------------------------------------------- Frames
/// Each plan has buffers 0 to the last of its list, each one allocation of one size on one row.
pub proof fn lemma_plan_frame(k: nat)
    requires
        k < n_records(),
    ensures
        ({
            let f = one_d().plans[plan_of(k) as int].frame;
            &&& forall|b: BufferId| #[trigger] f.buffers.contains_key(b) <==> b.0 < n_buffers(k)
            &&& forall|b: BufferId|
                b.0 < n_buffers(k) ==> #[trigger] f.buffers[b] == (BufferFrame {
                    alloc: AllocId(b.0),
                    first: 0,
                    count: 1,
                })
            &&& forall|a: AllocId| #[trigger] f.allocs.contains_key(a) <==> a.0 < n_buffers(k)
            &&& forall|a: AllocId|
                a.0 < n_buffers(k) ==> #[trigger] f.allocs[a] == alloc_of(
                    slot_row(slot_at(k, a.0)).0,
                    slot_size(slot_at(k, a.0)) as int,
                )
            &&& k == 0 ==> forall|p: ParamId| !#[trigger] f.params.contains_key(p)
            &&& k > 0 ==> forall|p: ParamId|
                (#[trigger] f.params.contains_key(p) <==> p.0 < 1) && (p.0 < 1 ==> f.params[p] == (
                ParamRange { lo: 1, hi: ROWS as int }))
        }),
{
    hide(one_d);
    lemma_parts();
    let f = one_d().plans[plan_of(k) as int].frame;
    assert forall|a: AllocId| a.0 < n_buffers(k) implies #[trigger] f.allocs[a] == alloc_of(
        slot_row(slot_at(k, a.0)).0,
        slot_size(slot_at(k, a.0)) as int,
    ) by {
        assert(a.0 == 0 || a.0 == 1 || a.0 == 2 || a.0 == 3 || a.0 == 4 || a.0 == 5 || a.0 == 6);
    }
}

} // verus!
