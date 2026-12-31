//! **The copies and the host's read are the plan's events**, and what the run reads of the
//! deployment (`lemma_runs_on`), from what `fits` says of the kernels and `copy_forms` of how the
//! plans cut their copies and lay out their memory: one text for each example.
#[cfg(verus_keep_ghost)]
use super::{copy_forms::*, fits::*};
#[cfg(verus_keep_ghost)]
use super::stated::{decides, lemma_decider_meets};
#[cfg(verus_keep_ghost)]
use crate::fits::{lemma_number_in, lemma_number_of};
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::*, coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*, coral_spec::execution::memory::View,
    coral_spec::execution::run::*, super::deploy::*, super::plan_numbers::*, super::plans::*,
    super::run::*, super::world::*, vstd::view::View as _,
};
use vstd::prelude::*;

verus! {

/// The points of a block are its numbers.
pub(crate) proof fn lemma_block_point(m: Mem, a: Args, v: View, count: int, pt: Point)
    requires
        v.rank == 1 && v.bounds == seq![num(count)] && v.guards.len() == 0,
    ensures
        in_box(a, pt, v.rank, v.bounds) <==> pt.len() == 1 && 0 <= pt[0] < count,
        point_ok(m, a, v, pt) <==> pt.len() == 1 && 0 <= pt[0] < count,
{
    lemma_num(m, a, pt, count);
    assert(v.bounds[0] == num(count));
    if pt.len() == 1 && 0 <= pt[0] < count {
        assert forall|k: int|
            #![trigger eval_linear(a, pt, v.bounds[k])]
            0 <= k < 1 implies match eval_linear(a, pt, v.bounds[k]) {
            Some(b) => 0 <= pt[k] < b,
            None => false,
        } by {
            assert(k == 0);
        }
    }
    if in_box(a, pt, v.rank, v.bounds) {
        assert(eval_linear(a, pt, v.bounds[0]) == Some(count));
    }
}

/// **A block is `count` numbers from its buffer's first byte on**, read or written, at any memory.
/// `k` is the slot that the buffer lies in.
pub(crate) proof fn lemma_block(
    m: Mem,
    a: Args,
    buffer: nat,
    count: int,
    width: nat,
    codec: nat,
    write: bool,
    k: nat,
)
    requires
        a.base.contains_key(BufferId(buffer)) && a.base[BufferId(buffer)] == slot_addr(k),
        is_slot(k),
        0 < width,
        0 <= count && count * width == slot_size(k),
    ensures
        view_footprint(m, a, block_view(buffer, count, width, codec, write)) == slot_bytes(k),
        write ==> view_write_bytes(m, a, block_view(buffer, count, width, codec, write))
            == slot_bytes(k),
{
    let v = block_view(buffer, count, width, codec, write);
    let base = slot_addr(k);
    assert forall|x: Addr| #[trigger] slot_bytes(k).contains(x) implies view_footprint(
        m,
        a,
        v,
    ).contains(x) && (write ==> view_write_bytes(m, a, v).contains(x)) by {
        let pt: Point = seq![(x.offset - base.offset) / width as int];
        lemma_number_of(x.offset - base.offset, width as int, count);
        assert(pt.len() == 1 && 0 <= pt[0] < count && width as int * pt[0] <= x.offset - base.offset
            < width as int * pt[0] + width);
        lemma_block_point(m, a, v, count, pt);
        lemma_block_cell(m, a, pt, buffer, width, x);
        assert(in_box(a, pt, v.rank, v.bounds) && guards_hold(m, a, pt, v.guards));
        assert(point_ok(m, a, v, pt));
    }
    assert forall|x: Addr| #[trigger] view_footprint(m, a, v).contains(x) implies slot_bytes(
        k,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(a, pt, v.rank, v.bounds) && (guards_reads(a, pt, v.guards).contains(x)
                || cells_reads(a, pt, v.cells).contains(x) || cells_reads(
                a,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m, a, pt, v.guards) && cells_bytes(
                m,
                a,
                pt,
                v.cells,
            ).contains(x)));
        lemma_block_point(m, a, v, count, pt);
        lemma_block_cell(m, a, pt, buffer, width, x);
        assert(!guards_reads(a, pt, v.guards).contains(x));
        lemma_number_in(pt[0], width as int, count);
    }
    assert(view_footprint(m, a, v) =~= slot_bytes(k));
    if write {
        assert forall|x: Addr| #[trigger] view_write_bytes(m, a, v).contains(x) implies slot_bytes(
            k,
        ).contains(x) by {
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, a, v, pt) && cells_bytes(m, a, pt, v.write_units).contains(x);
            lemma_block_point(m, a, v, count, pt);
            lemma_block_cell(m, a, pt, buffer, width, x);
            assert(view_footprint(m, a, v).contains(x));
        }
        assert(view_write_bytes(m, a, v) =~= slot_bytes(k));
    }
}

/// A block touches its buffer alone.
pub(crate) proof fn lemma_block_touches(
    buffer: nat,
    count: int,
    width: nat,
    codec: nat,
    write: bool,
    b: BufferId,
)
    ensures
        view_touches(block_view(buffer, count, width, codec, write), b) <==> b == BufferId(buffer),
        cells_in(block_view(buffer, count, width, codec, write).write_units, b) <==> write && b
            == BufferId(buffer),
{
    let v = block_view(buffer, count, width, codec, write);
    assert(v.cells[0].buffer == BufferId(buffer) && v.cells.len() == 1);
    if write {
        assert(v.write_units[0].buffer == BufferId(buffer));
    }
}

/// A pointer to a buffer's first byte is the address of its slot.
pub(crate) proof fn lemma_pointer(l: Launch, a: Args, m: Mem, i: int, b: nat, k: nat)
    requires
        0 <= i < l.slots.len() && l.slots[i] == start_of(b),
        a.base.contains_key(BufferId(b)) && a.base[BufferId(b)] == slot_addr(k),
    ensures
        received(l, a, m)[i] == at_slot(k),
{
    reveal(received);
    lemma_num(m, a, Seq::empty(), 0);
}

/// What a copy's call receives.
pub(crate) proof fn lemma_copy_call(
    l: Launch,
    a: Args,
    m: Mem,
    from: nat,
    to: nat,
    bytes: int,
    kf: nat,
    kt: nat,
)
    requires
        l.slots == copy_slots(from, to, bytes),
        a.base.contains_key(BufferId(from)) && a.base[BufferId(from)] == slot_addr(kf),
        a.base.contains_key(BufferId(to)) && a.base[BufferId(to)] == slot_addr(kt),
    ensures
        received(l, a, m) == seq![at_slot(kf), at_slot(kt), SlotWord::Scalar(Some(bytes), 8)],
{
    hide(eval_affine);
    lemma_num(m, a, Seq::empty(), bytes);
    lemma_pointer(l, a, m, 0, from, kf);
    lemma_pointer(l, a, m, 1, to, kt);
    lemma_scalar(l, a, m, 2, plain(num(bytes)), 8, bytes);
    assert(received(l, a, m) =~= seq![at_slot(kf), at_slot(kt), SlotWord::Scalar(Some(bytes), 8)]);
}

/// It names the buffers that the run says.
#[verifier::opaque]
pub open spec fn buffers_right(e: AtomicEvent, j: nat) -> bool {
    &&& forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0)
    &&& forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) ==> b.0
            == written_buffer(j)
    &&& unit_of(j) != 5 ==> e.writes.len() > 0 && cells_in(
        e.writes[0].write_units,
        BufferId(written_buffer(j)),
    )
}

/// An event that states nothing before it.
pub(crate) proof fn lemma_no_ints(e: AtomicEvent, j: nat)
    requires
        e.int_pre.len() == 0,
    ensures
        ints_right(e, j),
{
    reveal(ints_right);
}

/// A copy of a block between two buffers, whose slots are `kf` and `kt`.
pub(crate) proof fn lemma_copy_bytes(
    m: Mem,
    a: Args,
    from: nat,
    to: nat,
    count: int,
    width: nat,
    codec: nat,
    kf: nat,
    kt: nat,
    l: Launch,
)
    requires
        a.base.contains_key(BufferId(from)) && a.base[BufferId(from)] == slot_addr(kf) && is_slot(
            kf,
        ),
        a.base.contains_key(BufferId(to)) && a.base[BufferId(to)] == slot_addr(kt) && is_slot(kt),
        0 < width,
        0 <= count && count * width == slot_size(kf) && slot_size(kf) == slot_size(kt),
    ensures
        ({
            let e = copy_of_block(
                l,
                block_view(from, count, width, codec, false),
                block_view(to, count, width, codec, true),
            );
            views_footprint(m, a, e.reads) == slot_bytes(kf) && views_write_bytes(m, a, e.writes)
                == slot_bytes(kt)
        }),
{
    lemma_block(m, a, from, count, width, codec, false, kf);
    lemma_block(m, a, to, count, width, codec, true, kt);
    lemma_one_read(m, a, block_view(from, count, width, codec, false), slot_bytes(kf));
    lemma_one_write(m, a, block_view(to, count, width, codec, true), slot_bytes(kt));
}

/// **The deployment's parts**, for the proofs that then keep it closed: unfolding it whole costs
/// each of them more than its own work.
// verus-lint: allow(spinoff-prover-cap): rlimit 1.23M -> 258k; the deployment unfolds whole, nothing to split
#[verifier::spinoff_prover]
pub proof fn lemma_parts()
    ensures
        one_d().devices == one_devices() && one_d().reference_graph == one_graph() && one_d().cert
            == one_cert(),
        one_d().plans.len() == 2 && one_d().plans[LOAD_PLAN as int] == load_execution_plan()
            && one_d().plans[TOKEN_PLAN as int] == token_execution_plan(),
        forall|c: ContractId| #[trigger] one_d().contracts.contains_key(c) <==> c.0 < 8,
        forall|c: ContractId|
            c.0 < 8 ==> #[trigger] one_d().contracts[c] == one_contracts()[c.0 as int],
{
    hide(load_execution_plan);
    hide(token_execution_plan);
    hide(one_contracts);
}

/// The contract of each unit.
pub(crate) proof fn lemma_unit_contracts()
    ensures
        load_execution_plan().units.len() == 2 && forall|u: int|
            0 <= u < 2 ==> (#[trigger] load_execution_plan().units[u]).contract == ContractId(
                unit_contract(LOAD_PLAN as nat, u as nat),
            ),
        token_execution_plan().units.len() == 6 && forall|u: int|
            0 <= u < 6 ==> (#[trigger] token_execution_plan().units[u]).contract == ContractId(
                unit_contract(TOKEN_PLAN as nat, u as nat),
            ),
{
    let (ls, us) = (load_execution_plan().units, token_execution_plan().units);
    assert forall|u: int| 0 <= u < 2 implies (#[trigger] ls[u]).contract == ContractId(
        unit_contract(LOAD_PLAN as nat, u as nat),
    ) by {
        assert(u == 0 || u == 1);
    }
    assert forall|u: int| 0 <= u < 6 implies (#[trigger] us[u]).contract == ContractId(
        unit_contract(TOKEN_PLAN as nat, u as nat),
    ) by {
        assert(u == 0 || u == 1 || u == 2 || u == 3 || u == 4 || u == 5);
    }
}

/// The contract of unit `u` of plan `q`.
pub(crate) proof fn lemma_unit_contract(q: nat, u: nat)
    requires
        q == LOAD_PLAN && u < 2 || q == TOKEN_PLAN && u < 6,
    ensures
        ({
            let c = unit_contract(q, u);
            &&& plan_unit(one_d(), q, u as int).contract == ContractId(c)
                && one_d().contracts.contains_key(ContractId(c))
            &&& contract_of(one_d(), q, u as int) == one_contracts()[c as int]
        }),
{
    lemma_parts();
    lemma_unit_contracts();
}

/// Its event in the deployment, its unit's contract, and that there is one.
pub proof fn lemma_contract_at(j: nat)
    requires
        j < n_events(),
    ensures
        event_in(one_d(), j) == one_contracts()[contract_at(j) as int].events[0],
        contract_of(one_d(), plan_of(record_of(j)), unit_of(j) as int)
            == one_contracts()[contract_at(j) as int],
        one_d().contracts.contains_key(
            plan_unit(one_d(), plan_of(record_of(j)), unit_of(j) as int).contract,
        ),
{
    lemma_event_at(j);
    lemma_unit_contract(plan_of(record_of(j)), unit_of(j));
}

/// Each contract has that one event.
pub proof fn lemma_contract_event(c: nat)
    requires
        c < 8,
    ensures
        one_contracts()[c as int].events.len() == 1 && one_contracts()[c as int].events[0]
            == event_of_contract(c),
{
    lemma_contract_list();
    assert(c == 0 || c == 1 || c == 2 || c == 3 || c == 4 || c == 5 || c == 6 || c == 7);
}

/// How many bytes it copies: the slot that it writes, whole.
pub open spec fn copy_bytes(j: nat) -> int {
    slot_size(writes_slot(j)->0) as int
}

/// Where a copy's two buffers lie: whole slots of one size, the ones that the run says.
pub(crate) proof fn lemma_copy_places(j: nat)
    requires
        is_copy_at(j),
    ensures
        ({
            let (x, k) = (copy_shape(j), record_of(j));
            let (a, kf, kt) = (run_args(k), slot_at(k, x.0), slot_at(k, x.1));
            &&& a.base.contains_key(BufferId(x.0)) && a.base[BufferId(x.0)] == slot_addr(kf)
                && is_slot(kf)
            &&& a.base.contains_key(BufferId(x.1)) && a.base[BufferId(x.1)] == slot_addr(kt)
                && is_slot(kt)
            &&& (x.3 == 1 || x.3 == 4 || x.3 == 8) && 0 <= x.2 && x.2 * x.3 == slot_size(kf)
                && slot_size(kf) == slot_size(kt)
            &&& kf == copies_from(j) && writes_slot(j) == Some(kt)
            &&& stated_reads(j) == slot_bytes(kf) && stores_of(j) == slot_bytes(kt)
        }),
{
    lemma_event_at(j);
    lemma_run_args(record_of(j));
    let kf = slot_at(record_of(j), copy_shape(j).0);
    if !is_upload_at(j) {
        assert(loads_of(j) =~= slot_bytes(kf));
    }
}

/// Its call.
pub(crate) proof fn lemma_copy_calls(e: AtomicEvent, j: nat)
    requires
        is_copy_at(j) && copies_as(e, j),
    ensures
        call_right(e, j),
{
    let (x, k) = (copy_shape(j), record_of(j));
    let a = run_args(k);
    lemma_copy_places(j);
    assert forall|m: Mem| #[trigger]
        received(e.launches[0], a, m) == sent_of(j).words && dims_eval(
            m,
            a,
            e.launches[0].grid,
            sent_of(j).grid,
        ) && dims_eval(m, a, e.launches[0].block, sent_of(j).block) by {
        lemma_copy_call(
            e.launches[0],
            a,
            m,
            x.0,
            x.1,
            copy_bytes(j),
            slot_at(k, x.0),
            slot_at(k, x.1),
        );
    }
    reveal(call_right);
}

/// Its bytes.
pub(crate) proof fn lemma_copy_all_bytes(e: AtomicEvent, j: nat)
    requires
        is_copy_at(j) && copies_as(e, j),
    ensures
        bytes_right(e, j),
{
    let (x, k) = (copy_shape(j), record_of(j));
    let a = run_args(k);
    lemma_copy_places(j);
    assert forall|m: Mem|
        views_footprint(m, a, e.reads) == stated_reads(j) && views_write_bytes(m, a, e.writes)
            == stores_of(j) by {
        lemma_copy_bytes(
            m,
            a,
            x.0,
            x.1,
            x.2,
            x.3,
            x.4,
            slot_at(k, x.0),
            slot_at(k, x.1),
            e.launches[0],
        );
    }
    reveal(bytes_right);
}

/// Its buffers.
pub(crate) proof fn lemma_copy_buffers(e: AtomicEvent, j: nat)
    requires
        is_copy_at(j) && copies_as(e, j),
    ensures
        buffers_right(e, j),
{
    let x = copy_shape(j);
    let (v, v2) = (block_view(x.0, x.2, x.3, x.4, false), block_view(x.1, x.2, x.3, x.4, true));
    assert(e.reads == seq![v] && e.writes == seq![v2]);
    assert(x.1 == written_buffer(j) && forall|b: nat| names_buffer(j, b) <==> b == x.0 || b == x.1);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_block_touches(x.0, x.2, x.3, x.4, false, b);
        lemma_block_touches(x.1, x.2, x.3, x.4, true, b);
        assert(e.reads[0] == v && e.writes[0] == v2);
        if b.0 == x.0 {
            assert(view_touches(e.reads[0], b));
        }
        if b.0 == x.1 {
            assert(view_touches(e.writes[0], b));
        }
    }
    assert forall|i: int, b: BufferId|
        0 <= i < e.writes.len() && #[trigger] cells_in(e.writes[i].write_units, b) implies b.0
        == written_buffer(j) by {
        lemma_block_touches(x.1, x.2, x.3, x.4, true, b);
    }
    lemma_block_touches(x.1, x.2, x.3, x.4, true, BufferId(x.1));
    reveal(buffers_right);
}

/// The host's read is one call without a word, which reads the outbox and writes nothing.
pub(crate) proof fn lemma_read_is_event(j: nat)
    requires
        j < n_events() && unit_of(j) == 5,
    ensures
        ({
            let (e, x) = (read_contract().events[0], read_form());
            &&& e.launches.len() == 1 && e.launches[0] == bare_launch(
                x.0,
                2,
                code(0xc2),
                None,
                Seq::empty(),
            )
            &&& e.preds.len() == 0 && e.int_pre.len() == 0 && e.int_post.len() == 0
            &&& e.reads == seq![block_view(OUTBOX as nat, x.1, x.2, x.3, false)] && e.writes
                == Seq::<View>::empty()
            &&& event_of_contract(contract_at(j)) == e
        }),
{
}

/// Its call.
pub(crate) proof fn lemma_read_calls(j: nat)
    requires
        j < n_events() && unit_of(j) == 5,
    ensures
        call_right(read_contract().events[0], j),
{
    let e = read_contract().events[0];
    let a = run_args(record_of(j));
    lemma_read_is_event(j);
    assert forall|m: Mem| #[trigger] received(e.launches[0], a, m) == sent_of(j).words by {
        reveal(received);
        assert(received(e.launches[0], a, m) =~= sent_of(j).words);
    }
    reveal(call_right);
}

/// Its bytes and its one buffer.
pub(crate) proof fn lemma_read_bytes(j: nat)
    requires
        j < n_events() && unit_of(j) == 5,
    ensures
        bytes_right(read_contract().events[0], j) && buffers_right(read_contract().events[0], j),
{
    let e = read_contract().events[0];
    let a = run_args(record_of(j));
    let o = outbox_of(record_of(j));
    let x = read_form();
    let v = block_view(OUTBOX as nat, x.1, x.2, x.3, false);
    lemma_event_at(j);
    lemma_run_args(record_of(j));
    lemma_read_is_event(j);
    assert(loads_of(j) =~= slot_bytes(o));
    assert forall|m: Mem|
        views_footprint(m, a, e.reads) == stated_reads(j) && views_write_bytes(m, a, e.writes)
            == stores_of(j) by {
        lemma_block(m, a, OUTBOX as nat, x.1, x.2, x.3, false, o);
        lemma_one_read(m, a, v, slot_bytes(o));
        assert(views_write_bytes(m, a, e.writes) =~= ISet::<Addr>::empty());
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_block_touches(OUTBOX as nat, x.1, x.2, x.3, false, b);
        assert(e.reads[0] == v);
        if b.0 == OUTBOX {
            assert(view_touches(e.reads[0], b));
        }
    }
    reveal(bytes_right);
    reveal(buffers_right);
}

/// The deployment's devices: the first and the third are of the host.
proof fn lemma_devices_run()
    ensures
        one_d().devices.len() == 3 && forall|x: DeviceId| #[trigger]
            is_host(one_d().devices, x) <==> x.0 == 0 || x.0 == 2,
{
    hide(one_d);
    lemma_parts();
    lemma_unit_contracts();
    let d = one_d();
    assert forall|x: DeviceId| #[trigger] is_host(d.devices, x) <==> x.0 == 0 || x.0 == 2 by {
        assert(x.0 < 3 ==> x.0 == 0 || x.0 == 1 || x.0 == 2);
    }
}

/// Each record's plan has its units.
proof fn lemma_plans_run()
    ensures
        one_d().plans.len() == n_plans() && forall|k: nat|
            k < n_records() ==> one_d().plans[#[trigger] plan_of(k) as int].units.len() == n_units(
                k,
            ),
{
    hide(one_d);
    lemma_parts();
    lemma_unit_contracts();
}

/// Each event is its plan's.
proof fn lemma_events_run()
    ensures
        forall|j: nat| j < n_events() ==> #[trigger] event_right(one_d(), j),
{
    hide(one_d);
    let d = one_d();
    assert forall|j: nat| j < n_events() implies #[trigger] event_right(d, j) by {
        lemma_event_at(j);
        if unit_of(j) == 2 || unit_of(j) == 3 {
            lemma_kernel_right(j);
        } else if unit_of(j) == 5 {
            lemma_read_right(j);
        } else {
            lemma_copy_right(j);
        }
    }
}

/// Each record's frame is its plan's.
proof fn lemma_frames_run()
    ensures
        forall|k: nat| k < n_records() ==> #[trigger] frame_right(one_d(), k),
{
    hide(one_d);
    let d = one_d();
    assert forall|k: nat| k < n_records() implies #[trigger] frame_right(d, k) by {
        lemma_frame_right(k);
    }
}

/// A unit waits for earlier ones alone.
proof fn lemma_waits_go_back()
    ensures
        forall|q: int, a: nat, b: nat|
            0 <= q < n_plans() && #[trigger] one_d().plans[q].sync.contains((a, b)) ==> a < b,
{
    hide(one_d);
    lemma_parts();
    lemma_unit_contracts();
}

/// An event that decides by a word waits for the one before it, of its own record and on the card.
proof fn lemma_decider_waits(j: nat)
    requires
        j < n_events(),
    ensures
        decides(j) ==> {
            let i = (j - 1) as nat;
            &&& j > 0 && record_of(i) == record_of(j) && unit_of(i) + 1 == unit_of(j)
            &&& row_of(i) == DeviceId(1) && row_of(j) == DeviceId(1)
            &&& one_d().plans[plan_of(record_of(j)) as int].sync.contains((unit_of(i), unit_of(j)))
        },
{
    hide(one_d);
    if decides(j) {
        lemma_event_at(j);
        lemma_event_at((j - 1) as nat);
        lemma_parts();
    }
}

/// So each of them waits for the event that writes that word.
proof fn lemma_deciders_wait()
    ensures
        forall|j: nat| j < n_events() && #[trigger] decides(j) ==> waits_for_last(one_d(), j),
{
    hide(one_d);
    let d = one_d();
    lemma_events_run();
    assert forall|j: nat| j < n_events() && #[trigger] decides(j) implies waits_for_last(d, j) by {
        assert(event_right(d, (j - 1) as nat) && event_right(d, j));
        lemma_decider_waits(j);
        lemma_decider_meets(j);
    }
}

/// **The run is one of the deployment's.**
pub proof fn lemma_runs_on()
    ensures
        runs_on(one_d()),
{
    hide(one_d);
    lemma_devices_run();
    lemma_plans_run();
    lemma_events_run();
    lemma_frames_run();
    lemma_waits_go_back();
    lemma_deciders_wait();
}

} // verus!
