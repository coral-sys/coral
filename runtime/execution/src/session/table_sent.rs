//! **A record of the update plan writes its run to the run's place in the table**
//! (`lemma_run_call`). This follows from what the plan's launches say of a run
//! (`table_open::run_copy`), at the arguments of a record that sends one. The upload on each
//! GPU, as it was submitted (`copy_right`), copies the run's bytes from the slot to the run's own
//! place in that GPU's table, and nothing else.
//!
//! That the slot holds the run's bytes when the upload begins is not shown here; it follows from
//! the slot order.
//!
//! The lemma is about the copy on one GPU. A plan has one for each GPU, each with its own upload,
//! so a caller uses the lemma once per GPU. The call in its premise is the one that the session
//! keeps for every record (`works_planned`, whose `built_item` for the upload's item gives
//! `copy_right` at the record's own arguments).
#[cfg(verus_keep_ghost)]
use crate::session::control::built::copy_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_launches_on_range;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    table_open::{contract_at, ints_opened, run_copy, run_ints, update_opened, UpdatePlan},
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::{dst_at, evaluates_to, moves, staged_copy};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::{input_bounds_ok, lemma_bounds_unit},
    data::{AffineData, ArgData, DeploymentData, EventData, LaunchData},
    facts::lemma_event_den,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{
    copy::{
        copies_ok,
        host::lemma_copy_slots,
        lemma_upload_den,
        meets::{
            named::{lemma_copy_reads_named, lemma_copy_writes_named},
            plan::lemma_copy_planned,
        },
        upload_in,
    },
    devices::{lemma_contract_den, lemma_unit_contract},
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, packs, Backend, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, contract_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{views_footprint, views_write_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, byte_range, eval_affine, sum_words, Args, BufferId, DeviceId, Mem, ParamId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{launches_on, received, SlotWord};
use vstd::prelude::*;

verus! {

/// The three arguments of a copy's launch under the arguments `v`: two pointers at `x` and `y`
/// bytes, and a count of `n`.
#[verifier::opaque]
spec fn copy_terms(l: LaunchData, v: Args, x: int, y: int, n: int) -> bool {
    let a = l.args@;
    a.len() == 3 && match (a[0], a[1], a[2]) {
        (
            ArgData::Ptr { offset: p, .. },
            ArgData::Ptr { offset: q, .. },
            ArgData::Scalar { value: k, .. },
        ) => evaluates_to(v, p, x) && evaluates_to(v, q, y) && evaluates_to(v, k, n),
        _ => false,
    }
}

/// An affine term that reads no memory has the value of its linear part.
proof fn lemma_no_words(m: Mem, v: Args, a: AffineData, n: int)
    requires
        evaluates_to(v, a, n),
    ensures
        eval_affine(m, v, Seq::empty(), a.den()) == Some(n),
{
    reveal_with_fuel(sum_words, 1);
    assert(a.den().words.len() == 0);
}

/// The words that such a launch receives.
proof fn lemma_copy_received(l: LaunchData, v: Args, m: Mem, at: (int, int, int))
    requires
        copy_terms(l, v, at.0, at.1, at.2),
        v.base.contains_key(BufferId(l.args@[0]->Ptr_buffer.0 as nat)),
        v.base.contains_key(BufferId(l.args@[1]->Ptr_buffer.0 as nat)),
    ensures
        ({
            let ws = received(l.den(), v, m);
            &&& ws.len() == 3
            &&& ws[0] == ptr_word(
                addr_plus(v.base[BufferId(l.args@[0]->Ptr_buffer.0 as nat)], at.0),
            )
            &&& ws[1] == ptr_word(
                addr_plus(v.base[BufferId(l.args@[1]->Ptr_buffer.0 as nat)], at.1),
            )
            &&& ws[2] matches SlotWord::Scalar(k, _) && k == Some(at.2)
        }),
{
    reveal(copy_terms);
    reveal(received);
    reveal(LaunchData::den);
    let a = l.args@;
    let slots = l.den().slots;
    assert(slots.len() == 3 && slots[0] == a[0].den() && slots[1] == a[1].den() && slots[2]
        == a[2].den());
    lemma_no_words(m, v, a[0]->Ptr_offset, at.0);
    lemma_no_words(m, v, a[1]->Ptr_offset, at.1);
    lemma_no_words(m, v, a[2]->Scalar_value, at.2);
}

/// **The ranges of a copy whose launch has these terms.**
proof fn lemma_copy_ranges<B: Backend>(
    e: EventData,
    dev: DeviceId,
    v: Args,
    to: (DevRange, DevRange),
    at: (int, int, int),
)
    requires
        copy_right::<B>(e.den().launches, dev, v, to.0, to.1),
        e.launches@.len() == 1 && copy_terms(e.launches@[0], v, at.0, at.1, at.2),
        v.base.contains_key(BufferId(e.launches@[0].args@[0]->Ptr_buffer.0 as nat)),
        v.base.contains_key(BufferId(e.launches@[0].args@[1]->Ptr_buffer.0 as nat)),
    ensures
        to.0.addr() == addr_plus(
            v.base[BufferId(e.launches@[0].args@[0]->Ptr_buffer.0 as nat)],
            at.0,
        ),
        to.1.addr() == addr_plus(
            v.base[BufferId(e.launches@[0].args@[1]->Ptr_buffer.0 as nat)],
            at.1,
        ),
        to.0.len() == at.2,
{
    let m: Mem = arbitrary();
    let ls = e.den().launches;
    let on = launches_on(ls, dev);
    lemma_event_den(e);
    lemma_launches_on_range(ls, dev);
    let s = copy_sent(B::copy_code(), seq![(to.0, to.1)]);
    assert(packs(ls, dev, v, m, seq![s]));
    assert(s.words == received(e.launches@[0].den(), v, m)) by {
        reveal(packs);
        assert(seq![s][0] == s);
        assert(0 <= on[0] < ls.len());
    }
    lemma_copy_received(e.launches@[0], v, m, at);
    reveal(copy_sent);
    assert(s.words[0] == ptr_word(to.0.addr()) && s.words[1] == ptr_word(to.1.addr()) && s.words[2]
        == SlotWord::Scalar(Some(to.0.len() as int), 8));
}

/// The launch of copy `c` of `u`, at the arguments of a record that sends the rows from `row` on.
proof fn lemma_run_terms(
    d: DeploymentData,
    u: UpdatePlan,
    size: (int, int),
    row: int,
    c: int,
    v: Args,
)
    requires
        update_opened(d, u, size.0, size.1),
        0 <= c < u.copies@.len(),
        0 <= row && row + u.rows <= size.0,
        v.ints == ints_den(run_ints(u, size.1, row)),
    ensures
        ({
            let k = contract_at(d, u.plan as int, u.copies@[c].upload as int);
            let l = k.events@[0].launches@[0];
            &&& k.events@.len() == 1 && k.events@[0].launches@.len() == 1
            &&& copy_terms(l, v, 0, 4 * (size.1 * row), 4 * (size.1 * u.rows))
            &&& l.args@[0]->Ptr_buffer == u.copies@[c].slot && l.args@[1]->Ptr_buffer
                == u.copies@[c].dst
        }),
        0 < size.1,
{
    let (q, y) = (u.plan as int, u.copies@[c]);
    let k = contract_at(d, q, y.upload as int);
    let (first, words) = (size.1 * row, size.1 * u.rows);
    let s = ParamId(u.first.0 as nat);
    assert(moves(k, y.slot, y.dst, y.first, 4 * words) && y.first == Some(u.first)
        && v.ints.contains_key(s) && v.ints[s] == first && 0 < size.1) by {
        reveal(update_opened);
        reveal(run_copy);
        reveal(staged_copy);
        reveal(ints_opened);
        vstd::arithmetic::mul::lemma_mul_nonnegative(size.1, row);
        vstd::arithmetic::mul::lemma_mul_is_commutative(size.1, row);
        vstd::arithmetic::mul::lemma_mul_is_commutative(size.1, size.0 - u.rows);
        vstd::arithmetic::mul::lemma_mul_inequality(row, size.0 - u.rows, size.1);
    }
    reveal(moves);
    reveal(copy_terms);
    assert(dst_at(v, y.first) == 4 * first);
}

/// **What the upload of a run reads and writes, by its contract**: copy `c` of `u`, at the
/// arguments of a record that sends the rows from `row` on, reads the whole slot and writes the
/// run's rows of the table, whatever the memory `m`.
pub proof fn lemma_run_range(
    d: DeploymentData,
    u: UpdatePlan,
    size: (int, int),
    row: int,
    c: int,
    v: Args,
    m: Mem,
)
    requires
        copies_ok(d) && input_bounds_ok(d),
        update_opened(d, u, size.0, size.1),
        0 <= c < u.copies@.len(),
        0 <= row && row + u.rows <= size.0,
        v.ints == ints_den(run_ints(u, size.1, row)),
        args_ok(d.den(), u.plan as nat, v),
        v.base.contains_key(BufferId(u.copies@[c].slot.0 as nat)),
        v.base.contains_key(BufferId(u.copies@[c].dst.0 as nat)),
    ensures
        ({
            let k = contract_of(d.den(), u.plan as nat, u.copies@[c].upload as int);
            let n = (4 * (size.1 * u.rows)) as nat;
            &&& k.events.len() == 1
            &&& views_footprint(m, v, k.events[0].reads) == byte_range(
                v.base[BufferId(u.copies@[c].slot.0 as nat)],
                n,
            )
            &&& views_write_bytes(m, v, k.events[0].writes) == byte_range(
                addr_plus(v.base[BufferId(u.copies@[c].dst.0 as nat)], 4 * (size.1 * row)),
                n,
            )
        }),
{
    let (q, y) = (u.plan as int, u.copies@[c]);
    let ui = y.upload as int;
    let k = contract_at(d, q, ui);
    let l = k.events@[0].launches@[0];
    let (first, n) = (4 * (size.1 * row), 4 * (size.1 * u.rows));
    lemma_run_terms(d, u, size, row, c, v);
    assert(q < d.plans@.len() && ui < d.plans@[q].units@.len() && upload_in(
        d.devices@,
        d.plans@[q].frame,
        k,
    ) && 0 <= n) by {
        reveal(update_opened);
        reveal(run_copy);
        reveal(staged_copy);
        vstd::arithmetic::mul::lemma_mul_nonnegative(size.1, u.rows as int);
    }
    lemma_bounds_unit(d, q, ui);
    lemma_unit_contract(d, q, ui);
    lemma_contract_den(k);
    lemma_event_den(k.events@[0]);
    lemma_upload_den(d, d.plans@[q].frame, k);
    assert(k.den().events[0].launches[0] == l.den());
    lemma_copy_received(l, v, m, (0, first, n));
    let (kd, _, _) = lemma_copy_planned(d, q, ui, v, 0);
    lemma_copy_slots(kd);
    let slot = v.base[BufferId(y.slot.0 as nat)];
    assert(addr_plus(slot, 0) == slot);
    assert(received(kd.den().events[0].launches[0], v, m)[2] == SlotWord::Scalar(Some(n), 8)) by {
        reveal(received);
    }
    lemma_copy_reads_named(kd, v, m, slot, n);
    lemma_copy_writes_named(kd, v, m, addr_plus(v.base[BufferId(y.dst.0 as nat)], first), n);
}

/// The call that copy `on` of `u` makes for a record that sends the rows from `row` on: it copies
/// the whole run, from the slot's first byte to its place in the table.
pub proof fn lemma_run_call<B: Backend>(
    d: DeploymentData,
    u: UpdatePlan,
    size: (int, int),
    row: int,
    on: (int, DeviceId),
    sent: (Args, DevRange, DevRange),
)
    requires
        update_opened(d, u, size.0, size.1),
        0 <= on.0 < u.copies@.len(),
        0 <= row && row + u.rows <= size.0,
        sent.0.ints == ints_den(run_ints(u, size.1, row)),
        copy_right::<B>(
            contract_at(d, u.plan as int, u.copies@[on.0].upload as int).events@[0].den().launches,
            on.1,
            sent.0,
            sent.1,
            sent.2,
        ),
        sent.0.base.contains_key(BufferId(u.copies@[on.0].slot.0 as nat)),
        sent.0.base.contains_key(BufferId(u.copies@[on.0].dst.0 as nat)),
    ensures
        sent.1.addr() == sent.0.base[BufferId(u.copies@[on.0].slot.0 as nat)],
        sent.2.addr() == addr_plus(
            sent.0.base[BufferId(u.copies@[on.0].dst.0 as nat)],
            4 * (size.1 * row),
        ),
        sent.1.len() == 4 * (size.1 * u.rows),
        0 < size.1,
{
    let (c, args) = (u.copies@[on.0], sent.0);
    let e = contract_at(d, u.plan as int, c.upload as int).events@[0];
    let (first, words) = (size.1 * row, size.1 * u.rows);
    lemma_run_terms(d, u, size, row, on.0, args);
    lemma_copy_ranges::<B>(e, on.1, args, (sent.1, sent.2), (0, 4 * first, 4 * words));
}

/// Control: a copy to the table's first byte is no upload of a run that starts at a later row, and
/// a copy of another length is no upload of any of this plan's runs.
proof fn control_run_elsewhere<B: Backend>(
    d: DeploymentData,
    u: UpdatePlan,
    size: (int, int),
    row: int,
    on: (int, DeviceId),
    sent: (Args, DevRange, DevRange),
)
    requires
        update_opened(d, u, size.0, size.1),
        0 <= on.0 < u.copies@.len(),
        0 <= row && row + u.rows <= size.0,
        sent.0.ints == ints_den(run_ints(u, size.1, row)),
        sent.0.base.contains_key(BufferId(u.copies@[on.0].slot.0 as nat)),
        sent.0.base.contains_key(BufferId(u.copies@[on.0].dst.0 as nat)),
        (0 < row && sent.2.addr() == sent.0.base[BufferId(u.copies@[on.0].dst.0 as nat)])
            || sent.1.len() != 4 * (size.1 * u.rows),
    ensures
        !copy_right::<B>(
            contract_at(d, u.plan as int, u.copies@[on.0].upload as int).events@[0].den().launches,
            on.1,
            sent.0,
            sent.1,
            sent.2,
        ),
{
    if copy_right::<B>(
        contract_at(d, u.plan as int, u.copies@[on.0].upload as int).events@[0].den().launches,
        on.1,
        sent.0,
        sent.1,
        sent.2,
    ) {
        lemma_run_call::<B>(d, u, size, row, on, sent);
        if 0 < row {
            vstd::arithmetic::mul::lemma_mul_strictly_positive(size.1, row);
        }
    }
}

} // verus!
