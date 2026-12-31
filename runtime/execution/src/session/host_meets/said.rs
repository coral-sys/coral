//! **The host units meet their contracts, from what a session knows of its host's work**
//! (`lemma_units_meet`). This joins the three children of `host_meets`, in terms that a proof
//! outside `host_meets` can give.
//!
//! A session gives two facts from its list. Each host unit that a kernel ran satisfies `unit_said`
//! (`lemma_unit_said_of`). Each upload of a finished record copied what an earlier host unit of the
//! record left in its slot (`upload_from`, by `lemma_upload_from_of`), or, from a host cache slot,
//! what an earlier offload left there (`restore_uploads_send_offloaded_bytes`, which rests on a
//! trusted assumption). Everything else here comes from the plan verifier, from a trusted
//! assumption about what ran, or from physical safety of the finished records.
//!
//! **To avoid a circular argument**, nothing that helps to prove `unfinished_physical` may use this
//! file, because this file takes `unfinished_physical` as a premise.
#[cfg(verus_keep_ghost)]
use super::planned::given::{copy_entries, lemma_upload_call, lemma_uploads_given};
#[cfg(verus_keep_ghost)]
use super::planned::logs_there::lemma_logs_in_records;
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use super::planned::{lemma_staged_run_of, lemma_staged_units_said};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::session::restore_uploads::restore_uploads_send_offloaded_bytes;
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::{op_args, op_event};
#[cfg(verus_keep_ghost)]
use crate::session::host_sources::{lemma_op_stores_miss, unit_sources_in, writes_miss};
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::upload_entry;
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::{copy_entry, entries_checked};
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::{is_restore_upload, lemma_entry_staged};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::staged_mem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::unit_sized;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_finished_invocations, lemma_unfinished};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the session gives
/// `unit_said`, from its parts.
pub proof fn lemma_unit_said_of<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    at: (int, int, int),
    entry: ((DeviceId, int), K::Unit, SlotView),
)
    requires
        ({
            let (k2, u, i) = at;
            let ((h, n), x, slot) = entry;
            let rec = r.invocations[k2].units[u];
            &&& 0 <= i < r.trace.ops.len() && r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u
                && r.trace.ops[i].local == 0
            &&& finished(r.trace.ops[i]) && is_host(d.devices, h) && logged(
                r.logs,
                h,
                n,
                op_ref(r.trace.ops[i]),
            ) && ran.contains_key((h, n))
            &&& ran[(h, n)] matches HostWorkEntry::Unit { src, from, dst, after } && dst
                == slot.range@ && after == slot.bytes && kern.contract(x) == contract_of(
                d,
                r.invocations[k2].plan,
                u,
            ) && ran_from_source(kern, x, rec.args, ran[(h, n)], slot)
            &&& kern.means(x, sem) && rec.events.len() == 1 && rec.body_values == kern.body(
                x,
                sem,
                rec.events[0].m0,
                rec.args,
            )
        }),
    ensures
        unit_said(kern, sem, d, r, ran, at, entry),
{
}

/// A unit that the plan verifier found to be a host read is one.
pub proof fn lemma_reads_outbox_of(
    d: Deployment,
    q: nat,
    u: int,
    h: DeviceId,
    v: coral_spec::execution::memory::View,
)
    requires
        host_read_unit(d, q, u, h, v),
    ensures
        reads_outbox(d, q, u),
{
}

/// `host_units_said`, if each unit satisfies `unit_said`.
pub proof fn lemma_host_units_said_of<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
)
    requires
        forall|k2: int, u: int|
            0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
                && unit_host_built(d, r.invocations[k2].plan, u) && !reads_outbox(
                d,
                r.invocations[k2].plan,
                u,
            ) && #[trigger] unit_finished(r, k2, u) ==> exists|
                i: int,
                e: ((DeviceId, int), K::Unit, SlotView),
            | #[trigger]
                unit_said(kern, sem, d, r, ran, (k2, u, i), e),
    ensures
        host_units_said(kern, sem, d, r, ran, k),
{
    reveal(host_units_said);
}

/// Upload op `i` copied, by log entry `c.0`, what the host unit of op `f` left in its slot (`e`:
/// its entry, its unit and the slot). The unit is in the same record and before the upload in the
/// plan, and a slot that is not empty is on a host. `c.1`: the copy's code and destination.
// verus-lint: allow(bytes): the copy's code, as the log keeps it
pub closed spec fn upload_from<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    by: (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange))),
) -> bool {
    let (f, e, c) = by;
    let (o, slot) = (r.trace.ops[i], e.2);
    &&& 0 <= f < r.trace.ops.len() && r.trace.ops[f].step == o.step && ref_lt(
        op_ref(r.trace.ops[f]),
        op_ref(o),
    )
    &&& unit_said(kern, sem, d, r, ran, (o.step as int, r.trace.ops[f].unit as int, f), e)
    &&& upload_entry(r, i, c.0) && copy_entry(
        r.logs[c.0.0][c.0.1],
        c.1.0,
        slot.range,
        c.1.1,
        slot.bytes,
    )
    &&& slot.range.len() > 0 ==> is_host(d.devices, slot.range.device())
}

/// `upload_from`, from its parts.
pub proof fn lemma_upload_from_of<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    by: (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange))),
)
    requires
        ({
            let (f, e, c) = by;
            let (o, slot) = (r.trace.ops[i], e.2);
            &&& 0 <= f < r.trace.ops.len() && r.trace.ops[f].step == o.step && ref_lt(
                op_ref(r.trace.ops[f]),
                op_ref(o),
            )
            &&& unit_said(kern, sem, d, r, ran, (o.step as int, r.trace.ops[f].unit as int, f), e)
            &&& upload_entry(r, i, c.0) && copy_entry(
                r.logs[c.0.0][c.0.1],
                c.1.0,
                slot.range,
                c.1.1,
                slot.bytes,
            )
            &&& slot.range.len() > 0 ==> is_host(d.devices, slot.range.device())
        }),
    ensures
        upload_from(kern, sem, d, r, ran, i, by),
{
}

/// Every upload of a record up to `k` satisfies `upload_from`, except one that a host built and one
/// that copies out of a host cache slot (`is_restore_upload`).
#[verifier::opaque]
pub closed spec fn uploads_from<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= k && r.trace.ops[i].staged is Some
            && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int)
            && !is_restore_upload(d, r, i) ==> exists|
            by: (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange))),
        | #[trigger]
            upload_from(kern, sem, d, r, ran, i, by)
}

/// Control: an upload of record `k` or an earlier one, not from a host cache slot, that no host
/// unit filled is refused, in a deployment that has host cache slots too (`kept_buffer`: a plan and
/// its kept source).
proof fn lemma_unfilled_from_refused<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
    of: (int, (nat, BufferId)),
)
    requires
        coral_spec::execution::run::host_static::kept_source(d, of.1.0, of.1.1),
        0 <= of.0 < r.trace.ops.len() && r.trace.ops[of.0].step <= k
            && r.trace.ops[of.0].staged is Some,
        !unit_host_built(d, r.trace.ops[of.0].plan, r.trace.ops[of.0].unit as int),
        ({
            let e = op_ref(r.trace.ops[of.0]);
            crate::session::rules::uploads_staged::no_kept_source(
                d,
                r.invocations[e.step as int].plan,
                e.unit as int,
                e.local as int,
            )
        }),
        forall|
            by: (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange))),
        |
            !#[trigger] upload_from(kern, sem, d, r, ran, of.0, by),
    ensures
        !uploads_from(kern, sem, d, r, ran, k),
{
    reveal(uploads_from);
    assert(r.trace.ops[of.0] == r.trace.ops[of.0]);
}

/// `uploads_from`, if each such upload satisfies `upload_from`.
pub proof fn lemma_uploads_from_of<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
)
    requires
        forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= k && r.trace.ops[i].staged is Some
                && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int)
                && !is_restore_upload(d, r, i) ==> exists|
                by: (
                    int,
                    ((DeviceId, int), K::Unit, SlotView),
                    ((DeviceId, int), (Seq<u8>, DevRange)),
                ),
            | #[trigger]
                upload_from(kern, sem, d, r, ran, i, by),
    ensures
        uploads_from(kern, sem, d, r, ran, k),
{
    reveal(uploads_from);
}

// ---------------------------------------------------------------- The sources
/// **Each op of a run with finished records met its integer facts and stayed in its event**
/// (`entry_facts_hold_below`), at one op.
proof fn lemma_op_met(d: Deployment, r: Run, k: nat, j: int)
    requires
        unfinished_physical(d, r, k),
        entry_facts_hold_below(d, r, r.trace.ops.len() as int),
        0 <= j < r.trace.ops.len(),
    ensures
        op_event_ok(d, r, j) && pre_at(d, r, j),
        ints_hold(op_event(d, r, j).int_pre, r.trace.ops[j].event.m0, op_args(r, j)),
{
    lemma_unfinished(d, r, k);
    reveal(ops_in_events);
    lemma_entry_facts_hold_at(d, r, r.trace.ops.len() as int, j);
}

/// **No op stores into a source**, so each source is unchanged when its unit's op runs
/// (`host_sources_kept`). `src` holds the sources' bytes.
proof fn lemma_sources_stay(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    src: ISet<Addr>,
    k: nat,
)
    requires
        unfinished_physical(d, r, k),
        entry_facts_hold_below(d, r, r.trace.ops.len() as int),
        names_honest(ran),
        unit_sources_in(d, r, ran, src),
        writes_miss(d, r, src),
    ensures
        host_sources_kept(d, r, ran, k),
{
    lemma_unfinished(d, r, k);
    assert(ops_name_events(r)) by {
        reveal(submission_prefix_rules);
    }
    reveal(host_sources_kept);
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= k
            && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n))
            && ran[(h, n)] is Unit implies source_kept(r, ran[(h, n)]->Unit_src.addrs(), i) by {
        let w = ran[(h, n)];
        let s = w->Unit_src.addrs();
        assert(unit_sized(w)) by {
            reveal(names_honest);
        }
        assert forall|j: int, x: Addr|
            0 <= j < r.trace.ops.len() && #[trigger] s.contains(x) && (r.trace.ops[j].step
                <= r.trace.ops[i].step || j < i) implies !(
        #[trigger] r.trace.ops[j]).event.stores.contains(x) by {
            assert(source_byte(ran[(h, n)], x) is Some);
            assert(src.contains(x)) by {
                reveal(unit_sources_in);
            }
            lemma_op_met(d, r, k, j);
            lemma_op_stores_miss(d, r, src, j, x);
        }
        reveal(unstored_until);
    }
}

// ---------------------------------------------------------------- The uploads
/// **One upload has its fill**, as `uploads_have_fills` states it: any triple that the upload's
/// call and its staged bytes name is the slot, the destination and the bytes of its log entry.
proof fn lemma_one_fill<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
    up: (int, (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange)))),
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        unfinished_physical(d, r, hr.last_record),
        0 <= up.0 < r.trace.ops.len(),
        r.trace.ops[up.0].local == 0,
        r.trace.ops[up.0].staged is Some,
        upload_from(kern, sem, d, r, hr.ran, up.0, up.1),
        invocation_shape_ok(d, r.invocations[r.trace.ops[up.0].step as int]),
        r.trace.ops[up.0].unit < r.invocations[r.trace.ops[up.0].step as int].units.len(),
        ({
            let o = r.trace.ops[up.0];
            &&& upload_words(
                r,
                o.step as int,
                o.unit as int,
                contract_of(d, r.invocations[o.step as int].plan, o.unit as int),
                nm,
            )
            &&& staged_holds(o.staged->Some_0, nm)
        }),
    ensures
        nm.2.len() > 0 ==> is_host(d.devices, nm.0.device),
        upload_fill_said(
            kern,
            sem,
            d,
            r,
            hr.ran,
            ((r.trace.ops[up.0].step as int, r.trace.ops[up.0].unit as int), nm),
            (r.trace.ops[up.1.0].unit as int, up.1.0, up.1.1),
        ),
{
    let (i, (f, e, c)) = up;
    let (o, slot, at) = (r.trace.ops[i], e.2, c.0);
    let (k2, u) = (o.step as int, o.unit as int);
    let st = r.invocations[k2];
    let (dst, bytes) = (c.1.1, slot.bytes);
    lemma_unfinished(d, r, hr.last_record);
    lemma_entry_staged(d, r, i, at);
    lemma_submission_prefix_rules(d, r);
    let s = r.logs[at.0][at.1];
    assert(is_upload(d, r, op_ref(o)));
    assert(contract_of(d, st.plan, u).events[0].launches.len() == 1) by {
        reveal(is_upload);
        assert(event_of(d, r, op_ref(o)) == contract_of(d, st.plan, u).events[0]);
    }
    assert(st.units[u].args == st.args);
    lemma_upload_call(d, r, at, k2, u, (c.1.0, slot.range, dst, bytes));
    let own = (slot.range.addr(), dst.addr(), bytes);
    let b = o.staged->Some_0;
    assert(b == staged_mem(dst, bytes));
    assert(nm.0 == own.0 && nm.1 == own.1 && nm.2.len() == own.2.len());
    assert(nm.2 =~= own.2) by {
        assert forall|x: int| 0 <= x < nm.2.len() implies nm.2[x] == own.2[x] by {
            assert(b.bytes.contains_key(addr_plus(nm.1, x)) && b.bytes[addr_plus(nm.1, x)]
                == nm.2[x]);
            assert(b.bytes.contains_key(addr_plus(own.1, x)) && b.bytes[addr_plus(own.1, x)]
                == own.2[x]);
        }
    }
}

/// The fill of upload op `at.2`, which is unit `at.1` of record `at.0`, for one triple that its
/// call and its staged bytes name.
proof fn lemma_fill_named<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
    at: (int, int, int),
    named: (Mem, (Addr, Addr, Seq<u8>)),
)
    requires
        unfinished_physical(d, r, hr.last_record),
        uploads_from(kern, sem, d, r, hr.ran, hr.last_record),
        0 <= at.0 <= hr.last_record && at.0 < r.invocations.len() && 0 <= at.1
            < r.invocations[at.0].units.len(),
        invocation_shape_ok(d, r.invocations[at.0]),
        !unit_host_built(d, r.invocations[at.0].plan, at.1) && !is_restore_upload(d, r, at.2),
        upload_ran(r, at.0, at.1, at.2, named.0),
        upload_words(r, at.0, at.1, contract_of(d, r.invocations[at.0].plan, at.1), named.1),
        staged_holds(named.0, named.1),
    ensures
        has_fill(kern, sem, d, r, hr.ran, ((at.0, at.1), named.1)),
{
    let i = at.2;
    assert(r.trace.ops[i].plan == r.invocations[at.0].plan) by {
        lemma_unfinished(d, r, hr.last_record);
        lemma_ops_name_events(d, r);
    }
    let by = {
        reveal(uploads_from);
        choose|
            by: (int, ((DeviceId, int), K::Unit, SlotView), ((DeviceId, int), (Seq<u8>, DevRange))),
        | #[trigger]
            upload_from(kern, sem, d, r, hr.ran, i, by)
    };
    lemma_one_fill(kern, sem, d, r, hr, (i, by), named.1);
    reveal(has_fill);
    assert(upload_fill_said(
        kern,
        sem,
        d,
        r,
        hr.ran,
        ((at.0, at.1), named.1),
        (r.trace.ops[by.0].unit as int, by.0, by.1),
    ));
}

/// **Each upload of a finished record has its fill** (`uploads_have_fills`).
proof fn lemma_uploads_filled_said<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
)
    requires
        unfinished_physical(d, r, hr.last_record),
        forall|k2: int|
            0 <= k2 < r.invocations.len() ==> invocation_shape_ok(d, #[trigger] r.invocations[k2]),
        uploads_from(kern, sem, d, r, hr.ran, hr.last_record),
    ensures
        uploads_have_fills(kern, sem, d, r, hr.ran, hr.last_record),
{
    reveal(uploads_have_fills);
    assert forall|k2: int, u: int, i: int, b: Mem, nm: (Addr, Addr, Seq<u8>)|
        0 <= k2 <= hr.last_record && k2 < r.invocations.len() && 0 <= u
            < r.invocations[k2].units.len() && #[trigger] upload_ran(r, k2, u, i, b)
            && !unit_host_built(d, r.invocations[k2].plan, u) && !is_restore_upload(d, r, i)
            && upload_words(r, k2, u, contract_of(d, r.invocations[k2].plan, u), nm)
            && #[trigger] staged_holds(b, nm) implies has_fill(
        kern,
        sem,
        d,
        r,
        hr.ran,
        ((k2, u), nm),
    ) by {
        assert(invocation_shape_ok(d, r.invocations[k2]));
        lemma_fill_named(kern, sem, d, r, hr, (k2, u, i), (b, nm));
    }
}

/// The facts about the plans and the run that show that each byte has one writer.
proof fn lemma_writers_of(x: DeploymentData, r: Run, k: nat)
    requires
        unfinished_physical(x.den(), r, k),
        entry_facts_hold_below(x.den(), r, r.trace.ops.len() as int),
        readout_facts(x),
    ensures
        writers_ctx(x.den(), r),
        ops_ok_through(x.den(), r, k),
{
    let d = x.den();
    lemma_unfinished(d, r, k);
    reveal(ops_ok_through);
    assert forall|c: int|
        0 <= c < r.trace.ops.len() && (#[trigger] r.trace.ops[c]).step <= k implies op_event_ok(
        d,
        r,
        c,
    ) && pre_at(d, r, c) by {
        lemma_op_met(d, r, k, c);
    }
}

// ---------------------------------------------------------------- The join
/// **Every finished unit whose bytes the engine provides meets its contract**
/// (`engine_units_meet`), for the records up to `hr.k`. `x` is the plan data, and `src` holds every
/// byte that a host unit read as its source.
pub proof fn lemma_units_meet<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    x: DeploymentData,
    r: Run,
    hr: HostRun,
    src: ISet<Addr>,
)
    requires
        copies_ok(x) && readout_facts(x),
        // The run, and what its hosts did.
        unfinished_physical(x.den(), r, hr.last_record),
        entry_facts_hold_below(x.den(), r, r.trace.ops.len() as int) && host_entries_own(
            x.den(),
            r,
        ),
        host_works_did(x.den(), r, hr.ran),
        plans_run(x.den(), hr.records) && r.invocations == written(
            x.den(),
            hr.records,
            r.trace,
            hr.bodies,
        ),
        forall|k2: int|
            0 <= k2 < r.invocations.len() ==> invocation_shape_ok(
                x.den(),
                #[trigger] r.invocations[k2],
            ),
        // The names and the sources.
        names_honest(hr.ran) && sources_apart(hr.ran),
        unit_sources_in(x.den(), r, hr.ran, src) && writes_miss(x.den(), r, src),
        // The host's units and the uploads.
        host_units_said(kern, sem, x.den(), r, hr.ran, hr.last_record),
        copy_entries(r) && entries_checked(x.den(), r) && copies_off_staged(x.den(), r),
        uploads_from(kern, sem, x.den(), r, hr.ran, hr.last_record)
            && restore_uploads_send_offloaded_bytes(x.den(), r),
    ensures
        engine_units_meet(sem, x.den(), r, hr.last_record),
{
    let (d, k) = (x.den(), hr.last_record);
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    assert(submissions_at_most_once(r)) by {
        lemma_submission_prefix_rules(d, r);
    }
    lemma_sources_stay(d, r, hr.ran, src, k);
    lemma_uploads_filled_said(kern, sem, d, r, hr);
    lemma_writers_of(x, r, k);
    lemma_slots_filled(kern, sem, d, r, hr);
    lemma_logs_in_records(d, r, k);
    lemma_staged_run_of(x, r);
    lemma_uploads_given(x, r, k);
    lemma_staged_units_said(x, r, k);
    lemma_host_meets_through(kern, sem, d, r, hr);
}

} // verus!
