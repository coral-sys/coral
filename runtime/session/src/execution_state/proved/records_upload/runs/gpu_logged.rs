//! **The GPU that holds a block table has a log** (`lemma_table_gpu_logged`): the place of the
//! table's buffer in record `k`, where the walk over the noted updates (`noted::noted_ground`)
//! ends, is on a GPU whose log the run keeps.
//!
//! The table's buffer is one that an entry fact reads, so it lies on no host
//! (`lemma_table_off_host`). The first noted update's first run was sent whole by a record before
//! `k`, and its upload writes the table's place there, on the same GPU: so that upload has a part
//! on the GPU (`lemma_first_upload`), and a record sent whole has each part on its GPU's log. The
//! proof reads the lists, the plans and the path alone; it asks of no record that it ended.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo strips what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::super::super::step_names::lemma_word_home;
#[cfg(verus_keep_ghost)]
use super::submitted::noted::{
    lemma_noted_place, lemma_noted_run, lemma_notes_chained, noted_ground, noted_log,
};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    exits_of, lemma_exits_on_hosts, lemma_planned_cover,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_listed_steps;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::lemma_whole_record_logged;
use vstd::prelude::*;

verus! {

/// **The GPU of table `ti`'s buffer `b` in record `km.0` is no host and has a log**, under the
/// ground of the walk over the first `km.1` noted updates up to record `km.0`.
pub(in crate::execution_state) proof fn lemma_table_gpu_logged<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
)
    requires
        noted_ground(ti, p, d, r, km, b),
    ensures
        ({
            let g = r.invocations[km.0].args.base[BufferId(b.0 as nat)].device;
            r.logs.contains_key(g) && !is_host(d.devices, g)
        }),
{
    let g = r.invocations[km.0].args.base[id_of(b)].device;
    lemma_table_off_host(ti, p, d, r, km, b);
    let e = lemma_first_upload(ti, p, d, r, km, b);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_planned_cover(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2));
    lemma_exits_on_hosts::<B, K>(p.opened.0, p.opened.1, p.host.0);
    lemma_listed_steps(d, r, p.lists.2);
    lemma_whole_record_logged(p.host, p.sides, p.lists, exits_of(p.opened.0), d, r, (e, g));
    let n = choose|n: int| #[trigger] logged(r.logs, g, n, e);
}

/// **The table's buffer in record `km.0` lies on no host**: an entry fact of some plan reads it,
/// and such a buffer is on a GPU in every plan.
proof fn lemma_table_off_host<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
)
    requires
        noted_ground(ti, p, d, r, km, b),
    ensures
        ({
            let st = r.invocations[km.0];
            &&& d.plans[st.plan as int].frame.buffers.contains_key(id_of(b))
            &&& !is_host(d.devices, st.args.base[id_of(b)].device)
        }),
{
    let (raw, st) = (p.opened.1.raw, r.invocations[km.0]);
    lemma_record_args(p, d, r, km.0);
    assert(raw.den().plans.len() == raw.plans@.len()) by {
        reveal(DeploymentData::den);
    }
    lemma_homes_kept(p, d);
    lemma_word_home(raw, p.homes.allocation_ranges_of_plans(), st.plan as int, b);
}

/// **The upload of the first noted update's first run has a part on the table's GPU**: its record
/// comes before `km.0` and was sent whole, and its upload writes the table's place, which is where
/// record `km.0` has it.
proof fn lemma_first_upload<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
) -> (e: EventRef)
    requires
        noted_ground(ti, p, d, r, km, b),
        !is_host(d.devices, r.invocations[km.0].args.base[id_of(b)].device),
    ensures
        is_event(d, r, e) && 0 < e.step < km.0,
        parts(d, r, e).contains(r.invocations[km.0].args.base[id_of(b)].device),
        p.lists.0[e.step as int].placed.len() == p.lists.0[e.step as int].ws.len(),
{
    let gl = noted_log(ti, p, r, km, b);
    let o = (0int, 0int);
    lemma_notes_chained(ti, p, d, r, km, b);
    assert(gl.has(o)) by {
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(gl.us[0]) && !gl.us[0].held);
    }
    let on = lemma_noted_run(ti, p, d, r, km, b, o);
    let q = gl.rec(o);
    lemma_noted_place(ti, p, d, r, km, b, q);
    lemma_noted_place(ti, p, d, r, km, b, km.0);
    let (raw, u, size, run) = (
        p.opened.1.raw,
        p.update@[ti][on.0],
        p.tables[ti].shape,
        gl.us[o.0].sent[o.1],
    );
    let (st, c) = (r.invocations[q], u.copies@[on.1]);
    let e = EventRef { step: q as nat, unit: c.upload as nat, local: 0 };
    assert(e == (gl.up)(o));
    lemma_plan_copy(ti, p, d, on);
    lemma_record_args(p, d, r, q);
    lemma_frame_ints(p, d, r, q);
    lemma_lists_len(p, d, r);
    lemma_upload_event(raw, r, q, c.upload as int);
    lemma_const_bytes(raw, st.plan, st.args, c.slot.0, 4 * (size.1 * u.rows));
    lemma_const_bytes(raw, st.plan, st.args, c.dst.0, 4 * (size.1 * size.0));
    let m0: Mem = arbitrary();
    lemma_run_range(raw, u, size, run.spec_first_row(), on.1, st.args, m0);
    let y = addr_plus(st.args.base[id_of(b)], 4 * (size.1 * run.spec_first_row()));
    assert(views_write_bytes(m0, st.args, event_of(d, r, e).writes).contains(y));
    lemma_part_there(d, r, e, m0, y);
    e
}

} // verus!
