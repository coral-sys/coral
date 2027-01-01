//! **What each record says, after one that computes a value** (`lemma_values_names`, the first
//! half): its arguments fit its plan, and each upload of its block has the facts that the block was
//! checked for.
//!
//! [`lemma_block_passes`] is of a checked block alone, whatever its record is for, where the plan
//! reads no block table: no fact then depends on what an earlier update left there.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use crate::execution_state::steps::submit::run_later;
use super::super::*;
use super::run::*;
use super::value::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::{
    records_sent::{
        is_restore_upload_entry, lemma_restore_upload_checked, lemma_new_upload, lemma_old_entry,
        sent_checked,
    },
    records_upload::{ints_within, lemma_ends_hold},
    records_upload_staged::{
        checked_for, copy_made, lemma_chain_ends, lemma_copy_made, lemma_facts_after,
        lemma_ints_within, lemma_opened_plan, lemma_planned_args, lemma_unit_integer,
        lemma_unit_there, lemma_unit_uploads,
    },
    slots::{lemma_plan_facts, plan_facts},
    uploads_sent::{lemma_upload_sent, upload_of},
    value_sent::lemma_value_sent,
};
use super::super::proved::records_upload_staged::Checked;
#[cfg(verus_keep_ghost)]
use super::value_sources_proof::lemma_value_path;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::inbox_given::inbox_given,
    opened_ok::opened_ok,
    path::{
        calls::given::{lemma_build_checked, lemma_later_parts},
        each_table::rows_list,
        groups::{lemma_path, lemma_state},
        run_half::lemma_path_args,
    },
    session_run::lemma_records_are,
    upload_checks::{copy_entry, entries_checked, entry_checked, has_bytes, upload_checked},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::log_left;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_check::block_checked,
    record_group::{judged_for, step_checked},
    record_uploads::{copies_ask_nothing, upload_known, upload_opened, uploads_opened},
    table_open::contract_at,
};
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{bounds::input_bounds_ok, facts::lemma_event_den};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::lemma_contract_den;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, contract_of, unit_host_built};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ints_hold;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::same_outside;
use coral_spec::execution::memory::{DeviceId, Mem};
use coral_spec::execution::run::{EventRef, Run};
use vstd::prelude::*;

verus! {

/// **An upload of a checked block has the facts that its copy states**, where the plan's block has
/// no cells of a store.
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
proof fn lemma_block_passes<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: Checked,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_holds(p, d, r) && 0 <= qi.0 && upload_of(p.lists, qi, c) && p.opened.1.raw == x.raw
            && x.raw.den() == d,
        plan_facts(p, d) && input_bounds_ok(x.raw) && readout_facts(x.raw),
        checked_for(x, r.invocations[qi.0].args) && r.invocations[qi.0].plan == x.plan
            && x.uploads_and_places.1.cells@.len() == 0,
        inbox_given(
            p.lists.0[qi.0].frame,
            p.lists.0[qi.0].ws,
            x.uploads_and_places.1.parts@,
            x.block_and_made.0,
        ),
        c.1.len() == c.2.len() && c.3.len() == c.1.len(),
        r.logs[at.0][at.1]->Op_at == (EventRef {
            step: qi.0 as nat,
            unit: p.lists.0[qi.0].ws[qi.1].unit as nat,
            local: p.lists.0[qi.0].ws[qi.1].local as nat,
        }),
    ensures
        sent_checked(d, r, at, c),
{
    let (st, w) = (r.invocations[qi.0], p.lists.0[qi.0].ws[qi.1]);
    let (raw, q, unit, args) = (x.raw, x.plan, w.unit as int, st.args);
    lemma_copy_made(p, d, r, qi, c);
    assert(uploads_opened(raw, q, x.uploads_and_places.1, x.uploads_and_places.0)) by {
        reveal(checked_for);
    }
    assert(contract_at(raw, q, unit).events@.len() == 1 && contract_of(d, q as nat, unit)
        == contract_at(raw, q, unit).den() && 0 <= q < raw.plans@.len() && 0 <= unit
        < raw.plans@[q].units@.len() && args_ok(d, q as nat, args)) by {
        reveal(copy_made);
    }
    let kd = contract_at(raw, q, unit);
    let e = contract_of(d, st.plan, unit).events[0];
    lemma_unit_there(raw, q, unit);
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    lemma_unit_integer(raw, q, unit);
    if e.int_post.len() == 0 {
        reveal(upload_checked);
        return;
    }
    let i = lemma_unit_uploads(x, unit, args, (c.1, c.2));
    let u = x.uploads_and_places.0[i];
    assert(upload_known(raw, q, x.uploads_and_places.1, x.uploads_and_places.0[i])
        && copies_ask_nothing(raw, q)) by {
        reveal(uploads_opened);
    }
    reveal(upload_known);
    let ch = choose|ch: StagedCopy| upload_opened(raw, q, x.uploads_and_places.1, u, ch);
    lemma_chain_ends(raw, q, (x.uploads_and_places.1, u, ch), args, (c.1, c.2));
    lemma_upload_sent(
        p,
        r,
        qi,
        c,
        ch,
        (x.uploads_and_places.1.parts@, u.part, x.block_and_made.0),
        at,
    );
    let held = log_left(d, r, at.0, at.1);
    assert forall|m0: Mem, m1: Mem|
        #![trigger ints_hold(e.int_pre, m0, args), ints_hold(e.int_post, m1, args)]
        ints_hold(e.int_pre, m0, args) && holds_at(m0, c.1@, c.3) && has_bytes(m0, held)
            && same_outside(m0, m1, c.2.addrs()) && holds_at(m1, c.2@, c.3) implies ints_hold(
        e.int_post,
        m1,
        args,
    ) by {
        lemma_ends_hold((m0, m1), args, u, x.block_and_made.0, (c.1, c.2, c.3));
        lemma_facts_after(x, i, m1, args);
    }
    reveal(upload_checked);
}

/// What the call has of the record's block.
spec fn block_of_value<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, s: ValuesSent) -> Checked {
    let p = old.path.view();
    let po = p.opened.0.spec_plans()[s.plan as int];
    Checked {
        raw: p.opened.1.raw,
        plan: s.plan as int,
        uploads_and_places: (po.spec_uploads(), po.spec_table_places()),
        block_and_made: (s.c.record().block(), s.c.record().made()),
        tables: rows_list(p.update, p.shapes()),
        parts: s.c.tables(),
    }
}

/// **The block was checked for the record's own plan**, whose block has no cells of a store, since
/// it was built with no pages.
proof fn lemma_value_checked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.turned(),
        values_out(t, s),
        values_listed(t),
        t.w2.d == t.w.d && path_holds(t.new.path.view(), t.w.d, t.w2.r),
    ensures
        ({
            let (x, k, r) = (
                block_of_value(t.old, s),
                t.old.path.view().lists.2.len() as int,
                t.w2.r,
            );
            &&& checked_for(x, r.invocations[k].args) && r.invocations[k].plan == x.plan
                && x.uploads_and_places.1.cells@.len() == 0
            &&& inbox_given(
                t.new.path.view().lists.0[k].frame,
                t.new.path.view().lists.0[k].ws,
                x.uploads_and_places.1.parts@,
                x.block_and_made.0,
            )
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w2.r);
    let (x, k, made) = (block_of_value(t.old, s), p0.lists.2.len() as int, s.c.record().made());
    assert(d == t.old.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    lemma_value_sent(t, s);
    lemma_state(p0, d);
    lemma_path(p1, d, r);
    lemma_records_are(p1.lists.2, r);
    assert(p1.lists.2.last() == p1.lists.2[k] && p1.lists.0.last() == p1.lists.0[k]);
    assert(r.invocations[k].plan == s.plan && r.invocations[k].args.ints == ints_den(made.params))
        by {
        assert(p1.lists.2[k].plan == r.invocations[k].plan && p1.lists.2[k].args
            == r.invocations[k].args);
    }
    assert(values_judged(t.old, s)) by {
        reveal(values_out);
    }
    reveal(values_judged);
    lemma_build_checked((p0, p0), (s.tables.0, s.tables.0), s.g, s.c);
    assert(block_checked(x.block_and_made.0, made)) by {
        reveal(step_checked);
    }
    assert(p0.opened.0.spec_plans().len() == x.raw.plans@.len() && x.raw.den() == d) by {
        reveal(opened_ok);
    }
    lemma_opened_plan(p0, d, x.plan);
    lemma_planned_args(p1, d, r, k);
    lemma_ints_within(x.raw, x.plan, r.invocations[k].args);
    assert(made.cells.len() == 0) by {
        reveal(judged_for);
        reveal(block_checked);
    }
    assert(made.parts == x.uploads_and_places.1.parts@ && made.cells
        == x.uploads_and_places.1.cells@) by {
        reveal(judged_for);
    }
    assert(checked_for(x, r.invocations[k].args)) by {
        reveal(judged_for);
        reveal(checked_for);
    }
}

/// An entry that the record logged passes the check: it is no upload, or one of its block.
proof fn lemma_value_entry<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent, at: (DeviceId, int))
    requires
        t.turned(),
        values_out(t, s),
        t.w2.d == t.w.d && path_holds(t.old.path.view(), t.w.d, t.w.r) && path_holds(
            t.new.path.view(),
            t.w.d,
            t.w2.r,
        ),
        t.w2.r.logs.contains_key(at.0) && 0 <= at.1 < t.w2.r.logs[at.0].len()
            && t.w2.r.logs[at.0][at.1] is Op,
        !(t.w.r.logs.contains_key(at.0) && at.1 < t.w.r.logs[at.0].len()),
    ensures
        entry_checked(t.w2.d, t.w2.r, at.0, at.1),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    let ent = r1.logs[at.0][at.1];
    let st = r1.invocations[ent->Op_at.step as int];
    let e = contract_of(d, st.plan, ent->Op_at.unit as int).events[ent->Op_at.local as int];
    lemma_value_sent(t, s);
    lemma_later_parts(p0, p1);
    assert(p0.opened.1.raw.den() == d && readout_facts(p0.opened.1.raw) && input_bounds_ok(
        p0.opened.1.raw,
    ) && t.old.state_holds()) by {
        reveal(ExecutionState::holds);
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
        t.old.path.lemma_view_opened();
    }
    lemma_plan_facts(t.old, t.w);
    reveal(entry_checked);
    assert forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
        copy_entry(ent, code, slot, dst, bytes) && !unit_host_built(
            d,
            st.plan,
            ent->Op_at.unit as int,
        ) implies upload_checked(e, st.args, slot, dst, bytes, log_left(d, r1, at.0, at.1)) by {
        let c = (code, slot, dst, bytes);
        if is_restore_upload_entry(d, r1, at) {
            lemma_restore_upload_checked(p1, d, r1, at, c);
        } else {
            let qi = lemma_new_upload((p0, p1), d, (r0, r1), at, c);
            assert(qi.0 == p0.lists.2.len() && values_listed(t));
            lemma_value_checked(t, s);
            lemma_block_passes(p1, d, r1, block_of_value(t.old, s), at, qi, c);
        }
        assert(sent_checked(d, r1, at, c));
    }
}

/// **Each record's arguments and entries are its plan's**, the new record's included.
pub(super) proof fn lemma_value_records<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.turned(),
        values_out(t, s),
        run_later(t.w, t.w2),
    ensures
        records_right(t.w2),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    lemma_value_sent(t, s);
    assert(path_holds(p0, d, r0) && records_right(t.w)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(t.w2.d == d) by {
        reveal(run_later);
    }
    lemma_value_path(t, s);
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_path_args(p1, d, r1);
    reveal(records_right);
    assert(entries_checked(d, r1)) by {
        reveal(entries_checked);
        assert forall|dev: DeviceId, n: int|
            r1.logs.contains_key(dev) && 0 <= n < r1.logs[dev].len() && (
            #[trigger] r1.logs[dev][n]) is Op implies entry_checked(d, r1, dev, n) by {
            if r0.logs.contains_key(dev) && n < r0.logs[dev].len() {
                lemma_old_entry((p0, p1), d, (r0, r1), (dev, n));
            } else {
                lemma_value_entry(t, s, (dev, n));
            }
        }
    }
}

} // verus!
