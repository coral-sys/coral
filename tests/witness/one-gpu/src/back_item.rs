//! **The item by which a token record hands its token over** (`lemma_back_item`): its call says
//! where the record's outbox buffer starts.
#[cfg(verus_keep_ghost)]
use {
    super::{
        deploy::*,
        plan_numbers::*,
        fit::rows_like,
        fits::{
            event_of_contract, lemma_contract_at, lemma_contract_event, lemma_num, lemma_runs_on,
        },
        outbox_item::{copies_out, lemma_copy_lands, lemma_copy_out},
        plans::*,
        reads::lemma_read_no_copy,
        run::*,
        size::ROWS,
        world::*,
    },
    coral_runtime_execution::session::control::planned::works_planned,
    coral_runtime_execution::session::path::{groups::path_state, view::PathView},
    coral_runtime_runner::runner::record::{listed::listed, Doing},
    coral_kernel_host::fill::FillKernel,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// Unit 4 of the token plan is the copy to the outbox.
proof fn lemma_back_unit()
    ensures
        contract_of(one_d(), TOKEN_PLAN as nat, 4).events.len() == 1 && contract_of(
            one_d(),
            TOKEN_PLAN as nat,
            4,
        ).events[0] == back_contract().events[0],
        TOKEN_PLAN < one_d().plans.len() && 4 < one_d().plans[TOKEN_PLAN as int].units.len(),
        !is_host(one_d().devices, DeviceId(1)) && is_host(one_d().devices, DeviceId(2)),
{
    // Hidden: 290,955 with it, 384,441 without (dearest of four seeds).
    hide(one_d);
    lemma_runs_on();
    lemma_unit_at(1, 4);
    lemma_contract_at(event_at(1, 4));
    let c = unit_contract(TOKEN_PLAN as nat, 4);
    lemma_contract_event(c);
    assert(event_of_contract(c) == back_contract().events[0]);
}

/// What that copy is: one launch on the GPU for the reading host, which names the first byte of the
/// outbox and its length.
proof fn lemma_back_shape()
    ensures
        ({
            let c = back_contract();
            let l = c.events[0].launches[0];
            &&& c.events.len() == 1 && c.events[0].launches.len() == 1 && l.device == DeviceId(1)
                && l.peer == Some(DeviceId(2))
            &&& l.slots.len() == 3 && l.slots[1] == (ArgSlot::Ptr {
                buffer: BufferId(OUTBOX as nat),
                offset: plain(num(0)),
            })
            &&& l.slots[2] == (ArgSlot::Scalar { value: plain(num(8 * ROWS as int)), width: 8 })
        }),
{
}

/// It is no upload: it writes a host's memory alone.
proof fn lemma_no_upload(r: Run, k: nat)
    requires
        1 <= k < n_records(),
        k < r.invocations.len() && r.invocations[k as int].plan == TOKEN_PLAN,
    ensures
        !is_upload(one_d(), r, EventRef { step: k, unit: 4, local: 0 }),
{
    hide(one_d);
    let (d, j) = (one_d(), event_at(k, 4));
    // What is asked reads the plan of the record alone, so a run with the example's records says
    // it.
    let x = Run { invocations: run_records(), ..r };
    lemma_runs_on();
    lemma_unit_at(k, 4);
    lemma_run_record(k);
    lemma_uploads(d, x, j);
    assert(x.invocations[k as int].plan == TOKEN_PLAN);
    assert(event_of(d, x, ref_of(j)) == event_of(d, r, ref_of(j)));
    reveal(is_upload);
}

/// **Record `k` has an item that copies its token out**, a readback, whose slot starts where the
/// record's outbox does.
pub proof fn lemma_back_item<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat) -> (i: int)
    requires
        path_state(p, one_d()),
        rows_like(p.sides) && listed(p.host, p.sides, p.lists, one_d()),
        works_planned(one_d(), p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2)),
        1 <= k < n_records(),
        k < p.lists.0.len() && k < p.lists.2.len() && k < r.invocations.len()
            && p.lists.2[k as int].plan == TOKEN_PLAN,
        r.invocations[k as int].plan == TOKEN_PLAN && r.invocations[k as int].args
            == p.lists.2[k as int].args,
    ensures
        0 <= i < p.lists.0[k as int].ws.len(),
        p.lists.0[k as int].ws[i].work matches Doing::Read { dst, .. } && dst.len() == 8 * ROWS
            && p.lists.2[k as int].args.base.contains_key(BufferId(OUTBOX as nat))
            && p.lists.2[k as int].args.base[BufferId(OUTBOX as nat)] == dst.addr(),
{
    hide(one_d);
    let (a, m) = (p.lists.2[k as int].args, run_mem(0));
    lemma_back_unit();
    lemma_back_shape();
    lemma_num(m, a, Seq::empty(), 0);
    lemma_num(m, a, Seq::empty(), 8 * ROWS as int);
    assert(copies_out(one_d(), TOKEN_PLAN as nat, 4, DeviceId(1)));
    lemma_no_upload(r, k);
    lemma_read_no_copy(p, k);
    let i = lemma_copy_out(p, one_d(), r, k, 4, m);
    let w = p.lists.0[k as int].ws[i].work;
    let ls = contract_of(one_d(), TOKEN_PLAN as nat, 4).events[0].launches;
    lemma_copy_lands(
        ls,
        DeviceId(1),
        B::copy_code(),
        a,
        m,
        (w->Read_src, w->Read_dst),
        (BufferId(OUTBOX as nat), plain(num(0))),
        plain(num(8 * ROWS as int)),
    );
    i
}

} // verus!
