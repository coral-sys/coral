//! **The item by which a round hands its block over** (`lemma_back_item`): its call says where the
//! record's outbox buffer (3) starts.
#[cfg(verus_keep_ghost)]
use {
    super::{
        deploy::*,
        fit::rows_like,
        fits::lemma_runs_on,
        outbox_item::{copies_out, lemma_copy_lands, lemma_copy_out},
        plans::*,
        reads::lemma_read_no_copy,
        run::*,
        world::*,
    },
    crate::plans::{
        contract_of_copy, copy_at, copy_launch, frame_at, lemma_block_deployment, lemma_units, lin,
        num, part_terms, plain, round_plan, BlockPart,
    },
    coral_runtime_execution::session::control::planned::works_planned,
    coral_runtime_execution::session::path::{
        args_of::lemma_args_keys, groups::path_state, view::PathView,
    },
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

/// The launch of the copy to the outbox.
spec fn back_launch() -> Launch {
    let x = copy_at(3);
    copy_launch(x.by, x.src, x.dst, x.n)
}

/// Unit 1 of a round is that copy.
proof fn lemma_back_unit()
    ensures
        contract_of(one_d(), 1, 1).events.len() == 1 && contract_of(
            one_d(),
            1,
            1,
        ).events[0].launches == seq![back_launch()],
        1 < one_d().plans.len() && 1 < one_d().plans[1].units.len(),
        !is_host(one_d().devices, DeviceId(1)) && is_host(one_d().devices, DeviceId(2)),
{
    lemma_block_deployment();
    lemma_units();
    let d = one_d();
    assert(d.plans[1] == round_plan());
    assert(d.plans[1].units[1].contract == ContractId(3));
    assert(contract_of(d, 1, 1) == contract_of_copy(copy_at(3)));
}

/// What it says of its target: the start of buffer 3, as the request slot's part moved back by as
/// much, and eight bytes.
proof fn lemma_back_shape()
    ensures
        ({
            let l = back_launch();
            &&& l.device == DeviceId(1) && l.peer == Some(DeviceId(2)) && l.slots.len() == 3
            &&& l.slots[1] == (ArgSlot::Ptr {
                buffer: BufferId(3),
                offset: plain(lin(0, part_terms(BlockPart::Moved))),
            })
            &&& l.slots[2] == (ArgSlot::Scalar { value: plain(num(8)), width: 8 })
        }),
{
}

/// The part that is moved back starts at the first byte, whatever the request slot.
proof fn lemma_moved_back(m: Mem, a: Args)
    requires
        a.ints.contains_key(ParamId(3)),
    ensures
        eval_affine(m, a, Seq::empty(), plain(lin(0, part_terms(BlockPart::Moved)))) == Some(0int),
        eval_affine(m, a, Seq::empty(), plain(num(8))) == Some(8int),
{
    let (pt, l) = (Seq::<int>::empty(), lin(0, part_terms(BlockPart::Moved)));
    let v = a.ints[ParamId(3)];
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(l.terms.len() == 2 && l.terms[0].0 == 256 && l.terms[1].0 == -256 && l.terms[0].1
        == l.terms[1].1);
    assert(var_val(a, pt, l.terms[0].1) == Some(v));
    assert(256 * v + (-256) * v == 0);
}

/// It is no upload: it writes a host's memory alone.
proof fn lemma_no_upload(r: Run, k: nat)
    requires
        has_read(k),
        k < r.invocations.len() && r.invocations[k as int].plan == 1,
    ensures
        !is_upload(one_d(), r, EventRef { step: k, unit: 1, local: 0 }),
{
    // Hidden: 122,439 with it, 122,168 without (dearest of four seeds).
    hide(one_d);
    let (d, j) = (one_d(), event_at(k, 1));
    // What is asked reads the plan of the record alone, so a run with the example's records says
    // it.
    let x = Run { invocations: run_records(), ..r };
    lemma_runs_on();
    lemma_unit_at(k, 1);
    lemma_run_record(k);
    lemma_uploads(d, x, j);
    assert(x.invocations[k as int].plan == 1);
    assert(event_of(d, x, ref_of(j)) == event_of(d, r, ref_of(j)));
    reveal(is_upload);
}

/// **Record `k`, a round, has an item that copies its block out**, a readback, whose slot starts
/// where the record's outbox buffer does.
pub proof fn lemma_back_item<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat) -> (i: int)
    requires
        path_state(p, one_d()),
        rows_like(p.sides) && listed(p.host, p.sides, p.lists, one_d()),
        works_planned(one_d(), p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2)),
        has_read(k),
        k < p.lists.0.len() && k < p.lists.2.len() && k < r.invocations.len()
            && p.lists.2[k as int].plan == 1,
        r.invocations[k as int].plan == 1 && r.invocations[k as int].args
            == p.lists.2[k as int].args,
    ensures
        0 <= i < p.lists.0[k as int].ws.len(),
        p.lists.0[k as int].ws[i].work matches Doing::Read { dst, .. } && dst.len() == 8
            && p.lists.2[k as int].args.base.contains_key(BufferId(outbox_buffer()))
            && p.lists.2[k as int].args.base[BufferId(outbox_buffer())] == dst.addr(),
{
    let (a, m) = (p.lists.2[k as int].args, run_mem(0));
    lemma_back_unit();
    lemma_back_shape();
    lemma_args_keys(p, one_d(), k as int);
    assert(a.ints.contains_key(ParamId(3))) by {
        lemma_block_deployment();
        assert(one_d().plans[1].frame == frame_at(1));
        assert(one_d().plans[1].frame.params.contains_key(ParamId(3)));
    }
    lemma_moved_back(m, a);
    let ls = contract_of(one_d(), 1, 1).events[0].launches;
    assert(ls[0] == back_launch());
    assert(copies_out(one_d(), 1, 1, DeviceId(1)));
    lemma_no_upload(r, k);
    lemma_read_no_copy(p, k);
    let i = lemma_copy_out(p, one_d(), r, k, 1, m);
    let w = p.lists.0[k as int].ws[i].work;
    let to = (BufferId(3), plain(lin(0, part_terms(BlockPart::Moved))));
    lemma_copy_lands(
        ls,
        DeviceId(1),
        B::copy_code(),
        a,
        m,
        (w->Read_src, w->Read_dst),
        to,
        plain(num(8)),
    );
    i
}

} // verus!
