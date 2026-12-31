//! **A copy of the plan meets its contract**: for plan data of the copy form whose ports lie inside
//! its read block in the plan's frame (the plan check), a run with arguments in the frame's ranges
//! that moved the block as the form says meets the contract it denotes. It joins the plan check's
//! facts to `lemma_copy_meets`.
#[cfg(verus_keep_ghost)]
use {
    super::inside::lemma_ports_in_reads,
    super::{
        CopyMove, copy_run, counts_are_bounds, form_names, lemma_copy_meets, lemma_core_copy,
        lemma_form_move, point_free,
    },
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    crate::copy::{
        copies_ok, copy_form, copy_in, lemma_peer_copy_in, params_only, port_counts,
        port_in_blocks, ports_inside, unit_copy_ok,
    },
    coral_plan_ir::data::{
        AffineData, ContractData, DeploymentData, EventData, FrameData, LaunchData, LinearData,
        PortData, VarData,
    },
    crate::devices::{lemma_contract_den, lemma_unit_contract},
    coral_plan_analysis::blocks::{lemma_blocked_bounds, lemma_blocked_single, lemma_view_den},
    coral_plan_analysis::inside::lemma_frame_params,
    coral_plan_analysis::ranges::params_in,
    coral_spec::execution::plan_verifier::{args_ok, contract_of},
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::Sem,
    coral_spec::execution::memory::*,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A term that names parameters only, as data, names no coordinate of the point.
proof fn lemma_free_data(l: LinearData)
    requires
        params_only(l),
    ensures
        point_free(l.den()),
{
    assert forall|t: int| 0 <= t < l.den().terms.len() implies (
    #[trigger] l.den().terms[t]).1 is Param by {
        assert(l.terms@[t].1 is Param);
    }
}

/// One port that counts by its bounds, as data, counts by them as the core port it denotes.
proof fn lemma_port_counts(p: PortData)
    requires
        port_counts(p),
    ensures
        ({
            let v = p.den().view;
            &&& v.rank == 3 && v.bounds.len() == v.rank && bounds_in_order(v)
            &&& point_free(v.bounds[1]) && point_free(v.bounds[2])
            &&& p.den().members == Affine { linear: v.bounds[1], words: seq![] }
        }),
{
    reveal(coral_plan_ir::data::ViewData::den);
    let v = p.den().view;
    assert(v.bounds[1] == p.view.bounds@[1].den() && v.bounds[2] == p.view.bounds@[2].den());
    lemma_free_data(p.view.bounds@[1]);
    lemma_free_data(p.view.bounds@[2]);
    assert(p.den().members.words =~= Seq::<(int, Word)>::empty());
}

/// One port in blocks, as data, counts by its bounds as the core port it denotes.
proof fn lemma_port_in_blocks(items: AffineData, p: PortData)
    requires
        port_in_blocks(items, p),
    ensures
        ({
            let v = p.den().view;
            &&& v.rank >= 5 && v.bounds.len() == v.rank && bounds_in_order(v)
            &&& point_free(v.bounds[1]) && point_free(v.bounds[2])
            &&& p.den().members == Affine { linear: v.bounds[1], words: seq![] }
        }),
{
    let v = p.den().view;
    lemma_view_den(p.view);
    lemma_free_data(p.view.bounds@[1]);
    lemma_blocked_bounds(v, items.den(), p.members.den(), p.view.bounds@[2].constant as int);
    assert(v.bounds[1] == p.view.bounds@[1].den());
    assert(p.den().members.words =~= Seq::<(int, Word)>::empty());
}

/// The copy form's ports count by their bounds.
proof fn lemma_form_counts(kd: ContractData)
    requires
        copy_form(kd),
    ensures
        counts_are_bounds(kd.den()),
{
    lemma_contract_den(kd);
    let k = kd.den();
    assert forall|j: int| 0 <= j < k.inputs.len() implies {
        let v = (#[trigger] k.inputs[j]).view;
        &&& v.rank >= 3 && v.bounds.len() == v.rank && bounds_in_order(v)
        &&& point_free(v.bounds[1]) && point_free(v.bounds[2])
        &&& k.inputs[j].members == Affine { linear: v.bounds[1], words: seq![] }
    } by {
        if port_counts(kd.inputs@[j]) {
            lemma_port_counts(kd.inputs@[j]);
        } else {
            assert(port_in_blocks(kd.items, kd.inputs@[j]));
            lemma_port_in_blocks(kd.items, kd.inputs@[j]);
        }
    }
}

/// **Each element of a copy's port is one point**, at any memory and arguments: the port has no
/// coordinate past the element, or only such as split it in blocks.
pub proof fn lemma_form_single(kd: ContractData, args: Args, m: Mem)
    requires
        copy_form(kd),
    ensures
        ports_single(kd.den(), args, m),
{
    lemma_contract_den(kd);
    let k = kd.den();
    assert forall|p: int| 0 <= p < k.inputs.len() implies view_single(
        (#[trigger] k.inputs[p]).view,
        args,
        m,
    ) by {
        let x = kd.inputs@[p];
        if port_counts(x) {
            lemma_port_counts(x);
            lemma_view_single_plain(k.inputs[p].view, args, m);
        } else {
            assert(port_in_blocks(kd.items, x));
            lemma_blocked_single(
                m,
                args,
                x.view.den(),
                kd.items.den(),
                x.members.den(),
                x.view.bounds@[2].constant as int,
            );
        }
    }
    lemma_ports_single_each(k, args, m);
}

/// **A copy of the plan meets its contract**: plan data of the copy form whose ports lie inside its
/// read block in frame `f`, run at arguments in `f`'s ranges that moved the block by a move the
/// form names (`form_names`, `copy_run`). `copy_run`'s last clause, that the integer facts after
/// the copy hold when those before it held, is a premise the runner earns, never passed on as
/// given: for a host fill its kernel proves it (the word pairs from the copy, the count bound from
/// refusing unless the stated bound holds, `host_built_ok`); for an upload the record's check gives
/// it. For an upload, "the source byte in the event's first memory" is the staging slot's, so its
/// `copy_run` also needs that the slot still holds the staged bytes when the copy runs
/// (`slots_kept`).
pub proof fn lemma_plan_copy_meets(
    sem: Sem,
    kd: ContractData,
    f: FrameData,
    mv: CopyMove,
    ev: UnitEvent,
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        ports_inside(f, kd),
        kd.outputs@.len() <= u64::MAX,
        params_in(ev.args, f.params@),
        ev.events.len() == 1,
        copy_run(kd.den(), mv, ev),
    ensures
        meets(kd.den(), sem, ev),
        kd.den().body.len() == 0,
{
    lemma_form_single(kd, ev.args, ev.events[0].m0);
    lemma_core_copy(kd, mv);
    lemma_form_counts(kd);
    lemma_ports_in_reads(kd, f, ev);
    lemma_copy_meets(sem, kd.den(), mv, ev);
}

/// **What the plan verifier says of a unit that runs a peer copy, at arguments in the plan's
/// frame**: its contract is plan data of the copy form, so it has one event, with a move that the
/// form names, its ports lie inside the bytes the copy moves, and the arguments lie in the frame's
/// parameter ranges: what `lemma_plan_copy_meets` asks of the plan.
pub proof fn lemma_copy_planned(x: DeploymentData, q: int, u: int, args: Args, j: int) -> (r: (
    ContractData,
    FrameData,
    CopyMove,
))
    requires
        copies_ok(x),
        input_bounds_ok(x),
        0 <= q < x.plans@.len(),
        0 <= u < x.plans@[q].units@.len(),
        args_ok(x.den(), q as nat, args),
        ({
            let k = contract_of(x.den(), q as nat, u);
            0 <= j < k.events.len() && k.events[j].launches.len() > 0
                && k.events[j].launches[0].peer is Some
        }),
    ensures
        contract_of(x.den(), q as nat, u) == r.0.den(),
        r.0.den().events.len() == 1,
        copy_form(r.0),
        form_names(r.0, r.2),
        ports_inside(r.1, r.0),
        r.0.outputs@.len() <= u64::MAX,
        params_in(args, r.1.params@),
{
    lemma_bounds_unit(x, q, u);
    lemma_unit_contract(x, q, u);
    let k = x.contracts@[x.plans@[q].units@[u].contract.0 as int];
    let f = x.plans@[q].frame;
    lemma_contract_den(k);
    assert(k.den().events[j] == k.events@[j].den());
    assert(k.events@[j].launches@.len() > 0 && k.events@[j].launches@[0].peer is Some) by {
        reveal(EventData::den);
        reveal(LaunchData::den);
        assert(k.den().events[j].launches[0] == k.events@[j].launches@[0].den());
    }
    lemma_peer_copy_in(x, q, u, j, 0);
    assert(copy_in(x, q, k));
    assert(ports_inside(f, k)) by {
        reveal(unit_copy_ok);
    }
    lemma_frame_params(x.den(), q as nat, args, f);
    assert(k.outputs.len() == k.outputs@.len());
    (k, f, lemma_form_move(k))
}

} // verus!
