//! **Each kernel's unit of a deployment can go on well, asked of the plans' data** (`check_units`).
//! For a unit that no host code does and that is no upload, the plan's own check of a unit has to
//! pass (`check_unit`), its contract has to be one of which this crate knows a result
//! (`check::check_contract`), and all that it reads has to be on the GPUs.
#[cfg(verus_keep_ghost)]
use super::bytes::{all_bytes, byte_of, plain};
use super::check::*;
use super::copied_out::*;
use super::frame::*;
use super::homes::*;
#[cfg(verus_keep_ghost)]
use super::last::last_writes;
use super::met::*;
use super::rows::*;
use super::starts::*;
use super::tables::*;
use super::steps::HoldsFamilies;
use super::values::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::*;
use coral_graph_rewrites::derived::*;
use coral_runtime_session::execution_state::serial::build::*;
use coral_runtime_session::execution_state::serial::can::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::values::can_good;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::Site;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::outputs::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::bind_graph::kinds_den;
use coral_plan_units::unit::*;
use coral_plan_units::unit_sound::*;
use coral_plan_units::unit_starts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::apply;
use coral_spec::execution::run::host_static::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The contract has events, the last with one launch at the most, and of several events the last
/// promises no integer fact.
pub open spec fn last_alone(k: ContractData) -> bool {
    let e = k.events@.last();
    k.events@.len() >= 1 && e.launches@.len() <= 1 && (k.events@.len() > 1 ==> e.int_post@.len()
        == 0)
}

/// What the walk has shown of unit `u` of plan `q`.
#[verifier::opaque]
pub open spec fn unit_shown(
    sem: Sem,
    d: DeploymentData,
    ns: NodesData,
    t: LensData,
    q: int,
    u: int,
) -> bool {
    let (p, x) = (d.plans@[q], d.plans@[q].units@[u]);
    let k = d.contracts@[x.contract.0 as int];
    &&& x.contract.0 < d.contracts@.len() && last_alone(k)
    &&& unit_static_ok(ns.den(), kinds_den(d.reference_graph.kinds@), t, p.frame, k, x.binding)
    &&& can_be_met(sem, k.den(), p.frame.params@)
    &&& on_gpus(k.den(), p.frame.den(), d.den().devices)
    &&& plain_args(k.den()) && stores_own(k.den())
}

/// `stores_own`. The session wants of each unit that it stores numbers whatever the memory holds.
fn check_stores_own(k: &ContractData) -> (r: bool)
    ensures
        r ==> stores_own(k.den()),
{
    if k.body.is_empty() {
        proof {
            reveal(ContractData::den);
        }
        return true;
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> !((#[trigger] k.outputs@[x]).source is Input),
        decreases k.outputs@.len() - o,
    {
        if matches!(k.outputs[o].source, OperandData::Input(_)) {
            return false;
        }
        o += 1;
    }
    proof {
        reveal(ContractData::den);
        assert forall|x: int| 0 <= x < k.den().outputs.len() implies !((
        #[trigger] k.den().outputs[x]).source is Input) by {
            assert(k.den().outputs[x] == k.outputs@[x].den());
            assert(!(k.outputs@[x].source is Input));
        }
    }
    true
}

/// `plain_args`. A unit with an operand that goes on is none of the walk's: it would have to take
/// from the plan verifier that the operand's count is a number.
fn check_plain_args(k: &ContractData) -> (r: bool)
    ensures
        r ==> plain_args(k.den()),
{
    let mut b: usize = 0;
    while b < k.body.len()
        invariant
            b <= k.body@.len(),
            forall|y: int, x: int|
                0 <= y < b && 0 <= x < k.body@[y].args@.len() ==> !(
                #[trigger] k.body@[y].args@[x] is Extended),
        decreases k.body@.len() - b,
    {
        let args = &k.body[b].args;
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len(),
                forall|x: int| 0 <= x < a ==> !(#[trigger] args@[x] is Extended),
            decreases args@.len() - a,
        {
            if matches!(args[a], OperandData::Extended { .. }) {
                return false;
            }
            a += 1;
        }
        b += 1;
    }
    proof {
        reveal(ContractData::den);
        reveal(plain_args);
        let kd = k.den();
        assert forall|y: int, x: int|
            0 <= y < kd.body.len() && 0 <= x < kd.body[y].args.len() implies !goes_on(
            #[trigger] kd.body[y].args[x],
        ) by {
            assert(kd.body[y].args[x] == k.body@[y].args@[x].den());
            assert(!(k.body@[y].args@[x] is Extended));
        }
    }
    true
}

/// A graph with these nodes and kinds, and a unit there: what `lemma_unit_starts` speaks of. It
/// reads no other part of the run.
spec fn at_graph(g: OperatorGraph, k: KernelContract, b: Binding, args: Args, m: Mem) -> Here {
    Here {
        w: EvaluationContext {
            operator_graph: g,
            step_graph: arbitrary(),
            policy: arbitrary(),
            codecs: arbitrary(),
            ingress: arbitrary(),
            weights: arbitrary(),
        },
        k,
        b,
        args,
        names: arbitrary(),
        m,
    }
}

/// The event that does nothing, written down.
pub open spec fn written_idle() -> EventExecution {
    idle(Mem { bytes: IMap::empty() })
}

/// From a memory where some fact of the contract does not hold, nothing is asked, and nothing done
/// is right.
proof fn lemma_idle(sem: Sem, k: KernelContract, args: Args, m: Mem)
    requires
        k.events.len() >= 1 && !facts_there(k, args, m),
        forall|j: int| 0 <= j < k.events.len() - 1 ==> (#[trigger] k.events[j]).int_post.len() == 0,
        k.events.len() > 1 ==> k.events.last().int_post.len() == 0,
    ensures
        one_is_good(sem, k, args, written_idle(), IMap::empty(), m),
{
    let ue = unit_from(k.events.len(), written_idle(), args, IMap::empty(), m);
    assert(apply(m, written_idle()).bytes =~= m.bytes);
    assert forall|j: int| 0 <= j < k.events.len() implies (#[trigger] ue.events[j]) == idle(m) by {}
    let j = choose|j: int|
        0 <= j < k.events.len() && !ints_hold((#[trigger] k.events[j]).int_pre, m, args);
    assert(!all_int_pre(k, ue)) by {
        assert(!ints_hold(k.events[j].int_pre, ue.events[j].m0, ue.args));
    }
    assert forall|i: int| 0 <= i < k.events.len() implies event_ok(
        #[trigger] k.events[i],
        args,
        ue.events[i],
    ) by {
        if k.events.len() > 1 {
            assert(k.events[i].int_post.len() == 0);
        }
    }
    assert forall|i: int| 0 <= i < k.events.len() implies inside(
        k.events[i],
        args,
        #[trigger] ue.events[i],
    ) by {
        reveal(inside);
    }
    reveal(one_is_good);
}

/// Where a unit's facts hold, each byte of its outputs is one that its event may write: a server's
/// start shows it (`outputs_in_writes`).
proof fn lemma_written_there(d: Deployment, q: nat, u: int, args: Args, m: Mem)
    requires
        outputs_in_writes(d) && args_ok(d, q, args),
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len(),
        contract_of(d, q, u).events.len() == 1 && formed(contract_of(d, q, u)),
        all_rows(contract_of(d, q, u)) is None,
        ints_hold(contract_of(d, q, u).events[0].int_pre, m, args),
    ensures
        outputs_written(contract_of(d, q, u), args, m),
{
    let k = contract_of(d, q, u);
    let (at, vs) = (seq![m], out_views(k));
    assert(start_facts_hold(k, args, at)) by {
        reveal(start_facts_hold);
    }
    assert(output_words_kept(k, args, at, m)) by {
        reveal(output_words_kept);
    }
    assert(output_bytes_covered_by_writes(k, args, at, m)) by {
        reveal(outputs_in_writes);
    }
    assert forall|x: Addr| #[trigger] all_bytes(m, args, vs).contains(x) implies views_write_bytes(
        m,
        args,
        k.events[0].writes,
    ).contains(x) by {
        let o = choose|o: (int, Point)| #[trigger] byte_of(m, args, vs, o, x);
        let v = k.outputs[o.0].view;
        assert(vs[o.0] == v && plain(v)) by {
            reveal(formed);
        }
        assert(cell_bytes(m, args, o.1, v.cells[0]).contains(x));
        assert(cells_bytes(m, args, o.1, v.cells).contains(x));
        assert(byte_may_be_written(k, args, at, x)) by {
            reveal(output_bytes_covered_by_writes);
            assert(point_ok(m, args, k.outputs[o.0].view, o.1));
        }
        reveal(byte_may_be_written);
    }
}

/// What a shown unit's contract is, at arguments that the plan admits: known in form, all that it
/// reads on the GPUs, its last event of one launch at the most.
pub proof fn lemma_shown_form(
    sem: Sem,
    d: DeploymentData,
    ns: NodesData,
    t: LensData,
    q: int,
    u: int,
    args: Args,
)
    requires
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        unit_shown(sem, d, ns, t, q, u) && args_ok(d.den(), q as nat, args),
    ensures
        ({
            let k = contract_of(d.den(), q as nat, u);
            let ps = d.plans@[q].frame.params@;
            &&& k == d.contracts@[d.plans@[q].units@[u].contract.0 as int].den()
            &&& k.events.len() >= 1 && k.events.last().launches.len() <= 1
            &&& k.events.len() > 1 ==> k.events.last().int_post.len() == 0
            &&& formed(k) && can_be_met(sem, k, ps) && params_in(args, ps) && stores_own(k)
            &&& contract_on(args, gpus(d.den().devices), k) && rows_placed(k, args)
        }),
{
    reveal(unit_shown);
    let (dd, p, x) = (d.den(), d.plans@[q], d.plans@[q].units@[u]);
    let kd = d.contracts@[x.contract.0 as int];
    let k = contract_of(dd, q as nat, u);
    assert(k == kd.den() && dd.plans[q].frame == p.frame.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(k.events.len() >= 1 && k.events.last().launches.len() <= 1 && (k.events.len() > 1
        ==> k.events.last().int_post.len() == 0)) by {
        reveal(ContractData::den);
        reveal(EventData::den);
        assert(k.events.last() == kd.events@.last().den());
    }
    assert(formed(k)) by {
        reveal(can_be_met);
    }
    coral_plan_analysis::inside::lemma_frame_params(dd, q as nat, args, p.frame);
    assert(contract_on(args, gpus(dd.devices), k) && rows_placed(k, args)) by {
        reveal(on_gpus);
    }
}

/// **Where a shown unit starts from a memory in which its facts hold.**
pub proof fn lemma_shown_starts(
    sem: Sem,
    d: DeploymentData,
    ns: NodesData,
    t: LensData,
    q: int,
    u: int,
    args: Args,
    m0: Mem,
) -> (at: (Here, UnitLens))
    requires
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        unit_shown(sem, d, ns, t, q, u) && args_ok(d.den(), q as nat, args),
        outputs_in_writes(d.den()) && facts_there(contract_of(d.den(), q as nat, u), args, m0),
    ensures
        ({
            let k = contract_of(d.den(), q as nat, u);
            &&& starts_here(k, d.plans@[q].frame.params@, at.0, at.1) && at.0.args == args && at.0.m
                == m0
            &&& starts_right(k, args, m0)
        }),
{
    lemma_shown_form(sem, d, ns, t, q, u, args);
    reveal(unit_shown);
    let (dd, p, x) = (d.den(), d.plans@[q], d.plans@[q].units@[u]);
    let kd = d.contracts@[x.contract.0 as int];
    let k = contract_of(dd, q as nat, u);
    assert(dd.plans.len() == d.plans@.len() && dd.plans[q].units.len() == p.units@.len()
        && dd.plans[q].frame == p.frame.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(ints_hold(k.events[0].int_pre, m0, args));
    let graph = OperatorGraph {
        nodes: ns.den(),
        kinds: kinds_den(d.reference_graph.kinds@),
        ..arbitrary()
    };
    let h = at_graph(graph, k, x.binding.den(), args, m0);
    let l = lemma_unit_starts(h, (dd, q as nat), (t, p.frame), UnitParts { k: kd, b: x.binding });
    if all_rows(k) is None && k.events.len() == 1 {
        lemma_written_there(dd, q as nat, u, args, m0);
    }
    assert(rows_reach(k, p.frame.params@) && (k.events.len() > 1 ==> outputs_written(k, args, m0)))
        by {
        reveal(can_be_met);
        reveal(last_writes);
    }
    lemma_starts_right(h, l, p.frame.params@);
    lemma_plain_defined(k, args, m0);
    (h, l)
}

/// **What is written down from a memory `m0` is good from every memory whose GPUs hold the same.**
pub proof fn lemma_written_good(d: Deployment, x: Written, m0: Mem, g: Mem)
    requires
        x.right() && x.g == m0 && x.near == gpus(d.devices) && gpus_hold(d, m0, g),
        x.k.events.len() >= 1 && x.k.events.last().launches.len() <= 1 && stores_own(x.k),
    ensures
        forall|m: Mem| #[trigger]
            gpus_hold(d, m, g) ==> one_is_good(x.sem, x.k, x.args, x.event(), x.vals, m) && alike(
                m0,
                m,
                x.near,
            ),
{
    let (k, args, near) = (x.k, x.args, x.near);
    assert forall|m: Mem| #[trigger] gpus_hold(d, m, g) implies one_is_good(
        x.sem,
        k,
        args,
        x.event(),
        x.vals,
        m,
    ) && alike(m0, m, near) by {
        lemma_gpus_agree(d, m0, m, g, near);
        assert(bytes_on(near) =~= ISet::new(|a: Addr| near.contains(a.device)));
        lemma_met(x, m);
        let ue = x.unit(m);
        assert forall|j: int| 0 <= j < k.events.len() implies inside(
            k.events[j],
            args,
            #[trigger] ue.events[j],
        ) by {
            reveal(inside);
        }
        reveal(one_is_good);
    }
}

/// **Where no memory with the GPUs' bytes `g` has all facts of the contract, nothing is asked, and
/// nothing done is good.**
pub proof fn lemma_idle_good(sem: Sem, d: Deployment, k: KernelContract, args: Args, g: Mem)
    requires
        formed(k) && k.events.len() >= 1 && (k.events.len() > 1 ==> k.events.last().int_post.len()
            == 0),
        forall|m: Mem| #[trigger] gpus_hold(d, m, g) ==> !facts_there(k, args, m),
    ensures
        forall|m: Mem| #[trigger]
            gpus_hold(d, m, g) ==> one_is_good(sem, k, args, written_idle(), IMap::empty(), m),
{
    assert forall|m: Mem| #[trigger] gpus_hold(d, m, g) implies one_is_good(
        sem,
        k,
        args,
        written_idle(),
        IMap::empty(),
        m,
    ) by {
        assert(forall|j: int|
            0 <= j < k.events.len() - 1 ==> (#[trigger] k.events[j]).int_post.len() == 0) by {
            reveal(formed);
        }
        lemma_idle(sem, k, args, m);
    }
}

/// **A unit that the walk has shown can go on well, whatever the GPUs hold.**
proof fn lemma_shown_can(
    sem: Sem,
    d: DeploymentData,
    ns: NodesData,
    t: LensData,
    q: int,
    u: int,
    args: Args,
    g: Mem,
)
    requires
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        unit_shown(sem, d, ns, t, q, u) && args_ok(d.den(), q as nat, args),
        outputs_in_writes(d.den()),
    ensures
        can_good(sem, d.den(), q as nat, u, args, g),
{
    let dd = d.den();
    let k = contract_of(dd, q as nat, u);
    let near = gpus(dd.devices);
    lemma_shown_form(sem, d, ns, t, q, u, args);
    if exists|m0: Mem| gpus_hold(dd, m0, g) && #[trigger] facts_there(k, args, m0) {
        let m0 = choose|m0: Mem| gpus_hold(dd, m0, g) && #[trigger] facts_there(k, args, m0);
        let (h, l) = lemma_shown_starts(sem, d, ns, t, q, u, args, m0);
        assert(starts_here(k, d.plans@[q].frame.params@, h, l));
        let vals = choose|vals: IMap<(int, int), Tensor>| #[trigger]
            values_good(sem, k, args, m0, vals);
        assert(values_good(sem, k, args, m0, vals)) by {
            reveal(can_be_met);
        }
        let w = lemma_written_down(sem, k, args, near, m0, vals);
        lemma_written_good(dd, w, m0, g);
        lemma_unit_can(sem, (dd, q as nat, u), args, g, w.event(), vals);
    } else {
        lemma_idle_good(sem, dd, k, args, g);
        lemma_unit_can(sem, (dd, q as nat, u), args, g, written_idle(), IMap::empty());
    }
}

/// Whether device `x` is a host.
pub fn on_host(d: &DeploymentData, x: u64) -> (r: bool)
    ensures
        r == is_host(d.den().devices, DeviceId(x as nat)),
{
    proof {
        reveal(DeploymentData::den);
    }
    x < d.devices.len() as u64 && matches!(d.devices[x as usize].kind, DeviceKindData::Host)
}

/// Unit `u` of plan `q` has the one event `k.events@[0]` of one launch, by the plan's data.
spec fn has_one_launch(d: DeploymentData, q: int, u: int) -> bool {
    let c = d.plans@[q].units@[u].contract.0 as int;
    &&& 0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && c < d.contracts@.len()
    &&& d.contracts@[c].events@.len() == 1 && d.contracts@[c].events@[0].launches@.len() == 1
}

/// The launch of that unit.
spec fn launch_there(d: DeploymentData, q: int, u: int) -> LaunchData {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[0].launches@[0]
}

/// The core's contract of such a unit is the one that the data has.
proof fn lemma_unit_data(d: DeploymentData, q: int, u: int)
    requires
        has_one_launch(d, q, u),
    ensures
        ({
            let (k, e) = (
                contract_of(d.den(), q as nat, u),
                d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[0],
            );
            &&& k.events.len() == 1 && k.events[0] == e.den() && e.den().launches.len() == 1
            &&& e.den().launches[0] == launch_there(d, q, u).den()
            &&& e.den().launches[0].device == DeviceId(launch_there(d, q, u).device as nat)
            &&& e.den().launches[0].peer == match launch_there(d, q, u).peer {
                Some(h) => Some(DeviceId(h as nat)),
                None => None,
            }
            &&& d.den().plans[q].frame == d.plans@[q].frame.den()
        }),
{
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
}

/// A unit whose launch is on a host is the engine's.
proof fn lemma_on_a_host(d: DeploymentData, q: int, u: int)
    requires
        has_one_launch(d, q, u),
        is_host(d.den().devices, DeviceId(launch_there(d, q, u).device as nat)),
    ensures
        !is_gpu_unit(d.den(), q as nat, u),
{
    lemma_unit_data(d, q, u);
    if is_gpu_unit(d.den(), q as nat, u) {
        lemma_gpu_unit(d.den(), q as nat, u);
        let k = contract_of(d.den(), q as nat, u);
        assert(is_host(d.den().devices, k.events[0].launches[0].device));
    }
}

/// So is one that copies from a host into a buffer on a GPU: its write `w` has a cell there.
proof fn lemma_an_upload(d: DeploymentData, q: int, u: int, w: int)
    requires
        has_one_launch(d, q, u),
        !is_host(d.den().devices, DeviceId(launch_there(d, q, u).device as nat)),
        launch_there(d, q, u).peer matches Some(h) && is_host(d.den().devices, DeviceId(h as nat)),
        ({
            let ws = d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[0].writes@;
            let f = d.plans@[q].frame;
            let b = ws[w].write_units@[0].buffer.0 as int;
            &&& 0 <= w < ws.len() && ws[w].write_units@.len() > 0 && b < f.buffers@.len()
            &&& f.buffers@[b].alloc < f.allocs@.len() && !is_host(
                d.den().devices,
                DeviceId(f.allocs@[f.buffers@[b].alloc as int].device as nat),
            )
        }),
    ensures
        !is_gpu_unit(d.den(), q as nat, u),
{
    lemma_unit_data(d, q, u);
    let (dd, f) = (d.den(), d.plans@[q].frame);
    let e = d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[0];
    let b = e.writes@[w].write_units@[0].buffer.0;
    assert(buffer_device(f.den(), BufferId(b as nat)) == DeviceId(
        f.allocs@[f.buffers@[b as int].alloc as int].device as nat,
    )) by {
        reveal(FrameData::den);
    }
    assert(cells_in(e.den().writes[w].write_units, BufferId(b as nat)) && w < e.den().writes.len())
        by {
        reveal(EventData::den);
        reveal(ViewData::den);
        assert(e.den().writes[w] == e.writes@[w].den());
        assert(e.den().writes[w].write_units[0] == e.writes@[w].write_units@[0].den());
    }
    assert(event_uploads(dd, q as nat, e.den())) by {
        reveal(event_uploads);
    }
    if is_gpu_unit(dd, q as nat, u) {
        lemma_gpu_unit(dd, q as nat, u);
    }
}

/// Whether some code of the host does the unit, or it is an upload: then nobody gives a result for
/// it.
fn is_the_engines(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
    ensures
        r ==> !is_gpu_unit(d.den(), q as nat, u as int),
{
    let p = &d.plans[q];
    let c = p.units[u].contract.0;
    if c >= d.contracts.len() as u64 {
        return false;
    }
    let k = &d.contracts[c as usize];
    if k.events.len() != 1 || k.events[0].launches.len() != 1 {
        return false;
    }
    let e = &k.events[0];
    let l = &e.launches[0];
    if on_host(d, l.device) {
        proof {
            lemma_on_a_host(*d, q as int, u as int);
        }
        return true;
    }
    let Some(from) = l.peer else {
        return false;
    };
    if !on_host(d, from) {
        return false;
    }
    let mut w: usize = 0;
    while w < e.writes.len()
        invariant
            w <= e.writes@.len() && has_one_launch(*d, q as int, u as int),
            *p == d.plans@[q as int] && *e
                == d.contracts@[p.units@[u as int].contract.0 as int].events@[0],
            !is_host(d.den().devices, DeviceId(launch_there(*d, q as int, u as int).device as nat)),
            launch_there(*d, q as int, u as int).peer matches Some(h) && is_host(
                d.den().devices,
                DeviceId(h as nat),
            ),
        decreases e.writes@.len() - w,
    {
        let cs = &e.writes[w].write_units;
        if !cs.is_empty() {
            let b = cs[0].buffer.0;
            if b < p.frame.buffers.len() as u64 {
                let a = p.frame.buffers[b as usize].alloc;
                if a < p.frame.allocs.len() as u64 && !on_host(
                    d,
                    p.frame.allocs[a as usize].device,
                ) {
                    proof {
                        lemma_an_upload(*d, q as int, u as int, w as int);
                    }
                    return true;
                }
            }
        }
        w += 1;
    }
    false
}

/// One unit of the walk.
fn check_one<O, C, J, I>(
    d: &DeploymentData,
    (ns, t): (&NodesData, &LensData),
    (q, u): (usize, usize),
    asked: &mut StartAnswers,
) -> (r: bool) where C: HoldsFloats<J>, O: HoldsFamilies<I>
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r ==> unit_shown(
            meaning::<O, C>(d.policy.ops@, d.policy.codecs@),
            *d,
            *ns,
            *t,
            q as int,
            u as int,
        ),
{
    let (p, x) = (&d.plans[q], &d.plans[q].units[u]);
    let c = x.contract.0;
    if c >= d.contracts.len() as u64 {
        return false;
    }
    let k = &d.contracts[c as usize];
    if k.events.is_empty() {
        return false;
    }
    let e = &k.events[k.events.len() - 1];
    if e.launches.len() > 1 || k.events.len() > 1 && !e.int_post.is_empty() || !check_plain_args(k)
        || !check_stores_own(k) {
        return false;
    }
    let tables = UnitTables {
        nodes: ns,
        kinds: &d.reference_graph.kinds,
        lens: t,
        frame: &p.frame,
    };
    let site = Site {
        plan: None,
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    let mut steps: u64 = 0;
    let bound = check_unit(&tables, k, &x.binding, site, asked, &mut steps).is_ok();
    let r = bound && check_contract::<O, C, J, I>(
        k,
        &p.frame.params,
        (&d.policy.ops, &d.policy.codecs),
    ).is_ok() && check_on_gpus(k, &p.frame, &d.devices);
    proof {
        reveal(unit_shown);
        reveal(DeploymentData::den);
        assert(d.den().devices =~= d.devices@.map_values(|x: DeviceData| x.den()));
    }
    r
}

/// The walk has shown each kernel's unit of each plan, but for those that copy a block, of which
/// another statement speaks (`copied_out::block_shown`).
#[verifier::opaque]
pub open spec fn all_shown(sem: Sem, d: DeploymentData, ns: NodesData, t: LensData) -> bool {
    forall|q: int, u: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_shown(
            sem,
            d,
            ns,
            t,
            q,
            u,
        ) || copies_a_block(d.den(), q as nat, u) || !is_gpu_unit(d.den(), q as nat, u)
}

/// One of them.
pub proof fn lemma_all_shown(
    sem: Sem,
    d: DeploymentData,
    ns: NodesData,
    t: LensData,
    q: int,
    u: int,
)
    requires
        all_shown(sem, d, ns, t) && 0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        is_gpu_unit(d.den(), q as nat, u) && !copies_a_block(d.den(), q as nat, u),
    ensures
        unit_shown(sem, d, ns, t, q, u),
{
    reveal(all_shown);
}

/// **Whether each kernel's unit of each plan can go on well.** The first unit of which the answer
/// is no is told to `told`: its plan and its number there.
pub fn check_units<O, C, J, I>(d: &DeploymentData, ns: &NodesData, t: &LensData) -> (r: Result<
    (),
    (usize, usize),
>) where C: HoldsFloats<J>, O: HoldsFamilies<I>
    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
        outputs_in_writes(d.den()),
    ensures
        r is Ok ==> every_unit_can(meaning::<O, C>(d.policy.ops@, d.policy.codecs@), d.den())
            && all_shown(meaning::<O, C>(d.policy.ops@, d.policy.codecs@), *d, *ns, *t),
{
    let ghost sem = meaning::<O, C>(d.policy.ops@, d.policy.codecs@);
    let mut asked = StartAnswers::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && sem == meaning::<O, C>(d.policy.ops@, d.policy.codecs@),
            ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
            forall|a: int, u: int|
                0 <= a < q && 0 <= u < d.plans@[a].units@.len() ==> #[trigger] unit_shown(
                    sem,
                    *d,
                    *ns,
                    *t,
                    a,
                    u,
                ) || block_shown(d.den(), a as nat, u) || !is_gpu_unit(d.den(), a as nat, u),
        decreases d.plans@.len() - q,
    {
        let n = d.plans[q].units.len();
        let mut u: usize = 0;
        while u < n
            invariant
                u <= n && n == d.plans@[q as int].units@.len() && q < d.plans@.len(),
                sem == meaning::<O, C>(d.policy.ops@, d.policy.codecs@),
                ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
                forall|x: int|
                    0 <= x < u ==> #[trigger] unit_shown(sem, *d, *ns, *t, q as int, x)
                        || block_shown(d.den(), q as nat, x) || !is_gpu_unit(d.den(), q as nat, x),
            decreases n - u,
        {
            if !is_the_engines(d, q, u) && !check_copied_out(d, q, u) && !check_one::<O, C, J, I>(
                d,
                (ns, t),
                (q, u),
                &mut asked,
            ) {
                return Err((q, u));
            }
            u += 1;
        }
        q += 1;
    }
    proof {
        let dd = d.den();
        assert(dd.plans.len() == d.plans@.len() && forall|a: int|
            0 <= a < dd.plans.len() ==> (#[trigger] dd.plans[a]).units.len()
                == d.plans@[a].units@.len()) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        assert forall|a: nat, u: int, args: Args, g: Mem|
            a < dd.plans.len() && 0 <= u < dd.plans[a as int].units.len() && args_ok(dd, a, args)
                && is_gpu_unit(dd, a, u) implies #[trigger] can_good(sem, dd, a, u, args, g) by {
            assert(unit_shown(sem, *d, *ns, *t, a as int, u) || block_shown(dd, a, u)
                || !is_gpu_unit(dd, a, u));
            if block_shown(dd, a, u) {
                reveal(always_can);
            } else {
                lemma_shown_can(sem, *d, *ns, *t, a as int, u, args, g);
            }
        }
        reveal(every_unit_can);
        reveal(all_shown);
    }
    Ok(())
}

} // verus!
