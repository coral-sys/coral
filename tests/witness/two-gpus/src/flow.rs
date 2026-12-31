//! **Values reach their readers, for any plan given as a table.** A `Flow` lists, unit by unit,
//! what each port reads and from where, and what each output stores, each with its buffer.
//! `lemma_flow_values`: if the table is the plan (`flow_is`), every port's source stores exactly
//! what the port reads and no unit in between stores into that buffer (`flow_ok`), and the buffers
//! are apart (`regions_ok`), then the plan meets the value half of `reaching_defs_ok`.
use crate::buffers::*;
use crate::local::*;
use crate::plain::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The table
/// A stored value: the buffer it is in, the view that reads it, and its name.
pub struct FlowPlace {
    pub buf: nat,
    pub view: View,
    pub target: TargetName,
}

/// The fact a place states.
pub open spec fn stored(p: FlowPlace) -> MemAssert {
    MemAssert::Stores { view: p.view, target: p.target }
}

/// Where a value comes from: the step's entry fact `x`, or output `o` of unit `u`.
pub enum FlowSrc {
    Entry(int),
    Unit(int, int),
}

/// Bytes a unit also reads or writes that carry no value of the model: the buffer and the view
/// (footprint only).
pub struct FlowSide {
    pub buf: nat,
    pub view: View,
}

/// How a unit's events share its footprint. `Whole`: one event reads every port, then the side
/// reads, and writes every output, then the side writes. `PerRank(h)`: one event a rank (two), no
/// side bytes; event `e` reads ports `e * h .. e * h + h`, writes output `e`, and assumes the
/// integer facts `pres[e]` (a kernel launched on both ranks, each on its own rank's buffers).
pub enum EventSplit {
    Whole,
    PerRank(nat, Seq<Seq<IntPre>>),
    /// One event that reads and writes the side views alone, blocks that hold the ports and the
    /// outputs, assumes no integer fact and promises these after it (as `int_post`'s first facts):
    /// a copy.
    Moved(Seq<MemAssert>),
}

/// Where an integer fact comes from: integer entry fact `y` of the plan (an index into
/// `Flow::int_entry`), or fact `g` that unit `u` promises after its one event.
pub enum IntFrom {
    Entry(int),
    Post(int, int),
}

/// An integer fact one event assumes: the fact, the buffer whose bytes it reads, and where it comes
/// from.
pub struct IntPre {
    pub fact: MemAssert,
    pub buf: nat,
    pub src: IntFrom,
}

/// One unit: what its ports read and where that comes from, what its outputs store, the value it
/// computes (`None` for a copy), the side bytes it reads and writes after its ports and outputs,
/// and how its events share that footprint.
pub struct FlowUnit {
    pub ports: Seq<FlowPlace>,
    pub srcs: Seq<FlowSrc>,
    pub outs: Seq<FlowPlace>,
    pub node: Option<GraphNodeId>,
    pub side_reads: Seq<FlowSide>,
    pub side_writes: Seq<FlowSide>,
    pub split: EventSplit,
}

/// A plan: its units in submission order, its entry facts (stored values, then integer facts), its
/// exit facts, and where each exit fact comes from.
pub struct Flow {
    pub units: Seq<FlowUnit>,
    pub entry: Seq<FlowPlace>,
    pub int_entry: Seq<MemAssert>,
    pub sync: ISet<(nat, nat)>,
    pub exit: Seq<FlowPlace>,
    pub exit_srcs: Seq<FlowSrc>,
}

/// The place a source stores.
pub open spec fn src_place(fl: Flow, s: FlowSrc) -> FlowPlace {
    match s {
        FlowSrc::Entry(x) => fl.entry[x],
        FlowSrc::Unit(u, o) => fl.units[u].outs[o],
    }
}

/// The first unit that runs after a source.
pub open spec fn src_next(s: FlowSrc) -> int {
    match s {
        FlowSrc::Entry(_) => 0,
        FlowSrc::Unit(u, _) => u + 1,
    }
}

pub open spec fn src_in_range(fl: Flow, s: FlowSrc) -> bool {
    match s {
        FlowSrc::Entry(x) => 0 <= x < fl.entry.len(),
        FlowSrc::Unit(u, o) => 0 <= u < fl.units.len() && 0 <= o < fl.units[u].outs.len(),
    }
}

/// Unit `u` stores nothing into buffer `b`.
pub open spec fn quiet(fl: Flow, u: int, b: nat) -> bool {
    &&& forall|o: int| 0 <= o < fl.units[u].outs.len() ==> (#[trigger] fl.units[u].outs[o]).buf != b
    &&& forall|s: int|
        0 <= s < fl.units[u].side_writes.len() ==> (#[trigger] fl.units[u].side_writes[s]).buf != b
}

/// Source `s` stores exactly place `p`, before unit `hi`, and no unit in between stores into `p`'s
/// buffer.
pub open spec fn src_ok(fl: Flow, s: FlowSrc, p: FlowPlace, hi: int) -> bool {
    &&& src_in_range(fl, s)
    &&& src_place(fl, s) == p
    &&& src_next(s) <= hi
    &&& forall|v: int| src_next(s) <= v < hi ==> #[trigger] quiet(fl, v, p.buf)
}

/// A value port `p` of unit `u` reads is computed by an earlier unit, or by none.
pub open spec fn port_ordered(fl: Flow, u: int, p: int) -> bool {
    forall|u2: int|
        0 <= u2 < fl.units.len() && (#[trigger] fl.units[u2]).node == Some(
            fl.units[u].ports[p].target.node,
        ) ==> u2 < u
}

pub open spec fn port_ok(fl: Flow, u: int, p: int) -> bool {
    src_ok(fl, fl.units[u].srcs[p], fl.units[u].ports[p], u) && port_ordered(fl, u, p)
}

/// The integer facts unit `u`'s events assume, event by event (only the `PerRank` ones assume any).
pub open spec fn unit_pres(f: FlowUnit) -> Seq<Seq<IntPre>> {
    match f.split {
        EventSplit::Whole => Seq::empty(),
        EventSplit::PerRank(_, pres) => pres,
        EventSplit::Moved(_) => Seq::empty(),
    }
}

/// The integer facts unit `u` promises after its one event (none unless it is a `Moved` unit).
pub open spec fn unit_posts(f: FlowUnit) -> Seq<MemAssert> {
    match f.split {
        EventSplit::Moved(posts) => posts,
        _ => Seq::empty(),
    }
}

/// Integer fact `a` of unit `u` has its source: an integer entry fact verbatim, which no unit
/// stores into; or what an earlier `Moved` unit promises verbatim, with a sync edge from it to `u`,
/// and no other unit storing into the buffer.
pub open spec fn pre_src_ok(fl: Flow, u: int, a: IntPre) -> bool {
    match a.src {
        IntFrom::Entry(y) => {
            &&& 0 <= y < fl.int_entry.len()
            &&& fl.int_entry[y] == a.fact
            &&& forall|v: int| 0 <= v < fl.units.len() ==> #[trigger] quiet(fl, v, a.buf)
        },
        IntFrom::Post(u2, g) => {
            &&& 0 <= u2 < u
            &&& fl.units[u2].split is Moved
            &&& 0 <= g < unit_posts(fl.units[u2]).len()
            &&& unit_posts(fl.units[u2])[g] == a.fact
            &&& fl.sync.contains((u2 as nat, u as nat))
            &&& forall|v: int| 0 <= v < fl.units.len() && v != u2 ==> #[trigger] quiet(fl, v, a.buf)
        },
    }
}

/// Unit `u`'s integer facts each have their source (`pre_src_ok`) and are integer facts.
pub open spec fn pres_ok(fl: Flow, u: int) -> bool {
    forall|e: int, f: int|
        0 <= e < unit_pres(fl.units[u]).len() && 0 <= f < unit_pres(fl.units[u])[e].len() ==> {
            let a = #[trigger] unit_pres(fl.units[u])[e][f];
            &&& pre_src_ok(fl, u, a)
            &&& !(a.fact is Stores)
        }
}

/// **The static check of a table.** Opaque: read through the lemmas below.
#[verifier::opaque]
pub open spec fn flow_ok(fl: Flow) -> bool {
    &&& fl.units.len() >= 1
    &&& forall|u: int| 0 <= u < fl.units.len() ==> #[trigger] pres_ok(fl, u)
    &&& forall|u: int, p: int|
        0 <= u < fl.units.len() && 0 <= p < fl.units[u].ports.len() ==> #[trigger] port_ok(fl, u, p)
    &&& forall|x: int|
        0 <= x < fl.exit.len() ==> #[trigger] src_ok(
            fl,
            fl.exit_srcs[x],
            fl.exit[x],
            fl.units.len() as int,
        )
}

/// Contract `k` and binding `b` are what the table says of unit `u`: one event with no integer
/// precondition, that stores what the outputs name.
#[verifier::opaque]
pub open spec fn unit_as(
    k: KernelContract,
    b: Binding,
    ports: Seq<FlowPlace>,
    outs: Seq<FlowPlace>,
    sreads: Seq<FlowSide>,
    swrites: Seq<FlowSide>,
    n: Option<GraphNodeId>,
) -> bool {
    &&& k.inputs.len() == ports.len() && b.inputs.len() == ports.len()
    &&& plain_ports(k)
    &&& forall|p: int|
        0 <= p < ports.len() ==> k.inputs[p].view == (#[trigger] ports[p]).view && b.inputs[p]
            == ports[p].target
    &&& k.outputs.len() == outs.len() && b.outputs.len() == outs.len()
    &&& forall|o: int|
        0 <= o < outs.len() ==> k.outputs[o].view == (#[trigger] outs[o]).view && b.outputs[o]
            == outs[o].target
    &&& k.events.len() == 1 && k.events[0].int_pre.len() == 0
    &&& k.events[0].writes.len() == outs.len() + swrites.len()
    &&& forall|o: int| 0 <= o < outs.len() ==> k.events[0].writes[o] == (#[trigger] outs[o]).view
    &&& forall|x: int|
        0 <= x < swrites.len() ==> k.events[0].writes[outs.len() + x] == (
        #[trigger] swrites[x]).view
    &&& k.events[0].reads.len() == ports.len() + sreads.len()
    &&& forall|p: int| 0 <= p < ports.len() ==> k.events[0].reads[p] == (#[trigger] ports[p]).view
    &&& forall|x: int|
        0 <= x < sreads.len() ==> k.events[0].reads[ports.len() + x] == (#[trigger] sreads[x]).view
    &&& match n {
        Some(x) => k.body.len() == 1 && b.body_nodes.len() == 1 && b.body_nodes[0] == x,
        None => k.body.len() == 0,
    }
}

/// Contract `k` and binding `b` are what the table says of a unit launched on both ranks
/// (`EventSplit::PerRank(h)`): its ports, outputs and value as in `unit_as`; two events with no
/// integer precondition, event `e` reading ports `e * h .. e * h + h`, storing through output `e`
/// only, and assuming the facts `pres[e]`.
#[verifier::opaque]
pub open spec fn unit_ranks(
    k: KernelContract,
    b: Binding,
    ports: Seq<FlowPlace>,
    outs: Seq<FlowPlace>,
    h: nat,
    pres: Seq<Seq<IntPre>>,
    n: Option<GraphNodeId>,
) -> bool {
    &&& k.inputs.len() == ports.len() && b.inputs.len() == ports.len()
    &&& plain_ports(k)
    &&& forall|p: int|
        0 <= p < ports.len() ==> k.inputs[p].view == (#[trigger] ports[p]).view && b.inputs[p]
            == ports[p].target
    &&& k.outputs.len() == outs.len() && b.outputs.len() == outs.len()
    &&& forall|o: int|
        0 <= o < outs.len() ==> k.outputs[o].view == (#[trigger] outs[o]).view && b.outputs[o]
            == outs[o].target
    &&& ports.len() == 2 * h && outs.len() == 2
    &&& k.events.len() == 2
    &&& pres.len() == 2
    &&& forall|e: int| 0 <= e < 2 ==> (#[trigger] k.events[e]).int_pre.len() == pres[e].len()
    &&& forall|e: int, f: int|
        0 <= e < 2 && 0 <= f < pres[e].len() ==> (#[trigger] k.events[e].int_pre[f])
            == pres[e][f].fact
    &&& forall|e: int| 0 <= e < 2 ==> (#[trigger] k.events[e]).writes == seq![outs[e].view]
    &&& forall|e: int| 0 <= e < 2 ==> (#[trigger] k.events[e]).reads.len() == h
    &&& forall|e: int, i: int|
        0 <= e < 2 && 0 <= i < h ==> (#[trigger] k.events[e].reads[i]) == ports[e * h + i].view
    &&& match n {
        Some(x) => k.body.len() == 1 && b.body_nodes.len() == 1 && b.body_nodes[0] == x,
        None => k.body.len() == 0,
    }
}

/// Contract `k` and binding `b` are what the table says of a `Moved` unit: ports, outputs and value
/// as in `unit_as`; one event that reads and writes the side views alone, with no integer
/// precondition, and promises `posts` first after it.
#[verifier::opaque]
pub open spec fn unit_moved(
    k: KernelContract,
    b: Binding,
    ports: Seq<FlowPlace>,
    outs: Seq<FlowPlace>,
    sreads: Seq<FlowSide>,
    swrites: Seq<FlowSide>,
    posts: Seq<MemAssert>,
    n: Option<GraphNodeId>,
) -> bool {
    &&& k.inputs.len() == ports.len() && b.inputs.len() == ports.len()
    &&& plain_ports(k)
    &&& forall|p: int|
        0 <= p < ports.len() ==> k.inputs[p].view == (#[trigger] ports[p]).view && b.inputs[p]
            == ports[p].target
    &&& k.outputs.len() == outs.len() && b.outputs.len() == outs.len()
    &&& forall|o: int|
        0 <= o < outs.len() ==> k.outputs[o].view == (#[trigger] outs[o]).view && b.outputs[o]
            == outs[o].target
    &&& k.events.len() == 1
    &&& k.events[0].int_pre.len() == 0
    &&& posts.len() <= k.events[0].int_post.len()
    &&& forall|g: int| 0 <= g < posts.len() ==> (#[trigger] k.events[0].int_post[g]) == posts[g]
    &&& k.events[0].writes.len() == swrites.len()
    &&& forall|x: int|
        0 <= x < swrites.len() ==> k.events[0].writes[x] == (#[trigger] swrites[x]).view
    &&& k.events[0].reads.len() == sreads.len()
    &&& forall|x: int| 0 <= x < sreads.len() ==> k.events[0].reads[x] == (#[trigger] sreads[x]).view
    &&& match n {
        Some(x) => k.body.len() == 1 && b.body_nodes.len() == 1 && b.body_nodes[0] == x,
        None => k.body.len() == 0,
    }
}

/// Contract `k` and binding `b` are what the table says of unit `f`, by how its events share the
/// footprint.
pub open spec fn unit_is(k: KernelContract, b: Binding, f: FlowUnit) -> bool {
    match f.split {
        EventSplit::Whole => unit_as(k, b, f.ports, f.outs, f.side_reads, f.side_writes, f.node),
        EventSplit::PerRank(h, pres) => f.side_reads.len() == 0 && f.side_writes.len() == 0
            && unit_ranks(k, b, f.ports, f.outs, h, pres, f.node),
        EventSplit::Moved(posts) => unit_moved(
            k,
            b,
            f.ports,
            f.outs,
            f.side_reads,
            f.side_writes,
            posts,
            f.node,
        ),
    }
}

/// The table is plan `q` of `d`. Opaque: read through the lemmas below.
#[verifier::opaque]
pub open spec fn flow_is(d: Deployment, q: nat, fl: Flow) -> bool {
    let plan = d.plans[q as int];
    &&& plan.units.len() == fl.units.len()
    &&& forall|u: int|
        0 <= u < fl.units.len() ==> unit_is(
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            #[trigger] fl.units[u],
        )
    &&& plan.entry.len() == fl.entry.len() + fl.int_entry.len()
    &&& forall|x: int| 0 <= x < fl.entry.len() ==> plan.entry[x] == stored(#[trigger] fl.entry[x])
    &&& forall|y: int|
        0 <= y < fl.int_entry.len() ==> plan.entry[fl.entry.len() + y] == #[trigger] fl.int_entry[y]
    &&& plan.exit.len() == fl.exit.len()
    &&& forall|x: int| 0 <= x < fl.exit.len() ==> plan.exit[x] == stored(#[trigger] fl.exit[x])
    &&& plan.sync == fl.sync
}

/// Port `p` of unit `u`.
proof fn lemma_is_port(d: Deployment, q: nat, fl: Flow, u: int, p: int)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
        0 <= p < fl.units[u].ports.len(),
    ensures
        contract_of(d, q, u).inputs[p].view == fl.units[u].ports[p].view,
        contract_of(d, q, u).inputs[p].zero.len() == 0,
        plan_unit(d, q, u).binding.inputs[p] == fl.units[u].ports[p].target,
{
    reveal(flow_is);
    let f = fl.units[u];
    assert(unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f));
    reveal(unit_as);
    reveal(unit_ranks);
    reveal(unit_moved);
}

/// Output `o` of unit `u`.
proof fn lemma_is_out(d: Deployment, q: nat, fl: Flow, u: int, o: int)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
        0 <= o < fl.units[u].outs.len(),
    ensures
        o < contract_of(d, q, u).outputs.len(),
        contract_of(d, q, u).outputs[o].view == fl.units[u].outs[o].view,
        plan_unit(d, q, u).binding.outputs[o] == fl.units[u].outs[o].target,
{
    reveal(flow_is);
    let f = fl.units[u];
    assert(unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f));
    reveal(unit_as);
    reveal(unit_ranks);
    reveal(unit_moved);
}

/// How many ports unit `u` has, and what it computes.
proof fn lemma_is_body(d: Deployment, q: nat, fl: Flow, u: int)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
    ensures
        contract_of(d, q, u).inputs.len() == fl.units[u].ports.len(),
        match fl.units[u].node {
            Some(x) => contract_of(d, q, u).body.len() == 1 && plan_unit(
                d,
                q,
                u,
            ).binding.body_nodes[0] == x,
            None => contract_of(d, q, u).body.len() == 0,
        },
{
    reveal(flow_is);
    let f = fl.units[u];
    assert(unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f));
    reveal(unit_as);
    reveal(unit_ranks);
    reveal(unit_moved);
}

/// Unit `u`'s one event stores through its outputs' views.
pub proof fn lemma_is_event(d: Deployment, q: nat, fl: Flow, u: int)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
        fl.units[u].split == EventSplit::Whole,
    ensures
        contract_of(d, q, u).events.len() == 1,
        contract_of(d, q, u).events[0].int_pre.len() == 0,
        contract_of(d, q, u).events[0].writes.len() == fl.units[u].outs.len()
            + fl.units[u].side_writes.len(),
        forall|o: int|
            0 <= o < fl.units[u].outs.len() ==> contract_of(d, q, u).events[0].writes[o] == (
            #[trigger] fl.units[u].outs[o]).view,
        forall|x: int|
            0 <= x < fl.units[u].side_writes.len() ==> contract_of(
                d,
                q,
                u,
            ).events[0].writes[fl.units[u].outs.len() + x] == (
            #[trigger] fl.units[u].side_writes[x]).view,
{
    reveal(flow_is);
    let f = fl.units[u];
    assert(unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f));
    reveal(unit_as);
}

/// Unit `u`'s two events, one a rank: each reads its rank's ports and stores through its rank's
/// output.
pub proof fn lemma_is_rank_events(
    d: Deployment,
    q: nat,
    fl: Flow,
    u: int,
    h: nat,
    pres: Seq<Seq<IntPre>>,
)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
        fl.units[u].split == EventSplit::PerRank(h, pres),
    ensures
        fl.units[u].side_reads.len() == 0,
        fl.units[u].side_writes.len() == 0,
        fl.units[u].ports.len() == 2 * h,
        fl.units[u].outs.len() == 2,
        contract_of(d, q, u).events.len() == 2,
        pres.len() == 2,
        forall|e: int|
            0 <= e < 2 ==> (#[trigger] contract_of(d, q, u).events[e]).int_pre.len()
                == pres[e].len(),
        forall|e: int, f: int|
            0 <= e < 2 && 0 <= f < pres[e].len() ==> (#[trigger] contract_of(
                d,
                q,
                u,
            ).events[e].int_pre[f]) == pres[e][f].fact,
        forall|e: int|
            0 <= e < 2 ==> (#[trigger] contract_of(d, q, u).events[e]).writes == seq![
                fl.units[u].outs[e].view,
            ],
        forall|e: int| 0 <= e < 2 ==> (#[trigger] contract_of(d, q, u).events[e]).reads.len() == h,
        forall|e: int, i: int|
            0 <= e < 2 && 0 <= i < h ==> (#[trigger] contract_of(d, q, u).events[e].reads[i])
                == fl.units[u].ports[e * h + i].view,
{
    reveal(flow_is);
    let f = fl.units[u];
    assert(unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f));
    reveal(unit_ranks);
}

/// Unit `u`'s one event, which moves its side views' bytes and promises `posts`.
pub proof fn lemma_is_moved_event(d: Deployment, q: nat, fl: Flow, u: int, posts: Seq<MemAssert>)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
        fl.units[u].split == EventSplit::Moved(posts),
    ensures
        contract_of(d, q, u).events.len() == 1,
        contract_of(d, q, u).events[0].int_pre.len() == 0,
        posts.len() <= contract_of(d, q, u).events[0].int_post.len(),
        forall|g: int|
            0 <= g < posts.len() ==> (#[trigger] contract_of(d, q, u).events[0].int_post[g])
                == posts[g],
        contract_of(d, q, u).events[0].writes.len() == fl.units[u].side_writes.len(),
        forall|x: int|
            0 <= x < fl.units[u].side_writes.len() ==> contract_of(d, q, u).events[0].writes[x] == (
            #[trigger] fl.units[u].side_writes[x]).view,
{
    reveal(flow_is);
    let f = fl.units[u];
    assert(unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f));
    reveal(unit_moved);
}

/// The plan's lengths and its entry and exit facts.
pub proof fn lemma_is_plan(d: Deployment, q: nat, fl: Flow)
    requires
        flow_is(d, q, fl),
    ensures
        d.plans[q as int].units.len() == fl.units.len(),
        d.plans[q as int].entry.len() == fl.entry.len() + fl.int_entry.len(),
        d.plans[q as int].exit.len() == fl.exit.len(),
        forall|x: int|
            0 <= x < fl.entry.len() ==> d.plans[q as int].entry[x] == stored(
                #[trigger] fl.entry[x],
            ),
        forall|y: int|
            0 <= y < fl.int_entry.len() ==> d.plans[q as int].entry[fl.entry.len() + y]
                == #[trigger] fl.int_entry[y],
        forall|x: int|
            0 <= x < fl.exit.len() ==> d.plans[q as int].exit[x] == stored(#[trigger] fl.exit[x]),
        d.plans[q as int].sync == fl.sync,
{
    reveal(flow_is);
}

// ---------------------------------------------------------------- Buffers
/// The bytes of each buffer.
pub type Regions = spec_fn(nat) -> ISet<Addr>;

/// Plan `q` of `d`, its table `fl`, the arguments and the buffers' bytes under them: what the frame
/// lemmas read.
pub struct FlowAt {
    pub d: Deployment,
    pub q: nat,
    pub fl: Flow,
    pub args: Args,
    pub rg: Regions,
}

/// Place `p` lies in its buffer, and its name reads no index word.
pub open spec fn placed(args: Args, rg: Regions, p: FlowPlace) -> bool {
    view_inside(args, p.view, rg(p.buf)) && target_no_index_words(p.target)
}

/// Every value the plan stores or starts from lies in its buffer, and different buffers share no
/// byte.
#[verifier::opaque]
pub open spec fn regions_ok(args: Args, fl: Flow, rg: Regions) -> bool {
    &&& forall|x: int| 0 <= x < fl.entry.len() ==> placed(args, rg, #[trigger] fl.entry[x])
    &&& forall|u: int, o: int|
        0 <= u < fl.units.len() && 0 <= o < fl.units[u].outs.len() ==> placed(
            args,
            rg,
            #[trigger] fl.units[u].outs[o],
        )
    &&& forall|u: int, x: int|
        0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_writes.len() ==> view_inside(
            args,
            (#[trigger] fl.units[u].side_writes[x]).view,
            rg(fl.units[u].side_writes[x].buf),
        )
    &&& forall|u: int, x: int|
        0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_reads.len() ==> view_inside(
            args,
            (#[trigger] fl.units[u].side_reads[x]).view,
            rg(fl.units[u].side_reads[x].buf),
        )
    &&& forall|u: int, e: int, f: int|
        0 <= u < fl.units.len() && 0 <= e < unit_pres(fl.units[u]).len() && 0 <= f < unit_pres(
            fl.units[u],
        )[e].len() ==> fact_inside(
            args,
            (#[trigger] unit_pres(fl.units[u])[e][f]).fact,
            rg(unit_pres(fl.units[u])[e][f].buf),
        )
    &&& forall|b1: nat, b2: nat| b1 != b2 ==> (#[trigger] rg(b1)).disjoint(#[trigger] rg(b2))
}

/// Integer fact `a` reads only bytes of `r`, at every memory.
pub open spec fn fact_inside(args: Args, a: MemAssert, r: ISet<Addr>) -> bool {
    forall|m: Mem| #[trigger] footprint(m, args, a).subset_of(r)
}

/// A source's place lies in its buffer.
proof fn lemma_src_placed(args: Args, fl: Flow, rg: Regions, s: FlowSrc)
    requires
        regions_ok(args, fl, rg),
        src_in_range(fl, s),
    ensures
        placed(args, rg, src_place(fl, s)),
{
    reveal(regions_ok);
}

// ---------------------------------------------------------------- One unit
/// The bytes of the buffers unit `u` stores into.
pub open spec fn unit_region(fl: Flow, rg: Regions, u: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            (exists|o: int|
                0 <= o < fl.units[u].outs.len() && rg(
                    (#[trigger] fl.units[u].outs[o]).buf,
                ).contains(x)) || (exists|s: int|
                0 <= s < fl.units[u].side_writes.len() && rg(
                    (#[trigger] fl.units[u].side_writes[s]).buf,
                ).contains(x)),
    )
}

/// A view inside `r` is inside any larger range.
proof fn lemma_inside_grow(args: Args, v: View, r: ISet<Addr>, r2: ISet<Addr>)
    requires
        view_inside(args, v, r),
        r.subset_of(r2),
    ensures
        view_inside(args, v, r2),
{
    reveal(view_inside);
}

/// Unit `u` stores only into its own buffers.
proof fn lemma_flow_writes(d: Deployment, q: nat, fl: Flow, args: Args, rg: Regions, u: int)
    requires
        flow_is(d, q, fl),
        regions_ok(args, fl, rg),
        0 <= u < fl.units.len(),
    ensures
        writes_inside(args, contract_of(d, q, u), unit_region(fl, rg, u)),
{
    match fl.units[u].split {
        EventSplit::Whole => lemma_flow_writes_whole(d, q, fl, args, rg, u),
        EventSplit::PerRank(h, pres) => lemma_flow_writes_ranks(
            FlowAt { d, q, fl, args, rg },
            u,
            h,
            pres,
        ),
        EventSplit::Moved(posts) => lemma_flow_writes_moved(
            FlowAt { d, q, fl, args, rg },
            u,
            posts,
        ),
    }
}

/// Output `o` of unit `u` lies in the unit's region.
proof fn lemma_out_inside(args: Args, fl: Flow, rg: Regions, u: int, o: int)
    requires
        regions_ok(args, fl, rg),
        0 <= u < fl.units.len(),
        0 <= o < fl.units[u].outs.len(),
    ensures
        view_inside(args, fl.units[u].outs[o].view, unit_region(fl, rg, u)),
{
    let pl = fl.units[u].outs[o];
    lemma_src_placed(args, fl, rg, FlowSrc::Unit(u, o));
    assert(rg(pl.buf).subset_of(unit_region(fl, rg, u)));
    lemma_inside_grow(args, pl.view, rg(pl.buf), unit_region(fl, rg, u));
}

proof fn lemma_flow_writes_whole(d: Deployment, q: nat, fl: Flow, args: Args, rg: Regions, u: int)
    requires
        flow_is(d, q, fl),
        regions_ok(args, fl, rg),
        0 <= u < fl.units.len(),
        fl.units[u].split == EventSplit::Whole,
    ensures
        writes_inside(args, contract_of(d, q, u), unit_region(fl, rg, u)),
{
    let k = contract_of(d, q, u);
    let w = unit_region(fl, rg, u);
    lemma_is_event(d, q, fl, u);
    let nout = fl.units[u].outs.len();
    assert forall|o: int| 0 <= o < k.events[0].writes.len() implies view_inside(
        args,
        #[trigger] k.events[0].writes[o],
        w,
    ) by {
        if o < nout {
            lemma_out_inside(args, fl, rg, u, o);
        } else {
            let x = o - nout;
            let sd = fl.units[u].side_writes[x];
            assert(k.events[0].writes[nout + x] == sd.view);
            assert(view_inside(args, sd.view, rg(sd.buf))) by {
                reveal(regions_ok);
            }
            assert(rg(sd.buf).subset_of(w));
            lemma_inside_grow(args, sd.view, rg(sd.buf), w);
        }
    }
    assert forall|j: int, o: int|
        0 <= j < k.events.len() && 0 <= o < k.events[j].writes.len() implies view_inside(
        args,
        #[trigger] k.events[j].writes[o],
        w,
    ) by {
        assert(j == 0);
    }
}

proof fn lemma_flow_writes_ranks(fa: FlowAt, u: int, h: nat, pres: Seq<Seq<IntPre>>)
    requires
        flow_is(fa.d, fa.q, fa.fl),
        regions_ok(fa.args, fa.fl, fa.rg),
        0 <= u < fa.fl.units.len(),
        fa.fl.units[u].split == EventSplit::PerRank(h, pres),
    ensures
        writes_inside(fa.args, contract_of(fa.d, fa.q, u), unit_region(fa.fl, fa.rg, u)),
{
    let (d, q, fl, args, rg) = (fa.d, fa.q, fa.fl, fa.args, fa.rg);
    let k = contract_of(d, q, u);
    let w = unit_region(fl, rg, u);
    lemma_is_rank_events(d, q, fl, u, h, pres);
    assert forall|j: int, o: int|
        0 <= j < k.events.len() && 0 <= o < k.events[j].writes.len() implies view_inside(
        args,
        #[trigger] k.events[j].writes[o],
        w,
    ) by {
        assert(k.events[j].writes == seq![fl.units[u].outs[j].view]);
        assert(o == 0);
        lemma_out_inside(args, fl, rg, u, j);
    }
}

proof fn lemma_flow_writes_moved(fa: FlowAt, u: int, posts: Seq<MemAssert>)
    requires
        flow_is(fa.d, fa.q, fa.fl),
        regions_ok(fa.args, fa.fl, fa.rg),
        0 <= u < fa.fl.units.len(),
        fa.fl.units[u].split == EventSplit::Moved(posts),
    ensures
        writes_inside(fa.args, contract_of(fa.d, fa.q, u), unit_region(fa.fl, fa.rg, u)),
{
    let (d, q, fl, args, rg) = (fa.d, fa.q, fa.fl, fa.args, fa.rg);
    let k = contract_of(d, q, u);
    let w = unit_region(fl, rg, u);
    lemma_is_moved_event(d, q, fl, u, posts);
    assert forall|j: int, o: int|
        0 <= j < k.events.len() && 0 <= o < k.events[j].writes.len() implies view_inside(
        args,
        #[trigger] k.events[j].writes[o],
        w,
    ) by {
        assert(j == 0);
        let sd = fl.units[u].side_writes[o];
        assert(view_inside(args, sd.view, rg(sd.buf))) by {
            reveal(regions_ok);
        }
        assert(rg(sd.buf).subset_of(w));
        lemma_inside_grow(args, sd.view, rg(sd.buf), w);
    }
}

/// A buffer unit `u` does not store into shares no byte with the ones it does.
proof fn lemma_region_apart(args: Args, fl: Flow, rg: Regions, u: int, b: nat)
    requires
        regions_ok(args, fl, rg),
        quiet(fl, u, b),
    ensures
        rg(b).disjoint(unit_region(fl, rg, u)),
{
    assert forall|x: Addr| rg(b).contains(x) implies !unit_region(fl, rg, u).contains(x) by {
        if unit_region(fl, rg, u).contains(x) {
            assert forall|o: int| 0 <= o < fl.units[u].outs.len() implies !rg(
                (#[trigger] fl.units[u].outs[o]).buf,
            ).contains(x) by {
                assert(rg(b).disjoint(rg(fl.units[u].outs[o].buf))) by {
                    reveal(regions_ok);
                }
            }
            assert forall|s: int| 0 <= s < fl.units[u].side_writes.len() implies !rg(
                (#[trigger] fl.units[u].side_writes[s]).buf,
            ).contains(x) by {
                assert(rg(b).disjoint(rg(fl.units[u].side_writes[s].buf))) by {
                    reveal(regions_ok);
                }
            }
        }
    }
}

/// A serialized record of plan `q` whose units kept to their bytes and copied exactly.
pub open spec fn flow_run(d: Deployment, fl: Flow, sem: Sem, st: PlanInvocation) -> bool {
    flow_is(d, st.plan, fl) && invocation_shape_ok(d, st) && invocation_framed(sem, d, st)
}

/// The memories around unit `u`.
proof fn lemma_run_unit(d: Deployment, fl: Flow, sem: Sem, st: PlanInvocation, u: int)
    requires
        flow_run(d, fl, sem, st),
        0 <= u < fl.units.len(),
    ensures
        st.units.len() == fl.units.len(),
        st.units[u].args == st.args,
        meets_frame(contract_of(d, st.plan, u), sem.codecs, st.units[u]),
        mem_before(st, u) == entry(st.units[u]),
        mem_before(st, u + 1) == exit(st.units[u]),
{
    reveal(invocation_framed);
    lemma_is_plan(d, st.plan, fl);
    if u + 1 < st.units.len() {
        assert(exit(st.units[u]) == entry(st.units[u + 1]));
    }
}

/// A serialized record of plan `q` whose events met the physical half of their contracts (both
/// halves of `reaching_defs_ok` give this much).
pub open spec fn flow_steps(d: Deployment, fl: Flow, st: PlanInvocation) -> bool {
    &&& flow_is(d, st.plan, fl)
    &&& invocation_shape_ok(d, st)
    &&& invocation_args_ok(d, st)
    &&& events_physical_ok(d, st)
}

/// Unit `u`'s events each had their integer precondition at their entry memory.
pub open spec fn unit_ints(d: Deployment, st: PlanInvocation, u: int) -> bool {
    forall|j: int|
        0 <= j < st.units[u].events.len() ==> ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        )
}

/// A met contract met its physical half.
pub proof fn lemma_run_steps(d: Deployment, fl: Flow, sem: Sem, st: PlanInvocation)
    requires
        flow_run(d, fl, sem, st),
        invocation_args_ok(d, st),
    ensures
        flow_steps(d, fl, st),
{
    assert forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies event_ok(
        contract_of(d, st.plan, u).events[j],
        st.args,
        #[trigger] st.units[u].events[j],
    ) by {
        reveal(invocation_framed);
        reveal(meets_frame);
        assert(meets_frame(contract_of(d, st.plan, u), sem.codecs, st.units[u]));
    }
}

/// Unit `u` leaves every buffer it does not store into alone, once its events had their integer
/// preconditions.
proof fn lemma_unit_keeps(d: Deployment, fl: Flow, st: PlanInvocation, rg: Regions, u: int, b: nat)
    requires
        flow_steps(d, fl, st),
        regions_ok(st.args, fl, rg),
        0 <= u < fl.units.len(),
        quiet(fl, u, b),
        unit_ints(d, st, u),
    ensures
        agree_on(entry(st.units[u]), exit(st.units[u]), rg(b)),
{
    let (k, ev, w) = (contract_of(d, st.plan, u), st.units[u], unit_region(fl, rg, u));
    lemma_is_plan(d, st.plan, fl);
    assert(ev.args == st.args && event_chain_ok(ev));
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(event_ok(contract_of(d, st.plan, u).events[j], st.args, st.units[u].events[j]));
    }
    assert forall|j: int| 0 <= j < k.events.len() implies ints_hold(
        #[trigger] k.events[j].int_pre,
        ev.events[j].m0,
        ev.args,
    ) by {
        assert(ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            st.units[u].events[j].m0,
            st.args,
        ));
    }
    lemma_flow_writes(d, st.plan, fl, st.args, rg, u);
    lemma_region_apart(st.args, fl, rg, u, b);
    lemma_unit_changes(k, ev, w);
    assert forall|x: Addr| #[trigger] rg(b).contains(x) implies w.complement().contains(x) by {}
}

/// An integer fact holds wherever the bytes it reads agree.
proof fn lemma_fact_carried(m0: Mem, m1: Mem, args: Args, a: MemAssert, r: ISet<Addr>)
    requires
        int_fact_holds(m0, args, a),
        fact_inside(args, a, r),
        agree_on(m0, m1, r),
    ensures
        int_fact_holds(m1, args, a),
{
    assert(footprint(m0, args, a).subset_of(r));
    assert(agree_on(m0, m1, footprint(m0, args, a)));
    lemma_frame(no_codecs(), m0, m1, args, IMap::empty(), a, IMap::empty());
}

/// Fact `f` of event `e` of unit `u` holds at the unit's entry: it held at the step's entry and no
/// earlier unit stored into its buffer.
proof fn lemma_pre_at_unit(
    d: Deployment,
    fl: Flow,
    st: PlanInvocation,
    rg: Regions,
    u: int,
    e: int,
    f: int,
)
    requires
        flow_steps(d, fl, st),
        flow_ok(fl),
        regions_ok(st.args, fl, rg),
        int_entry_holds(d, st),
        0 <= u < fl.units.len(),
        0 <= e < unit_pres(fl.units[u]).len(),
        0 <= f < unit_pres(fl.units[u])[e].len(),
        forall|v: int| 0 <= v < u ==> unit_ints(d, st, v),
    ensures
        int_fact_holds(entry(st.units[u]), st.args, unit_pres(fl.units[u])[e][f].fact),
{
    let a = unit_pres(fl.units[u])[e][f];
    let plan = d.plans[st.plan as int];
    lemma_is_plan(d, st.plan, fl);
    assert(pres_ok(fl, u)) by {
        reveal(flow_ok);
    }
    assert(pre_src_ok(fl, u, a) && !(a.fact is Stores));
    assert(fact_inside(st.args, a.fact, rg(a.buf))) by {
        reveal(regions_ok);
    }
    match a.src {
        IntFrom::Entry(y) => {
            let x = fl.entry.len() + y;
            assert(plan.entry[x] == fl.int_entry[y]);
            assert(!(plan.entry[x] is Stores));
            assert(int_fact_holds(invocation_entry(st), st.args, a.fact));
            assert forall|v: int| 0 <= v < u implies agree_on(
                entry(#[trigger] st.units[v]),
                exit(st.units[v]),
                rg(a.buf),
            ) by {
                assert(quiet(fl, v, a.buf));
                lemma_unit_keeps(d, fl, st, rg, v, a.buf);
            }
            lemma_units_agree(d, st, rg(a.buf), 0, u);
            assert(mem_before(st, 0) == invocation_entry(st));
            assert(mem_before(st, u) == entry(st.units[u]));
            lemma_fact_carried(
                invocation_entry(st),
                entry(st.units[u]),
                st.args,
                a.fact,
                rg(a.buf),
            );
        },
        IntFrom::Post(u2, g) => {
            lemma_post_holds(d, fl, st, rg, u2, g);
            assert forall|v: int| u2 + 1 <= v < u implies agree_on(
                entry(#[trigger] st.units[v]),
                exit(st.units[v]),
                rg(a.buf),
            ) by {
                assert(quiet(fl, v, a.buf));
                lemma_unit_keeps(d, fl, st, rg, v, a.buf);
            }
            lemma_units_agree(d, st, rg(a.buf), u2 + 1, u);
            assert(mem_before(st, u) == entry(st.units[u]));
            lemma_fact_carried(
                mem_before(st, u2 + 1),
                entry(st.units[u]),
                st.args,
                a.fact,
                rg(a.buf),
            );
        },
    }
}

/// Each unit recorded its contract's number of events.
proof fn lemma_unit_event_count(d: Deployment, st: PlanInvocation, u: int)
    requires
        invocation_args_ok(d, st),
        0 <= u < st.units.len(),
    ensures
        st.units[u].events.len() == contract_of(d, st.plan, u).events.len(),
{
}

/// The one event of a unit that moves data left its integer facts in the memory behind it.
proof fn lemma_moved_facts(d: Deployment, st: PlanInvocation, u: int)
    requires
        invocation_args_ok(d, st) && events_physical_ok(d, st),
        0 <= u < st.units.len(),
        contract_of(d, st.plan, u).events.len() == 1,
        unit_ints(d, st, u),
    ensures
        st.units[u].events.len() == 1,
        ints_hold(contract_of(d, st.plan, u).events[0].int_post, st.units[u].events[0].m1, st.args),
{
    hide(args_ok);
    hide(writes_apart);
    hide(ints_hold);
    let (k, ev) = (contract_of(d, st.plan, u), st.units[u]);
    lemma_unit_event_count(d, st, u);
    assert(event_ok(k.events[0], st.args, ev.events[0]));
    assert(ints_hold(k.events[0].int_pre, ev.events[0].m0, st.args));
}

/// The memory behind a unit of one event is the one that the next unit starts from.
proof fn lemma_memory_behind(d: Deployment, st: PlanInvocation, u: int)
    requires
        invocation_shape_ok(d, st) && 0 <= u < st.units.len() && st.units[u].events.len() == 1,
    ensures
        mem_before(st, u + 1) == st.units[u].events[0].m1,
{
    assert(exit(st.units[u]) == st.units[u].events[0].m1);
    if u + 1 < st.units.len() {
        assert(exit(st.units[u]) == entry(st.units[u + 1]));
    }
}

/// What a `Moved` unit promises holds once it has run, if its event had its integer precondition.
proof fn lemma_post_holds(d: Deployment, fl: Flow, st: PlanInvocation, rg: Regions, u2: int, g: int)
    requires
        flow_steps(d, fl, st),
        0 <= u2 < fl.units.len(),
        fl.units[u2].split is Moved,
        0 <= g < unit_posts(fl.units[u2]).len(),
        unit_ints(d, st, u2),
    ensures
        int_fact_holds(mem_before(st, u2 + 1), st.args, unit_posts(fl.units[u2])[g]),
{
    hide(invocation_args_ok);
    hide(events_physical_ok);
    hide(unit_ints);
    let posts = fl.units[u2].split->Moved_0;
    lemma_is_plan(d, st.plan, fl);
    lemma_is_moved_event(d, st.plan, fl, u2, posts);
    lemma_moved_facts(d, st, u2);
    lemma_memory_behind(d, st, u2);
    let k = contract_of(d, st.plan, u2);
    assert(k.events[0].int_post[g] == posts[g]);
}

/// **Every event had its integer precondition**: a `Whole` and a `Moved` unit have none; a unit
/// launched on both ranks assumes one integer entry fact an event, which no unit stores into, and
/// its first launch stores only through its own output.
pub proof fn lemma_unit_ints(d: Deployment, fl: Flow, st: PlanInvocation, rg: Regions, u: int)
    requires
        flow_steps(d, fl, st),
        flow_ok(fl),
        regions_ok(st.args, fl, rg),
        int_entry_holds(d, st),
        0 <= u < fl.units.len(),
    ensures
        unit_ints(d, st, u),
    decreases u,
{
    lemma_is_plan(d, st.plan, fl);
    assert forall|v: int| 0 <= v < u implies unit_ints(d, st, v) by {
        lemma_unit_ints(d, fl, st, rg, v);
    }
    let k = contract_of(d, st.plan, u);
    let ev = st.units[u];
    assert(ev.events.len() == k.events.len());
    match fl.units[u].split {
        EventSplit::Whole => {
            lemma_is_event(d, st.plan, fl, u);
            assert forall|j: int| 0 <= j < ev.events.len() implies ints_hold(
                k.events[j].int_pre,
                (#[trigger] ev.events[j]).m0,
                st.args,
            ) by {
                assert(j == 0);
            }
        },
        EventSplit::PerRank(h, pres) => {
            lemma_is_rank_events(d, st.plan, fl, u, h, pres);
            assert(pres_ok(fl, u)) by {
                reveal(flow_ok);
            }
            assert(entry(ev) == ev.events[0].m0);
            assert(ev.events[0].m1 == ev.events[1].m0);
            // Event 0's facts hold at the unit's entry.
            assert forall|f: int| 0 <= f < pres[0].len() implies int_fact_holds(
                ev.events[0].m0,
                st.args,
                (#[trigger] pres[0][f]).fact,
            ) by {
                lemma_pre_at_unit(d, fl, st, rg, u, 0, f);
            }
            assert(ints_hold(k.events[0].int_pre, ev.events[0].m0, st.args));
            // Event 0 stores only into the unit's region, which no fact's buffer meets.
            lemma_flow_writes(d, st.plan, fl, st.args, rg, u);
            assert(event_ok(k.events[0], st.args, ev.events[0]));
            assert(ev.args == st.args && event_chain_ok(ev));
            let (se, w) = (ev.events[0], unit_region(fl, rg, u));
            assert forall|x: Addr| se.stores.contains(x) implies w.contains(x) by {
                assert(views_write_bytes(se.m0, st.args, k.events[0].writes).contains(x));
                let o = choose|o: int|
                    0 <= o < k.events[0].writes.len() && #[trigger] view_write_bytes(
                        se.m0,
                        st.args,
                        k.events[0].writes[o],
                    ).contains(x);
                assert(view_inside(st.args, k.events[0].writes[o], w));
                lemma_inside_writes(se.m0, st.args, k.events[0].writes[o], w);
            }
            assert forall|f: int| 0 <= f < pres[1].len() implies int_fact_holds(
                ev.events[1].m0,
                st.args,
                (#[trigger] pres[1][f]).fact,
            ) by {
                let a = pres[1][f];
                assert(unit_pres(fl.units[u])[1][f] == a);
                assert(quiet(fl, u, a.buf));
                assert(fact_inside(st.args, a.fact, rg(a.buf))) by {
                    reveal(regions_ok);
                }
                lemma_region_apart(st.args, fl, rg, u, a.buf);
                lemma_pre_at_unit(d, fl, st, rg, u, 1, f);
                assert(same_outside(se.m0, se.m1, se.stores));
                assert forall|x: Addr| #[trigger]
                    rg(a.buf).contains(x) implies se.stores.complement().contains(x) by {
                    if se.stores.contains(x) {
                        assert(w.contains(x));
                    }
                }
                assert(agree_on(se.m0, se.m1, rg(a.buf)));
                lemma_fact_carried(se.m0, se.m1, st.args, a.fact, rg(a.buf));
            }
            assert(ints_hold(k.events[1].int_pre, ev.events[1].m0, st.args));
            assert forall|j: int| 0 <= j < ev.events.len() implies ints_hold(
                k.events[j].int_pre,
                (#[trigger] ev.events[j]).m0,
                st.args,
            ) by {
                if j == 0 {
                } else {
                    assert(j == 1);
                }
            }
        },
        EventSplit::Moved(posts) => {
            lemma_is_moved_event(d, st.plan, fl, u, posts);
            assert forall|j: int| 0 <= j < ev.events.len() implies ints_hold(
                k.events[j].int_pre,
                (#[trigger] ev.events[j]).m0,
                st.args,
            ) by {
                assert(j == 0);
            }
        },
    }
}

/// Unit `u` leaves every buffer it does not store into alone, in a record whose integer entry facts
/// held.
proof fn lemma_unit_keeps_all(
    d: Deployment,
    fl: Flow,
    st: PlanInvocation,
    rg: Regions,
    u: int,
    b: nat,
)
    requires
        flow_steps(d, fl, st),
        flow_ok(fl),
        regions_ok(st.args, fl, rg),
        int_entry_holds(d, st),
        0 <= u < fl.units.len(),
        quiet(fl, u, b),
    ensures
        agree_on(entry(st.units[u]), exit(st.units[u]), rg(b)),
{
    lemma_unit_ints(d, fl, st, rg, u);
    lemma_unit_keeps(d, fl, st, rg, u, b);
}

/// An event of a unit that is quiet on buffer `b` writes nothing an integer fact inside `b` reads.
pub proof fn lemma_event_misses(fa: FlowAt, u: int, j: int, a: MemAssert, b: nat)
    requires
        flow_is(fa.d, fa.q, fa.fl),
        regions_ok(fa.args, fa.fl, fa.rg),
        0 <= u < fa.fl.units.len(),
        0 <= j < contract_of(fa.d, fa.q, u).events.len(),
        quiet(fa.fl, u, b),
        fact_inside(fa.args, a, (fa.rg)(b)),
    ensures
        writes_disjoint_from_fact(contract_of(fa.d, fa.q, u).events[j], fa.args, a),
{
    let (d, q, fl, args, rg) = (fa.d, fa.q, fa.fl, fa.args, fa.rg);
    let (e, w) = (contract_of(d, q, u).events[j], unit_region(fl, rg, u));
    lemma_flow_writes(d, q, fl, args, rg, u);
    lemma_region_apart(args, fl, rg, u, b);
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.int_pre, m1, args) implies views_write_bytes(m1, args, e.writes).disjoint(
        #[trigger] footprint(m2, args, a),
    ) by {
        assert forall|x: Addr| views_write_bytes(m1, args, e.writes).contains(x) implies !footprint(
            m2,
            args,
            a,
        ).contains(x) by {
            let o = choose|o: int|
                0 <= o < e.writes.len() && #[trigger] view_write_bytes(
                    m1,
                    args,
                    e.writes[o],
                ).contains(x);
            assert(view_inside(args, contract_of(d, q, u).events[j].writes[o], w));
            lemma_inside_writes(m1, args, e.writes[o], w);
            assert(footprint(m2, args, a).subset_of(rg(b)));
        }
    }
}

/// Each integer fact event `(u, j)` takes from an earlier event's end comes from an event it meets
/// (`events_meet`): a sync edge orders only events that meet.
#[verifier::opaque]
pub open spec fn posts_meet_at(d: Deployment, q: nat, fl: Flow, u: int, j: int) -> bool {
    j < unit_pres(fl.units[u]).len() ==> forall|f: int|
        0 <= f < unit_pres(fl.units[u])[j].len() ==> match (#[trigger] unit_pres(
            fl.units[u],
        )[j][f]).src {
            IntFrom::Post(u2, _) => events_meet(
                d.plans[q as int].frame,
                contract_of(d, q, u2).events[0],
                contract_of(d, q, u).events[j],
            ),
            IntFrom::Entry(_) => true,
        }
}

/// **Every integer fact an event assumes has a verbatim source with no writer between**: the plan's
/// integer entry fact Integer fact `pa` that event `(u, j)` assumes has its verbatim source with no
/// writer between.
proof fn lemma_pre_src(fa: FlowAt, u: int, j: int, f: int, pa: IntPre)
    requires
        flow_is(fa.d, fa.q, fa.fl),
        regions_ok(fa.args, fa.fl, fa.rg),
        plan_event(fa.d, fa.q, u, j),
        0 <= f < contract_of(fa.d, fa.q, u).events[j].int_pre.len(),
        contract_of(fa.d, fa.q, u).events[j].int_pre[f] == pa.fact,
        pre_src_ok(fa.fl, u, pa),
        match pa.src {
            IntFrom::Post(u2, _) => events_meet(
                fa.d.plans[fa.q as int].frame,
                contract_of(fa.d, fa.q, u2).events[0],
                contract_of(fa.d, fa.q, u).events[j],
            ),
            IntFrom::Entry(_) => true,
        },
        !(pa.fact is Stores),
        fact_inside(fa.args, pa.fact, (fa.rg)(pa.buf)),
    ensures
        int_fact_sourced(fa.d, fa.q, fa.args, u, j, f),
{
    let (d, q, fl, args, rg) = (fa.d, fa.q, fa.fl, fa.args, fa.rg);
    lemma_is_plan(d, q, fl);
    let a = pa.fact;
    match pa.src {
        IntFrom::Entry(y) => {
            let s = IntFactSource::Entry((fl.entry.len() + y) as nat);
            assert(d.plans[q as int].entry[fl.entry.len() + y] == fl.int_entry[y]);
            assert(int_fact_source_valid(d, q, u, j, a, s));
            assert forall|u3: int, j3: int|
                plan_event(d, q, u3, j3) && #[trigger] may_run_between(
                    d,
                    q,
                    u3,
                    j3,
                    u,
                    j,
                    s,
                ) implies writes_disjoint_from_fact(contract_of(d, q, u3).events[j3], args, a) by {
                assert(quiet(fl, u3, pa.buf));
                lemma_event_misses(FlowAt { d, q, fl, args, rg }, u3, j3, a, pa.buf);
            }
            assert(no_writer_between(d, q, args, u, j, a, s));
        },
        IntFrom::Post(u2, g) => {
            lemma_is_moved_event(d, q, fl, u2, fl.units[u2].split->Moved_0);
            let s = IntFactSource::Post(u2 as nat, 0, g as nat);
            assert(contract_of(d, q, u2).events[0].int_post[g] == a);
            assert(plan_hb(d, q, u2, 0, u, j));
            assert(int_fact_source_valid(d, q, u, j, a, s));
            assert forall|u3: int, j3: int|
                plan_event(d, q, u3, j3) && #[trigger] may_run_between(
                    d,
                    q,
                    u3,
                    j3,
                    u,
                    j,
                    s,
                ) implies writes_disjoint_from_fact(contract_of(d, q, u3).events[j3], args, a) by {
                assert(u3 != u2);
                assert(quiet(fl, u3, pa.buf));
                lemma_event_misses(FlowAt { d, q, fl, args, rg }, u3, j3, a, pa.buf);
            }
            assert(no_writer_between(d, q, args, u, j, a, s));
        },
    }
}

/// **Every integer fact an event assumes has a verbatim source with no writer between**: an integer
/// entry fact or an earlier copy's promise, and no other event of the plan writes it.
pub proof fn lemma_flow_int_src(fa: FlowAt, u: int, j: int, f: int)
    requires
        flow_is(fa.d, fa.q, fa.fl),
        flow_ok(fa.fl),
        regions_ok(fa.args, fa.fl, fa.rg),
        plan_event(fa.d, fa.q, u, j),
        0 <= f < contract_of(fa.d, fa.q, u).events[j].int_pre.len(),
        posts_meet_at(fa.d, fa.q, fa.fl, u, j),
    ensures
        int_fact_sourced(fa.d, fa.q, fa.args, u, j, f),
{
    let (d, q, fl, args, rg) = (fa.d, fa.q, fa.fl, fa.args, fa.rg);
    lemma_is_plan(d, q, fl);
    reveal(posts_meet_at);
    assert(pres_ok(fl, u)) by {
        reveal(flow_ok);
    }
    match fl.units[u].split {
        EventSplit::Whole => {
            lemma_is_event(d, q, fl, u);
        },
        EventSplit::PerRank(h, pres) => {
            lemma_is_rank_events(d, q, fl, u, h, pres);
            let pa = pres[j][f];
            assert(unit_pres(fl.units[u])[j][f] == pa);
            assert(fact_inside(args, pa.fact, rg(pa.buf))) by {
                reveal(regions_ok);
            }
            lemma_pre_src(FlowAt { d, q, fl, args, rg }, u, j, f, pa);
        },
        EventSplit::Moved(posts) => {
            lemma_is_moved_event(d, q, fl, u, posts);
        },
    }
}

/// **Every event had its integer precondition**, in a record whose integer entry facts held.
pub proof fn lemma_flow_ints(d: Deployment, fl: Flow, st: PlanInvocation, rg: Regions)
    requires
        flow_steps(d, fl, st),
        flow_ok(fl),
        regions_ok(st.args, fl, rg),
        int_entry_holds(d, st),
    ensures
        events_int_pre(d, st),
{
    lemma_is_plan(d, st.plan, fl);
    assert forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
        contract_of(d, st.plan, u).events[j].int_pre,
        (#[trigger] st.units[u].events[j]).m0,
        st.args,
    ) by {
        lemma_unit_ints(d, fl, st, rg, u);
    }
}

/// The entry's integer facts, as `entry_holds` states them (an integer fact reads no codec, name or
/// value).
proof fn lemma_int_entry(cx: CodecEnv, d: Deployment, st: PlanInvocation, env: Env)
    requires
        entry_holds(cx, d, st, env),
    ensures
        int_entry_holds(d, st),
{
    let plan = d.plans[st.plan as int];
    assert forall|x: int|
        0 <= x < plan.entry.len() && !((#[trigger] plan.entry[x]) is Stores) implies int_fact_holds(
        invocation_entry(st),
        st.args,
        plan.entry[x],
    ) by {
        assert(holds(cx, invocation_entry(st), st.args, st.names, plan.entry[x], env));
    }
}

// ---------------------------------------------------------------- From a source to where it is
// read
/// An entry fact holds at the step's start.
proof fn lemma_entry_stored(
    cx: CodecEnv,
    d: Deployment,
    fl: Flow,
    sem: Sem,
    st: PlanInvocation,
    env: Env,
    x: int,
)
    requires
        flow_run(d, fl, sem, st),
        fl.units.len() >= 1,
        entry_holds(cx, d, st, env),
        0 <= x < fl.entry.len(),
    ensures
        holds(cx, mem_before(st, 0), st.args, st.names, stored(fl.entry[x]), env),
{
    lemma_run_unit(d, fl, sem, st, 0);
    lemma_is_plan(d, st.plan, fl);
    assert(holds(
        cx,
        invocation_entry(st),
        st.args,
        st.names,
        d.plans[st.plan as int].entry[x],
        env,
    ));
}

/// Output `o` of unit `u` is stored once the unit has run.
proof fn lemma_out_stored(sa: StepAt, fl: Flow, sem: Sem, u: int, o: int, n: int)
    requires
        flow_run(sa.d, fl, sem, sa.st),
        outputs_before(sa.cx, sa.d, sa.st, sa.env, n),
        0 <= u < n <= fl.units.len(),
        0 <= o < fl.units[u].outs.len(),
    ensures
        holds(
            sa.cx,
            mem_before(sa.st, u + 1),
            sa.st.args,
            sa.st.names,
            stored(fl.units[u].outs[o]),
            sa.env,
        ),
{
    let (cx, d, st, env) = (sa.cx, sa.d, sa.st, sa.env);
    lemma_run_unit(d, fl, sem, st, u);
    lemma_is_out(d, st.plan, fl, u, o);
    let (k, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    assert(outputs_hold(cx, exit(st.units[u]), st.args, st.names, k, b, env));
    assert(holds(
        cx,
        exit(st.units[u]),
        st.args,
        st.names,
        MemAssert::Stores { view: k.outputs[o].view, target: b.outputs[o] },
        env,
    ));
}

/// **A place holds where it is read**: its source ran, and no unit since stored into its buffer.
proof fn lemma_place_holds(
    sa: StepAt,
    fl: Flow,
    sem: Sem,
    rg: Regions,
    s: FlowSrc,
    p: FlowPlace,
    hi: int,
)
    requires
        flow_run(sa.d, fl, sem, sa.st),
        regions_ok(sa.st.args, fl, rg),
        flow_ok(fl),
        flow_steps(sa.d, fl, sa.st),
        entry_holds(sa.cx, sa.d, sa.st, sa.env),
        fl.units.len() >= 1,
        0 <= hi <= fl.units.len(),
        outputs_before(sa.cx, sa.d, sa.st, sa.env, hi),
        src_ok(fl, s, p, hi),
    ensures
        holds(sa.cx, mem_before(sa.st, hi), sa.st.args, sa.st.names, stored(p), sa.env),
{
    let (cx, d, st, env) = (sa.cx, sa.d, sa.st, sa.env);
    lemma_run_unit(d, fl, sem, st, 0);
    match s {
        FlowSrc::Entry(x) => lemma_entry_stored(cx, d, fl, sem, st, env, x),
        FlowSrc::Unit(u, o) => lemma_out_stored(StepAt { cx, d, st, env }, fl, sem, u, o, hi),
    }
    lemma_src_placed(st.args, fl, rg, s);
    assert forall|u: int| src_next(s) <= u < hi implies agree_on(
        entry(#[trigger] st.units[u]),
        exit(st.units[u]),
        rg(p.buf),
    ) by {
        assert(quiet(fl, u, p.buf));
        lemma_int_entry(cx, d, st, env);
        lemma_unit_keeps_all(d, fl, st, rg, u, p.buf);
    }
    lemma_stores_carried(StepAt { cx, d, st, env }, p.view, p.target, rg(p.buf), src_next(s), hi);
}

// ---------------------------------------------------------------- Producers first
/// Unit `u` defines only its table node.
proof fn lemma_defines_node(
    d: Deployment,
    fl: Flow,
    sem: Sem,
    st: PlanInvocation,
    u: int,
    id: ValueId,
)
    requires
        flow_is(d, st.plan, fl),
        0 <= u < fl.units.len(),
        defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        ),
    ensures
        fl.units[u].node == Some(id.node),
{
    lemma_is_body(d, st.plan, fl, u);
}

/// Port `p` of unit `u` passes the static check.
proof fn lemma_flow_port(fl: Flow, u: int, p: int)
    requires
        flow_ok(fl),
        0 <= u < fl.units.len(),
        0 <= p < fl.units[u].ports.len(),
    ensures
        port_ok(fl, u, p),
{
    reveal(flow_ok);
}

proof fn lemma_flow_producers(d: Deployment, fl: Flow, sem: Sem, st: PlanInvocation)
    requires
        flow_run(d, fl, sem, st),
        flow_ok(fl),
    ensures
        producers_first(d, st),
{
    lemma_is_plan(d, st.plan, fl);
    assert forall|u: int, u2: int, p: int, i: int, j: int, id: ValueId|
        0 <= u < st.units.len() && 0 <= u2 < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u).inputs[p],
            i,
        ) && #[trigger] member_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding.inputs[p],
            i,
            j,
        ) == Some(id) && #[trigger] defines(
            contract_of(d, st.plan, u2),
            plan_unit(d, st.plan, u2).binding,
            st.units[u2],
            st.names,
            id,
        ) implies u2 < u by {
        lemma_defines_node(d, fl, sem, st, u2, id);
        lemma_is_body(d, st.plan, fl, u);
        lemma_is_port(d, st.plan, fl, u, p);
        lemma_flow_port(fl, u, p);
        assert(port_ordered(fl, u, p));
        assert(fl.units[u2].node == Some(fl.units[u].ports[p].target.node));
    }
}

// ---------------------------------------------------------------- The value half
proof fn lemma_flow_inputs(
    d: Deployment,
    fl: Flow,
    w: EvaluationContext,
    st: PlanInvocation,
    rg: Regions,
    env: Env,
    u: int,
)
    requires
        flow_run(d, fl, sem_of(w), st),
        flow_ok(fl),
        flow_steps(d, fl, st),
        regions_ok(st.args, fl, rg),
        entry_holds(w.codecs, d, st, env),
        0 <= u < fl.units.len(),
        outputs_before(w.codecs, d, st, env, u),
    ensures
        unit_inputs_stored(w.codecs, d, st, env, u),
{
    let (k, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    lemma_run_unit(d, fl, sem_of(w), st, u);
    lemma_is_body(d, st.plan, fl, u);
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_stored(
        w.codecs,
        entry(st.units[u]),
        st.args,
        st.names,
        #[trigger] k.inputs[p],
        b.inputs[p],
        env,
    ) by {
        lemma_is_port(d, st.plan, fl, u, p);
        lemma_flow_port(fl, u, p);
        lemma_place_holds(
            StepAt { cx: w.codecs, d, st, env },
            fl,
            sem_of(w),
            rg,
            fl.units[u].srcs[p],
            fl.units[u].ports[p],
            u,
        );
    }
}

proof fn lemma_flow_exit(
    d: Deployment,
    fl: Flow,
    w: EvaluationContext,
    st: PlanInvocation,
    rg: Regions,
    env: Env,
)
    requires
        flow_run(d, fl, sem_of(w), st),
        flow_ok(fl),
        flow_steps(d, fl, st),
        regions_ok(st.args, fl, rg),
        entry_holds(w.codecs, d, st, env),
        outputs_before(w.codecs, d, st, env, fl.units.len() as int),
    ensures
        exit_holds(w.codecs, d, st, env),
{
    let n = fl.units.len() as int;
    lemma_is_plan(d, st.plan, fl);
    assert forall|x: int| 0 <= x < d.plans[st.plan as int].exit.len() implies holds(
        w.codecs,
        invocation_exit(st),
        st.args,
        st.names,
        #[trigger] d.plans[st.plan as int].exit[x],
        env,
    ) by {
        assert(src_ok(fl, fl.exit_srcs[x], fl.exit[x], n) && n >= 1) by {
            reveal(flow_ok);
        }
        assert(d.plans[st.plan as int].exit[x] == stored(fl.exit[x]));
        lemma_place_holds(
            StepAt { cx: w.codecs, d, st, env },
            fl,
            sem_of(w),
            rg,
            fl.exit_srcs[x],
            fl.exit[x],
            n,
        );
    }
}

/// **Every value reaches its reader**, in every valid run of a plan whose table checks and whose
/// buffers are apart.
pub proof fn lemma_flow_values(
    d: Deployment,
    fl: Flow,
    w: EvaluationContext,
    st: PlanInvocation,
    rg: Regions,
    env: Env,
)
    requires
        flow_run(d, fl, sem_of(w), st),
        invocation_args_ok(d, st),
        flow_ok(fl),
        regions_ok(st.args, fl, rg),
        entry_holds(w.codecs, d, st, env),
    ensures
        producers_first(d, st),
        forall|u: int|
            0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, d, st, env, u)
                ==> unit_inputs_stored(w.codecs, d, st, env, u),
        outputs_before(w.codecs, d, st, env, st.units.len() as int) ==> exit_holds(
            w.codecs,
            d,
            st,
            env,
        ),
{
    lemma_is_plan(d, st.plan, fl);
    lemma_run_steps(d, fl, sem_of(w), st);
    lemma_flow_producers(d, fl, sem_of(w), st);
    assert forall|u: int|
        0 <= u < st.units.len() && #[trigger] outputs_before(
            w.codecs,
            d,
            st,
            env,
            u,
        ) implies unit_inputs_stored(w.codecs, d, st, env, u) by {
        lemma_flow_inputs(d, fl, w, st, rg, env, u);
    }
    if outputs_before(w.codecs, d, st, env, st.units.len() as int) {
        lemma_flow_exit(d, fl, w, st, rg, env);
    }
}

} // verus!
