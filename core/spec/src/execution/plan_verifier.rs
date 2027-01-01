//! What a server runs, as data, what must hold of it before the server starts, and one execution of
//! one plan.
//!
//! A `Deployment` is plain data: the reference graph, the untrusted rewrite certificate, the kernel
//! contracts, the execution plans and the devices. A plan is a list of units in submission order,
//! with sync edges between them and assertions at its entry and exit; prefill, decode and each
//! batch size may have plans of their own.
//!
//! `seal_data` says that the certificate keeps the reference graph's structure (`admissible_data`)
//! and that the plans are sound: their bindings, where each fact that a unit needs comes from, and
//! which accesses may overlap. The plan verifier (`coral-plan-verifier`) establishes it at server
//! start. `seal_physical` is the part of it that speaks of no value and no policy.
use crate::execution::kernel_contract::*;
use crate::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::*;
use crate::model::graph::*;
use crate::optimization::rewrite::*;
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::item_isolation::operands_within;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use crate::execution::run::{
    affine_uses_param, assert_uses_param, event_writes_buffer, linear_uses_param,
};
use vstd::prelude::*;

pub use variants::{DeviceKind, IntFactSource};
verus! {

/// The id of one device allocation in an argument frame.
pub struct AllocId(
    /// The id's number.
    pub nat,
);

/// The values one parameter may take, both ends included.
pub struct ParamRange {
    /// The smallest allowed value.
    pub lo: int,
    /// The largest allowed value.
    pub hi: int,
}

/// One allocation: its device and its tiles, consecutive byte ranges whose sizes are linear in the
/// parameters (tile 0 first). Tiles let the conflict check stay linear: it compares tile runs, not
/// buffer pairs.
pub struct AllocFrame {
    /// The device the allocation is on.
    pub device: DeviceId,
    /// The byte size of each tile, in address order.
    pub tiles: Seq<Linear>,
}

/// One buffer: the run of consecutive tiles `first..first + count` of one allocation. Buffers of
/// one allocation share its storage at their tile offsets; buffers of different allocations are
/// disjoint.
pub struct BufferFrame {
    /// The allocation the buffer lies in.
    pub alloc: AllocId,
    /// The buffer's first tile.
    pub first: nat,
    /// How many consecutive tiles it covers.
    pub count: nat,
}

/// The argument frame of a plan: the range of every parameter, the tiles of every allocation, and
/// the tile run of every buffer.
pub struct ArgFrame {
    /// Every parameter's range.
    pub params: IMap<ParamId, ParamRange>,
    /// Every allocation's device and tiles.
    pub allocs: IMap<AllocId, AllocFrame>,
    /// Every buffer's tile run.
    pub buffers: IMap<BufferId, BufferFrame>,
}

/// The most streams one plan may use (the plan verifier is linear in units for a bounded number of
/// streams).
// verus-lint: allow(no-new-open-spec): a named bound, read by the stream checks
pub open spec fn stream_cap() -> nat {
    64
}

/// One execution plan: the units of one step in submission order, the number of streams, the sync
/// edges between units (`(u, v)`: unit `u` happens before unit `v`; the edges are transitively
/// closed, `plans_closed`), the assertions the step needs at entry and establishes at exit, and the
/// argument frame every invocation's `Args` must fit.
pub struct ExecutionPlan {
    /// The units, in submission order.
    pub units: Seq<Unit>,
    /// The number of streams the units use.
    pub streams: nat,
    /// The sync edges `(u, v)` between units.
    pub sync: ISet<(nat, nat)>,
    /// What must hold in memory before the step.
    pub entry: Seq<MemAssert>,
    /// What holds in memory after the step.
    pub exit: Seq<MemAssert>,
    /// The frame every invocation's arguments fit.
    pub frame: ArgFrame,
}

/// What the server runs, as data: the model graph, the rewrites applied to it, the kernel contracts
/// and the plans.
pub struct Deployment {
    /// The reference model graph.
    pub reference_graph: OperatorGraph,
    /// The rewrites that turn the reference graph into the graph the plans compute (the optimized
    /// graph). Not trusted: `admissible` checks them.
    pub cert: RewriteCert,
    /// The contract of every kernel the plans use.
    pub contracts: IMap<ContractId, KernelContract>,
    /// The execution plans; each step runs one.
    pub plans: Seq<ExecutionPlan>,
    /// The devices, hosts included: entry `i` is `DeviceId(i)`. No id is the host by convention.
    pub devices: Seq<DeviceInfo>,
}

/// One device of the deployment. Two devices never share all three (`devices_ok`). Verified startup
/// compares a listed device's kind with the device it opens, not its node or ordinal.
pub struct DeviceInfo {
    /// Its address space: one process with one virtual address range (the host and its GPUs share
    /// it under CUDA and HIP). Within a node an address number names one byte, whatever the device
    /// (`addresses_apart`). Another process, or a backend whose devices have address ranges of
    /// their own, gets another node; every node has a device of kind `Host`.
    pub node: nat,
    /// The host, or a device that runs kernels.
    pub kind: DeviceKind,
    /// Its number among that machine's devices of its kind.
    pub ordinal: nat,
}

/// `dev` is a host.
pub open spec fn is_host(devices: Seq<DeviceInfo>, dev: DeviceId) -> bool {
    dev.0 < devices.len() && devices[dev.0 as int].kind is Host
}

/// The semantic environment a deployment is sealed against: the policy (relation and exact
/// function), the law environment, and the codecs.
pub struct SemanticsEnv {
    /// What each operator computes, and which results of a kernel are acceptable.
    pub policy: OperatorSemantics,
    /// The rewrite laws the certificate may apply.
    pub laws: LawEnv,
    /// How stored bytes read as numbers.
    pub codecs: CodecEnv,
}

/// The library soundness premise, proved once per registered plugin law, op and codec library: the
/// law and partition environments are exactly equivalent under the policy
/// (`law_env_ok && partition_law_ok`), an exact result is acceptable, and no format that always
/// yields a number counts as float (`codecs_ok`).
pub open spec fn policy_env_ok(pe: SemanticsEnv) -> bool {
    &&& policy_ok(pe.policy, pe.laws)
    &&& codecs_ok(pe.codecs)
}

/// A run's semantic environment is the one its deployment was sealed against.
pub open spec fn env_matches(pe: SemanticsEnv, sem: Sem) -> bool {
    pe.policy == sem.policy && pe.codecs == sem.codecs
}

/// The optimized graph: `derive` of the reference graph and the certificate.
pub open spec fn optimized_graph(d: Deployment) -> OperatorGraph {
    derive(d.reference_graph, d.cert)
}

/// Unit `u` of plan `plan`.
pub open spec fn plan_unit(d: Deployment, plan: nat, u: int) -> Unit {
    d.plans[plan as int].units[u]
}

/// The contract of unit `u` of plan `plan`.
pub open spec fn contract_of(d: Deployment, plan: nat, u: int) -> KernelContract {
    d.contracts[plan_unit(d, plan, u).contract]
}

// ---------------------------------------------------------------- Argument frames
/// The byte offset of tile `k` within its allocation (the sizes of tiles `0..k`), if they evaluate
/// non-negative.
pub open spec fn tile_offset(args: Args, tiles: Seq<Linear>, k: nat) -> Option<int>
    decreases k,
{
    if k == 0 {
        Some(0)
    } else {
        match (
            tile_offset(args, tiles, (k - 1) as nat),
            eval_linear(args, Seq::empty(), tiles[k - 1]),
        ) {
            (Some(o), Some(n)) => if n >= 0 {
                Some(o + n)
            } else {
                None
            },
            _ => None,
        }
    }
}

/// The byte offsets of buffer `bf` within its allocation: start and end of its tile run.
pub open spec fn buffer_span(args: Args, f: ArgFrame, bf: BufferFrame) -> Option<(int, int)> {
    let tiles = f.allocs[bf.alloc].tiles;
    match (tile_offset(args, tiles, bf.first), tile_offset(args, tiles, bf.first + bf.count)) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    }
}

/// The byte range buffer `b` occupies under `args`.
pub open spec fn buffer_bytes(args: Args, f: ArgFrame, b: BufferId) -> ISet<Addr> {
    match buffer_span(args, f, f.buffers[b]) {
        Some((a, e)) => if args.base.contains_key(b) && a <= e {
            byte_range(args.base[b], (e - a) as nat)
        } else {
            ISet::empty()
        },
        None => ISet::empty(),
    }
}

/// The bytes plan `q`'s buffers occupy under `args` (the allocated memory a unit may touch).
pub open spec fn frame_bytes(d: Deployment, q: nat, args: Args) -> ISet<Addr> {
    let f = d.plans[q as int].frame;
    ISet::new(
        |x: Addr|
            exists|b: BufferId|
                f.buffers.contains_key(b) && #[trigger] buffer_bytes(args, f, b).contains(x),
    )
}

/// **Every device buffer starts at a multiple of 256**: what a test keyed by the shifted normal
/// form needs of the run it stands for (assumption `kernel-contracts`: a kernel's result depends on
/// each buffer's base only modulo 256). Buffers on any listed device of kind `Host` (a plan may
/// have several: the submitting thread, the reading thread, another machine's host) are named only
/// by copies and are not covered.
#[verifier::opaque]
pub open spec fn bases_aligned(args: Args, f: ArgFrame, devices: Seq<DeviceInfo>) -> bool {
    forall|b: BufferId|
        #![trigger args.base[b]]
        f.buffers.contains_key(b) && f.allocs.contains_key(f.buffers[b].alloc) && !is_host(
            devices,
            f.allocs[f.buffers[b].alloc].device,
        ) && args.base.contains_key(b) ==> args.base[b].offset % 256 == 0
}

/// `args` fits plan `q`'s frame: every parameter is in range; every buffer names an allocation and
/// a tile run inside it, has a base on the allocation's device, and its tile sizes evaluate;
/// buffers of one allocation sit at their tile offsets from one allocation base; buffers of
/// different allocations are disjoint.
pub open spec fn args_ok(d: Deployment, q: nat, args: Args) -> bool {
    let f = d.plans[q as int].frame;
    &&& q < d.plans.len()
    &&& forall|p: ParamId| #[trigger]
        f.params.contains_key(p) ==> args.ints.contains_key(p) && f.params[p].lo <= args.ints[p]
            <= f.params[p].hi
    &&& forall|b: BufferId| #[trigger]
        f.buffers.contains_key(b) ==> {
            &&& f.allocs.contains_key(f.buffers[b].alloc)
            &&& f.buffers[b].first + f.buffers[b].count <= f.allocs[f.buffers[b].alloc].tiles.len()
            &&& args.base.contains_key(b)
            &&& args.base[b].device == f.allocs[f.buffers[b].alloc].device
            &&& buffer_span(args, f, f.buffers[b]) is Some
        }
    &&& forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && f.buffers[b1].alloc
            == f.buffers[b2].alloc ==> args.base[b1].offset - buffer_span(
            args,
            f,
            f.buffers[b1],
        ).unwrap().0 == args.base[b2].offset - buffer_span(args, f, f.buffers[b2]).unwrap().0
    &&& forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && f.buffers[b1].alloc
            != f.buffers[b2].alloc ==> buffer_bytes(args, f, b1).disjoint(buffer_bytes(args, f, b2))
}

// ---------------------------------------------------------------- seal
/// **Bindings** (semantic; the plan verifier must prove that its result implies it and may refuse
/// more): for every world over the optimized graph with a well-formed step graph and every
/// invocation that is valid (shape, arguments, names) and ran as its plan's contracts say, every
/// unit whose events' integer preconditions hold has `binding_ok` at its entry and `words_stable`.
/// The integer facts it may use are four, and never a free ghost assertion: the unit's events'
/// `int_pre` (sourced by `reaching_defs_ok`), the plan's entry facts (`int_entry_holds`), what each
/// event of the plan left (`event_ok` in `events_physical_ok`: its exit facts, and that it wrote
/// inside its writes and nowhere else), and what each asked (`events_int_pre`). So a unit on
/// several devices whose tables were filled from one block may be bound right by that, though no
/// event of its own can ask it: an event speaks of its own launches' devices alone
/// (`event_on_devices`). Who uses the clause has shown the three for the invocation first
/// (`lemma_seal_units`, coral-theorems); none of them is shown by a binding.
///
/// The three speak of all units of the invocation, those behind the unit too. A plan with an exit
/// fact that no memory can meet has no such invocation, and then nothing is asked here. Its
/// contract is one that no kernel keeps, so the run it would speak of is outside `device_ok` as
/// well.
pub open spec fn bindings_static_ok(d: Deployment) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, u: int|
        #![trigger invocation_names_ok(w, d, st), st.units[u]]
        w.operator_graph == optimized_graph(d) && step_graph_wf(w.step_graph)
            && invocation_shape_ok(d, st) && invocation_args_ok(d, st) && invocation_names_ok(
            w,
            d,
            st,
        ) && int_entry_holds(d, st) && events_physical_ok(d, st) && events_int_pre(d, st) && 0 <= u
            < st.units.len() && all_int_pre(contract_of(d, st.plan, u), st.units[u]) ==> {
            &&& binding_ok(
                w,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.args,
                st.names,
                entry(st.units[u]),
            )
            &&& words_stable(
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
            )
        }
}

// ---------------------------------------------------------------- Reaching definitions
/// Event `(u, j)` of plan `q` exists.
pub open spec fn plan_event(d: Deployment, q: nat, u: int, j: int) -> bool {
    &&& 0 <= u < d.plans[q as int].units.len()
    &&& 0 <= j < contract_of(d, q, u).events.len()
}

/// Event `(u2, j2)` happens before event `(u, j)` inside plan `q`: the two events meet
/// (`events_meet`), and it is a declared predecessor in the same unit or its unit has a sync edge
/// to the other (`sync` is the closure). It is the filtered direct relation, not closed:
/// `a -> b -> c` may hold without `a -> c` when `a` and `c` do not meet.
pub open spec fn plan_hb(d: Deployment, q: nat, u2: int, j2: int, u: int, j: int) -> bool {
    &&& events_meet(
        d.plans[q as int].frame,
        contract_of(d, q, u2).events[j2],
        contract_of(d, q, u).events[j],
    )
    &&& {
        ||| (u2 == u && contract_of(d, q, u).events[j].preds.contains(EventId(j2 as nat)))
        ||| (u2 != u && d.plans[q as int].sync.contains((u2 as nat, u as nat)))
    }
}

/// `s` is a verbatim source of fact `a` needed by event `(u, j)` of plan `q`.
pub open spec fn int_fact_source_valid(
    d: Deployment,
    q: nat,
    u: int,
    j: int,
    a: MemAssert,
    s: IntFactSource,
) -> bool {
    match s {
        IntFactSource::Entry(x) => x < d.plans[q as int].entry.len() && !(
        d.plans[q as int].entry[x as int] is Stores) && d.plans[q as int].entry[x as int] == a,
        IntFactSource::Post(u2, j2, g) => plan_event(d, q, u2 as int, j2 as int) && g < contract_of(
            d,
            q,
            u2 as int,
        ).events[j2 as int].int_post.len() && contract_of(
            d,
            q,
            u2 as int,
        ).events[j2 as int].int_post[g as int] == a && plan_hb(d, q, u2 as int, j2 as int, u, j),
        IntFactSource::Args => !(a is Stores) && loads_no_word(a) && args_fact(d, q, a),
    }
}

/// Fact `a` is about the arguments alone. One about words that holds at any memory, such as that a
/// word is no less than itself, has a source like every other: from the arguments nobody would
/// refuse a write of its words in between, and a contract may cite a word by such a fact
/// (`event_reads_or_requires`, `events_ask`).
#[verifier::opaque]
pub open spec fn loads_no_word(a: MemAssert) -> bool {
    forall|b: BufferId| !#[trigger] fact_loads(a, b)
}

/// Integer fact `a` holds at every argument plan `q`'s frame admits, at any memory: it follows from
/// the parameter ranges alone (`invocations_args_ok` gives `args_ok` at every invocation), so no
/// event and no earlier invocation has to supply it.
#[verifier::opaque]
pub open spec fn args_fact(d: Deployment, q: nat, a: MemAssert) -> bool {
    forall|args: Args, m: Mem|
        args_ok(d, q, args) ==> #[trigger] holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            a,
            IMap::empty(),
        )
}

/// Event `(u3, j3)` may run between source `s` and its consumer `(u, j)`: it happens before the
/// consumer, is not the source, and does not happen before the source. Events unordered with the
/// consumer are not covered here: they are plan_accesses_safe's job (`unordered_spare_index_words`:
/// an event writes nothing an unordered event's int_pre reads).
pub open spec fn may_run_between(
    d: Deployment,
    q: nat,
    u3: int,
    j3: int,
    u: int,
    j: int,
    s: IntFactSource,
) -> bool {
    &&& plan_hb(d, q, u3, j3, u, j)
    &&& match s {
        IntFactSource::Entry(_) => true,
        IntFactSource::Post(u2, j2, _) => !(u3 == u2 && j3 == j2) && !plan_hb(
            d,
            q,
            u3,
            j3,
            u2 as int,
            j2 as int,
        ),
        IntFactSource::Args => false,
    }
}

/// Event `e` writes nothing `a` reads: at any memory where `e`'s int_pre holds, its write bytes
/// miss `a`'s footprint at any memory.
pub open spec fn writes_disjoint_from_fact(e: AtomicEvent, args: Args, a: MemAssert) -> bool {
    forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.int_pre, m1, args) ==> views_write_bytes(m1, args, e.writes).disjoint(
            #[trigger] footprint(m2, args, a),
        )
}

/// No event that may run between `s` and the consumer `(u, j)` writes `a`'s footprint.
pub open spec fn no_writer_between(
    d: Deployment,
    q: nat,
    args: Args,
    u: int,
    j: int,
    a: MemAssert,
    s: IntFactSource,
) -> bool {
    forall|u3: int, j3: int|
        plan_event(d, q, u3, j3) && #[trigger] may_run_between(d, q, u3, j3, u, j, s)
            ==> writes_disjoint_from_fact(contract_of(d, q, u3).events[j3], args, a)
}

/// Every event of plan `q` writes nothing `a` reads, except the source event and the events that
/// happen before it (the exit form: the exit follows every event).
pub open spec fn no_writer_after(
    d: Deployment,
    q: nat,
    args: Args,
    a: MemAssert,
    s: IntFactSource,
) -> bool {
    forall|u3: int, j3: int| #[trigger]
        plan_event(d, q, u3, j3) && match s {
            IntFactSource::Entry(_) => true,
            IntFactSource::Post(u2, j2, _) => !(u3 == u2 && j3 == j2) && !plan_hb(
                d,
                q,
                u3,
                j3,
                u2 as int,
                j2 as int,
            ),
            IntFactSource::Args => false,
        } ==> writes_disjoint_from_fact(contract_of(d, q, u3).events[j3], args, a)
}

/// The exit form of a source: an entry fact or any event's int_post, verbatim.
pub open spec fn exit_fact_source_valid(
    d: Deployment,
    q: nat,
    a: MemAssert,
    s: IntFactSource,
) -> bool {
    match s {
        IntFactSource::Entry(x) => x < d.plans[q as int].entry.len() && !(
        d.plans[q as int].entry[x as int] is Stores) && d.plans[q as int].entry[x as int] == a,
        IntFactSource::Post(u2, j2, g) => plan_event(d, q, u2 as int, j2 as int) && g < contract_of(
            d,
            q,
            u2 as int,
        ).events[j2 as int].int_post.len() && contract_of(
            d,
            q,
            u2 as int,
        ).events[j2 as int].int_post[g as int] == a,
        IntFactSource::Args => false,
    }
}

/// Fact `f` of event `(u, j)`'s int_pre has a source with no writer between, at `args`.
pub open spec fn int_fact_sourced(
    d: Deployment,
    q: nat,
    args: Args,
    u: int,
    j: int,
    f: int,
) -> bool {
    let a = contract_of(d, q, u).events[j].int_pre[f];
    exists|s: IntFactSource| #[trigger]
        int_fact_source_valid(d, q, u, j, a, s) && no_writer_between(d, q, args, u, j, a, s)
}

/// Exit fact `x` has a source with no writer after it, at `args`.
pub open spec fn exit_fact_sourced(d: Deployment, q: nat, args: Args, x: int) -> bool {
    let a = d.plans[q as int].exit[x];
    exists|s: IntFactSource| #[trigger]
        exit_fact_source_valid(d, q, a, s) && no_writer_after(d, q, args, a, s)
}

/// **Every integer fact has a source**: every event's int_pre facts and every non-Stores exit fact
/// have a verbatim source with no writer between, for every argument the plan's frame admits.
pub open spec fn int_facts_sourced(d: Deployment) -> bool {
    &&& forall|q: nat, args: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() ==> #[trigger] int_fact_sourced(d, q, args, u, j, f)
    &&& forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && !(
        d.plans[q as int].exit[x] is Stores) ==> #[trigger] exit_fact_sourced(d, q, args, x)
}

/// Assertion `a` holds as an integer fact at `m` (no codecs, no names, no valuation: how
/// `ints_hold` and `startup_ints_ok` read it).
pub open spec fn int_fact_holds(m: Mem, args: Args, a: MemAssert) -> bool {
    holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty())
}

/// Every non-`Stores` entry assertion of invocation `st`'s plan holds at the invocation's entry.
pub open spec fn int_entry_holds(d: Deployment, st: PlanInvocation) -> bool {
    let plan = d.plans[st.plan as int];
    forall|x: int|
        0 <= x < plan.entry.len() && !((#[trigger] plan.entry[x]) is Stores) ==> int_fact_holds(
            invocation_entry(st),
            st.args,
            plan.entry[x],
        )
}

/// Every non-`Stores` exit assertion of invocation `st`'s plan holds at the invocation's exit.
pub open spec fn int_exit_holds(d: Deployment, st: PlanInvocation) -> bool {
    let plan = d.plans[st.plan as int];
    forall|x: int|
        0 <= x < plan.exit.len() && !((#[trigger] plan.exit[x]) is Stores) ==> int_fact_holds(
            invocation_exit(st),
            st.args,
            plan.exit[x],
        )
}

/// Every event of invocation `st` met the physical half of its contract event (`event_ok`, every
/// bit pattern).
pub open spec fn events_physical_ok(d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() ==> event_ok(
            contract_of(d, st.plan, u).events[j],
            st.args,
            #[trigger] st.units[u].events[j],
        )
}

/// Every event of invocation `st` had its integer precondition at its entry memory.
pub open spec fn events_int_pre(d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() ==> ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        )
}

/// **`reaching_defs_ok`'s integer half**: for every serialized invocation of the deployment's plans
/// whose integer entry facts hold and whose events each met the physical half of their contract,
/// every event's `int_pre` held at its entry memory and every integer exit fact holds at the
/// invocation's exit. Semantic (the plan verifier's forward pass, which needs no values, proves its
/// exec result implies it). Its premises are physical, so `theorem_physical_safety` can use it.
pub open spec fn reaching_defs_int_ok(d: Deployment) -> bool {
    forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st)
            && events_physical_ok(d, st) ==> events_int_pre(d, st) && int_exit_holds(d, st)
}

/// Some entry `Stores` of the invocation's plan names value `id` at an in-box point whose guards
/// hold, at the step's entry memory.
pub open spec fn value_named_at_entry(d: Deployment, st: PlanInvocation, id: ValueId) -> bool {
    exists|x: int, pt: Point|
        #![trigger target_id(invocation_entry(st), st.args, st.names, d.plans[st.plan as int].entry[x]->Stores_target, pt)]
        0 <= x < d.plans[st.plan as int].entry.len() && d.plans[st.plan as int].entry[x] is Stores
            && in_box(
            st.args,
            pt,
            d.plans[st.plan as int].entry[x]->Stores_view.rank,
            d.plans[st.plan as int].entry[x]->Stores_view.bounds,
        ) && guards_hold(
            invocation_entry(st),
            st.args,
            pt,
            d.plans[st.plan as int].entry[x]->Stores_view.guards,
        ) && (match target_id(
            invocation_entry(st),
            st.args,
            st.names,
            d.plans[st.plan as int].entry[x]->Stores_target,
            pt,
        ) {
            Some((tid, _e)) => tid == id,
            None => false,
        })
}

/// Entry freshness (names level, no valuation): every value an entry `Stores` names at an in-box
/// guarded point is defined by no unit of the invocation. "Defined" is `defines`, a unit's body
/// values only: a copy output re-stores an existing value and defines nothing, so a unit may copy
/// an entry value. `lemma_compose` discharges it from `invocation_fresh` + `entry_holds(env0)`: a
/// named point puts the id in `env0`.
pub open spec fn entry_fresh(d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int, id: ValueId|
        0 <= u < st.units.len() && value_named_at_entry(d, st, id) ==> !(#[trigger] defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        ))
}

/// The invocation is one valid serialized run of plan `st.plan` in world `w` (names included, so
/// `producers_first` is checkable), every unit kept to its bytes and copied exactly, and the step's
/// entry assertions hold under `env`.
pub open spec fn reach_premises(
    d: Deployment,
    w: EvaluationContext,
    st: PlanInvocation,
    env: Env,
) -> bool {
    &&& w.operator_graph == optimized_graph(d)
    &&& step_graph_wf(w.step_graph)
    &&& invocation_shape_ok(d, st)
    &&& invocation_args_ok(d, st)
    &&& invocation_names_ok(w, d, st)
    &&& invocation_framed(sem_of(w), d, st)
    &&& entry_holds(w.codecs, d, st, env)
    &&& entry_fresh(d, st)
}

/// Every unit before `n` established its outputs at its own exit, under `env`.
pub open spec fn outputs_before(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    n: int,
) -> bool {
    forall|u: int|
        0 <= u < n ==> outputs_hold(
            cx,
            exit(#[trigger] st.units[u]),
            st.args,
            st.names,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            env,
        )
}

/// Unit `u`'s input `Stores` hold at its entry.
pub open spec fn unit_inputs_stored(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    u: int,
) -> bool {
    let k = contract_of(d, st.plan, u);
    let b = plan_unit(d, st.plan, u).binding;
    forall|p: int|
        0 <= p < k.inputs.len() ==> port_stored(
            cx,
            entry(st.units[u]),
            st.args,
            st.names,
            #[trigger] k.inputs[p],
            b.inputs[p],
            env,
        )
}

/// Producers come first: every port member a unit reads that some unit of the invocation defines is
/// defined by an earlier unit, whatever its length. So a member that no earlier unit defines is a
/// value from before the invocation.
pub open spec fn producers_first(d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int, u2: int, p: int, i: int, j: int, id: ValueId|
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
        ) ==> u2 < u
}

/// Reaching definitions, value part (semantic; the plan verifier must prove that its forward pass
/// implies it: each fact has a source and no writer in between, then `lemma_frame`). For every
/// valid invocation whose units met their contracts and whose entry assertions hold under `env`:
/// producers come first; once every earlier unit's outputs hold at its exit, unit `u`'s input
/// `Stores` hold at its entry; once every unit's outputs hold, the exit assertions hold at the
/// step's exit.
pub open spec fn reaching_values_ok(d: Deployment) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) ==> {
            &&& producers_first(d, st)
            &&& forall|u: int|
                0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, d, st, env, u)
                    ==> unit_inputs_stored(w.codecs, d, st, env, u)
            &&& outputs_before(w.codecs, d, st, env, st.units.len() as int) ==> exit_holds(
                w.codecs,
                d,
                st,
                env,
            )
        }
}

/// **Happens-before is given closed** (static): an event's preds list every event of its unit that
/// happens before it, and each plan's sync is transitive. Then `plan_hb`, read off direct data,
/// orders every pair a chain orders whose two events meet, so a chain `e0 -> e1 -> e2` cannot hide
/// a writer `e0` from `e2`'s no-writer clause (a writer and a byte it shares meet:
/// `lemma_shared_tile_meets`). The exec check is O(N * stream_cap()) through the plan's clocks,
/// never a pair walk.
pub open spec fn plans_closed(d: Deployment) -> bool {
    &&& forall|c: ContractId, j: int, p: int, p2: int|
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= p
            < d.contracts[c].events[j].preds.len() && 0 <= d.contracts[c].events[j].preds[p].0
            < d.contracts[c].events.len() && 0 <= p2
            < d.contracts[c].events[d.contracts[c].events[j].preds[p].0 as int].preds.len()
            ==> d.contracts[c].events[j].preds.contains(
            #[trigger] d.contracts[c].events[d.contracts[c].events[j].preds[p].0 as int].preds[p2],
        )
    &&& forall|q: int, u1: nat, u2: nat, u3: nat|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].sync.contains((u1, u2))
            && #[trigger] d.plans[q].sync.contains((u2, u3)) ==> d.plans[q].sync.contains((u1, u3))
}

/// **Reaching definitions** (semantic; the plan verifier must prove that its result implies it):
/// the source form `int_facts_sourced` (every needed integer fact has a verbatim source with no
/// writer between, any memory), the integer half (its premises are physical, so
/// `theorem_physical_safety` can use it: that theorem has no valuation), and the value half (input
/// `Stores` and exit assertions, premised on the names and `meets`).
pub open spec fn reaching_defs_ok(d: Deployment) -> bool {
    &&& int_facts_sourced(d)
    &&& reaching_defs_int_ok(d)
    &&& reaching_values_ok(d)
}

// -------------------------- Physical conflicts (what the plan verifier's conflict check must show)
/// One event stays within its buffers: under its `int_pre`, its read and write extents lie in the
/// plan's buffers and every index word of its views is initialized (`theorem_physical_safety` gets
/// from this that each access stays in the plan's buffers and each index word is defined).
pub open spec fn event_within_buffers(
    d: Deployment,
    q: nat,
    u: int,
    j: int,
    args: Args,
    m: Mem,
) -> bool {
    let ev = contract_of(d, q, u).events[j];
    &&& views_footprint(m, args, ev.reads).subset_of(frame_bytes(d, q, args))
    &&& views_write_bytes(m, args, ev.writes).subset_of(frame_bytes(d, q, args))
    &&& views_defined(m, args, ev.reads)
    &&& views_defined(m, args, ev.writes)
}

/// **Every event of every plan stays within its buffers**, at arguments the plan's frame admits and
/// a memory where its `int_pre` holds.
pub open spec fn events_within_buffers(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int, args: Args, m: Mem|
        #![trigger event_within_buffers(d, q, u, j, args, m)]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
            && args_ok(d, q, args) && ints_hold(contract_of(d, q, u).events[j].int_pre, m, args)
            ==> event_within_buffers(d, q, u, j, args, m)
}

/// Every index word and integer-fact byte event `e` relies on at `m`: its `int_pre` footprint and
/// its views' index words.
pub open spec fn pre_tables(m: Mem, args: Args, e: AtomicEvent) -> ISet<Addr> {
    asserts_footprint(m, args, e.int_pre).union(views_index_words(args, e.reads)).union(
        views_index_words(args, e.writes),
    )
}

/// Two different events of plan `q`, neither before the other. `plan_hb` is exact for pairs where
/// one writes a tile that the other names (`plans_closed` and `lemma_shared_tile_meets`). Of a pair
/// that does not meet the plan verifier shows that it shares no such byte: on two devices by
/// `lemma_apart_events_disjoint`, on one by the tiles.
pub open spec fn plan_unordered(d: Deployment, q: nat, u: int, j: int, u2: int, j2: int) -> bool {
    &&& plan_event(d, q, u, j) && plan_event(d, q, u2, j2)
    &&& !(u == u2 && j == j2)
    &&& !plan_hb(d, q, u, j, u2, j2)
    &&& !plan_hb(d, q, u2, j2, u, j)
}

/// **What places the loads and stores of event `e` is known at `m`**: its entry facts hold there.
/// Of an event of several launches none is asked: no memory decides where its launches load and
/// store (`joint_plain`), and one of its parts may start before what a fact for names only
/// (`key_only_fact`) speaks of was written.
pub open spec fn facts_place(e: AtomicEvent, m: Mem, args: Args) -> bool {
    e.launches.len() > 1 || ints_hold(e.int_pre, m, args)
}

/// One event spares the tables of another: event `(u, j)` writes, at `m1`, no table byte of event
/// `(u2, j2)` at `m2`, nor its `int_post` footprint there.
pub open spec fn spares_index_words_of(
    d: Deployment,
    q: nat,
    args: Args,
    u: int,
    j: int,
    u2: int,
    j2: int,
    m1: Mem,
    m2: Mem,
) -> bool {
    let w = views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes);
    let e2 = contract_of(d, q, u2).events[j2];
    &&& w.disjoint(pre_tables(m2, args, e2))
    &&& w.disjoint(asserts_footprint(m2, args, e2.int_post))
}

/// **Unordered events spare each other's tables**: where what places it is known (`facts_place`),
/// an event writes no table byte and no `int_post` byte of an unordered event, whatever memory that
/// event sees.
pub open spec fn unordered_spare_index_words(d: Deployment) -> bool {
    forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) ==> spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2)
}

/// One event's writes are apart from another event: event `(u, j)`'s write extent at `m1` misses
/// event `(u2, j2)`'s read and write extents at `m2`.
pub open spec fn writes_disjoint_from(
    d: Deployment,
    q: nat,
    args: Args,
    u: int,
    j: int,
    u2: int,
    j2: int,
    m1: Mem,
    m2: Mem,
) -> bool {
    let w = views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes);
    let e2 = contract_of(d, q, u2).events[j2];
    &&& w.disjoint(views_footprint(m2, args, e2.reads))
    &&& w.disjoint(views_write_bytes(m2, args, e2.writes))
}

/// **The writes of unordered events are apart**: where what places each of the two is known
/// (`facts_place`), each at a memory of its own, an event's write extent misses an unordered
/// event's read and write extents. The two memories need not agree on the events' tables: the check
/// lists every tile that a view may reach, whatever its index words hold, so two events that may be
/// given one page have an order in the plan.
pub open spec fn unordered_writes_disjoint(d: Deployment) -> bool {
    forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) && facts_place(contract_of(d, q, u2).events[j2], m2, args) ==> writes_disjoint_from(
            d,
            q,
            args,
            u,
            j,
            u2,
            j2,
            m1,
            m2,
        )
}

/// **No physical conflicts**: every event stays within its buffers, and of two unordered events
/// neither writes the other's tables or data. The plan verifier's conflict check must imply them.
/// It works per tile: accesses in different tiles are disjoint by the frame, and two in one tile go
/// through the byte and lane check. Opaque, so that a proof which only carries the sealed
/// deployment pays nothing for it.
#[verifier::opaque]
pub open spec fn plan_accesses_safe(d: Deployment) -> bool {
    &&& events_within_buffers(d)
    &&& unordered_spare_index_words(d)
    &&& unordered_writes_disjoint(d)
}

/// Every unit of every plan names a contract the deployment has.
pub open spec fn plans_have_contracts(d: Deployment) -> bool {
    forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() ==> d.contracts.contains_key(
            #[trigger] d.plans[q].units[u].contract,
        )
}

/// No unit defines a leaf value: every body node a plan unit binds is an optimized-graph node whose
/// kind is neither `ClientInput` nor `Weight` (a leaf's value is given, so a unit that defined one
/// could contradict it). Static; the plan verifier checks it at startup, with the bindings.
pub open spec fn bodies_not_leaves(d: Deployment) -> bool {
    forall|q: int, u: int, bi: int|
        #![trigger d.plans[q].units[u].binding.body_nodes[bi]]
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= bi < contract_of(
            d,
            q as nat,
            u,
        ).body.len() ==> {
            let n = d.plans[q].units[u].binding.body_nodes[bi];
            &&& optimized_graph(d).nodes.contains_key(n)
            &&& optimized_graph(d).kinds.contains_key(optimized_graph(d).nodes[n].op)
            &&& !(optimized_graph(d).kinds[optimized_graph(d).nodes[n].op] is ClientInput)
            &&& !(optimized_graph(d).kinds[optimized_graph(d).nodes[n].op] is Weight)
        }
}

/// Inside every plan, happens-before points forward in submission order: an event's declared
/// predecessors are earlier events of its unit, and every sync edge goes from an earlier unit to a
/// later one. Static; the plan verifier checks it at startup, with `units_wf`.
pub open spec fn plans_forward(d: Deployment) -> bool {
    &&& forall|c: ContractId, j: int, p: int|
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= p
            < d.contracts[c].events[j].preds.len() ==> (
        #[trigger] d.contracts[c].events[j].preds[p]).0 < j
    &&& forall|q: int, u: nat, v: nat|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].sync.contains((u, v)) ==> u < v
}

// ---------------------------------------------------------------- Devices
// An event touches the memory of its own launches' devices only, and a copy that of its peer too.
// Several launches are one joint step, so the launch list is the list of devices that take part;
// two ranks that each run a kernel over their own memory are two events. Without this a plan could
// let rank 1 read rank 0's copy of a value both ranks hold: the values agree, so nothing else
// refuses it. Static: one pass over the cells and words of the views and facts, with one frame
// lookup and one search of the event's launches each.
/// `a` loads a word of buffer `b`.
pub open spec fn affine_uses_buffer(a: Affine, b: BufferId) -> bool {
    exists|k: int| 0 <= k < a.words.len() && (#[trigger] a.words[k]).1.buffer == b
}

/// A cell of `cs` lies in `b`, or its offset loads a word of `b`.
pub open spec fn cells_touch(cs: Seq<Cell>, b: BufferId) -> bool {
    exists|k: int|
        0 <= k < cs.len() && ((#[trigger] cs[k]).buffer == b || affine_uses_buffer(cs[k].offset, b))
}

/// View `v` reads, writes or loads an index word of buffer `b`.
pub open spec fn view_touches(v: View, b: BufferId) -> bool {
    ||| cells_touch(v.cells, b)
    ||| cells_touch(v.write_units, b)
    ||| exists|k: int| 0 <= k < v.guards.len() && affine_uses_buffer(#[trigger] v.guards[k], b)
}

/// The event reads, writes or loads an index word of `b`, scratch included.
pub open spec fn event_touches(e: AtomicEvent, b: BufferId) -> bool {
    ||| exists|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b)
    ||| exists|k: int| 0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b)
}

/// The event loads from buffer `b`, stores into it or states an integer fact about it: a cell of a
/// read view, a write unit of a write view, an index word of either (a guard's, or a cell's or
/// write unit's offset's), or a word that a fact before or after the event reads lies in `b`.
/// `event_touches` says more of a view: it also counts the cells of a write view, which say how a
/// stored element decodes, and the write units of a read view. No byte moves through either.
#[verifier::opaque]
pub open spec fn event_accesses(e: AtomicEvent, b: BufferId) -> bool {
    ||| exists|k: int|
        0 <= k < e.reads.len() && (cells_in((#[trigger] e.reads[k]).cells, b) || view_loads(
            e.reads[k],
            b,
        ))
    ||| exists|k: int|
        0 <= k < e.writes.len() && (cells_in((#[trigger] e.writes[k]).write_units, b) || view_loads(
            e.writes[k],
            b,
        ))
    ||| event_states(e, b)
}

/// A cell of `cs` lies in `b`.
pub open spec fn cells_in(cs: Seq<Cell>, b: BufferId) -> bool {
    exists|k: int| 0 <= k < cs.len() && (#[trigger] cs[k]).buffer == b
}

/// View `v` loads an index word of `b`: a guard's, or a cell's or write unit's offset's.
pub open spec fn view_loads(v: View, b: BufferId) -> bool {
    ||| exists|k: int| 0 <= k < v.guards.len() && affine_uses_buffer(#[trigger] v.guards[k], b)
    ||| exists|k: int|
        0 <= k < v.cells.len() && affine_uses_buffer((#[trigger] v.cells[k]).offset, b)
    ||| exists|k: int|
        0 <= k < v.write_units.len() && affine_uses_buffer((#[trigger] v.write_units[k]).offset, b)
}

/// The contract's own statement reads `b`: a port or its zero guards, a count of items, members or
/// elements, a live guard, the term of a carry or an extended operand, or an index word of an
/// output.
pub open spec fn contract_cites(k: KernelContract, b: BufferId) -> bool {
    ||| affine_uses_buffer(k.items, b)
    ||| exists|p: int| 0 <= p < k.inputs.len() && port_loads(#[trigger] k.inputs[p], b)
    ||| exists|n: int| 0 <= n < k.body.len() && affine_uses_buffer((#[trigger] k.body[n]).len, b)
    ||| exists|n: int, a: int|
        0 <= n < k.body.len() && 0 <= a < k.body[n].args.len() && operand_loads(
            #[trigger] k.body[n].args[a],
            b,
        )
    ||| exists|o: int| 0 <= o < k.outputs.len() && output_loads(#[trigger] k.outputs[o], b)
}

/// Operand `o` itself loads a word of `b`: the term that says where a carry operand goes on, or how
/// many members an extended operand has. (What the operand's port loads is the port's.)
pub open spec fn operand_loads(o: Operand, b: BufferId) -> bool {
    match o {
        Operand::Carry { cont, .. } => affine_uses_buffer(cont, b),
        Operand::Extended { count, own, .. } => affine_uses_buffer(count, b) || affine_uses_buffer(
            own.last,
            b,
        ),
        Operand::Input(_) | Operand::Body(_) => false,
    }
}

/// Reading port `p` loads from `b`: its view, its member count or a zero guard.
pub open spec fn port_loads(p: Port, b: BufferId) -> bool {
    view_touches(p.view, b) || affine_uses_buffer(p.members, b) || exists|q: int|
        0 <= q < p.zero.len() && affine_uses_buffer(#[trigger] p.zero[q], b)
}

/// Placing output `o` loads an index word of `b`: its view or a live guard.
pub open spec fn output_loads(o: Output, b: BufferId) -> bool {
    view_loads(o.view, b) || exists|q: int|
        0 <= q < o.live.len() && affine_uses_buffer(#[trigger] o.live[q], b)
}

/// The contract says it stores into `b`: an output's write unit.
pub open spec fn contract_stores(k: KernelContract, b: BufferId) -> bool {
    ||| exists|o: int|
        0 <= o < k.outputs.len() && cells_in((#[trigger] k.outputs[o]).view.write_units, b)
}

/// An event of `k` reads `b`.
pub open spec fn events_read(k: KernelContract, b: BufferId) -> bool {
    exists|j: int, r: int|
        0 <= j < k.events.len() && 0 <= r < k.events[j].reads.len() && view_touches(
            #[trigger] k.events[j].reads[r],
            b,
        )
}

/// An event of `k` writes `b`.
pub open spec fn events_write(k: KernelContract, b: BufferId) -> bool {
    exists|j: int, r: int|
        0 <= j < k.events.len() && 0 <= r < k.events[j].writes.len() && cells_in(
            #[trigger] k.events[j].writes[r].write_units,
            b,
        )
}

/// An event of `k` asks, before it starts, for a fact about words of `b` and of a buffer that `k`
/// reads: a list, say, and the table that the list was made from. `int_facts_sourced` finds the
/// event that left the fact, and no event between the two wrote a word of either. That a table's
/// words are in range is such a fact about the table alone, and does not count.
#[verifier::opaque]
pub open spec fn events_ask(k: KernelContract, b: BufferId) -> bool {
    exists|j: int, f: int, read: BufferId|
        #![trigger k.events[j].int_pre[f], events_read(k, read)]
        0 <= j < k.events.len() && 0 <= f < k.events[j].int_pre.len() && fact_loads(
            k.events[j].int_pre[f],
            b,
        ) && fact_loads(k.events[j].int_pre[f], read) && events_read(k, read)
}

/// **A contract cites only what its launches read, and stores only through what they write.** An
/// index word or a count it may also cite by a fact that a launch before the unit left, about that
/// word and what the unit's launches read of it (`events_ask`): such a table was read once for
/// several units. The values of its ports its own launches read.
///
/// This is a guard of what a contract declares. It looks at buffers alone. A fact that names the
/// table and says nothing of it passes; that the fact ties each word that a port cites is the
/// contract's own word. So a unit may go by a list that was made from another table of the same
/// form, and ask only that the list's numbers are below a bound that the cited table gives: that
/// contract is false of every kernel, and here it passes, as it would with a launch that reads the
/// table and does nothing. What makes a cited table right is the fact itself: it stands in
/// `int_pre`. `int_facts_sourced` finds who left it, word for word, and refuses each write that is
/// ordered in between; `unordered_spare_index_words` refuses a write that nothing orders, such as
/// one on another queue; and `meets_frame` lets a kernel answer only where it holds.
pub open spec fn cites_its_events(k: KernelContract) -> bool {
    &&& forall|b: BufferId| #[trigger]
        contract_cites(k, b) ==> events_read(k, b) || events_ask(k, b)
    &&& forall|p: int, b: BufferId|
        0 <= p < k.inputs.len() && #[trigger] cells_in(k.inputs[p].view.cells, b) ==> events_read(
            k,
            b,
        )
    &&& forall|b: BufferId| #[trigger] contract_stores(k, b) ==> events_write(k, b)
}

/// The event has a launch on device `dev`.
pub open spec fn launched_on(e: AtomicEvent, dev: DeviceId) -> bool {
    exists|l: int| 0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == dev
}

/// **Two events share a card**: there is a device on which one of them runs and which the other may
/// touch (`may_touch`: a launch's device, or the peer of its one launch). Two uploads on two GPUs
/// that share only the host as a peer share none.
#[verifier::opaque]
pub open spec fn share_card(a: AtomicEvent, b: AtomicEvent) -> bool {
    exists|x: DeviceId|
        (launched_on(a, x) && may_touch(b, x)) || (launched_on(b, x) && may_touch(a, x))
}

/// Buffers `x` and `y` of frame `f` have a tile in common: they are runs of one allocation, neither
/// is empty, and each begins before the other ends. An empty buffer has no tile, though it may
/// stand inside another's run.
#[verifier::opaque]
pub open spec fn tiles_meet(f: ArgFrame, x: BufferId, y: BufferId) -> bool {
    let (r, s) = (f.buffers[x], f.buffers[y]);
    &&& f.buffers.contains_key(x) && f.buffers.contains_key(y) && r.alloc == s.alloc
    &&& r.count > 0 && s.count > 0
    &&& r.first < s.first + s.count && s.first < r.first + r.count
}

/// Event `a` writes a buffer that has a tile in common with one that event `b`'s contract names:
/// `b` loads from it, stores into it or states a fact about it (`event_accesses`). A view that
/// finds its page in a table names the whole pool, so no word of memory decides it.
#[verifier::opaque]
pub open spec fn stores_where_read(f: ArgFrame, a: AtomicEvent, b: AtomicEvent) -> bool {
    exists|x: BufferId, y: BufferId|
        event_writes_buffer(a, x) && event_accesses(b, y) && #[trigger] tiles_meet(f, x, y)
}

/// Event `a` leaves an integer fact that event `b` asks, word for word. It need not have written
/// the fact's words: a check that a table is in order leaves such a fact, and its reader starts
/// only behind it.
#[verifier::opaque]
pub open spec fn hands_a_fact(a: AtomicEvent, b: AtomicEvent) -> bool {
    exists|g: int, f: int|
        0 <= g < a.int_post.len() && 0 <= f < b.int_pre.len() && #[trigger] a.int_post[g]
            == #[trigger] b.int_pre[f]
}

/// **Two events of a plan with frame `f` meet**: they share a card (`share_card`), and one writes a
/// tile that the other's contract names, or one leaves a fact that the other asks, or both have
/// several launches, or both name one communicator: the collective library joins the n-th calls of
/// a group's devices, whatever bytes they name, and `comm_ordered` asks an order of any two calls
/// on one communicator, also where its group is a single card. A plan orders two events, by a
/// declared predecessor or by a sync edge, only when they meet. Two that do not meet may run at one
/// time, on one card too.
///
/// It goes by tiles and not by allocations: the frame gives the memory of a step to many values in
/// turn, a run of tiles to each.
///
/// **What it does not say.** A vendor's library may keep a state of its own from one call to the
/// next, for a matrix product say. No contract names it, and nothing here marks a launch as such a
/// call, so two products that share no written tile do not meet. That those calls keep one order is
/// a rule of the backend.
#[verifier::opaque]
pub open spec fn events_meet(f: ArgFrame, a: AtomicEvent, b: AtomicEvent) -> bool {
    &&& share_card(a, b)
    &&& {
        ||| stores_where_read(f, a, b) || stores_where_read(f, b, a)
        ||| hands_a_fact(a, b) || hands_a_fact(b, a)
        ||| a.launches.len() > 1 && b.launches.len() > 1
        ||| event_comm(a) is Some && event_comm(a) == event_comm(b)
    }
}

/// Buffer `b`'s device in frame `f`.
pub open spec fn buffer_device(f: ArgFrame, b: BufferId) -> DeviceId {
    f.allocs[f.buffers[b].alloc].device
}

/// Assertion `a` loads a word of `b`; a `Stores` does so too where its view touches `b`.
pub open spec fn fact_loads(a: MemAssert, b: BufferId) -> bool {
    match a {
        MemAssert::Stores { view, target } => view_touches(view, b) || affine_uses_buffer(
            target.group,
            b,
        ) || affine_uses_buffer(target.index, b) || affine_uses_buffer(target.element, b),
        MemAssert::AllHold { guards, conclusion, .. } => affine_uses_buffer(conclusion, b)
            || exists|k: int| 0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b),
        MemAssert::Distinct { guards, value, .. } => affine_uses_buffer(value, b) || exists|k: int|
            0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b),
        MemAssert::Apart { left, right } => affine_uses_buffer(left.value, b) || affine_uses_buffer(
            right.value,
            b,
        ) || (exists|k: int|
            0 <= k < left.guards.len() && affine_uses_buffer(#[trigger] left.guards[k], b)) || (
        exists|k: int|
            0 <= k < right.guards.len() && affine_uses_buffer(#[trigger] right.guards[k], b)),
    }
}

/// The event states a fact, before or after, about a word of `b`.
pub open spec fn event_states(e: AtomicEvent, b: BufferId) -> bool {
    ||| exists|k: int| 0 <= k < e.int_pre.len() && fact_loads(#[trigger] e.int_pre[k], b)
    ||| exists|k: int| 0 <= k < e.int_post.len() && fact_loads(#[trigger] e.int_post[k], b)
}

/// The event may touch device `dev`: a launch runs there, or its one launch, a copy, names it as
/// its peer.
pub open spec fn may_touch(e: AtomicEvent, dev: DeviceId) -> bool {
    launched_on(e, dev) || (e.launches.len() == 1 && e.launches[0].peer == Some(dev))
}

/// Every buffer the event reads or writes, and every buffer it states an integer fact about, is in
/// the frame, on a device it may touch: a kernel on rank 1 whose bounds are checked on rank 0's
/// table says nothing about the table it reads, and a collective states facts only about its own
/// launches' devices.
pub open spec fn event_on_devices(f: ArgFrame, e: AtomicEvent) -> bool {
    &&& forall|b: BufferId| #[trigger]
        event_touches(e, b) ==> f.buffers.contains_key(b) && may_touch(e, buffer_device(f, b))
    &&& forall|b: BufferId| #[trigger]
        event_states(e, b) ==> f.buffers.contains_key(b) && may_touch(e, buffer_device(f, b))
}

/// Only a copy names a peer: a contract with a body computes on its launches' own devices.
pub open spec fn peers_copy_only(k: KernelContract) -> bool {
    forall|j: int, l: int|
        0 <= j < k.events.len() && 0 <= l < k.events[j].launches.len() && (
        #[trigger] k.events[j].launches[l]).peer is Some ==> k.body.len() == 0
}

/// **An event that states integer facts at its end has exactly one launch.** Then an op of it that
/// finished on its one part finished, so its `int_post` holds at its end memory (the ownership
/// proof over a live run reads it so). Static; the plan verifier's `contract_check` checks it.
#[verifier::opaque]
pub open spec fn exit_facts_single_launch(d: Deployment) -> bool {
    forall|c: ContractId, j: int|
        #![trigger d.contracts[c].events[j]]
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len()
            && d.contracts[c].events[j].int_post.len() > 0
            ==> d.contracts[c].events[j].launches.len() == 1
}

/// **Every event of every plan touches memory of its own launches' devices only, or of a copy's
/// peer** (`event_on_devices`). It has at least one launch, and its launches are well formed
/// (`event_launches_ok`). Every contract cites only what its events read or ask a fact about
/// (`cites_its_events`), and only a copy names a peer (`peers_copy_only`).
pub open spec fn events_touch_own_devices(d: Deployment) -> bool {
    &&& forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() ==> cites_its_events(
            #[trigger] contract_of(d, q as nat, u),
        ) && peers_copy_only(contract_of(d, q as nat, u))
    &&& forall|q: int, u: int, j: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() ==> event_on_devices(
            d.plans[q].frame,
            #[trigger] contract_of(d, q as nat, u).events[j],
        ) && contract_of(d, q as nat, u).events[j].launches.len() > 0 && event_launches_ok(
            d.devices,
            d.plans[q].frame,
            contract_of(d, q as nat, u).events[j],
        )
}

/// The event's launches are on more than one device (a collective).
#[verifier::opaque]
pub open spec fn launches_span_devices(e: AtomicEvent) -> bool {
    exists|l: int, l2: int|
        0 <= l < e.launches.len() && 0 <= l2 < e.launches.len() && #[trigger] e.launches[l].device
            != #[trigger] e.launches[l2].device
}

/// One event's launches: a collective (launches on several devices) has one communicator on every
/// launch and reads and writes on each launch's device (`reads_and_writes_on`: one-way collectives
/// are refused), and any other launch has none; a launch whose peer is a host (an upload or a
/// readback) is the only launch of its event, so no copy from the host escapes staging; every
/// pointer slot points into a buffer that this event itself loads from, stores into or states a
/// fact about (`event_accesses`; scratch too, so a launch that is handed what another event of the
/// unit wrote cannot keep silent about it, and `plan_accesses_safe` asks for its wait) and that
/// lies on the launch's device or its peer; a launch that is not host work reads no memory word for
/// its arguments, grid or block (our host evaluates them at submission, maybe before the word's
/// writer has run); and, unless a launch is host work (our own code, which receives no vendor
/// argument list), every buffer the event reads or writes is reached by a pointer slot of a launch
/// on that buffer's device or with it as peer (`slot_names`), so each participant of a collective
/// is handed its own buffers. A kernel that reaches a buffer only through an address stored in a
/// table is refused here: no slot says which addresses stand in the table.
#[verifier::opaque]
pub open spec fn event_launches_ok(devices: Seq<DeviceInfo>, f: ArgFrame, e: AtomicEvent) -> bool {
    &&& launches_span_devices(e) ==> e.launches[0].comm is Some && forall|l: int|
        0 <= l < e.launches.len() ==> (#[trigger] e.launches[l]).comm == e.launches[0].comm
    &&& launches_span_devices(e) ==> forall|l: int|
        0 <= l < e.launches.len() ==> #[trigger] reads_and_writes_on(f, e, e.launches[l].device)
    &&& !launches_span_devices(e) ==> forall|l: int|
        0 <= l < e.launches.len() ==> (#[trigger] e.launches[l]).comm is None
    &&& forall|l: int|
        0 <= l < e.launches.len() && ((#[trigger] e.launches[l]).peer matches Some(h) && is_host(
            devices,
            h,
        )) ==> e.launches.len() == 1
    &&& forall|l: int, s: int|
        0 <= l < e.launches.len() && 0 <= s < e.launches[l].slots.len()
            ==> match #[trigger] e.launches[l].slots[s] {
            ArgSlot::Ptr { buffer, .. } => event_accesses(e, buffer) && reaches(
                e.launches[l],
                buffer_device(f, buffer),
            ),
            ArgSlot::Scalar { .. } | ArgSlot::Null => true,
        }
    &&& forall|l: int|
        0 <= l < e.launches.len() && !is_host(devices, (#[trigger] e.launches[l]).device)
            ==> launch_terms_static(e.launches[l])
    &&& !launches_on_host(devices, e) ==> forall|b: BufferId| #[trigger]
        event_touches(e, b) ==> slot_names(e, f, b)
}

/// Event `e` reads some buffer and writes some buffer on device `dev`, in frame `f`. Every part of
/// a collective does both, so no part can finish before every part has started (a broadcast's root
/// writes nothing and a receiver reads nothing there: such a transfer is a copy with a peer).
#[verifier::opaque]
pub open spec fn reads_and_writes_on(f: ArgFrame, e: AtomicEvent, dev: DeviceId) -> bool {
    &&& exists|v: int, b: BufferId|
        0 <= v < e.reads.len() && #[trigger] view_touches(e.reads[v], b) && buffer_device(f, b)
            == dev
    &&& exists|v: int, b: BufferId|
        0 <= v < e.writes.len() && #[trigger] cells_in(e.writes[v].write_units, b) && buffer_device(
            f,
            b,
        ) == dev
}

/// Launch `l` runs on device `dev` or names it as its peer.
pub open spec fn reaches(l: Launch, dev: DeviceId) -> bool {
    l.device == dev || l.peer == Some(dev)
}

/// No term of launch `l` (a pointer's offset, a scalar's value, a grid or block dimension) reads a
/// memory word.
#[verifier::opaque]
pub open spec fn launch_terms_static(l: Launch) -> bool {
    &&& forall|s: int|
        0 <= s < l.slots.len() ==> match #[trigger] l.slots[s] {
            ArgSlot::Ptr { offset, .. } => offset.words.len() == 0,
            ArgSlot::Scalar { value, .. } => value.words.len() == 0,
            ArgSlot::Null => true,
        }
    &&& forall|g: int| 0 <= g < l.grid.len() ==> (#[trigger] l.grid[g]).words.len() == 0
    &&& forall|g: int| 0 <= g < l.block.len() ==> (#[trigger] l.block[g]).words.len() == 0
}

/// Some launch of the event runs on a host (our own code, which receives no vendor argument list).
#[verifier::opaque]
pub open spec fn launches_on_host(devices: Seq<DeviceInfo>, e: AtomicEvent) -> bool {
    exists|l: int| 0 <= l < e.launches.len() && is_host(devices, (#[trigger] e.launches[l]).device)
}

/// Some pointer slot of a launch on buffer `b`'s device (or with it as peer) points into `b`, in
/// frame `f`.
#[verifier::opaque]
pub open spec fn slot_names(e: AtomicEvent, f: ArgFrame, b: BufferId) -> bool {
    exists|l: int, s: int|
        0 <= l < e.launches.len() && 0 <= s < e.launches[l].slots.len() && reaches(
            e.launches[l],
            buffer_device(f, b),
        ) && match #[trigger] e.launches[l].slots[s] {
            ArgSlot::Ptr { buffer, .. } => buffer == b,
            ArgSlot::Scalar { .. } | ArgSlot::Null => false,
        }
}

/// **The device table is sound**: no two devices are the same one, every machine in it has a host
/// (several `Host` devices of one machine are its host threads, told apart by ordinal, each with
/// its own log), and every device that a launch runs on or names as its peer, or that holds an
/// allocation, is listed.
#[verifier::opaque]
pub open spec fn devices_ok(d: Deployment) -> bool {
    let ds = d.devices;
    &&& forall|i: int, j: int| 0 <= i < j < ds.len() ==> #[trigger] ds[i] != #[trigger] ds[j]
    &&& forall|i: int|
        0 <= i < ds.len() ==> exists|h: int|
            0 <= h < ds.len() && (#[trigger] ds[h]).kind is Host && ds[h].node == (
            #[trigger] ds[i]).node
    &&& forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() ==> {
            let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
            launch.device.0 < ds.len() && (launch.peer matches Some(p) ==> p.0 < ds.len())
        }
    &&& forall|q: int, a: AllocId|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(a)
            ==> d.plans[q].frame.allocs[a].device.0 < ds.len()
}

/// Launch `l` gets something of buffer `b`: a pointer into it, or an argument, grid or block size
/// read from a word of it.
#[verifier::opaque]
pub open spec fn launch_gets(l: Launch, b: BufferId) -> bool {
    ||| exists|s: int|
        0 <= s < l.slots.len() && match #[trigger] l.slots[s] {
            ArgSlot::Ptr { buffer, offset } => buffer == b || affine_uses_buffer(offset, b),
            ArgSlot::Scalar { value, .. } => affine_uses_buffer(value, b),
            ArgSlot::Null => false,
        }
    ||| exists|k: int| 0 <= k < l.grid.len() && affine_uses_buffer(#[trigger] l.grid[k], b)
    ||| exists|k: int| 0 <= k < l.block.len() && affine_uses_buffer(#[trigger] l.block[k], b)
}

/// Event `e` uses buffer `b`: a view of it touches `b`, or a launch gets something of `b`.
#[verifier::opaque]
pub open spec fn event_uses_buffer(e: AtomicEvent, b: BufferId) -> bool {
    event_touches(e, b) || exists|l: int|
        0 <= l < e.launches.len() && launch_gets(#[trigger] e.launches[l], b)
}

/// Launch `l` reads parameter `p`: for an argument, a pointer's offset, or a grid or block size.
#[verifier::opaque]
pub open spec fn launch_uses_param(l: Launch, p: ParamId) -> bool {
    ||| exists|s: int|
        0 <= s < l.slots.len() && match #[trigger] l.slots[s] {
            ArgSlot::Ptr { offset, .. } => affine_uses_param(offset, p),
            ArgSlot::Scalar { value, .. } => affine_uses_param(value, p),
            ArgSlot::Null => false,
        }
    ||| exists|k: int| 0 <= k < l.grid.len() && affine_uses_param(#[trigger] l.grid[k], p)
    ||| exists|k: int| 0 <= k < l.block.len() && affine_uses_param(#[trigger] l.block[k], p)
}

/// View `v` reads parameter `p`: in a bound, a guard, the offset of a cell or a write unit, or the
/// lane.
#[verifier::opaque]
pub open spec fn view_uses_param(v: View, p: ParamId) -> bool {
    ||| exists|k: int| 0 <= k < v.bounds.len() && linear_uses_param(#[trigger] v.bounds[k], p)
    ||| exists|k: int| 0 <= k < v.guards.len() && affine_uses_param(#[trigger] v.guards[k], p)
    ||| exists|k: int|
        0 <= k < v.cells.len() && affine_uses_param((#[trigger] v.cells[k]).offset, p)
    ||| exists|k: int|
        0 <= k < v.write_units.len() && affine_uses_param((#[trigger] v.write_units[k]).offset, p)
    ||| linear_uses_param(v.lane, p)
}

/// A launch or a view of event `e` reads parameter `p`.
#[verifier::opaque]
pub open spec fn event_uses_param(e: AtomicEvent, p: ParamId) -> bool {
    ||| exists|l: int| 0 <= l < e.launches.len() && launch_uses_param(#[trigger] e.launches[l], p)
    ||| exists|k: int| 0 <= k < e.reads.len() && view_uses_param(#[trigger] e.reads[k], p)
    ||| exists|k: int| 0 <= k < e.writes.len() && view_uses_param(#[trigger] e.writes[k], p)
}

/// Buffers `b` and `b2` of frame `f` lie in two allocations, so they share no byte (two buffers of
/// one allocation may).
pub open spec fn other_alloc(f: ArgFrame, b: BufferId, b2: BufferId) -> bool {
    f.buffers.contains_key(b) && f.buffers.contains_key(b2) && f.buffers[b].alloc
        != f.buffers[b2].alloc
}

/// **A fact for names only**, in a plan with frame `f`: nothing the event does can depend on it. It
/// reads a memory word; every buffer it reads a word of lies in another allocation than every
/// buffer the event uses (`event_uses_buffer`); and no launch and no view of the event reads a
/// parameter that the fact reads. (Such a word may still be read by the plan's item keys, which is
/// why the fact is there.) A fact over parameters alone reads no word, so it is never one:
/// `joint_plain` asks `args_fact` of it.
#[verifier::opaque]
pub open spec fn key_only_fact(f: ArgFrame, e: AtomicEvent, a: MemAssert) -> bool {
    let reads_a_word = exists|b: BufferId| #[trigger] fact_loads(a, b);
    &&& reads_a_word
    &&& forall|b: BufferId, b2: BufferId| #[trigger]
        fact_loads(a, b) && #[trigger] event_uses_buffer(e, b2) ==> other_alloc(f, b, b2)
    &&& forall|p: ParamId| #[trigger] assert_uses_param(a, p) ==> !event_uses_param(e, p)
}

/// **What a collective's contract may state** (event `e` of plan `q`, two launches or more): each
/// entry fact follows from the parameter ranges alone (`args_fact`, what `IntFactSource::Args`
/// asks) or is for names only, no view reads a memory word, and it states no exit fact. One part
/// can start before the call is in the trace, so no memory may decide where its launches load and
/// store.
#[verifier::opaque]
pub open spec fn joint_plain(d: Deployment, q: nat, e: AtomicEvent) -> bool {
    &&& forall|f: int|
        0 <= f < e.int_pre.len() ==> !((#[trigger] e.int_pre[f]) is Stores) && (args_fact(
            d,
            q,
            e.int_pre[f],
        ) || key_only_fact(d.plans[q as int].frame, e, e.int_pre[f]))
    &&& forall|args: Args, x: Addr|
        !(#[trigger] views_index_words(args, e.reads).contains(x)) && !(
        #[trigger] views_index_words(args, e.writes).contains(x))
    &&& e.int_post.len() == 0
}

/// **Every collective of every plan is plain** (`joint_plain`).
#[verifier::opaque]
pub open spec fn joints_plain(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() && contract_of(d, q, u).events[j].launches.len()
            > 1 ==> joint_plain(d, q, contract_of(d, q, u).events[j])
}

/// The communicator that event `e` names: its first launch's. Every launch of a sealed event names
/// the same one, or none does (`event_launches_ok`).
pub open spec fn event_comm(e: AtomicEvent) -> Option<CommId> {
    if e.launches.len() > 0 {
        e.launches[0].comm
    } else {
        None
    }
}

/// No two launches of event `e`, one of them on a communicator, are on one device.
#[verifier::opaque]
pub open spec fn one_launch_each(e: AtomicEvent) -> bool {
    forall|l: int, l2: int|
        0 <= l < l2 < e.launches.len() && (e.launches[l].comm is Some
            || e.launches[l2].comm is Some) ==> (#[trigger] e.launches[l]).device != (
        #[trigger] e.launches[l2]).device
}

/// Two events have launches on the same devices.
#[verifier::opaque]
pub open spec fn same_devices(e: AtomicEvent, e2: AtomicEvent) -> bool {
    forall|x: DeviceId|
        #![trigger launched_on(e, x)]
        #![trigger launched_on(e2, x)]
        launched_on(e, x) <==> launched_on(e2, x)
}

/// **Every collective makes one call on each device of its communicator**: an event that names a
/// communicator has no two launches on one device, and any two events that name one communicator,
/// of one plan or of two, have launches on the same devices. The vendor's library joins the n-th
/// calls that the devices of a communicator make; with this and `comm_ordered` those are the calls
/// of one event. Checked at startup (`collectives_call_every_device.rs` of the plan checks). It
/// cannot say that the devices joined one vendor group, and one of their own.
#[verifier::opaque]
pub open spec fn collectives_call_every_device(d: Deployment) -> bool {
    &&& forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() ==> one_launch_each(
            contract_of(d, q, u).events[j],
        )
    &&& forall|q: nat, u: int, j: int, q2: nat, u2: int, j2: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() && #[trigger] plan_event(d, q2, u2, j2) && q2
            < d.plans.len() && event_comm(contract_of(d, q, u).events[j]) is Some && event_comm(
            contract_of(d, q, u).events[j],
        ) == event_comm(contract_of(d, q2, u2).events[j2]) ==> same_devices(
            contract_of(d, q, u).events[j],
            contract_of(d, q2, u2).events[j2],
        )
}

/// The physical half of `seal` (no valuation, no policy).
pub open spec fn seal_physical(d: Deployment) -> bool {
    &&& plans_have_contracts(d)
    &&& plans_forward(d)
    &&& plans_closed(d)
    &&& reaching_defs_ok(d)
    &&& devices_ok(d)
    &&& events_touch_own_devices(d)
    &&& plan_accesses_safe(d)
    &&& joints_plain(d)
    &&& collectives_call_every_device(d)
}

/// Every plan uses at most `stream_cap()` streams and every unit names one of them.
pub open spec fn units_wf(d: Deployment) -> bool {
    forall|q: int|
        0 <= q < d.plans.len() ==> (#[trigger] d.plans[q]).streams <= stream_cap() && forall|u: int|

            0 <= u < d.plans[q].units.len() ==> (#[trigger] d.plans[q].units[u]).stream
                < d.plans[q].streams
}

/// The reference graph's law environment is the sealed one.
pub open spec fn laws_match(d: Deployment, pe: SemanticsEnv) -> bool {
    d.reference_graph.laws == pe.laws
}

/// What the plan verifier must establish at startup: the rewrite certificate passes its data checks
/// (`admissible_data`), the law environment is the sealed one, and the plans are sound. That the
/// laws and formats themselves are right is `policy_env_ok`, proved once for each library.
pub open spec fn seal_data(d: Deployment, pe: SemanticsEnv) -> bool {
    &&& admissible_data(d.reference_graph, d.cert)
    &&& laws_match(d, pe)
    &&& units_wf(d)
    &&& plans_have_contracts(d)
    &&& bodies_not_leaves(d)
    &&& plans_forward(d)
    &&& plans_closed(d)
    &&& bindings_static_ok(d)
    &&& reaching_defs_ok(d)
    &&& devices_ok(d)
    &&& events_touch_own_devices(d)
    &&& plan_accesses_safe(d)
    &&& operands_within(d)
    &&& joints_plain(d)
    &&& collectives_call_every_device(d)
}

// ---------------------------------------------------------------- One step through the execution
// plan (serialized)
/// One serialized execution of a plan: the steps it runs (a batch: several requests, multi-token
/// prefill, K+1 verify candidates or CFG branches sit in one invocation; the invocations partition
/// the step graph's steps in topological order), the plan, its arguments and names, and one event
/// per unit.
pub struct PlanInvocation {
    /// The steps this invocation runs.
    pub steps: Seq<StepId>,
    /// The index of the plan it runs.
    pub plan: nat,
    /// The arguments of the invocation.
    pub args: Args,
    /// The step each item key stands for.
    pub names: Names,
    /// One event per unit of the plan, in submission order.
    pub units: Seq<UnitEvent>,
}

/// The units ran back to back in submission order, each with the step's arguments.
pub open spec fn invocation_shape_ok(d: Deployment, st: PlanInvocation) -> bool {
    &&& st.plan < d.plans.len()
    &&& st.units.len() == d.plans[st.plan as int].units.len()
    &&& st.units.len() >= 1
    &&& forall|u: int|
        0 <= u < st.units.len() ==> (#[trigger] st.units[u]).args == st.args && event_chain_ok(
            st.units[u],
        )
    &&& forall|u: int|
        0 <= u < st.units.len() - 1 ==> exit(#[trigger] st.units[u]) == entry(st.units[u + 1])
}

/// The memory the step starts from.
pub open spec fn invocation_entry(st: PlanInvocation) -> Mem {
    entry(st.units[0])
}

/// The memory the step ends in.
pub open spec fn invocation_exit(st: PlanInvocation) -> Mem {
    exit(st.units.last())
}

/// Every unit kept to its bytes and copied exactly (`meets_frame`). Whether its results are right
/// is not said here: a wrong one is in `invocation_misses`.
#[verifier::opaque]
pub open spec fn invocation_framed(sem: Sem, d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int|
        0 <= u < st.units.len() ==> meets_frame(
            contract_of(d, st.plan, u),
            sem.codecs,
            #[trigger] st.units[u],
        )
}

/// A contract the engine's own host code takes part in (scheduler page and slot tables, startup
/// tables): some launch names a host. One host launch is enough, so a contract that also launches
/// on a GPU is the engine's (`host_built_ok`), never the kernels'. Derived from the launches, so no
/// table builder can be left out of a list.
pub open spec fn host_built(c: KernelContract, devices: Seq<DeviceInfo>) -> bool {
    exists|e: int, l: int|
        0 <= e < c.events.len() && 0 <= l < c.events[e].launches.len() && is_host(
            devices,
            (#[trigger] c.events[e].launches[l]).device,
        )
}

/// Unit `u` of plan `plan` runs a host-built contract.
pub open spec fn unit_host_built(d: Deployment, plan: nat, u: int) -> bool {
    host_built(contract_of(d, plan, u), d.devices)
}

/// The values the step's units reported as faulted.
pub open spec fn invocation_faults(cx: CodecEnv, d: Deployment, st: PlanInvocation) -> ISet<
    ValueId,
> {
    ISet::new(
        |id: ValueId|
            exists|u: int|
                0 <= u < st.units.len() && #[trigger] unit_faults(
                    cx,
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                ).contains(id),
    )
}

/// The values of an invocation's missed items.
#[verifier::opaque]
pub open spec fn invocation_misses(sem: Sem, d: Deployment, st: PlanInvocation) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|u: int|
                0 <= u < st.units.len() && #[trigger] unit_misses(
                    sem,
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                ).contains(id),
    )
}

/// The values of the step's items that faulted or missed.
#[verifier::opaque]
pub open spec fn invocation_taint(sem: Sem, d: Deployment, st: PlanInvocation) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|u: int|
                0 <= u < st.units.len() && #[trigger] unit_taint(
                    sem,
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                ).contains(id),
    )
}

/// The plan's entry assertions hold in the step's first memory, under `env`.
pub open spec fn entry_holds(cx: CodecEnv, d: Deployment, st: PlanInvocation, env: Env) -> bool {
    let plan = d.plans[st.plan as int];
    forall|x: int|
        0 <= x < plan.entry.len() ==> holds(
            cx,
            invocation_entry(st),
            st.args,
            st.names,
            #[trigger] plan.entry[x],
            env,
        )
}

/// The plan's exit assertions hold in the step's last memory, under `env`.
pub open spec fn exit_holds(cx: CodecEnv, d: Deployment, st: PlanInvocation, env: Env) -> bool {
    let plan = d.plans[st.plan as int];
    forall|x: int|
        0 <= x < plan.exit.len() ==> holds(
            cx,
            invocation_exit(st),
            st.args,
            st.names,
            #[trigger] plan.exit[x],
            env,
        )
}

/// The invocation's dynamic validity, physical half: its arguments fit its plan's frame (`args_ok`:
/// parameter ranges and the tiled non-aliasing layout), no unit writes a buffer that shares bytes
/// with another of its buffers (`writes_apart`), and every unit recorded exactly its contract's
/// number of events. (Each launch's invocation matching the sealed contract is `device_trace_ok`'s
/// `device_ran_logged_calls`.)
pub open spec fn invocation_args_ok(d: Deployment, st: PlanInvocation) -> bool {
    &&& args_ok(d, st.plan, st.args)
    &&& writes_apart(d, st.plan, st.args)
    &&& forall|u: int|
        0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
            d,
            st.plan,
            u,
        ).events.len()
}

/// Some event of `k` reads or writes `b`, loads an index word of it, or states an integer fact
/// about it; scratch included.
#[verifier::opaque]
pub open spec fn unit_touches(k: KernelContract, b: BufferId) -> bool {
    exists|j: int|
        0 <= j < k.events.len() && (event_touches(#[trigger] k.events[j], b) || event_states(
            k.events[j],
            b,
        ))
}

/// Two different buffers of one unit share no byte when the unit writes one of them. A kernel that
/// works in place names one buffer for its input and its output, so its contract and its test cover
/// that case. What no contract can see is a frame that puts two differently named buffers on the
/// same bytes.
#[verifier::opaque]
pub open spec fn writes_apart(d: Deployment, q: nat, args: Args) -> bool {
    let f = d.plans[q as int].frame;
    forall|u: int, b1: BufferId, b2: BufferId|
        #![trigger events_write(contract_of(d, q, u), b1), unit_touches(contract_of(d, q, u), b2)]
        0 <= u < d.plans[q as int].units.len() && b1 != b2 && events_write(contract_of(d, q, u), b1)
            && unit_touches(contract_of(d, q, u), b2) ==> buffer_bytes(args, f, b1).disjoint(
            buffer_bytes(args, f, b2),
        )
}

/// The invocation's dynamic validity, naming half: every item of every unit names one of this
/// invocation's steps, at a value its stage instantiates, never a padding step; a port takes a zero
/// without a read only at a padding step; two items of one unit name different steps; every port's
/// member keys are exactly the graph input's window; every member of every port names an
/// instantiated value, also for a port that only a copy output reads (so a padding member is in the
/// run valuation, which lists every instantiated padding value); no value is defined by two units;
/// and every input of a value instantiated in this invocation is itself instantiated (windows into
/// an earlier step of another stage, such as decode reading prefill, included).
pub open spec fn invocation_names_ok(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
) -> bool {
    &&& forall|u: int, i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() ==> match body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i,
            bi,
        ) {
            Some(id) => st.steps.contains(id.step) && instantiated(
                w.operator_graph,
                w.step_graph,
                id,
            ) && !is_pad(w.operator_graph, w.step_graph, id.step),
            None => false,
        }
    &&& forall|u: int, i: int, bi: int, a: int|
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
            d,
            st.plan,
            u,
        ).body[bi].args.len() ==> #[trigger] members_exact(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
            i,
            bi,
            a,
        )
    &&& forall|u: int, i: int, p: int, j: int|
        #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u).inputs[p],
            i,
        ) ==> match member_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding.inputs[p],
            i,
            j,
        ) {
            Some(id) => instantiated(w.operator_graph, w.step_graph, id),
            None => false,
        }
    &&& forall|u: int, p: int|
        0 <= u < st.units.len() && 0 <= p < contract_of(d, st.plan, u).inputs.len()
            ==> zeros_are_padding(
            w,
            #[trigger] contract_of(d, st.plan, u).inputs[p],
            plan_unit(d, st.plan, u).binding.inputs[p],
            st.args,
            st.names,
            entry(st.units[u]),
        )
    &&& forall|u: int, i1: int, i2: int|
        0 <= u < st.units.len() && 0 <= i1 < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= i2 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && i1
            != i2 ==> #[trigger] item_step(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i1,
        ) != #[trigger] item_step(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i2,
        )
    &&& forall|u1: int, u2: int, id: ValueId|
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
            contract_of(d, st.plan, u1),
            plan_unit(d, st.plan, u1).binding,
            st.units[u1],
            st.names,
            id,
        ) ==> !(#[trigger] defines(
            contract_of(d, st.plan, u2),
            plan_unit(d, st.plan, u2).binding,
            st.units[u2],
            st.names,
            id,
        ))
    &&& forall|id: ValueId, i: int, j: int|
        #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
        instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
            < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
            w.operator_graph,
            w.step_graph,
            id,
        )[i].len() ==> instantiated(
            w.operator_graph,
            w.step_graph,
            input_ids(w.operator_graph, w.step_graph, id)[i][j],
        )
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
/// variant or field doc.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use crate::execution::plan_verifier::*;
    #[cfg(verus_keep_ghost)]
    use vstd::prelude::*;

    verus! {

/// What a device is.
pub enum DeviceKind {
    /// The host: it submits work and owns host memory.
    Host,
    /// A device that runs kernels, the CPU that a CPU backend runs them on included.
    Device {
        /// The backend and the exact target it compiles for, for example `hip:gfx90a`.
        backend: Seq<char>,
    },
}

/// Where a needed integer fact comes from: entry fact `x`, `int_post[index]` of event `event` of
/// unit `unit`, or the arguments alone (a fact every argument the plan's frame admits makes true at
/// any memory).
pub enum IntFactSource {
    /// Entry fact `x` of the plan.
    Entry(
        /// The fact's index.
        nat,
    ),
    /// An integer fact an earlier event leaves behind.
    Post(
        /// The unit.
        nat,
        /// The event within the unit.
        nat,
        /// The index in the event's `int_post`.
        nat,
    ),
    /// The frame's parameter ranges alone (`args_fact`): for example `0 <= N <= most` over the
    /// parameter of the live items, which reads no word and changes from step to step, so it is
    /// neither carried nor left behind by an event.
    Args,
}

} // verus!
}
