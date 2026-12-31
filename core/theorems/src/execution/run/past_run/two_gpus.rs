//! **A run of one collective on two GPUs that meets every duty of the assumption over the past run,
//! and the assumption itself** (`device_safe`). So the assumption can hold of a collective, and its
//! duties can all hold at once.
//!
//! It is not a served run: its submission log is empty, so the rules over log entries ask nothing
//! of it. That an op in the trace is logged is another assumption (`device_trace_logged`).
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use crate::execution::run::past_run::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::op_entry_facts_hold;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The byte of buffer `g` (0 or 1): the first of GPU `g`'s only allocation.
pub open spec fn byte_of(g: int) -> Addr {
    Addr { device: DeviceId(g as nat), offset: 256 * g }
}

/// A view of buffer `g`'s one byte.
pub open spec fn byte_view(g: int) -> View {
    let c = Cell {
        buffer: BufferId(g as nat),
        offset: plain(constant_linear(0)),
        dtype: DType { width: 1 },
    };
    View {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        cells: seq![c],
        write_units: seq![c],
        codec: CodecId(0),
        lane: constant_linear(0),
    }
}

/// GPU `g`'s part: rank `g` on the one communicator, given a pointer to its own buffer.
pub open spec fn part_launch(g: int) -> Launch {
    let (rank, device, buffer) = (RankId(g as nat), DeviceId(g as nat), BufferId(g as nat));
    let slots = seq![ArgSlot::Ptr { buffer, offset: plain(constant_linear(0)) }];
    let none = Seq::empty();
    Launch {
        kernel: KernelId(0),
        rank,
        device,
        digest: Seq::empty(),
        grid: none,
        block: none,
        peer: None,
        slots,
        comm: Some(CommId(0)),
    }
}

/// An in-place collective over the two bytes. Its entry facts: `0 <= Param(0)`, and
/// `c - Param(0) >= 0`.
pub open spec fn two_event(c: int) -> AtomicEvent {
    AtomicEvent {
        launches: seq![part_launch(0), part_launch(1)],
        preds: Seq::empty(),
        reads: seq![byte_view(0), byte_view(1)],
        writes: seq![byte_view(0), byte_view(1)],
        int_pre: seq![param_fact(0, 1), param_fact(c, -1)],
        int_post: Seq::empty(),
    }
}

/// The contract with that one event.
pub open spec fn two_contract(c: int) -> KernelContract {
    KernelContract {
        events: seq![two_event(c)],
        items: plain(constant_linear(0)),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// `Param(0)` in `0..=16`; buffer `g` is the one byte of allocation `g`, on GPU `g`.
pub open spec fn two_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| p.0 == 0, |p: ParamId| ParamRange { lo: 0, hi: 16 }),
        allocs: IMap::new(
            |a: AllocId| a.0 < 2,
            |a: AllocId| AllocFrame { device: DeviceId(a.0), tiles: seq![constant_linear(1)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// The one plan: one unit, on one stream.
pub open spec fn two_plan() -> ExecutionPlan {
    let (none, at) = (Seq::empty(), plain(constant_linear(0)));
    let binding = Binding {
        body_nodes: Seq::empty(),
        item_group: at,
        item_index: at,
        inputs: Seq::empty(),
        outputs: Seq::empty(),
    };
    let unit = Unit { contract: ContractId(0), binding, stream: 0 };
    ExecutionPlan {
        units: seq![unit],
        streams: 1,
        sync: ISet::empty(),
        entry: none,
        exit: none,
        frame: two_frame(),
    }
}

/// Two GPUs and their host, one plan: the collective.
pub open spec fn two_gpus(c: int) -> Deployment {
    let gpu = |g: nat|
        DeviceInfo { node: 0, kind: DeviceKind::Device { backend: Seq::empty() }, ordinal: g };
    let host = DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 };
    let contracts = IMap::new(|c: ContractId| c.0 == 0, |k: ContractId| two_contract(c));
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts,
        plans: seq![two_plan()],
        devices: seq![gpu(0), gpu(1), host],
    }
}

/// Both bytes hold `v`.
pub open spec fn both_hold(v: u8) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| x == byte_of(0) || x == byte_of(1), |x: Addr| v) }
}

/// The two bytes.
pub open spec fn both_bytes() -> ISet<Addr> {
    ISet::new(|x: Addr| x == byte_of(0) || x == byte_of(1))
}

/// Eight live items; buffer `g` at GPU `g`'s byte.
pub open spec fn two_args() -> Args {
    Args {
        ints: IMap::new(|p: ParamId| p.0 == 0, |p: ParamId| 8int),
        base: IMap::new(|b: BufferId| b.0 < 2, |b: BufferId| byte_of(b.0 as int)),
    }
}

/// What the collective did: it changed both bytes.
pub open spec fn two_step() -> EventExecution {
    EventExecution { m0: both_hold(0), m1: both_hold(1), loads: both_bytes(), stores: both_bytes() }
}

/// The run's one invocation.
pub open spec fn two_gpu_invocation() -> PlanInvocation {
    let unit = UnitEvent { args: two_args(), events: seq![two_step()], body_values: IMap::empty() };
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: two_args(),
        names: IMap::empty(),
        units: seq![unit],
    }
}

/// The collective ran once, on both GPUs, and changed a byte on each.
pub open spec fn two_run() -> Run {
    let op = DeviceOp {
        step: 0,
        plan: 0,
        unit: 0,
        local: 0,
        sent: IMap::empty(),
        staged: None,
        event: two_step(),
        unfinished: ISet::empty(),
    };
    let trace = DeviceTrace { mem0: both_hold(0), ops: seq![op] };
    let (none, given) = (
        IMap::empty(),
        seq![(DeviceId(0), 0int, 1nat), (DeviceId(1), 256int, 1nat)],
    );
    let (steps, fed, emitted) = (seq![two_gpu_invocation()], ISet::empty(), Seq::empty());
    Run {
        step_graph: arbitrary(),
        invocations: steps,
        ingress: IMap::empty(),
        weights: IMap::empty(),
        engine_fed: fed,
        emitted,
        trace,
        logs: none,
        sid: 0,
        captured: IMap::empty(),
        given,
    }
}

/// The arguments name both buffers.
pub open spec fn two_bases(args: Args) -> bool {
    args.base.contains_key(BufferId(0)) && args.base.contains_key(BufferId(1))
}

pub(super) proof fn lemma_const_linear(m: Mem, args: Args, pt: Point, k: int)
    ensures
        eval_linear(args, pt, constant_linear(k)) == Some(k),
        eval_affine(m, args, pt, plain(constant_linear(k))) == Some(k),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The view of buffer `g` is that buffer's first byte, and reads no word.
pub(super) proof fn lemma_byte_view(m: Mem, args: Args, g: int)
    requires
        g == 0 || g == 1,
        two_bases(args),
    ensures
        view_footprint(m, args, byte_view(g)) == byte_range(args.base[BufferId(g as nat)], 1),
        view_write_bytes(m, args, byte_view(g)) == byte_range(args.base[BufferId(g as nat)], 1),
        view_defined(m, args, byte_view(g)),
        view_index_words(args, byte_view(g)) == ISet::<Addr>::empty(),
{
    let v = byte_view(g);
    let pt: Point = Seq::empty();
    let base = args.base[BufferId(g as nat)];
    assert forall|p: Point| #[trigger] in_box(args, p, v.rank, v.bounds) implies p == pt by {
        assert(p =~= pt);
    }
    assert(in_box(args, pt, v.rank, v.bounds));
    lemma_const_linear(m, args, pt, 0);
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(addr_plus(base, 0)));
    assert(addr_plus(base, 0) == base);
    assert(point_ok(m, args, v, pt));
    assert forall|x: Addr|
        cells_bytes(m, args, pt, v.cells).contains(x) <==> byte_range(base, 1).contains(x) by {
        if byte_range(base, 1).contains(x) {
            assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
        }
    }
    assert forall|x: Addr| !#[trigger] cells_reads(args, pt, v.cells).contains(x) by {}
    assert forall|x: Addr| !#[trigger] guards_reads(args, pt, v.guards).contains(x) by {}
    assert(view_footprint(m, args, v) =~= byte_range(base, 1));
    assert(view_write_bytes(m, args, v) =~= byte_range(base, 1));
    assert(view_index_words(args, v) =~= ISet::<Addr>::empty());
}

/// The two buffers' bytes, together.
pub open spec fn two_bytes(args: Args) -> ISet<Addr> {
    byte_range(args.base[BufferId(0)], 1).union(byte_range(args.base[BufferId(1)], 1))
}

/// What two views read together is what the one reads and what the other reads.
proof fn lemma_pair_reads(m: Mem, args: Args, vs: Seq<View>, s0: ISet<Addr>, s1: ISet<Addr>)
    requires
        vs.len() == 2 && view_footprint(m, args, vs[0]) == s0 && view_footprint(m, args, vs[1])
            == s1,
    ensures
        views_footprint(m, args, vs) == s0.union(s1),
{
    assert forall|x: Addr| s0.union(s1).contains(x) implies views_footprint(m, args, vs).contains(
        x,
    ) by {
        if s0.contains(x) {
            assert(view_footprint(m, args, vs[0]).contains(x));
        } else {
            assert(view_footprint(m, args, vs[1]).contains(x));
        }
    }
    assert(views_footprint(m, args, vs) =~= s0.union(s1));
}

/// The same of what they write.
proof fn lemma_pair_writes(m: Mem, args: Args, vs: Seq<View>, s0: ISet<Addr>, s1: ISet<Addr>)
    requires
        vs.len() == 2 && view_write_bytes(m, args, vs[0]) == s0 && view_write_bytes(m, args, vs[1])
            == s1,
    ensures
        views_write_bytes(m, args, vs) == s0.union(s1),
{
    assert forall|x: Addr| s0.union(s1).contains(x) implies views_write_bytes(m, args, vs).contains(
        x,
    ) by {
        if s0.contains(x) {
            assert(view_write_bytes(m, args, vs[0]).contains(x));
        } else {
            assert(view_write_bytes(m, args, vs[1]).contains(x));
        }
    }
    assert(views_write_bytes(m, args, vs) =~= s0.union(s1));
}

/// The event reads and writes the two buffers' bytes.
proof fn lemma_two_views(m: Mem, args: Args, c: int)
    requires
        two_bases(args),
    ensures
        views_footprint(m, args, two_event(c).reads) == two_bytes(args),
        views_write_bytes(m, args, two_event(c).writes) == two_bytes(args),
        views_defined(m, args, two_event(c).reads),
        views_defined(m, args, two_event(c).writes),
{
    let vs = two_event(c).reads;
    let (s0, s1) = (byte_range(args.base[BufferId(0)], 1), byte_range(args.base[BufferId(1)], 1));
    lemma_byte_view(m, args, 0);
    lemma_byte_view(m, args, 1);
    assert(vs[0] == byte_view(0) && vs[1] == byte_view(1) && vs.len() == 2 && two_event(c).writes
        == vs);
    lemma_pair_reads(m, args, vs, s0, s1);
    lemma_pair_writes(m, args, vs, s0, s1);
}

/// No view of it loads a word, whatever the arguments.
proof fn lemma_two_no_words(c: int)
    ensures
        forall|args: Args, x: Addr|
            !#[trigger] views_index_words(args, two_event(c).reads).contains(x),
        two_event(c).writes == two_event(c).reads,
{
    let vs = two_event(c).reads;
    assert forall|args: Args, x: Addr| !#[trigger] views_index_words(args, vs).contains(x) by {
        assert forall|k: int| 0 <= k < vs.len() implies !(#[trigger] view_index_words(
            args,
            vs[k],
        )).contains(x) by {}
    }
}

/// The event touches the two buffers and no other, no fact of it reads a buffer, and its view `b`
/// reads and writes buffer `b`.
proof fn lemma_two_touch(c: int, b: BufferId)
    ensures
        event_touches(two_event(c), b) <==> b.0 < 2,
        !event_states(two_event(c), b),
        b.0 < 2 ==> cells_in(two_event(c).writes[b.0 as int].write_units, b) && view_touches(
            two_event(c).reads[b.0 as int],
            b,
        ),
{
    let e = two_event(c);
    assert(e.int_pre[0] == param_fact(0, 1) && e.int_pre[1] == param_fact(c, -1));
    assert forall|k: int| 0 <= k < e.int_pre.len() implies !fact_loads(
        #[trigger] e.int_pre[k],
        b,
    ) by {}
    if b.0 < 2 {
        let v = e.reads[b.0 as int];
        assert(v == byte_view(b.0 as int));
        assert(v.cells[0].buffer == b && v.write_units[0].buffer == b);
        assert(cells_touch(v.cells, b));
        assert(view_touches(v, b));
        assert(cells_in(v.write_units, b));
    }
    assert forall|k: int|
        0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) implies b.0 < 2 by {
        assert(e.reads[k] == byte_view(k));
    }
    assert forall|k: int|
        0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b) implies b.0 < 2 by {
        assert(e.writes[k] == byte_view(k));
    }
}

proof fn lemma_two_plan(c: int, q: nat, u: int, j: int)
    requires
        q == 0,
        plan_event(two_gpus(c), q, u, j),
    ensures
        u == 0 && j == 0,
        contract_of(two_gpus(c), q, u) == two_contract(c),
        contract_of(two_gpus(c), q, u).events[j] == two_event(c),
{
}

/// Buffer `b` of the frame is one byte at its base.
proof fn lemma_two_buffer(args: Args, b: BufferId)
    requires
        b.0 < 2,
        args.base.contains_key(b),
    ensures
        buffer_span(args, two_frame(), two_frame().buffers[b]) == Some((0int, 1int)),
        buffer_bytes(args, two_frame(), b) == byte_range(args.base[b], 1),
{
    let f = two_frame();
    let tiles = f.allocs[f.buffers[b].alloc].tiles;
    assert(tiles =~= seq![constant_linear(1)]);
    lemma_const_linear(both_hold(0), args, Seq::empty(), 1);
    reveal_with_fuel(tile_offset, 2);
    assert(tile_offset(args, tiles, 1) == Some(1int));
}

/// Each launch's device takes part, and no other.
proof fn lemma_two_parts(c: int, dev: DeviceId)
    ensures
        launched_on(two_event(c), dev) <==> dev.0 < 2,
{
    let e = two_event(c);
    assert(e.launches[0] == part_launch(0) && e.launches[1] == part_launch(1));
    if dev.0 < 2 {
        assert(e.launches[dev.0 as int].device == dev);
    }
}

/// Both entry facts follow from the parameter's range. Only `c >= 16` keeps the second one true
/// over it.
proof fn lemma_two_facts(c: int)
    requires
        c >= 16,
    ensures
        forall|a: int| 0 <= a < 2 ==> args_fact(two_gpus(c), 0, #[trigger] two_event(c).int_pre[a]),
{
    let d = two_gpus(c);
    let e = two_event(c);
    reveal(args_fact);
    assert forall|a: int| 0 <= a < 2 implies args_fact(d, 0, #[trigger] e.int_pre[a]) by {
        assert(e.int_pre[a] == if a == 0 {
            param_fact(0, 1)
        } else {
            param_fact(c, -1)
        });
        assert forall|args: Args, m: Mem| args_ok(d, 0, args) implies #[trigger] holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            e.int_pre[a],
            IMap::empty(),
        ) by {
            assert(two_frame().params.contains_key(ParamId(0)));
            lemma_param_fact_value(m, args, 0, 1);
            lemma_param_fact_value(m, args, c, -1);
        }
    }
}

/// Each entry fact's source is the parameter range.
proof fn lemma_two_sources(c: int)
    requires
        c >= 16,
    ensures
        int_facts_sourced(two_gpus(c)),
{
    let d = two_gpus(c);
    let e = two_event(c);
    lemma_two_facts(c);
    assert forall|q: nat, args: Args, u: int, j: int, x: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= x < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, args, u, j, x) by {
        lemma_two_plan(c, q, u, j);
        assert(e.int_pre[x] == if x == 0 {
            param_fact(0, 1)
        } else {
            param_fact(c, -1)
        });
        assert(loads_no_word(e.int_pre[x])) by {
            reveal(loads_no_word);
        }
        assert(int_fact_source_valid(d, q, u, j, e.int_pre[x], IntFactSource::Args));
        assert(no_writer_between(d, q, args, u, j, e.int_pre[x], IntFactSource::Args));
    }
}

/// So the entry facts hold at every invocation of the plan.
proof fn lemma_two_ints(c: int)
    requires
        c >= 16,
    ensures
        reaching_defs_int_ok(two_gpus(c)),
{
    let d = two_gpus(c);
    let e = two_event(c);
    lemma_two_facts(c);
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) implies events_int_pre(d, st)
        && int_exit_holds(d, st) by {
        assert(st.plan == 0);
        assert forall|u: int, j: int|
            0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        ) by {
            assert(u == 0 && st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
            assert(j == 0);
            reveal(args_fact);
            assert(args_fact(d, 0, e.int_pre[0]) && args_fact(d, 0, e.int_pre[1]));
        }
    }
}

/// The collective passes the static check.
proof fn lemma_two_joints(c: int)
    requires
        c >= 16,
    ensures
        joints_plain(two_gpus(c)),
{
    reveal(joints_plain);
    reveal(joint_plain);
    let d = two_gpus(c);
    let e = two_event(c);
    lemma_two_facts(c);
    lemma_two_no_words(c);
    assert(e.int_pre[0] == param_fact(0, 1) && e.int_pre[1] == param_fact(c, -1) && e.int_pre.len()
        == 2);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies joint_plain(
        d,
        q,
        contract_of(d, q, u).events[j],
    ) by {
        lemma_two_plan(c, q, u, j);
    }
}

/// The one collective has one launch on each of the two GPUs.
proof fn lemma_two_comms(c: int)
    ensures
        collectives_call_every_device(two_gpus(c)),
{
    let d = two_gpus(c);
    let e = two_event(c);
    assert(e.launches[0] == part_launch(0) && e.launches[1] == part_launch(1));
    assert(one_launch_each(e)) by {
        reveal(one_launch_each);
    }
    assert forall|x: DeviceId| #[trigger] launched_on(e, x) <==> two_devices().contains(x) by {
        lemma_two_parts(c, x);
    }
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(d, q, u).events[j] == e by {
        lemma_two_plan(c, q, u, j);
    }
    lemma_comms_whole(d, two_devices());
}

/// The two GPUs.
spec fn two_devices() -> ISet<DeviceId> {
    ISet::new(|x: DeviceId| x.0 < 2)
}

/// The plan is sealed.
proof fn lemma_two_sealed(c: int)
    requires
        c >= 16,
    ensures
        seal_physical(two_gpus(c)),
{
    let d = two_gpus(c);
    assert(d.plans.len() == 1 && d.plans[0].units.len() == 1);
    lemma_two_devices(c);
    lemma_two_sources(c);
    lemma_two_ints(c);
    lemma_two_launches(c);
    lemma_two_conflicts(c);
    lemma_two_joints(c);
    lemma_two_comms(c);
    assert(reaching_values_ok(d));
}

proof fn lemma_two_devices(c: int)
    ensures
        devices_ok(two_gpus(c)),
{
    let d = two_gpus(c);
    let ds = d.devices;
    lemma_devices_distinct(c);
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies ({
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < ds.len() && (launch.peer matches Some(p) ==> p.0 < ds.len())
    }) by {
        assert(contract_of(d, q as nat, u).events[j] == two_event(c));
        assert(two_event(c).launches[l] == part_launch(l));
    }
    reveal(devices_ok);
}

/// The three devices: all different, and the host is on their node.
proof fn lemma_devices_distinct(c: int)
    ensures
        ({
            let ds = two_gpus(c).devices;
            &&& ds.len() == 3
            &&& forall|i: int, j: int|
                0 <= i < j < ds.len() ==> #[trigger] ds[i] != #[trigger] ds[j]
            &&& ds[2].kind is Host && forall|i: int|
                0 <= i < ds.len() ==> (#[trigger] ds[i]).node == 0
        }),
{
    let ds = two_gpus(c).devices;
    assert(ds[0].ordinal == 0 && ds[1].ordinal == 1 && !(ds[0].kind is Host) && !(
    ds[1].kind is Host) && ds[2].kind is Host);
    assert forall|i: int, j: int| 0 <= i < j < ds.len() implies #[trigger] ds[i]
        != #[trigger] ds[j] by {
        if j == 2 {
            assert(i == 0 || i == 1);
        } else {
            assert(i == 0 && j == 1);
        }
    }
    assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).node == 0 by {
        assert(i == 0 || i == 1 || i == 2);
    }
}

/// One event: nothing is unordered with it, and it stays in the frame.
proof fn lemma_two_conflicts(c: int)
    ensures
        plan_accesses_safe(two_gpus(c)),
{
    let d = two_gpus(c);
    let (e, f) = (two_event(c), two_frame());
    reveal(plan_accesses_safe);
    assert(d.plans.len() == 1 && d.plans[0].frame == f);
    assert(events_within_buffers(d)) by {
        assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
            #![trigger event_within_buffers(d, q, u, j, args, m)]
            0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
                && args_ok(d, q, args) implies event_within_buffers(d, q, u, j, args, m) by {
            assert(q == 0);
            lemma_two_plan(c, q, u, j);
            assert(f.buffers.contains_key(BufferId(0)) && f.buffers.contains_key(BufferId(1)));
            lemma_two_views(m, args, c);
            lemma_two_buffer(args, BufferId(0));
            lemma_two_buffer(args, BufferId(1));
            assert forall|x: Addr|
                views_footprint(m, args, e.reads).contains(x) implies frame_bytes(
                d,
                q,
                args,
            ).contains(x) by {
                assert(buffer_bytes(args, f, BufferId(0)).contains(x) || buffer_bytes(
                    args,
                    f,
                    BufferId(1),
                ).contains(x));
            }
        }
    }
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int|
        args_ok(d, q, args) implies !(#[trigger] args_ok(d, q, args) && #[trigger] plan_unordered(
        d,
        q,
        u,
        j,
        u2,
        j2,
    )) by {
        assert(q == 0);
    }
    assert(unordered_spare_index_words(d));
    assert(unordered_writes_disjoint(d));
}

/// Each launch reads and writes on its own device, and names the buffer the event touches there.
proof fn lemma_two_slots(c: int)
    ensures
        forall|g: int|
            0 <= g < 2 ==> #[trigger] reads_and_writes_on(
                two_frame(),
                two_event(c),
                DeviceId(g as nat),
            ),
        forall|b: BufferId| #[trigger]
            event_touches(two_event(c), b) ==> slot_names(two_event(c), two_frame(), b),
{
    let (e, f) = (two_event(c), two_frame());
    reveal(reads_and_writes_on);
    reveal(slot_names);
    assert forall|g: int| 0 <= g < 2 implies #[trigger] reads_and_writes_on(
        f,
        e,
        DeviceId(g as nat),
    ) by {
        let b = BufferId(g as nat);
        lemma_two_touch(c, b);
        assert(f.buffers[b].alloc == AllocId(g as nat) && buffer_device(f, b) == DeviceId(
            g as nat,
        ));
        assert(view_touches(e.reads[g], b));
        assert(cells_in(e.writes[g].write_units, b));
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
        lemma_two_touch(c, b);
        let l = b.0 as int;
        assert(e.launches[l] == part_launch(l));
        assert(buffer_device(f, b) == DeviceId(b.0));
        assert(reaches(e.launches[l], buffer_device(f, b)));
        assert(e.launches[l].slots[0] == ArgSlot::Ptr {
            buffer: b,
            offset: plain(constant_linear(0)),
        });
    }
}

/// The event stores one byte on each GPU, so it accesses both buffers.
proof fn lemma_two_accesses(c: int, b: BufferId)
    requires
        b.0 < 2,
    ensures
        event_accesses(two_event(c), b),
{
    reveal(event_accesses);
    let w = two_event(c).writes[b.0 as int];
    assert(w == byte_view(b.0 as int) && w.write_units[0].buffer == b);
    assert(cells_in(w.write_units, b));
}

/// The plan's one event meets `events_touch_own_devices`.
proof fn lemma_two_launches(c: int)
    ensures
        events_touch_own_devices(two_gpus(c)),
{
    let d = two_gpus(c);
    let e = two_event(c);
    let f = two_frame();
    let k = two_contract(c);
    assert(contract_of(d, 0, 0) == k && k.events.len() == 1 && k.events[0] == e);
    assert(e.launches[0] == part_launch(0) && e.launches[1] == part_launch(1) && e.launches.len()
        == 2);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> b.0 < 2 by {
        lemma_two_touch(c, b);
    }
    assert forall|b: BufferId| !#[trigger] event_states(e, b) by {
        lemma_two_touch(c, b);
    }
    assert forall|x: DeviceId| #[trigger] launched_on(e, x) <==> x.0 < 2 by {
        lemma_two_parts(c, x);
    }
    reveal(launches_span_devices);
    lemma_two_slots(c);
    assert(cites_its_events(k));
    assert(event_on_devices(f, e));
    assert forall|b: BufferId| b.0 < 2 implies #[trigger] event_accesses(e, b) by {
        lemma_two_accesses(c, b);
    }
    assert forall|l: int| 0 <= l < e.launches.len() implies #[trigger] e.launches[l] == part_launch(
        l,
    ) by {}
    assert(!is_host(d.devices, DeviceId(0)) && !is_host(d.devices, DeviceId(1)));
    assert(!launches_on_host(d.devices, e)) by {
        reveal(launches_on_host);
    }
    assert forall|l: int| 0 <= l < 2 implies launch_terms_static(#[trigger] part_launch(l)) by {
        reveal(launch_terms_static);
    }
    assert(launches_span_devices(e)) by {
        assert(e.launches[0].device != e.launches[1].device);
    }
    assert forall|l: int, s: int|
        0 <= l < e.launches.len() && 0 <= s
            < e.launches[l].slots.len() implies match #[trigger] e.launches[l].slots[s] {
        ArgSlot::Ptr { buffer, .. } => event_accesses(e, buffer) && reaches(
            e.launches[l],
            buffer_device(f, buffer),
        ),
        ArgSlot::Scalar { .. } | ArgSlot::Null => true,
    } by {
        assert(s == 0 && e.launches[l].slots[0] == ArgSlot::Ptr {
            buffer: BufferId(l as nat),
            offset: plain(constant_linear(0)),
        });
        assert(buffer_device(f, BufferId(l as nat)) == DeviceId(l as nat));
    }
    assert forall|l: int| 0 <= l < e.launches.len() implies #[trigger] reads_and_writes_on(
        f,
        e,
        e.launches[l].device,
    ) by {
        assert(e.launches[l] == part_launch(l) && DeviceId(l as nat) == e.launches[l].device);
    }
    assert(event_launches_ok(d.devices, f, e)) by {
        reveal(event_launches_ok);
    }
}

/// The two buffers of the invocation's arguments: one byte each, at the first byte of its GPU's
/// allocation.
proof fn lemma_two_spans()
    ensures
        forall|b: BufferId|
            b.0 < 2 ==> buffer_span(two_args(), two_frame(), #[trigger] two_frame().buffers[b])
                == Some((0int, 1int)),
        forall|b: BufferId|
            b.0 < 2 ==> #[trigger] buffer_bytes(two_args(), two_frame(), b) == byte_range(
                byte_of(b.0 as int),
                1,
            ),
{
    let (args, f) = (two_args(), two_frame());
    assert forall|b: BufferId| b.0 < 2 implies buffer_span(args, f, #[trigger] f.buffers[b])
        == Some((0int, 1int)) by {
        lemma_two_buffer(args, b);
    }
    assert forall|b: BufferId| b.0 < 2 implies #[trigger] buffer_bytes(args, f, b) == byte_range(
        byte_of(b.0 as int),
        1,
    ) by {
        lemma_two_buffer(args, b);
    }
}

/// The invocation's arguments fit the frame.
proof fn lemma_two_args_fit(c: int)
    ensures
        args_ok(two_gpus(c), 0, two_args()),
{
    lemma_two_spans();
}

/// The two buffers the event writes share no byte.
proof fn lemma_two_writes_apart(c: int)
    ensures
        writes_apart(two_gpus(c), 0, two_args()),
{
    let (d, args) = (two_gpus(c), two_args());
    assert(contract_of(d, 0, 0) == two_contract(c));
    lemma_two_spans();
    reveal(writes_apart);
    reveal(unit_touches);
    let k = two_contract(c);
    assert forall|b: BufferId| #[trigger] unit_touches(k, b) implies b.0 < 2 by {
        lemma_two_touch(c, b);
        assert(k.events[0] == two_event(c));
    }
    assert forall|b: BufferId| #[trigger] events_write(k, b) implies b.0 < 2 by {
        let (j, w) = choose|j: int, w: int|
            0 <= j < k.events.len() && 0 <= w < k.events[j].writes.len() && cells_in(
                #[trigger] k.events[j].writes[w].write_units,
                b,
            );
        assert(k.events[j].writes[w] == byte_view(w));
    }
}

/// The two bytes have two addresses.
proof fn lemma_two_addresses(c: int)
    ensures
        addresses_apart(two_gpus(c), two_run()),
{
    let (d, r, args) = (two_gpus(c), two_run(), two_args());
    lemma_two_spans();
    reveal(addresses_apart);
    assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            r.invocations[k2].args,
            d.plans[r.invocations[k2].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device implies x.offset != y.offset by {
        assert(args.base.contains_key(b) && args.base.contains_key(b2));
    }
}

/// Both addresses are multiples of 256.
proof fn lemma_two_aligned(devices: Seq<DeviceInfo>)
    ensures
        bases_aligned(two_args(), two_frame(), devices),
{
    reveal(bases_aligned);
}

/// The byte of GPU `g` is that GPU's one allocation.
proof fn lemma_two_in_given(g: int)
    requires
        g == 0 || g == 1,
    ensures
        in_one_allocation(two_run(), byte_of(g).device, byte_of(g).offset, byte_of(g).offset + 1),
{
    reveal(in_one_allocation);
    assert(two_run().given[g].0 == byte_of(g).device);
}

/// Each buffer lies in memory the backend gave.
proof fn lemma_two_given(c: int)
    ensures
        buffers_aligned_in_allocations(two_gpus(c), two_run()),
{
    let (d, r, args) = (two_gpus(c), two_run(), two_args());
    lemma_two_spans();
    lemma_two_aligned(d.devices);
    reveal(buffers_aligned_in_allocations);
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(
            d,
            r,
            k,
            b,
        ) implies in_one_allocation(
        r,
        args.base[b].device,
        args.base[b].offset,
        args.base[b].offset + 1,
    ) by {
        assert(b.0 < 2);
        lemma_two_in_given(b.0 as int);
    }
}

/// The invocation's arguments fit, the two bytes have two addresses, and each lies in memory the
/// backend gave.
proof fn lemma_two_args(c: int)
    ensures
        invocations_args_ok(two_gpus(c), two_run()),
{
    let (d, r) = (two_gpus(c), two_run());
    assert(contract_of(d, 0, 0) == two_contract(c));
    lemma_two_args_fit(c);
    lemma_two_writes_apart(c);
    assert(invocation_args_ok(d, r.invocations[0]));
    lemma_two_addresses(c);
    lemma_two_given(c);
}

/// With nothing in the logs, the rules over log entries ask nothing; the one op names the one
/// event.
proof fn lemma_two_rules(c: int)
    ensures
        submission_prefix_rules(two_gpus(c), two_run()),
        ops_name_events(two_run()),
{
    let (d, r) = (two_gpus(c), two_run());
    assert(contract_of(d, 0, 0) == two_contract(c));
    assert(r.trace.ops.len() == 1 && r.invocations.len() == 1 && r.invocations[0].units.len() == 1
        && r.invocations[0].units[0].events.len() == 1);
    assert forall|dev: DeviceId, n: int, e: EventRef| !#[trigger] logged(r.logs, dev, n, e) by {
        reveal(logged);
    }
    assert forall|p: Part| !#[trigger] part_logged(r.logs, p) by {
        reveal(part_logged);
    }
    assert forall|dev: DeviceId, n: int, k: Know| !#[trigger] knew(r, dev, n, k) by {}
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        !#[trigger] knew_done(r, dev, n, e, x) by {
        reveal(knew_done);
    }
    assert forall|dev: DeviceId| #[trigger] launched_on(two_event(c), dev) implies !is_host(
        d.devices,
        dev,
    ) by {
        lemma_two_parts(c, dev);
    }
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
    }
    assert forall|e: EventRef, e2: EventRef| !#[trigger] run_fences(r).contains((e, e2)) by {
        reveal(run_fences);
        reveal(submitted_waits);
        assert forall|x: DeviceId, y: DeviceId| !#[trigger] waits_for(r.logs, (e, x), (e2, y)) by {
            lemma_no_logs_no_wait(r.logs, (e, x), (e2, y));
        }
    }
    reveal(submission_prefix_rules);
    assert(submitted_launches_ok(d, r)) by {
        reveal(submitted_launches_ok);
    }
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(logs_ordered(r)) by {
        reveal(logs_ordered);
    }
    assert(waits_named(d, r)) by {
        reveal(waits_named);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
    }
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
    }
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
    }
    assert(kept_uploads_ok(d, r)) by {
        reveal(kept_uploads_ok);
        reveal(kept_upload);
    }
    assert(tokens_ok(r)) by {
        reveal(tokens_ok);
    }
    assert(slots_kept(d, r)) by {
        reveal(slots_kept);
    }
    assert(!op_on_host(d, r.trace.ops[0])) by {
        reveal(op_on_host);
        assert(two_event(c).launches[0] == part_launch(0) && two_event(c).launches[1]
            == part_launch(1));
    }
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
    }
    assert(host_waits_ran(d, r)) by {
        reveal(host_waits_ran);
    }
    assert(host_parts_logged(d, r)) by {
        reveal(host_parts_logged);
    }
    assert(waits_cover_hb(d, r)) by {
        reveal(waits_cover_hb);
        assert(plan_edges_logged(d, r)) by {
            reveal(plan_edges_logged);
        }
        assert(ordered_parts_have_waits(d, r)) by {
            reveal(ordered_parts_have_waits);
        }
    }
    assert(waits_backed_by_tokens(d, r)) by {
        reveal(waits_backed_by_tokens);
    }
    assert(early_parts_apart(d, r)) by {
        reveal(early_parts_apart);
    }
}

/// No log, no wait.
proof fn lemma_no_logs_no_wait(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        logs == IMap::<DeviceId, SubmitLog>::empty(),
    ensures
        !waits_for(logs, a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
}

/// The collective is one that the device assumption speaks of, with a part on each GPU and on
/// nothing else.
proof fn lemma_two_joint(c: int)
    ensures
        ({
            let (d, r) = (two_gpus(c), two_run());
            &&& ev_of(d, r, 0) == two_event(c) && is_joint(d, r, 0)
            &&& forall|x: DeviceId| #[trigger]
                parts(d, r, op_ref(r.trace.ops[0])).contains(x) <==> x.0 < 2
        }),
{
    let (d, r) = (two_gpus(c), two_run());
    let (e, k) = (two_event(c), two_contract(c));
    assert(contract_of(d, 0, 0) == k && ev_of(d, r, 0) == e && e.launches.len() == 2);
    assert(event_of(d, r, op_ref(r.trace.ops[0])) == e);
    assert forall|x: DeviceId| #[trigger]
        parts(d, r, op_ref(r.trace.ops[0])).contains(x) <==> x.0 < 2 by {
        lemma_two_parts(c, x);
    }
    assert(!op_engine_built(d, r.trace.ops[0])) by {
        assert forall|j: int, l: int|
            0 <= j < k.events.len() && 0 <= l < k.events[j].launches.len() implies !is_host(
            d.devices,
            (#[trigger] k.events[j].launches[l]).device,
        ) by {
            assert(k.events[j].launches[l] == part_launch(l));
        }
    }
}

/// Its entry facts hold on its past: eight items are live.
proof fn lemma_two_pre(c: int)
    requires
        c >= 8,
    ensures
        past_run(two_gpus(c), two_run()).trace.ops[0].event.m0 == both_hold(0),
        entry_facts_hold_below(two_gpus(c), past_run(two_gpus(c), two_run()), 1),
{
    let (d, r) = (two_gpus(c), two_run());
    let (p, e, args) = (past_run(d, r), two_event(c), two_args());
    assert(contract_of(d, 0, 0) == two_contract(c));
    reveal_with_fuel(past_mem_of_ops_below, 1);
    assert(p.trace.ops[0] == past_op(d, r, 0));
    lemma_param_fact_value(both_hold(0), args, 0, 1);
    lemma_param_fact_value(both_hold(0), args, c, -1);
    assert(e.int_pre[0] == param_fact(0, 1) && e.int_pre[1] == param_fact(c, -1) && e.int_pre.len()
        == 2);
    assert(op_entry_facts_hold(d, p, 0));
    reveal(entry_facts_hold_below);
}

/// **Each part stayed in the contract**: its loads and stores are its own GPU's byte, and it left
/// its start memory with that one store. (With the part's end memory taken from the whole op this
/// is false: GPU 1's byte changed outside the stores of GPU 0's part.)
proof fn lemma_two_part_ok(c: int, dev: DeviceId)
    requires
        c >= 8,
    ensures
        op_event_ok(
            two_gpus(c),
            part_run(two_gpus(c), past_run(two_gpus(c), two_run()), 0, dev),
            0,
        ),
{
    let (d, r) = (two_gpus(c), two_run());
    let (p, e, args) = (past_run(d, r), two_event(c), two_args());
    lemma_two_pre(c);
    assert(contract_of(d, 0, 0) == two_contract(c) && ev_of(d, p, 0) == e && e.launches.len() == 2);
    lemma_two_views(both_hold(0), args, c);
    assert(two_bytes(args) =~= both_bytes());
    let se = part_run(d, p, 0, dev).trace.ops[0].event;
    assert(same_outside(se.m0, se.m1, se.stores));
    assert(event_ok(e, args, se));
}

/// The duties of the assumption hold.
proof fn lemma_two_duties()
    ensures
        engine_duties(two_gpus(16), two_run()),
{
    let (d, r) = (two_gpus(16), two_run());
    lemma_two_sealed(16);
    lemma_two_args(16);
    lemma_two_rules(16);
    lemma_param_facts(d, r);
    lemma_one_stream(d, r, 0);
}

/// **The assumption can hold of a two-GPU collective, with every duty met**: the op changed a byte
/// on GPU 0 and a byte on GPU 1, both parts had ended, every fact holds, and the assumption's
/// conclusion is true of both parts.
pub proof fn lemma_device_safe_satisfiable_2gpu()
    ensures
        ({
            let (d, r) = (two_gpus(16), two_run());
            &&& engine_duties(d, r) && entry_facts_hold_below(d, past_run(d, r), 1)
            &&& is_joint(d, r, 0) && part_before(d, r, 0, DeviceId(0), 1) && part_before(
                d,
                r,
                0,
                DeviceId(1),
                1,
            )
            &&& r.trace.ops[0].event.m0.bytes[byte_of(0)] != r.trace.ops[0].event.m1.bytes[byte_of(
                0,
            )]
            &&& r.trace.ops[0].event.m0.bytes[byte_of(1)] != r.trace.ops[0].event.m1.bytes[byte_of(
                1,
            )]
            &&& device_safe(d, r)
        }),
{
    reveal(device_safe);
    reveal(collective_on_participants);
    let (d, r) = (two_gpus(16), two_run());
    lemma_two_duties();
    lemma_two_joint(16);
    lemma_two_pre(16);
    assert forall|i: int, dev: DeviceId, n: int| #[trigger]
        part_before(d, r, i, dev, n) implies op_event_ok(
        d,
        #[trigger] part_run(d, past_run(d, r), i, dev),
        i,
    ) by {
        assert(i == 0);
        lemma_two_part_ok(16, dev);
    }
}

/// **A false fact over parameters is refused**: with `-1 - Param(0) >= 0` as an entry fact the
/// collective is not `joints_plain`.
pub proof fn lemma_false_param_fact_refused()
    ensures
        !joints_plain(two_gpus(-1)),
{
    reveal(joints_plain);
    reveal(joint_plain);
    let d = two_gpus(-1);
    let (e, args) = (two_event(-1), two_args());
    lemma_two_args_fit(-1);
    assert(contract_of(d, 0, 0) == two_contract(-1) && two_contract(-1).events[0] == e);
    assert(plan_event(d, 0, 0, 0));
    assert(e.int_pre[1] == param_fact(-1, -1));
    lemma_param_only_not_name_fact(two_frame(), e, -1, -1);
    lemma_param_fact_value(both_hold(0), args, -1, -1);
    assert(!args_fact(d, 0, e.int_pre[1])) by {
        reveal(args_fact);
    }
}

} // verus!
