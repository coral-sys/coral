//! The deployment: one card, one host, four buffers of one byte, and six plans of one call each.
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{constant_linear, plain};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The card. Device 0 is its host.
pub open spec fn card() -> DeviceId {
    DeviceId(1)
}

/// The byte of buffer `b`: 0 is page A, 1 the slot on the host, 2 page B, 3 the steps' output.
pub open spec fn place(b: int) -> Addr {
    if b == 1 {
        Addr { device: DeviceId(0), offset: 4096 }
    } else {
        Addr { device: card(), offset: 256 * (b + 1) }
    }
}

/// The buffer that plan `q`'s call reads.
pub open spec fn from_of(q: int) -> int {
    let beside = 0int;
    if q == 0 {
        3
    } else if q == 1 {
        0
    } else if q == 2 {
        beside
    } else if q == 3 {
        1
    } else {
        2
    }
}

/// The buffer that it writes.
pub open spec fn to_of(q: int) -> int {
    if q == 0 {
        0
    } else if q == 1 || q == 5 {
        1
    } else if q == 3 {
        2
    } else {
        3
    }
}

/// Plans 1, 3 and 5 are the driver's copies; the others are kernels.
pub open spec fn is_copy(q: int) -> bool {
    q == 1 || q == 3 || q == 5
}

pub open spec fn ptr_to(b: int) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(b as nat), offset: plain(constant_linear(0)) }
}

/// The view of buffer `b`'s one byte.
pub open spec fn byte_view(b: int) -> View {
    let c = Cell {
        buffer: BufferId(b as nat),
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

/// The one call of plan `q`: a source, a target and a length. A copy names the host as its peer.
pub open spec fn launch_of(q: int) -> Launch {
    let slots = seq![
        ptr_to(from_of(q)),
        ptr_to(to_of(q)),
        ArgSlot::Scalar { value: plain(constant_linear(1)), width: 8 },
    ];
    let peer = if is_copy(q) {
        Some(DeviceId(0))
    } else {
        None
    };
    Launch {
        kernel: KernelId(q as nat),
        rank: RankId(0),
        device: card(),
        digest: Seq::empty(),
        grid: Seq::empty(),
        block: Seq::empty(),
        peer,
        slots,
        comm: None,
    }
}

pub open spec fn event_at(q: int) -> AtomicEvent {
    AtomicEvent {
        launches: seq![launch_of(q)],
        preds: Seq::empty(),
        reads: seq![byte_view(from_of(q))],
        writes: seq![byte_view(to_of(q))],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// **The contract of plan `q`**: its one call, `event_at(q)`. It has no items, so nothing is said
/// of a value of the graph.
pub open spec fn contract_at(q: int) -> KernelContract {
    KernelContract {
        events: seq![event_at(q)],
        items: plain(constant_linear(0)),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// Buffer `b` is the one byte of allocation `b`.
pub open spec fn frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 4,
            |a: AllocId|
                AllocFrame { device: place(a.0 as int).device, tiles: seq![constant_linear(1)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

pub open spec fn plan_at(q: int) -> ExecutionPlan {
    let at = plain(constant_linear(0));
    let binding = Binding {
        body_nodes: Seq::empty(),
        item_group: at,
        item_index: at,
        inputs: Seq::empty(),
        outputs: Seq::empty(),
    };
    let unit = Unit { contract: ContractId(q as nat), binding, stream: 0 };
    ExecutionPlan {
        units: seq![unit],
        streams: 1,
        sync: ISet::empty(),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame: frame(),
    }
}

/// **A host and its card**, and the six plans.
pub open spec fn offload() -> Deployment {
    let host = DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 };
    let gpu = DeviceInfo {
        node: 0,
        kind: DeviceKind::Device { backend: Seq::empty() },
        ordinal: 0,
    };
    let contracts = IMap::new(|c: ContractId| c.0 < 6, |c: ContractId| contract_at(c.0 as int));
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts,
        plans: Seq::new(6, |q: int| plan_at(q)),
        devices: seq![host, gpu],
    }
}

/// The contracts that are declared: each plan's own, and no other pair.
pub open spec fn declared() -> ISet<(nat, ContractId)> {
    ISet::new(|p: (nat, ContractId)| p.0 < 6 && p.1 == ContractId(p.0))
}

/// Where the four buffers are, in every record.
pub open spec fn args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(|b: BufferId| b.0 < 4, |b: BufferId| place(b.0 as int)),
    }
}

/// The one byte of buffer `b`.
pub open spec fn byte(b: int) -> ISet<Addr> {
    byte_range(place(b), 1)
}

/// The four places are four places.
pub proof fn lemma_places()
    ensures
        forall|b: int, x: Addr| 0 <= b < 4 ==> (#[trigger] byte(b).contains(x) <==> x == place(b)),
        forall|b: int, c: int|
            0 <= b < 4 && 0 <= c < 4 && b != c ==> #[trigger] place(b) != #[trigger] place(c)
                && place(b).offset != place(c).offset,
        forall|b: int|
            0 <= b < 4 ==> is_host(offload().devices, #[trigger] place(b).device) == (b == 1),
        !is_host(offload().devices, card()) && is_host(offload().devices, DeviceId(0)),
        offload().devices.len() == 2,
{
    let ds = offload().devices;
    assert(ds.len() == 2 && ds[0].kind is Host && !(ds[1].kind is Host));
}

pub proof fn lemma_const_linear(m: Mem, a: Args, pt: Point, k: int)
    ensures
        eval_linear(a, pt, constant_linear(k)) == Some(k),
        eval_affine(m, a, pt, plain(constant_linear(k))) == Some(k),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The view of buffer `b` is that buffer's first byte, and reads no word.
pub proof fn lemma_byte_view(m: Mem, a: Args, b: int)
    requires
        0 <= b < 4 && a.base.contains_key(BufferId(b as nat)),
    ensures
        view_footprint(m, a, byte_view(b)) == byte_range(a.base[BufferId(b as nat)], 1),
        view_write_bytes(m, a, byte_view(b)) == byte_range(a.base[BufferId(b as nat)], 1),
        view_defined(m, a, byte_view(b)),
        view_index_words(a, byte_view(b)) == ISet::<Addr>::empty(),
{
    let v = byte_view(b);
    let pt: Point = Seq::empty();
    let base = a.base[BufferId(b as nat)];
    assert forall|p: Point| #[trigger] in_box(a, p, v.rank, v.bounds) implies p == pt by {
        assert(p =~= pt);
    }
    assert(in_box(a, pt, v.rank, v.bounds));
    lemma_const_linear(m, a, pt, 0);
    assert(cell_addr(m, a, pt, v.cells[0]) == Some(addr_plus(base, 0)));
    assert(addr_plus(base, 0) == base);
    assert(point_ok(m, a, v, pt));
    assert forall|x: Addr|
        cells_bytes(m, a, pt, v.cells).contains(x) <==> byte_range(base, 1).contains(x) by {
        if byte_range(base, 1).contains(x) {
            assert(cell_bytes(m, a, pt, v.cells[0]).contains(x));
        }
    }
    assert forall|x: Addr| !#[trigger] cells_reads(a, pt, v.cells).contains(x) by {}
    assert forall|x: Addr| !#[trigger] guards_reads(a, pt, v.guards).contains(x) by {}
    assert(view_footprint(m, a, v) =~= byte_range(base, 1));
    assert(view_write_bytes(m, a, v) =~= byte_range(base, 1));
    assert(view_index_words(a, v) =~= ISet::<Addr>::empty());
}

/// What plan `q`'s call reads and writes: one buffer each, and no word.
pub proof fn lemma_event_views(m: Mem, a: Args, q: int)
    requires
        0 <= q < 6 && a.base.contains_key(BufferId(from_of(q) as nat)) && a.base.contains_key(
            BufferId(to_of(q) as nat),
        ),
    ensures
        views_footprint(m, a, event_at(q).reads) == byte_range(
            a.base[BufferId(from_of(q) as nat)],
            1,
        ),
        views_write_bytes(m, a, event_at(q).writes) == byte_range(
            a.base[BufferId(to_of(q) as nat)],
            1,
        ),
        views_index_words(a, event_at(q).reads) == ISet::<Addr>::empty(),
        views_index_words(a, event_at(q).writes) == ISet::<Addr>::empty(),
{
    let e = event_at(q);
    let (s, t) = (
        byte_range(a.base[BufferId(from_of(q) as nat)], 1),
        byte_range(a.base[BufferId(to_of(q) as nat)], 1),
    );
    lemma_byte_view(m, a, from_of(q));
    lemma_byte_view(m, a, to_of(q));
    assert(e.reads.len() == 1 && e.reads[0] == byte_view(from_of(q)) && e.writes.len() == 1
        && e.writes[0] == byte_view(to_of(q)));
    assert forall|x: Addr| s.contains(x) implies views_footprint(m, a, e.reads).contains(x) by {
        assert(view_footprint(m, a, e.reads[0]).contains(x));
    }
    assert forall|x: Addr| t.contains(x) implies views_write_bytes(m, a, e.writes).contains(x) by {
        assert(view_write_bytes(m, a, e.writes[0]).contains(x));
    }
    assert(views_footprint(m, a, e.reads) =~= s);
    assert(views_write_bytes(m, a, e.writes) =~= t);
    assert(views_index_words(a, e.reads) =~= ISet::<Addr>::empty());
    assert(views_index_words(a, e.writes) =~= ISet::<Addr>::empty());
}

/// Plan `q`: one unit, one event with one launch on the card, no edge.
pub proof fn lemma_plan(q: int)
    requires
        0 <= q < 6,
    ensures
        ({
            let (d, k, e) = (offload(), contract_at(q), event_at(q));
            &&& d.plans.len() == 6 && d.plans[q] == plan_at(q) && d.plans[q].units.len() == 1
                && d.plans[q].units[0].contract == ContractId(q as nat)
            &&& d.plans[q].frame == frame() && d.plans[q].sync == ISet::<(nat, nat)>::empty()
                && d.plans[q].exit.len() == 0 && d.plans[q].entry.len() == 0
            &&& d.contracts.contains_key(ContractId(q as nat)) && d.contracts[ContractId(q as nat)]
                == k && contract_of(d, q as nat, 0) == k
            &&& k.events.len() == 1 && k.events[0] == e && k.inputs.len() == 0 && k.body.len() == 0
                && k.outputs.len() == 0
            &&& e.preds.len() == 0 && e.int_pre.len() == 0 && e.int_post.len() == 0
                && e.launches.len() == 1 && e.launches[0] == launch_of(q)
        }),
{
    assert(offload().plans[q] == plan_at(q));
    assert(contract_of(offload(), q as nat, 0) == contract_at(q));
}

pub proof fn lemma_plan_event(q: nat, u: int, j: int)
    requires
        q < 6 && plan_event(offload(), q, u, j),
    ensures
        u == 0 && j == 0 && contract_of(offload(), q, u) == contract_at(q as int),
        contract_of(offload(), q, u).events[j] == event_at(q as int),
{
    lemma_plan(q as int);
}

/// The event names its two buffers and writes the second.
pub proof fn lemma_names(q: int, b: BufferId)
    requires
        0 <= q < 6,
    ensures
        event_touches(event_at(q), b) <==> b.0 == from_of(q) || b.0 == to_of(q),
        event_writes_buffer(event_at(q), b) <==> b.0 == to_of(q),
        !event_states(event_at(q), b),
{
    let (e, s, t) = (event_at(q), from_of(q), to_of(q));
    reveal(event_writes_buffer);
    let (v, w) = (byte_view(s), byte_view(t));
    assert(e.reads[0] == v && e.writes[0] == w);
    assert(v.cells[0].buffer == BufferId(s as nat) && w.cells[0].buffer == BufferId(t as nat)
        && w.write_units[0].buffer == BufferId(t as nat));
    if b.0 == s {
        assert(cells_touch(v.cells, b));
        assert(view_touches(e.reads[0], b));
    }
    if b.0 == t {
        assert(cells_touch(w.cells, b));
        assert(view_touches(e.writes[0], b));
        assert(cells_in(e.writes[0].write_units, b));
    }
    assert forall|k: int|
        0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) implies b.0 == s by {
        assert(e.reads[k] == v);
    }
    assert forall|k: int|
        0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b) implies b.0 == t by {
        assert(e.writes[k] == w);
    }
    assert forall|k: int|
        0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b) implies b.0
        == t by {
        assert(e.writes[k] == w);
    }
}

/// Buffer `b` is one byte, whatever the arguments.
pub proof fn lemma_span(a: Args, b: BufferId)
    requires
        b.0 < 4,
    ensures
        buffer_span(a, frame(), frame().buffers[b]) == Some((0int, 1int)),
        a.base.contains_key(b) ==> buffer_bytes(a, frame(), b) == byte_range(a.base[b], 1),
        buffer_device(frame(), b) == place(b.0 as int).device,
{
    let f = frame();
    let tiles = f.allocs[f.buffers[b].alloc].tiles;
    assert(tiles =~= seq![constant_linear(1)]);
    lemma_const_linear(arbitrary(), a, Seq::empty(), 1);
    reveal_with_fuel(tile_offset, 2);
    assert(tile_offset(a, tiles, 1) == Some(1int));
}

/// The records' arguments fit each plan.
pub proof fn lemma_args_fit(q: nat)
    requires
        q < 6,
    ensures
        args_ok(offload(), q, args()),
{
    lemma_plan(q as int);
    assert(offload().plans[q as int].frame == frame());
    assert forall|b: BufferId| #[trigger] frame().buffers.contains_key(b) implies buffer_span(
        args(),
        frame(),
        frame().buffers[b],
    ) == Some((0int, 1int)) by {
        lemma_span(args(), b);
    }
}

} // verus!
