//! Kernel contracts: what a kernel launch, or a short chain of launches, reads, computes and
//! stores.
//!
//! What an event may touch is stated under integer facts alone, whatever the bits of the numbers
//! (`event_ok`). What is computed is stated item by item (`item_ok`), so a fault in one item
//! excuses no other (`meets`).
//!
//! A `KernelContract` mentions only decoded tensors, physical views, operators and integer bounds;
//! never graph nodes, steps or valuations. The untrusted plan binds it to the optimized graph
//! (`Binding`), and the plan verifier checks that binding (`binding_ok`). A value that a kernel
//! computes and does not store is a witness in `UnitEvent::body_values`, so the valuation after a
//! unit is a function of the one before it and of what the unit did.
//!
//! Port and output convention: a port or output view's first three dimensions are (item, member,
//! element); further dimensions are auxiliary and pinned by guards (a page `q == L[x]`). Member `j`
//! of item `i` is window member `j` of the graph input the port feeds; element `e` is the flat
//! element index of that member's tensor.
//!
//! One contract shape covers every execution pattern:
//! - untrusted proposer: events 1..N, empty body, no outputs (physical safety and integers only);
//! - copy, transfer, upload, broadcast: one event, empty body (an output's source is an input); a
//!   host-built rounded startup table is one event with `body = [table_op]` at the policy's
//!   tolerance (no zero-error axiom);
//! - single kernel: one event, one body node;
//! - multi-launch chain (split-KV, MoE): N events, one body node, private scratch in `writes`;
//! - in-place collective: one joint event (all ranks read at entry), outputs share one body node;
//! - replicated kernel (a sampler or a router run on every rank): one event a rank, no `preds`, one
//!   body node, one output a rank, one port a rank: rank 0's, and the others its mirrors
//!   (`Port::mirror`);
//! - intra-kernel publication (NVSHMEM, async TP, persistent loops): a sequence of events with
//!   `preds`;
//! - register fusion: one event, k body nodes; unstored intermediates have no output;
//! - a run of steps in one launch (a recurrent layer over a piece of a prompt): one event, one item
//!   a step, and an operand that reads what the item before it computed (`Operand::Carry`);
//! - a step of a whole model in one launch: one event, one item a step, and an attention whose
//!   operand reads the stored members at a port and after them what the launch itself computed for
//!   the request's items (`Operand::Extended`).
use crate::model::eval::*;
use crate::model::graph::*;
use crate::execution::memory::*;
use crate::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::Pick;
use vstd::prelude::*;

pub use variants::{ArgSlot, Operand};

verus! {

// ---------------------------------------------------------------- Contract data
/// A kernel, by its index in the kernel catalog.
pub struct KernelId(pub nat);

/// A rank of the deployment.
pub struct RankId(pub nat);

/// An event's index within its contract's `events`.
pub struct EventId(pub nat);

/// A contract's index within the deployment's `contracts`.
pub struct ContractId(pub nat);

/// A collective communicator. Launches on one communicator are paired across devices in call order.
pub struct CommId(
    /// The communicator's number.
    pub nat,
);

/// One launch: the kernel, the rank and device, the digest of the whole launch key (assumed: the
/// device runs what that key names), and its grid and block dimensions (affine over the event's
/// parameters). What bounds the sizes that a kernel is made for (items, positions, words) is
/// carried in its events' `int_pre` as `AllHold` bounds on parameters, so arguments beyond it are
/// refused. `device` is the device whose stream the launch is enqueued on. `peer` is the other
/// device a copy touches: an upload, a readback and a copy between two GPUs name one; a kernel
/// names none (`execution::plan_verifier::peers_copy_only`). `slots` is the plan's argument list:
/// what the launch call is to receive, in slot order. A launch that lists its arguments pins which
/// of them point into one buffer, so a kernel that works in place says so.
pub struct Launch {
    /// The kernel that runs.
    pub kernel: KernelId,
    /// The rank it runs for.
    pub rank: RankId,
    /// The device whose stream it is enqueued on.
    pub device: DeviceId,
    /// The digest of the whole launch key: the code object, the stack size, the cluster shape, the
    /// attributes, the descriptors, the library's algorithm pick and the collective environment.
    pub digest: Seq<u8>,
    /// The grid's dimensions.
    pub grid: Seq<Affine>,
    /// The block's dimensions.
    pub block: Seq<Affine>,
    /// The other device a copy touches; `None` for a kernel.
    pub peer: Option<DeviceId>,
    /// The launch's arguments, in slot order.
    pub slots: Seq<ArgSlot>,
    /// The communicator of a collective; `None` for every other launch.
    pub comm: Option<CommId>,
}

/// One observable atomic event: one launch, or one joint multi-rank collective step, or one
/// externally visible publication inside a kernel. `preds` are the events of the same contract that
/// happen before it. Views are evaluated at the event's entry memory; integer assertions are never
/// `Stores` (`ints_hold`).
pub struct AtomicEvent {
    /// The launches that make up the event: one, or one a rank for a collective step.
    pub launches: Seq<Launch>,
    /// The events of the same contract that happen before it.
    pub preds: Seq<EventId>,
    /// The views it reads.
    pub reads: Seq<View>,
    /// The views it writes.
    pub writes: Seq<View>,
    /// The integer facts it needs at its entry memory.
    pub int_pre: Seq<MemAssert>,
    /// The integer facts it gives at its exit memory.
    pub int_post: Seq<MemAssert>,
}

/// An input port: its view, and the number of members of item `i` (`members` at point `[i]`).
/// `zero`: at a point of the view where every one of these guards holds, the element is 0 and the
/// kernel reads no cell (a flag word tells it that the request has no history yet, so the cells may
/// hold anything). Empty for an ordinary port. A binding allows a zero point only on a member that
/// is a padding step (`zero_points_ok`). `pin`: with it, `members` may also read coordinate
/// `pin_dim()`, which memory fixes from the item, and the view's coordinate `pin_dim()` is that one
/// (`pins_ok`). `mirror`: the port reads another copy of an earlier port's values (a replicated
/// kernel reads one copy a rank): the binding names both with one target (`mirrors_ok`), no operand
/// needs to read it (`port_used`), and `meets` claims an item's values only when its copies decode
/// alike (`mirrors_agree`). `lemma_unit_step` proves that they do in a valid run; an item whose
/// copies differ is not a fault, so a run whose ranks disagree is not excused. A mirror and the
/// port it copies have no zero points (`mirror_ok`). A mirror names the copied port's target, so it
/// has the same pin, in the copied port's own table words, and some event of the contract has to
/// know each of them (`pin_bound`).
pub struct Port {
    /// Where the members' elements lie.
    pub view: View,
    /// Item `i`'s member count, at point `[i]`.
    pub members: Affine,
    /// The guards of a zero point; empty for an ordinary port.
    pub zero: Seq<Affine>,
    /// The earlier port whose values this one holds another copy of.
    pub mirror: Option<nat>,
    /// The coordinate that memory fixes from the item.
    pub pin: PinRef,
}

/// An ordinary port: every point reads its cells.
pub open spec fn port(view: View, members: Affine) -> Port {
    Port { view, members, zero: Seq::empty(), mirror: None, pin: no_pin() }
}

/// Point `pt` of port `p` is zero without a read.
pub open spec fn zero_at(m: Mem, args: Args, p: Port, pt: Point) -> bool {
    p.zero.len() > 0 && guards_hold(m, args, pt, p.zero)
}

/// The element of port `p` at `pt`, as the kernel takes it.
pub open spec fn port_scalar(cx: CodecEnv, m: Mem, args: Args, p: Port, pt: Point) -> Option<
    Scalar,
> {
    if zero_at(m, args, p, pt) {
        Some(Scalar::Finite(0real))
    } else {
        view_scalar(cx, m, args, p.view, pt)
    }
}

/// The items of a launch that computed the further members of an extended operand
/// (`Operand::Extended`).
pub struct OwnItems {
    /// The item of the last member, at `[i]`.
    pub last: Affine,
    /// How many items each member stands behind the one before it: 1, or the steps of a block.
    pub every: nat,
}

/// One operator of the kernel's body. `len` is the element count of its value for item `i`
/// (evaluated at `[i]`): the kernel's own shape statement, which mentions no graph node or
/// valuation.
pub struct BodyNode {
    /// The operator, as the optimized graph names it.
    pub op: OpId,
    /// Its operands, in order.
    pub args: Seq<Operand>,
    /// The element count of its value for item `i`, at `[i]`.
    pub len: Affine,
}

/// An output view stores its source's value (`Input(p)` is an exact copy). Item `i` stores the
/// output only when every `live[q]` evaluates to `>= 0` at `[i]` (device words allowed; empty means
/// every item). The live guards are the first guards of `view`, so a non-live item has no output
/// point. `pin`: as for a port, for the live guards. Every item needs its pinned value, also one
/// that is not live: an undefined live guard is refused (`counts_defined`).
pub struct Output {
    /// Where the value is stored.
    pub view: View,
    /// The value it stores.
    pub source: Operand,
    /// The guards under which item `i` stores it; empty for every item.
    pub live: Seq<Affine>,
    /// The coordinate that memory fixes from the item, for the live guards.
    pub pin: PinRef,
}

/// What a kernel launch, or a short chain of launches, reads, computes and stores (`meets`).
pub struct KernelContract {
    /// What the unit does to memory, in order.
    pub events: Seq<AtomicEvent>,
    /// The item count.
    pub items: Affine,
    /// The values it reads.
    pub inputs: Seq<Port>,
    /// The operators it computes, each reading ports, earlier nodes and nodes of the item before.
    pub body: Seq<BodyNode>,
    /// The values it stores.
    pub outputs: Seq<Output>,
}

/// What one atomic event did: memory before and after, and the bytes it loaded and stored.
pub struct EventExecution {
    /// Memory before the event.
    pub m0: Mem,
    /// Memory after it.
    pub m1: Mem,
    /// The bytes it loaded.
    pub loads: ISet<Addr>,
    /// The bytes it stored.
    pub stores: ISet<Addr>,
}

/// One execution of a contract: its arguments, its observed events, and every body value per (item,
/// body node), stored in memory or not.
pub struct UnitEvent {
    /// The arguments it ran with.
    pub args: Args,
    /// Its observed events, one for each event of the contract.
    pub events: Seq<EventExecution>,
    /// The value of body node `b` for item `i`, at `(i, b)`.
    pub body_values: IMap<(int, int), Tensor>,
}

// ---------------------------------------------------------------- Physical half (all bit patterns)
/// The bytes that any of the views `vs` touches (`view_footprint`).
pub open spec fn views_footprint(m: Mem, args: Args, vs: Seq<View>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int|
                0 <= k < vs.len() && #[trigger] view_footprint(m, args, vs[k]).contains(x),
    )
}

/// The bytes that writes through the views `vs` may store (`view_write_bytes`).
pub open spec fn views_write_bytes(m: Mem, args: Args, vs: Seq<View>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int|
                0 <= k < vs.len() && #[trigger] view_write_bytes(m, args, vs[k]).contains(x),
    )
}

/// Integer assertions hold (no `Stores`; they read no valuation and decode nothing).
pub open spec fn ints_hold(asserts: Seq<MemAssert>, m: Mem, args: Args) -> bool {
    forall|k: int|
        0 <= k < asserts.len() ==> !(asserts[k] is Stores) && holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            #[trigger] asserts[k],
            IMap::empty(),
        )
}

/// Per-event physical safety, unconditional on float bit patterns: under the integer precondition,
/// loads stay in the read extent, stores in the write extent, everything else is unchanged, and the
/// integer postcondition holds.
pub open spec fn event_ok(e: AtomicEvent, args: Args, se: EventExecution) -> bool {
    ints_hold(e.int_pre, se.m0, args) ==> {
        &&& se.loads.subset_of(views_footprint(se.m0, args, e.reads))
        &&& se.stores.subset_of(views_write_bytes(se.m0, args, e.writes))
        &&& same_outside(se.m0, se.m1, se.stores)
        &&& ints_hold(e.int_post, se.m1, args)
    }
}

/// An event that had not finished stayed inside its contract so far: given its `int_pre`, it loaded
/// only bytes its read views cover and stored only bytes its write views cover, and changed nothing
/// else. Nothing about its `int_post`.
pub open spec fn event_partial_ok(e: AtomicEvent, args: Args, se: EventExecution) -> bool {
    ints_hold(e.int_pre, se.m0, args) ==> {
        &&& se.loads.subset_of(views_footprint(se.m0, args, e.reads))
        &&& se.stores.subset_of(views_write_bytes(se.m0, args, e.writes))
        &&& same_outside(se.m0, se.m1, se.stores)
    }
}

/// Every byte the integer facts `s` consult at memory `m` (union of their guarded footprints).
pub open spec fn asserts_footprint(m: Mem, args: Args, s: Seq<MemAssert>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int| 0 <= k < s.len() && #[trigger] footprint(m, args, s[k]).contains(x),
    )
}

/// Every index word any of `vs` reads over its box (union of their `view_index_words`).
pub open spec fn views_index_words(args: Args, vs: Seq<View>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int|
                0 <= k < vs.len() && #[trigger] view_index_words(args, vs[k]).contains(x),
    )
}

/// Every view of `vs` is defined over its whole box.
pub open spec fn views_defined(m: Mem, args: Args, vs: Seq<View>) -> bool {
    forall|k: int| 0 <= k < vs.len() ==> view_defined(m, args, #[trigger] vs[k])
}

/// Memory at the unit's entry: before its first event.
pub open spec fn entry(ev: UnitEvent) -> Mem {
    ev.events[0].m0
}

/// Memory at the unit's exit: after its last event.
pub open spec fn exit(ev: UnitEvent) -> Mem {
    ev.events.last().m1
}

/// The unit's events ran back to back (after serialization).
pub open spec fn event_chain_ok(ev: UnitEvent) -> bool {
    &&& ev.events.len() >= 1
    &&& forall|j: int|
        0 <= j < ev.events.len() - 1 ==> #[trigger] ev.events[j].m1 == ev.events[j + 1].m0
}

/// Every event's integer preconditions hold at its own entry memory.
pub open spec fn all_int_pre(k: KernelContract, ev: UnitEvent) -> bool {
    forall|j: int|
        0 <= j < k.events.len() ==> ints_hold(
            #[trigger] k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        )
}

// ---------------------------------------------------------------- Decoded item tensors
/// The number of items; 0 when the count does not evaluate (`counts_defined` refuses that).
pub open spec fn item_count(m: Mem, args: Args, k: KernelContract) -> int {
    match eval_affine(m, args, Seq::empty(), k.items) {
        Some(n) => n,
        None => 0,
    }
}

/// A point of `v` with leading coordinates (i, j, e).
pub open spec fn at_ije(m: Mem, args: Args, v: View, i: int, j: int, e: int, pt: Point) -> bool {
    point_ok(m, args, v, pt) && pt.len() >= 3 && pt[0] == i && pt[1] == j && pt[2] == e
}

/// The first point of `v` that starts with `head` and continues with a coordinate below `n`, then
/// any others.
pub open spec fn first_below(m: Mem, args: Args, v: View, head: Point, n: nat) -> Option<Point>
    decreases v.rank - head.len(), 0nat, n,
{
    if n == 0 || head.len() >= v.rank {
        None
    } else {
        match first_below(m, args, v, head, (n - 1) as nat) {
            Some(pt) => Some(pt),
            None => first_point(m, args, v, head.push(n - 1)),
        }
    }
}

/// The first point of `v` that starts with `head`, in the order of its other coordinates. Each of
/// them runs below its bound, evaluated from the coordinates before it (`bounds_in_order`).
pub open spec fn first_point(m: Mem, args: Args, v: View, head: Point) -> Option<Point>
    decreases v.rank - head.len(), 1nat, 0nat,
{
    if head.len() >= v.rank {
        if point_ok(m, args, v, head) {
            Some(head)
        } else {
            None
        }
    } else {
        match eval_linear(args, head, v.bounds[head.len() as int]) {
            Some(n) => first_below(
                m,
                args,
                v,
                head,
                if n > 0 {
                    n as nat
                } else {
                    0
                },
            ),
            None => None,
        }
    }
}

/// The bound of every coordinate after the element reads earlier coordinates only, so `first_point`
/// misses no point.
pub open spec fn bounds_in_order(v: View) -> bool {
    forall|d: int| 3 <= d < v.rank ==> linear_dims_below(#[trigger] v.bounds[d], d as nat)
}

/// The point element (i, j, e) of a view is read at. Opaque: `lemma_elem_point` of
/// `coral_theorems::execution::kernel_contract::elem_point` says what it finds.
#[verifier::opaque]
pub open spec fn elem_point(m: Mem, args: Args, v: View, i: int, j: int, e: int) -> Option<Point> {
    first_point(m, args, v, seq![i, j, e])
}

/// The decoded element (i, j, e) of a port. `binding_ok` asks that the port has one point for it
/// (`ports_single`).
pub open spec fn elem_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    p: Port,
    i: int,
    j: int,
    e: int,
) -> Option<Scalar> {
    match elem_point(m, args, p.view, i, j, e) {
        Some(pt) => port_scalar(cx, m, args, p, pt),
        None => None,
    }
}

/// The value of a finite scalar; 0 for any other, so callers first check that it is finite.
pub open spec fn finite_val(o: Option<Scalar>) -> real {
    match o {
        Some(Scalar::Finite(r)) => r,
        _ => 0real,
    }
}

/// The number of members of item `i` at port `p`; 0 when the count does not evaluate
/// (`counts_defined` refuses that).
pub open spec fn member_count(m: Mem, args: Args, p: Port, i: int) -> int {
    match pin_eval(m, args, p.pin, seq![i], p.members) {
        Some(n) => n,
        None => 0,
    }
}

/// The element count of member (i, j): bound 2 evaluated at `[i, j]`.
pub open spec fn member_len(args: Args, v: View, i: int, j: int) -> int {
    if v.bounds.len() >= 3 {
        match eval_linear(args, seq![i, j], v.bounds[2]) {
            Some(n) => n,
            None => 0,
        }
    } else {
        0
    }
}

/// Member (i, j) as a tensor, if every element is present and finite.
pub open spec fn member_tensor(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int, j: int) -> Option<
    Tensor,
> {
    let n = member_len(args, p.view, i, j);
    if n >= 0 && (forall|e: int|
        0 <= e < n ==> (#[trigger] elem_at(cx, m, args, p, i, j, e)) matches Some(
            Scalar::Finite(_),
        )) {
        Some(Seq::new(n as nat, |e: int| finite_val(elem_at(cx, m, args, p, i, j, e))))
    } else {
        None
    }
}

/// Every member of item `i` at port `p`, in order; `None` when a member does not decode to a finite
/// tensor.
pub open spec fn port_tensors(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int) -> Option<
    Seq<Tensor>,
> {
    let n = member_count(m, args, p, i);
    if n >= 0 && (forall|j: int|
        0 <= j < n ==> (#[trigger] member_tensor(cx, m, args, p, i, j)) is Some) {
        Some(Seq::new(n as nat, |j: int| member_tensor(cx, m, args, p, i, j).unwrap()))
    } else {
        None
    }
}

/// Item `i`'s inputs, per port, per member; `None` if any element is missing or non-finite.
pub open spec fn item_inputs(cx: CodecEnv, m: Mem, args: Args, k: KernelContract, i: int) -> Option<
    Seq<Seq<Tensor>>,
> {
    if (forall|p: int|
        0 <= p < k.inputs.len() ==> (#[trigger] port_tensors(
            cx,
            m,
            args,
            k.inputs[p],
            i,
        )) is Some) {
        Some(Seq::new(k.inputs.len(), |p: int| port_tensors(cx, m, args, k.inputs[p], i).unwrap()))
    } else {
        None
    }
}

/// The term `cont` of a carry operand for item `i`: `>= 0` where the item goes on from the item
/// before it, negative where it starts from port `init`. It is evaluated as that port's member
/// count is, with the port's pinned coordinate if it has one. The term `count` of an extended
/// operand is evaluated in the same way: the number of its members in all.
#[verifier::opaque]
pub open spec fn carry_eval(
    m: Mem,
    args: Args,
    k: KernelContract,
    init: nat,
    cont: Affine,
    i: int,
) -> Option<int> {
    pin_eval(m, args, k.inputs[init as int].pin, seq![i], cont)
}

/// The tensors an operand of item `i` stands for: a port's members `ins[p]`, the one value of a
/// body node, for a carry operand the one value of a body node of item `i - 1` where the item goes
/// on, and a port's members where it starts, or for an extended operand a port's members and body
/// values after them (`extended_vals`).
pub open spec fn operand_vals(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    o: Operand,
) -> Seq<Tensor> {
    match o {
        Operand::Input(p) => ins[p as int],
        Operand::Body(b) => seq![ev.body_values[(i, b as int)]],
        Operand::Carry { init, body, cont } => carry_vals(k, ev, ins, i, init, body, cont),
        Operand::Extended { .. } => extended_vals(k, ev, ins, i, o),
    }
}

/// The item that computed member `j` of an extended operand with `n` members in all, for a member
/// past the port's: item `last` computed the last one, and each one before stands `every` items
/// further back.
pub open spec fn extended_item(last: int, every: nat, n: int, j: int) -> int {
    last - every * (n - 1 - j)
}

/// The items of an operand that goes on up to the reader, one after the other: a step's rows of one
/// request as text has them.
#[verifier::opaque]
pub open spec fn up_to_reader() -> OwnItems {
    let own = Linear {
        constant: 0,
        terms: seq![(1int, Var::Dim(DimId(0)))],
        stride_terms: Seq::empty(),
    };
    OwnItems { last: Affine { linear: own, words: Seq::empty() }, every: 1 }
}

/// The tensors of an extended operand `o`: the members of port `init`, then the values of body node
/// `body` at the items that `extended_item` names, up to `count` tensors in all. A port that has as
/// many already is taken whole.
#[verifier::opaque]
pub open spec fn extended_vals(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    o: Operand,
) -> Seq<Tensor>
    recommends
        o is Extended,
{
    let (init, body, own) = (o->Extended_init, o->Extended_body, o->own);
    let had = ins[init as int];
    match (
        carry_eval(entry(ev), ev.args, k, init, o->count, i),
        carry_eval(entry(ev), ev.args, k, init, own.last, i),
    ) {
        (Some(n), Some(last)) => had + Seq::new(
            (if n > had.len() {
                n - had.len()
            } else {
                0
            }) as nat,
            |x: int|
                ev.body_values[(extended_item(last, own.every, n, had.len() + x), body as int)],
        ),
        _ => had,
    }
}

/// The tensors of a carry operand: the body value of the item before where item `i` goes on, else
/// the port's members.
pub open spec fn carry_vals(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    init: nat,
    body: nat,
    cont: Affine,
) -> Seq<Tensor> {
    if carry_eval(entry(ev), ev.args, k, init, cont, i) matches Some(c) && c >= 0 {
        seq![ev.body_values[(i - 1, body as int)]]
    } else {
        ins[init as int]
    }
}

/// The operands of body node `b` for item `i`, one list of tensors each.
pub open spec fn body_ins(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    b: int,
) -> Seq<Seq<Tensor>> {
    k.body[b].args.map_values(|o: Operand| operand_vals(k, ev, ins, i, o))
}

/// Every point of item `i` in the output view holds element `vals[pt[1]][pt[2]]` (stated per point,
/// so several points with the same (i, j, e) are all constrained).
pub open spec fn output_stored(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    out: Output,
    i: int,
    vals: Seq<Tensor>,
) -> bool {
    forall|pt: Point| #[trigger]
        point_ok(m, args, out.view, pt) && pt.len() >= 3 && pt[0] == i ==> {
            &&& 0 <= pt[1] < vals.len()
            &&& 0 <= pt[2] < vals[pt[1]].len()
            &&& view_scalar(cx, m, args, out.view, pt) == Some(Scalar::Finite(vals[pt[1]][pt[2]]))
        }
}

/// The element count body node `b` declares for item `i`.
pub open spec fn body_len(m: Mem, args: Args, k: KernelContract, i: int, b: int) -> Option<int> {
    eval_affine(m, args, seq![i], k.body[b].len)
}

/// Item `i` is correct: its inputs decode, every body value has its declared length and is related
/// to its operands, and every output stores its source's value at exit.
pub open spec fn item_ok(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    match item_inputs(sem.codecs, entry(ev), ev.args, k, i) {
        Some(ins) => {
            &&& forall|b: int|
                0 <= b < k.body.len() ==> #[trigger] ev.body_values.contains_key((i, b))
                    && body_len(entry(ev), ev.args, k, i, b) == Some(
                    ev.body_values[(i, b)].len() as int,
                ) && (sem.policy.rel)(
                    k.body[b].op,
                    body_ins(k, ev, ins, i, b),
                    ev.body_values[(i, b)],
                )
            &&& forall|o: int|
                0 <= o < k.outputs.len() ==> output_stored(
                    sem.codecs,
                    exit(ev),
                    ev.args,
                    #[trigger] k.outputs[o],
                    i,
                    operand_vals(k, ev, ins, i, k.outputs[o].source),
                )
        },
        None => false,
    }
}

// ---------------------------------------------------------------- Faults (computed from observed
// memory)
/// Item `i` stores a non-finite element at the unit's exit.
pub open spec fn output_nonfinite(cx: CodecEnv, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    exists|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(exit(ev), ev.args, k.outputs[o].view, pt)
            && pt.len() >= 1 && pt[0] == i && view_scalar(
            cx,
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) == Some(Scalar::NonFinite)
}

/// Item `i` faulted: a pure function of observed memory (a missing or non-finite input element, or
/// a non-finite stored output). Never chosen by a proof.
pub open spec fn item_faulted(cx: CodecEnv, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    let excused = output_nonfinite(cx, k, ev, i);
    ||| item_inputs(cx, entry(ev), ev.args, k, i) is None
    ||| excused
}

/// **Numbers stay numbers in `ev`**, a unit of contract `k`: if it computes anything, each item
/// whose inputs were numbers stored numbers. `meets` does not say it: it excuses an item that
/// stored a NaN or an infinity. So an item of such a unit faults on a missing or non-finite input
/// alone.
#[verifier::opaque]
pub open spec fn numbers_stay(sem: Sem, k: KernelContract, ev: UnitEvent) -> bool {
    k.body.len() > 0 ==> forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) && item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            k,
            i,
        ) is Some ==> !#[trigger] output_nonfinite(sem.codecs, k, ev, i)
}

/// The port output `o` copies, or -1 for an output that copies none.
pub open spec fn copy_source(k: KernelContract, o: int) -> int {
    match k.outputs[o].source {
        Operand::Input(p) => p as int,
        Operand::Body(_) | Operand::Carry { .. } | Operand::Extended { .. } => -1,
    }
}

/// A copy never changes finite bytes: every input member of item `i` that decodes to a finite
/// tensor is stored exactly by every output that copies its port, whether or not the item faulted
/// elsewhere. (A copy re-stores an existing value, so its fault could not be recorded on any value;
/// the claim is per member so a faulted neighbor member excuses nothing.)
pub open spec fn copies_exact(cx: CodecEnv, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    forall|o: int, pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) && pt.len() >= 3 && pt[0] == i && 0 <= pt[1] < member_count(
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
        ) && member_tensor(cx, entry(ev), ev.args, k.inputs[copy_source(k, o)], i, pt[1]) is Some
            ==> {
            let t = member_tensor(
                cx,
                entry(ev),
                ev.args,
                k.inputs[copy_source(k, o)],
                i,
                pt[1],
            ).unwrap();
            &&& 0 <= pt[2] < t.len()
            &&& view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(
                Scalar::Finite(t[pt[2]]),
            )
        }
}

/// **Every number that the unit copies arrives as it was**: `copies_exact` of each of its items. It
/// says something of a unit that computes nothing, an upload or a host's copy, of which
/// `numbers_stay` says nothing.
#[verifier::opaque]
pub open spec fn copied_values_exact(cx: CodecEnv, k: KernelContract, ev: UnitEvent) -> bool {
    forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) ==> #[trigger] copies_exact(cx, k, ev, i)
}

/// Every mirror port of item `i` decodes to the same tensors, member by member, as the port it
/// copies. Not a fault source: a proof must show it (`lemma_unit_step` does, from `inputs_hold`),
/// so ranks that disagree are never excused.
pub open spec fn mirrors_agree(cx: CodecEnv, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] mirror_agrees(cx, k, ev, i, p)
}

/// Port `p`, if it is a mirror, decodes to the same tensors as the port it copies, for item `i`.
pub open spec fn mirror_agrees(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    p: int,
) -> bool {
    match k.inputs[p].mirror {
        Some(q) => port_tensors(cx, entry(ev), ev.args, k.inputs[p], i) == port_tensors(
            cx,
            entry(ev),
            ev.args,
            k.inputs[q as int],
            i,
        ),
        None => true,
    }
}

/// The whole kernel contract: every event is physically safe; under the integer preconditions,
/// every item that did not fault, and whose copies of one input agree, is correct, and copies are
/// exact. Per item, so a neighbor's NaN never excuses item `i`. No range of values is read: finite
/// inputs with a finite, wrong output break the contract (`lemma_finite_garbage_refused`), however
/// large the inputs are. It does not say that a result is finite.
///
/// A body value that is not stored can overflow without showing in an output. The contract then
/// fails for that item.
///
/// No premise says it of a declared kernel: `device_ok` asks for `meets_frame` alone, and that an
/// item is correct is expected (`docs/guarantee/05i-wrong-numbers.md`).
pub open spec fn meets(k: KernelContract, sem: Sem, ev: UnitEvent) -> bool {
    &&& ev.events.len() == k.events.len()
    &&& forall|j: int|
        0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j])
    &&& all_int_pre(k, ev) ==> forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) ==> {
            &&& !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i)
                ==> #[trigger] item_ok(sem, k, ev, i)
            &&& copies_exact(sem.codecs, k, ev, i)
        }
}

/// **What a unit leaves when one of its items may be wrong**: every event is physically safe and
/// copies are exact. It reads no operator, so it is the half of `meets` that a wrong result cannot
/// break. A copy has no value of its own to mark, so a copy that changes a finite byte stays a
/// condition of the whole run.
#[verifier::opaque]
pub open spec fn meets_frame(k: KernelContract, cx: CodecEnv, ev: UnitEvent) -> bool {
    let in_bytes = forall|j: int|
        0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j]);
    let copied = all_int_pre(k, ev) ==> forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) ==> #[trigger] copies_exact(cx, k, ev, i);
    &&& ev.events.len() == k.events.len()
    &&& in_bytes
    &&& copied
}

/// **Item `i` missed**: nothing non-finite shows in it, the copies of one input agree, and it is
/// still not correct. No host can see a miss, and no check looks for one. The claim about a value
/// says nothing when an item it was computed from missed.
pub open spec fn item_missed(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i) && !item_ok(
        sem,
        k,
        ev,
        i,
    )
}

/// Item `i` gives no value to rely on: it faulted, or it missed.
#[verifier::opaque]
pub open spec fn item_tainted(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    let missed = item_missed(sem, k, ev, i);
    item_faulted(sem.codecs, k, ev, i) || missed
}

// ---------------------------------------------------------------- Binding to the optimized graph
// (checked, untrusted plan data)
/// How a contract instance binds to the optimized graph: body node `b` is optimized-graph node
/// `body_nodes[b]`; item `i` is the step named by key `(item_group, item_index)` at point `[i]`
/// (one step per item: the unit of fault containment); port `p` member `j` and output points are
/// named by `inputs[p]` and `outputs[o]`.
pub struct Binding {
    /// The optimized-graph node of each body node.
    pub body_nodes: Seq<GraphNodeId>,
    /// The group of item `i`'s key, at `[i]`.
    pub item_group: Affine,
    /// The index of item `i`'s key, at `[i]`.
    pub item_index: Affine,
    /// The optimized-graph value each port's elements are.
    pub inputs: Seq<TargetName>,
    /// The optimized-graph value each output's elements are.
    pub outputs: Seq<TargetName>,
}

/// One unit of a plan: a contract, bound to the optimized graph, on a stream.
pub struct Unit {
    /// The contract it runs.
    pub contract: ContractId,
    /// How the contract's instance binds to the optimized graph.
    pub binding: Binding,
    /// The stream the unit is submitted on (`< plan.streams <= stream_cap()`).
    pub stream: nat,
}

/// The affine term `pt[2]` (the element coordinate).
pub open spec fn elem_affine() -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(2)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The step that item `i`'s key names; `None` when the key does not evaluate or names no step.
pub open spec fn item_step(m: Mem, args: Args, names: Names, b: Binding, i: int) -> Option<StepId> {
    match (
        eval_affine(m, args, seq![i], b.item_group),
        eval_affine(m, args, seq![i], b.item_index),
    ) {
        (Some(g), Some(x)) => if names.contains_key(ItemKey { group: g, index: x }) {
            Some(names[ItemKey { group: g, index: x }])
        } else {
            None
        },
        _ => None,
    }
}

/// The optimized-graph value that body node `bi` computes for item `i`: its bound node, at the
/// item's step.
pub open spec fn body_value_id(
    m: Mem,
    args: Args,
    names: Names,
    b: Binding,
    i: int,
    bi: int,
) -> Option<ValueId> {
    match item_step(m, args, names, b, i) {
        Some(s) => Some(ValueId { step: s, node: b.body_nodes[bi] }),
        None => None,
    }
}

/// The value member (i, j) of a port names.
pub open spec fn member_id(
    m: Mem,
    args: Args,
    names: Names,
    t: TargetName,
    i: int,
    j: int,
) -> Option<ValueId> {
    match (
        pin_eval(m, args, t.pin, seq![i, j], t.group),
        pin_eval(m, args, t.pin, seq![i, j], t.index),
    ) {
        (Some(g), Some(x)) => if names.contains_key(ItemKey { group: g, index: x }) {
            Some(ValueId { step: names[ItemKey { group: g, index: x }], node: t.node })
        } else {
            None
        },
        _ => None,
    }
}

/// A carry operand follows the optimized graph's edge `gi`: the graph input reads one step back,
/// its source is the node that body node `body` computes, and port `init` holds values of that same
/// node. `body` may be any body node, also `bi` itself or a later one, since it is read at the item
/// before. `cont` reads the item's coordinate only, and the pinned one if port `init` has a pin.
#[verifier::opaque]
pub open spec fn carry_follows(
    gi: Input,
    k: KernelContract,
    b: Binding,
    init: nat,
    body: nat,
    cont: Affine,
) -> bool {
    &&& init < k.inputs.len()
    &&& body < k.body.len()
    &&& (match k.inputs[init as int].pin.get() {
        None => affine_dims_below(cont, 1),
        Some(_) => affine_pinned(cont, 1),
    })
    &&& gi.source == b.body_nodes[body as int]
    &&& gi.source == b.inputs[init as int].node
    &&& gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each
}

/// An extended operand `o` of body node `bi` follows the optimized graph's edge `gi`: its port and
/// its body node hold values of the node that the edge reads, and the body node is computed before
/// `bi`. No value rests on itself: the values are of an earlier node, and of the reader's item or
/// one before it (`extended_members_exact`).
///
/// **How far apart its own members stand is the edge's word**: one item further each time where the
/// edge reads every step of its range, or the reader's group with it; and `k` items further each
/// time where it reads the steps that end a block of `k`. How far back the edge reads, and that no
/// step of a group is behind the reader, is asked of the members.
///
/// `count` and `last` read the item's coordinate only, and the pinned one if the port has a pin.
#[verifier::opaque]
pub open spec fn extended_follows(
    gi: Input,
    k: KernelContract,
    b: Binding,
    bi: int,
    o: Operand,
) -> bool {
    o matches Operand::Extended { init, body, count, own } && {
        &&& init < k.inputs.len()
        &&& body < bi && body < k.body.len()
        &&& (match k.inputs[init as int].pin.get() {
            None => affine_dims_below(count, 1) && affine_dims_below(own.last, 1),
            Some(_) => affine_pinned(count, 1) && affine_pinned(own.last, 1),
        })
        &&& gi.source == b.body_nodes[body as int]
        &&& gi.source == b.inputs[init as int].node
        &&& match gi.window.pick {
            Pick::Each => own.every == 1,
            Pick::Group => own.every == 1 && gi.window.lo == 0,
            Pick::Ends(block) => own.every == block && block >= 1,
        }
    }
}

/// Operand `a` of body node `bi` follows the optimized graph's edge: a body operand is a
/// current-step input from that body node; a port operand reads the port's node; a carry operand
/// reads one step back (`carry_follows`); an extended operand reads one node at a port and in the
/// body (`extended_follows`).
#[verifier::opaque]
pub open spec fn operand_follows(
    g: OperatorGraph,
    k: KernelContract,
    b: Binding,
    bi: int,
    a: int,
) -> bool {
    let gi = g.nodes[b.body_nodes[bi]].inputs[a];
    match k.body[bi].args[a] {
        Operand::Body(c) => c < bi && gi.source == b.body_nodes[c as int] && gi.window.lo == 0
            && gi.window.hi == Some(1nat) && gi.window.pick is Each,
        Operand::Input(p) => p < k.inputs.len() && gi.source == b.inputs[p as int].node,
        Operand::Carry { init, body, cont } => carry_follows(gi, k, b, init, body, cont),
        Operand::Extended { .. } => extended_follows(gi, k, b, bi, k.body[bi].args[a]),
    }
}

/// One item of a unit, at one memory, and the step its key names (`item_step`).
pub struct ItemContext {
    /// The unit's arguments.
    pub args: Args,
    /// The names of the steps.
    pub names: Names,
    /// The memory its terms are evaluated at.
    pub m: Mem,
    /// The item.
    pub i: int,
    /// Its step.
    pub s: StepId,
}

/// Port `p`'s members at item `x` are exactly the window of the graph input `gi`, in order: what
/// `members_exact` asks of a port operand, for a carry operand that starts there.
#[verifier::opaque]
pub open spec fn port_members_exact(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
) -> bool {
    let ws = window_steps(w.step_graph, x.s, gi.window);
    &&& member_count(x.m, x.args, k.inputs[p as int], x.i) == ws.len()
    &&& forall|j: int|
        0 <= j < ws.len() ==> #[trigger] member_id(x.m, x.args, x.names, b.inputs[p as int], x.i, j)
            == Some(ValueId { step: ws[j], node: gi.source })
}

/// Every member of port `p` at item `x` is of an earlier step of the item's own chain along the
/// edge `gi` reads back over.
#[verifier::opaque]
pub open spec fn port_in_own_past(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
) -> bool {
    forall|j: int|
        0 <= j < member_count(x.m, x.args, k.inputs[p as int], x.i) ==> match #[trigger] member_id(
            x.m,
            x.args,
            x.names,
            b.inputs[p as int],
            x.i,
            j,
        ) {
            Some(v) => exists|d: nat|
                d >= 1 && #[trigger] ancestor(w.step_graph, x.s, gi.window.edge, d) == Some(v.step),
            None => false,
        }
}

/// A carry operand at item `x`: where the item goes on, the item before it is the one step of the
/// graph input's window; where it starts, port `init` has that window's members, as for a port
/// operand. A `cont` without a value is refused. Where the item goes on, the operator does not take
/// port `init`, but the kernel may still read it, and an element there that is not finite faults
/// the item. So its members are of the item's own past (`port_in_own_past`): another request's item
/// there would let that request's fault reach this one.
#[verifier::opaque]
pub open spec fn carry_members_exact(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    init: nat,
    cont: Affine,
) -> bool {
    match carry_eval(x.m, x.args, k, init, cont, x.i) {
        None => false,
        Some(c) => if c >= 0 {
            let ws = window_steps(w.step_graph, x.s, gi.window);
            &&& x.i >= 1 && gi.window.pick is Each
            &&& ws.len() == 1
            &&& item_step(x.m, x.args, x.names, b, x.i - 1) == Some(ws[0])
            &&& port_in_own_past(w, gi, k, b, x, init)
        } else {
            port_members_exact(w, gi, k, b, x, init)
        },
    }
}

/// An extended operand `o` at item `x`: its members are exactly the window of the graph input, in
/// order, each by the name that the target of the port gives a member of its number. The port
/// shows the first ones; each further one is the value of an item, and the item's own step is the
/// step of that name. So an item of another request is never among them, and no step counts twice.
/// **The port names members that it does not show, since the next step asks for them by this
/// name**: by their place in the request, where the launch that computed them names them by their
/// item. Without that clause nothing says that the two are one step. A `count` or a `last` without
/// a value is refused, and a `count` below what the port shows.
///
/// **What the port shows is from before the launch**: it is the step of no item. Memory held it
/// when the launch began, and the launch computes the steps of its items only then.
///
/// **The items are of the launch, and none is behind the reader.** The reader need not be one of
/// them: where the edge reads the steps that each end a block, the last one is the reader's own
/// only if the reader ends its block, and there may be none of this launch at all.
///
/// **Of an edge that reads the reader's group the reader has to be the last step.** The items could
/// not show a later one, but the port could, where it has the whole window: then no item says which
/// step is the reader's.
/// That no places of a picture pass for rows of text here rests on another clause of the claim: a
/// step's group is the request's own run of places (`serving::session::ends_with`, asked with
/// `together_end`). Whoever changes that clause changes this one.
#[verifier::opaque]
pub open spec fn extended_members_exact(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
) -> bool {
    let (init, own) = (o->Extended_init, o->own);
    let ws = window_steps(w.step_graph, x.s, gi.window);
    let had = member_count(x.m, x.args, k.inputs[init as int], x.i);
    match (
        carry_eval(x.m, x.args, k, init, o->count, x.i),
        carry_eval(x.m, x.args, k, init, own.last, x.i),
    ) {
        (Some(n), Some(last)) => {
            &&& o is Extended && 0 <= had <= n == ws.len()
            &&& gi.window.pick is Group ==> 0 < n && ws.last() == x.s
            &&& had < n ==> 0 <= extended_item(last, own.every, n, had) && last <= x.i
            &&& forall|j: int|
                0 <= j < n ==> #[trigger] member_id(
                    x.m,
                    x.args,
                    x.names,
                    b.inputs[init as int],
                    x.i,
                    j,
                ) == Some(ValueId { step: ws[j], node: gi.source })
            &&& forall|j: int|
                had <= j < n ==> item_step(
                    x.m,
                    x.args,
                    x.names,
                    b,
                    #[trigger] extended_item(last, own.every, n, j),
                ) == Some(ws[j])
            &&& forall|j: int, h: int|
                0 <= j < had && 0 <= h < item_count(x.m, x.args, k) ==> #[trigger] item_step(
                    x.m,
                    x.args,
                    x.names,
                    b,
                    h,
                ) != Some(#[trigger] ws[j])
        },
        _ => false,
    }
}

/// For item `i`, the members of the port feeding operand `a` of body node `bi` are exactly the
/// graph input's window, in order (the same set of members is not enough, since an operator reads
/// its members by place); a carry operand reads the item before it or such a port
/// (`carry_members_exact`); an extended operand reads the window's first steps at a port and the
/// others from the items (`extended_members_exact`).
pub open spec fn members_exact(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    bi: int,
    a: int,
) -> bool {
    match (k.body[bi].args[a], item_step(m, args, names, b, i)) {
        (Operand::Input(p), Some(s)) => {
            let gi = w.operator_graph.nodes[b.body_nodes[bi]].inputs[a];
            let ws = window_steps(w.step_graph, s, gi.window);
            &&& member_count(m, args, k.inputs[p as int], i) == ws.len()
            &&& forall|j: int|
                0 <= j < ws.len() ==> #[trigger] member_id(m, args, names, b.inputs[p as int], i, j)
                    == Some(ValueId { step: ws[j], node: gi.source })
        },
        (Operand::Body(_), Some(_)) => true,
        (Operand::Carry { init, cont, .. }, Some(s)) => carry_members_exact(
            w,
            w.operator_graph.nodes[b.body_nodes[bi]].inputs[a],
            k,
            b,
            ItemContext { args, names, m, i, s },
            init,
            cont,
        ),
        (Operand::Extended { .. }, Some(s)) => extended_members_exact(
            w,
            w.operator_graph.nodes[b.body_nodes[bi]].inputs[a],
            k,
            b,
            ItemContext { args, names, m, i, s },
            k.body[bi].args[a],
        ),
        (_, None) => false,
    }
}

/// Output `o` stores what its source names: a body output names that body node at the item's key; a
/// copy names the port's values. An output's source is never a carry or an extended operand: a
/// value of another item is that item's to store.
pub open spec fn output_follows(k: KernelContract, b: Binding, o: int) -> bool {
    &&& b.outputs[o].element == elem_affine()
    &&& match k.outputs[o].source {
        Operand::Body(bi) => bi < k.body.len() && b.outputs[o].node == b.body_nodes[bi as int]
            && b.outputs[o].group == b.item_group && b.outputs[o].index == b.item_index,
        Operand::Input(p) => p < k.inputs.len() && b.outputs[o].node == b.inputs[p as int].node
            && b.outputs[o].group == b.inputs[p as int].group && b.outputs[o].index
            == b.inputs[p as int].index,
        Operand::Carry { .. } | Operand::Extended { .. } => false,
    }
}

/// The values output `o` of item `i` stores, member by member (one body value, or the copied port's
/// members; none for a source that `output_follows` refuses).
pub open spec fn output_member_ids(
    m: Mem,
    args: Args,
    names: Names,
    k: KernelContract,
    b: Binding,
    o: int,
    i: int,
) -> Seq<Option<ValueId>> {
    match k.outputs[o].source {
        Operand::Body(bi) => seq![body_value_id(m, args, names, b, i, bi as int)],
        Operand::Input(p) => Seq::new(
            (if member_count(m, args, k.inputs[p as int], i) >= 0 {
                member_count(m, args, k.inputs[p as int], i)
            } else {
                0
            }) as nat,
            |j: int| member_id(m, args, names, b.inputs[p as int], i, j),
        ),
        Operand::Carry { .. } | Operand::Extended { .. } => Seq::empty(),
    }
}

/// An output that every item stores: it has no live guard and no pin.
pub open spec fn out(view: View, source: Operand) -> Output {
    Output { view, source, live: Seq::empty(), pin: no_pin() }
}

/// Live guard `a` of output `o` at item `i` (the point `[i]`, and the item's pinned coordinate if
/// the output has one).
pub open spec fn live_eval(m: Mem, args: Args, o: Output, a: Affine, i: int) -> Option<int> {
    pin_eval(m, args, o.pin, seq![i], a)
}

/// Item `i` stores output `o`: every live guard is defined and `>= 0` at `[i]`.
pub open spec fn live_at(m: Mem, args: Args, o: Output, i: int) -> bool {
    forall|q: int|
        #![trigger o.live[q]]
        0 <= q < o.live.len() ==> match live_eval(m, args, o, o.live[q], i) {
            Some(x) => x >= 0,
            None => false,
        }
}

/// Every live guard reads only the item coordinate (dimension 0), and the pinned one if the output
/// has a pin, and is one of the view's first guards, in order. So at a point `pt` with `pt[0] == i`
/// the guard has the value it has at `[i]`, and a non-live item has no `point_ok` point: the output
/// claims nothing for it.
pub open spec fn live_shaped(k: KernelContract) -> bool {
    forall|o: int, q: int|
        #![trigger k.outputs[o].live[q]]
        0 <= o < k.outputs.len() && 0 <= q < k.outputs[o].live.len() ==> {
            &&& (match k.outputs[o].pin.get() {
                None => affine_dims_below(k.outputs[o].live[q], 1),
                Some(_) => affine_pinned(k.outputs[o].live[q], 1),
            })
            &&& q < k.outputs[o].view.guards.len()
            &&& k.outputs[o].view.guards[q] == k.outputs[o].live[q]
        }
}

/// Every port and output view has the (item, member, element) shape: rank equal to its number of
/// bounds, and at least 3 (stated unconditionally, also when there are no items). A port's bounds
/// are in order (`bounds_in_order`).
pub open spec fn views_shaped(k: KernelContract) -> bool {
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).view.rank >= 3
            && k.inputs[p].view.bounds.len() == k.inputs[p].view.rank && bounds_in_order(
            k.inputs[p].view,
        )
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).view.rank >= 3
            && k.outputs[o].view.bounds.len() == k.outputs[o].view.rank
}

/// Every count the contract evaluates is defined (never coerced to 0): the item count, every port's
/// member count per item, every port member's element bound, every output's live guards, and every
/// carry operand's `cont` and extended operand's `count` at every item.
pub open spec fn counts_defined(k: KernelContract, args: Args, m: Mem) -> bool {
    &&& (match eval_affine(m, args, Seq::empty(), k.items) {
        Some(n) => n >= 0,
        None => false,
    })
    &&& forall|i: int, p: int|
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() ==> #[trigger] members_defined(
            m,
            args,
            k.inputs[p],
            i,
        )
    &&& forall|i: int, p: int, j: int|
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) ==> #[trigger] member_len_defined(args, k.inputs[p].view, i, j)
    &&& forall|i: int, o: int, q: int|
        0 <= i < item_count(m, args, k) && 0 <= o < k.outputs.len() && 0 <= q
            < k.outputs[o].live.len() ==> (#[trigger] live_eval(
            m,
            args,
            k.outputs[o],
            k.outputs[o].live[q],
            i,
        )) is Some
    &&& forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
            ==> #[trigger] operand_defined(m, args, k, k.body[bi].args[a], i)
}

/// What operand `o` evaluates at item `i` has a value: a carry operand's `cont`, an extended
/// operand's `count` and `last`.
pub open spec fn operand_defined(
    m: Mem,
    args: Args,
    k: KernelContract,
    o: Operand,
    i: int,
) -> bool {
    match o {
        Operand::Carry { init, cont, .. } => carry_eval(m, args, k, init, cont, i) is Some,
        Operand::Extended { init, count, own, .. } => carry_eval(m, args, k, init, count, i) is Some
            && carry_eval(m, args, k, init, own.last, i) is Some,
        Operand::Input(_) | Operand::Body(_) => true,
    }
}

/// The index words operand `o` evaluates at item `i`: a carry operand's `cont` or an extended
/// operand's `count` and `last`, with the pin of its port. None where the contract has no such
/// port; no binding takes that operand (`carry_follows`, `extended_follows`).
#[verifier::opaque]
pub open spec fn operand_words(args: Args, k: KernelContract, o: Operand, i: int) -> ISet<Addr> {
    match o {
        Operand::Carry { init, cont, .. } => if init < k.inputs.len() {
            pin_reads(args, k.inputs[init as int].pin, i, cont)
        } else {
            ISet::empty()
        },
        Operand::Extended { init, count, own, .. } => if init < k.inputs.len() {
            pin_reads(args, k.inputs[init as int].pin, i, count).union(
                pin_reads(args, k.inputs[init as int].pin, i, own.last),
            )
        } else {
            ISet::empty()
        },
        Operand::Input(_) | Operand::Body(_) => ISet::empty(),
    }
}

/// Item `i`'s member count at port `p` evaluates and is not negative.
pub open spec fn members_defined(m: Mem, args: Args, p: Port, i: int) -> bool {
    match pin_eval(m, args, p.pin, seq![i], p.members) {
        Some(c) => c >= 0,
        None => false,
    }
}

/// The element bound of member `(i, j)` evaluates.
pub open spec fn member_len_defined(args: Args, v: View, i: int, j: int) -> bool {
    v.bounds.len() >= 3 && eval_linear(args, seq![i, j], v.bounds[2]) is Some
}

/// Element (i, j, e) of a view has at least one point.
pub open spec fn has_point(m: Mem, args: Args, v: View, i: int, j: int, e: int) -> bool {
    exists|pt: Point| #[trigger] at_ije(m, args, v, i, j, e, pt)
}

/// Coverage at a unit's entry: shapes, defined counts, and the three coverage parts (`cover_ports`,
/// `cover_body`, `cover_outputs`). Together they tie view extents to the value lengths
/// (`OperatorGraph::lens`), so a relation is never judged on a truncated input, and no guard
/// silently drops an element a port or body output promises.
pub open spec fn coverage_ok(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    &&& views_shaped(k)
    &&& live_shaped(k)
    &&& counts_defined(k, args, m)
    &&& cover_ports(w, k, b, args, names, m)
    &&& cover_body(w, k, b, args, names, m)
    &&& cover_outputs(w, k, b, args, names, m)
}

/// Port coverage: every port member of every item has a point at every element (no guard drops
/// one), and its declared length is its value's length and positive (so element 0 is a point where
/// the member is stored or is a padding zero: `lemma_members_present`). It reads arguments only.
pub open spec fn cover_ports(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    let n = item_count(m, args, k);
    &&& forall|i: int, p: int, j: int, e: int|
        0 <= i < n && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i) && 0
            <= e < member_len(args, k.inputs[p].view, i, j) ==> #[trigger] has_point(
            m,
            args,
            k.inputs[p].view,
            i,
            j,
            e,
        )
    &&& forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < n && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i)
            ==> match member_id(m, args, names, b.inputs[p], i, j) {
            Some(id) => member_len(args, k.inputs[p].view, i, j) == (w.operator_graph.lens)(id)
                && member_len(args, k.inputs[p].view, i, j) > 0,
            None => false,
        }
}

/// Body coverage: every body node's declared length, per item, is its value's length.
pub open spec fn cover_body(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    let n = item_count(m, args, k);
    &&& forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < n && 0 <= bi < k.body.len() ==> match body_value_id(m, args, names, b, i, bi) {
            Some(id) => body_len(m, args, k, i, bi) == Some((w.operator_graph.lens)(id) as int),
            None => false,
        }
}

/// Output coverage: a body output has a point at every element it promises for every live item (a
/// copy output claims only the points it stores); bounds 0 and 1 are capacities (every output point
/// has `pt[0] < item_count` and `pt[1] <` the number of values it stores); member lengths are
/// defined and equal the values' lengths.
pub open spec fn cover_outputs(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    let n = item_count(m, args, k);
    &&& forall|o: int, i: int, j: int, e: int|
        0 <= o < k.outputs.len() && k.outputs[o].source is Body && 0 <= i < n && live_at(
            m,
            args,
            k.outputs[o],
            i,
        ) && 0 <= j < output_member_ids(m, args, names, k, b, o, i).len() && 0 <= e < member_len(
            args,
            k.outputs[o].view,
            i,
            j,
        ) ==> #[trigger] has_point(m, args, k.outputs[o].view, i, j, e)
    &&& forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(m, args, k.outputs[o].view, pt) ==> pt.len()
            >= 2 && 0 <= pt[0] < n && 0 <= pt[1] < output_member_ids(
            m,
            args,
            names,
            k,
            b,
            o,
            pt[0],
        ).len()
    &&& forall|o: int, i: int, j: int|
        0 <= o < k.outputs.len() && 0 <= i < n && 0 <= j < output_member_ids(
            m,
            args,
            names,
            k,
            b,
            o,
            i,
        ).len() ==> #[trigger] member_len_defined(args, k.outputs[o].view, i, j)
    &&& forall|o: int, i: int|
        #![trigger output_member_ids(m, args, names, k, b, o, i)]
        0 <= o < k.outputs.len() && 0 <= i < n ==> {
            &&& forall|j: int|
                #![trigger output_member_ids(m, args, names, k, b, o, i)[j]]
                0 <= j < output_member_ids(m, args, names, k, b, o, i).len()
                    ==> match output_member_ids(m, args, names, k, b, o, i)[j] {
                    Some(id) => member_len(args, k.outputs[o].view, i, j) == (
                    w.operator_graph.lens)(id),
                    None => false,
                }
        }
}

/// Every index word a view reads over its box: guard, cell offset and write-unit offset words.
pub open spec fn view_index_words(args: Args, v: View) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                    || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                    args,
                    pt,
                    v.write_units,
                ).contains(x)),
    )
}

/// Every index word a port or output view reads: its view's index words plus its target words, over
/// the box.
pub open spec fn view_words(args: Args, v: View, t: TargetName) -> ISet<Addr> {
    view_index_words(args, v).union(
        ISet::new(
            |x: Addr|
                exists|pt: Point| #[trigger]
                    in_box(args, pt, v.rank, v.bounds) && target_reads(args, pt, t).contains(x),
        ),
    )
}

/// The words port `p`'s zero guards read, over the view's whole box.
pub open spec fn zero_words(args: Args, p: Port) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, p.view.rank, p.view.bounds) && guards_reads(
                    args,
                    pt,
                    p.zero,
                ).contains(x),
    )
}

/// The index words an affine term evaluated at item point `[i]` reads.
pub open spec fn item_reads(args: Args, a: Affine, i: int) -> ISet<Addr> {
    affine_reads(args, seq![i], a)
}

/// The other index words a unit evaluates, at entry memory `m`: the item count, and for every item
/// in range (`0 <= i < item_count`) the item key, every port's member count, every body length,
/// every output's live guards and every carry operand's `cont`, plus every port's zero-guard words.
/// (Bounding `i` matters: a word-valued key over all integers would cover every byte and make
/// `words_stable` vacuous.) Counts and keys are read at unit entry and `words_stable` keeps the
/// unit from writing them, so a device-written count must come from an EARLIER unit: a kernel that
/// writes its count and the items it counts is two units.
pub open spec fn unit_index_words(m: Mem, args: Args, k: KernelContract, b: Binding) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            affine_reads(args, Seq::empty(), k.items).contains(x) || (exists|i: int|
                0 <= i < item_count(m, args, k) && (#[trigger] item_reads(
                    args,
                    b.item_group,
                    i,
                ).contains(x) || item_reads(args, b.item_index, i).contains(x))) || (exists|
                i: int,
                p: int,
            |
                0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && #[trigger] pin_reads(
                    args,
                    k.inputs[p].pin,
                    i,
                    k.inputs[p].members,
                ).contains(x)) || (exists|i: int, bi: int|
                0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && #[trigger] item_reads(
                    args,
                    k.body[bi].len,
                    i,
                ).contains(x)) || (exists|i: int, o: int, q: int|
                0 <= i < item_count(m, args, k) && 0 <= o < k.outputs.len() && 0 <= q
                    < k.outputs[o].live.len() && #[trigger] pin_reads(
                    args,
                    k.outputs[o].pin,
                    i,
                    k.outputs[o].live[q],
                ).contains(x)) || (exists|i: int, bi: int, a: int|
                0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
                    < k.body[bi].args.len() && #[trigger] operand_words(
                    args,
                    k,
                    k.body[bi].args[a],
                    i,
                ).contains(x)) || (exists|p: int|
                0 <= p < k.inputs.len() && #[trigger] zero_words(args, k.inputs[p]).contains(x)),
    )
}

/// Every index word of every port and output view, and every count, key and body-length word, lies
/// outside the write extent of every event whose `int_pre` holds, so they evaluate the same at
/// entry and exit. (Buffer-id disjointness is not enough: `args.base` may alias.) Guarded by
/// `int_pre` because the plan verifier can bound a write extent only under it (an index word in
/// range); `lemma_unit_step` also requires `all_int_pre`, so no event escapes.
pub open spec fn words_stable(k: KernelContract, b: Binding, ev: UnitEvent) -> bool {
    &&& forall|j: int|
        0 <= j < k.events.len() && ints_hold(k.events[j].int_pre, ev.events[j].m0, ev.args)
            ==> unit_index_words(entry(ev), ev.args, k, b).disjoint(
            views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
        )
    &&& forall|j: int, p: int|
        0 <= j < k.events.len() && 0 <= p < k.inputs.len() && ints_hold(
            k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) ==> view_words(ev.args, (#[trigger] k.inputs[p]).view, b.inputs[p]).disjoint(
            views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
        )
    &&& forall|j: int, o: int|
        0 <= j < k.events.len() && 0 <= o < k.outputs.len() && ints_hold(
            k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) ==> view_words(ev.args, (#[trigger] k.outputs[o]).view, b.outputs[o]).disjoint(
            views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
        )
}

/// Every dimension an index term reads is below `r` (an item key reads only the item coordinate).
pub open spec fn linear_dims_below(l: Linear, r: nat) -> bool {
    &&& forall|t: int|
        0 <= t < l.terms.len() ==> match (#[trigger] l.terms[t]).1 {
            Var::Dim(d) => d.0 < r,
            Var::Param(_) => true,
            Var::ItemDiv(_) | Var::ItemMod(_) => 0 < r,
        }
    &&& forall|t: int| 0 <= t < l.stride_terms.len() ==> (#[trigger] l.stride_terms[t]).0.0 < r
}

/// The term, with the indices of the words it loads, reads only coordinates below `r`.
pub open spec fn affine_dims_below(a: Affine, r: nat) -> bool {
    &&& linear_dims_below(a.linear, r)
    &&& forall|t: int|
        0 <= t < a.words.len() ==> linear_dims_below((#[trigger] a.words[t]).1.index, r)
}

/// The binding is checked at a unit's entry: body ops match the bound optimized-graph nodes (never
/// a leaf), operands follow optimized-graph edges, each port's member list equals the graph's exact
/// input list, items have distinct keys naming steps that instantiate every body node, coverage
/// holds, output views are defined at every box point (guards and offsets) and injective over their
/// write units and lanes, and no two outputs claim the same storage and lane.
pub open spec fn binding_ok(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    // Completeness by construction: every field of the binding invocation is named here (no `..`),
    // so a field added later fails to compile until a clause below handles it.
    let Binding { body_nodes, item_group, item_index, inputs, outputs } = b;
    let n = item_count(m, args, k);
    &&& body_nodes.len() == k.body.len() && inputs.len() == k.inputs.len() && outputs.len()
        == k.outputs.len()
    &&& body_nodes.no_duplicates()
    &&& affine_dims_below(item_group, 1) && affine_dims_below(item_index, 1)
    &&& forall|bi: int|
        0 <= bi < k.body.len() ==> {
            &&& w.operator_graph.nodes.contains_key(#[trigger] b.body_nodes[bi])
            &&& w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op
            &&& w.operator_graph.kinds.contains_key(k.body[bi].op)
            &&& (w.operator_graph.kinds[k.body[bi].op] is Continuous
                || w.operator_graph.kinds[k.body[bi].op] is Discrete)
            &&& w.operator_graph.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
        }
    &&& forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_follows(
            w.operator_graph,
            k,
            b,
            bi,
            a,
        )
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] inputs[p].element == elem_affine()
    &&& forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o)
    &&& forall|i: int, bi: int, a: int|
        0 <= i < n && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
            ==> #[trigger] members_exact(w, k, b, args, names, m, i, bi, a)
    &&& forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < n && 0 <= bi < k.body.len() ==> match body_value_id(m, args, names, b, i, bi) {
            Some(id) => instantiated(w.operator_graph, w.step_graph, id) && !is_pad(
                w.operator_graph,
                w.step_graph,
                id.step,
            ),
            None => false,
        }
    &&& zero_points_ok(w, k, b, args, names, m)
    &&& pins_ok(k, b, args, m)
    &&& ports_single(k, args, m)
    &&& forall|i1: int, i2: int|
        0 <= i1 < n && 0 <= i2 < n && i1 != i2 ==> #[trigger] item_step(m, args, names, b, i1)
            != #[trigger] item_step(m, args, names, b, i2)
    &&& coverage_ok(w, k, b, args, names, m)
    &&& ports_used(k)
    &&& mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b)
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> view_injective(m, args, #[trigger] k.outputs[o].view)
            && view_defined(m, args, k.outputs[o].view)
    &&& forall|o1: int, o2: int|
        0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2 ==> views_separate(
            m,
            args,
            (#[trigger] k.outputs[o1]).view,
            (#[trigger] k.outputs[o2]).view,
        )
}

/// **A port takes a zero without a read only where the graph's member is a padding step**, whose
/// value is zero by definition: a flag that says "no history" over a real earlier step is refused,
/// whatever that step's value. The zero guards evaluate over the whole box, and the words they read
/// are among the words the launch's events declare as read. (Which step a member is comes from the
/// step graph and what the flag says from memory, so `zeros_are_padding` is a fact about a run,
/// like `members_exact`: `invocation_names_ok` states it as well, and the host that writes the flag
/// from the request's history owes it.)
pub open spec fn zero_points_ok(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    forall|p: int|
        0 <= p < k.inputs.len() ==> port_zero_ok(
            w,
            k,
            #[trigger] k.inputs[p],
            b.inputs[p],
            args,
            names,
            m,
        )
}

/// Every zero point of port `p` names a padding step.
pub open spec fn zeros_are_padding(
    w: EvaluationContext,
    p: Port,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    forall|pt: Point| #[trigger]
        point_ok(m, args, p.view, pt) && zero_at(m, args, p, pt) ==> match target_id(
            m,
            args,
            names,
            t,
            pt,
        ) {
            Some((id, e)) => is_pad(w.operator_graph, w.step_graph, id.step),
            None => false,
        }
}

/// A port with zero guards: they evaluate over its whole box, a zero point names only padding
/// values (`zeros_are_padding`), and some event reads every word they load.
pub open spec fn port_zero_ok(
    w: EvaluationContext,
    k: KernelContract,
    p: Port,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    p.zero.len() > 0 ==> {
        &&& forall|pt: Point| #[trigger]
            in_box(args, pt, p.view.rank, p.view.bounds) ==> guards_defined(m, args, pt, p.zero)
        &&& zeros_are_padding(w, p, t, args, names, m)
        &&& forall|x: Addr| #[trigger]
            zero_words(args, p).contains(x) ==> exists|j: int|
                0 <= j < k.events.len() && #[trigger] views_footprint(
                    m,
                    args,
                    k.events[j].reads,
                ).contains(x)
    }
}

/// **A pinned coordinate is the view's own.** The pin's guards read the item and the pinned
/// coordinate only; they are guards of the view, from position `at` on, and the view's coordinate
/// `pin_dim()` ranges over the pin's `count`. So at every point of the view that coordinate has the
/// item's pinned value, and what is evaluated per item or per member is what holds at the points.
/// Each word the guards read, for every item and over the whole range, an event of the contract
/// knows (`event_reads_or_requires`); also when the view has no point for an item (no member, or
/// empty ones), since the member count reads them.
pub open spec fn pin_bound(
    k: KernelContract,
    v: View,
    at: nat,
    p: Pin,
    args: Args,
    m: Mem,
) -> bool {
    &&& v.rank > pin_dim() && v.bounds.len() == v.rank && v.bounds[pin_dim() as int] == p.count
    &&& at + p.guards.len() <= v.guards.len()
    &&& forall|g: int|
        0 <= g < p.guards.len() ==> v.guards[at + g] == #[trigger] p.guards[g] && affine_pinned(
            p.guards[g],
            1,
        )
    &&& forall|x: Addr| #[trigger]
        pin_words(args, p, item_count(m, args, k)).contains(x) ==> exists|j: int|
            0 <= j < k.events.len() && #[trigger] event_reads_or_requires(m, args, k.events[j], x)
}

/// Event `e` declares that it reads the word, or asks before it starts for a fact with the word in
/// its footprint. A kernel need not load every word by which a contract names its items: a launch
/// before the unit may have read them once for many units and left what it found. The fact then
/// guards the word as a read would, and more: `int_facts_sourced` finds who left it and refuses a
/// write of its footprint in between, and `unordered_spare_index_words` a write of it that nothing
/// orders. A word that stands only behind a guard that fails is in no footprint, and so not known
/// by the fact.
#[verifier::opaque]
pub open spec fn event_reads_or_requires(m: Mem, args: Args, e: AtomicEvent, x: Addr) -> bool {
    ||| views_footprint(m, args, e.reads).contains(x)
    ||| exists|f: int|
        0 <= f < e.int_pre.len() && #[trigger] footprint(m, args, e.int_pre[f]).contains(x)
}

/// The words the pin's guards read for items `0..n`, at every value in range.
pub open spec fn pin_words(args: Args, p: Pin, n: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|i: int, q: int|
                0 <= i < n && 0 <= q < pin_count(args, p) && #[trigger] guards_reads(
                    args,
                    pin_point(i, 0, q),
                    p.guards,
                ).contains(x),
    )
}

/// Every pin of the contract is bound in its view (a port's before the view's other guards, an
/// output's after the live guards), and its target reads the same pin. A copy of a pinned port has
/// that port's pin, since it names the port's members. Memory and arguments only: no name, step or
/// graph enters. Opaque: `lemma_no_pins` gives it for a contract without pins.
#[verifier::opaque]
pub open spec fn pins_ok(k: KernelContract, b: Binding, args: Args, m: Mem) -> bool {
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> b.inputs[p].pin == (#[trigger] k.inputs[p]).pin && (
        k.inputs[p].pin.get() matches Some(c) ==> pin_bound(k, k.inputs[p].view, 0, c, args, m))
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> b.outputs[o].pin == (#[trigger] k.outputs[o]).pin && (
        k.outputs[o].pin.get() matches Some(c) ==> pin_bound(
            k,
            k.outputs[o].view,
            k.outputs[o].live.len(),
            c,
            args,
            m,
        )) && (k.outputs[o].source matches Operand::Input(p) ==> (
        k.inputs[p as int].pin.get() is Some ==> k.outputs[o].pin == k.inputs[p as int].pin))
}

/// **An element of a port is one point.** Two points of a port with the same item, member and
/// element are the same point, so the one `elem_at` reads is the only one. A view with more than
/// three coordinates meets it when its guards fix the others (the digits of a block, a page and a
/// place in it, a pin). Outputs need no such clause: `output_stored` speaks of every point. Opaque:
/// `lemma_ports_single` gives it for ports of rank 3 and for pinned ports of rank 4.
#[verifier::opaque]
pub open spec fn ports_single(k: KernelContract, args: Args, m: Mem) -> bool {
    forall|p: int, pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, k.inputs[p].view, pt1), point_ok(m, args, k.inputs[p].view, pt2)]
        0 <= p < k.inputs.len() && point_ok(m, args, k.inputs[p].view, pt1) && point_ok(
            m,
            args,
            k.inputs[p].view,
            pt2,
        ) && same_element(pt1, pt2) ==> pt1 == pt2
}

/// Two points of the same item, member and element.
pub open spec fn same_element(pt1: Point, pt2: Point) -> bool {
    pt1.len() >= 3 && pt2.len() >= 3 && pt1[0] == pt2[0] && pt1[1] == pt2[1] && pt1[2] == pt2[2]
}

/// Every port feeds some body operand or some copy output, or mirrors a port that does (no spare
/// port). Faulting stays per item: an item whose body nodes read different ports faults as a whole
/// when any of them does; this is intended.
pub open spec fn ports_used(k: KernelContract) -> bool {
    forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] port_used(k, p)
}

/// Port `p` has a reader: a body node names it (a carry operand as its start, an extended operand
/// for its first members) or an output does, or it is a mirror.
pub open spec fn port_used(k: KernelContract, p: int) -> bool {
    ||| exists|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && (#[trigger] k.body[bi].args[a]
            == Operand::Input(p as nat) || (k.body[bi].args[a] matches Operand::Carry { init, .. }
            && init == p) || (k.body[bi].args[a] matches Operand::Extended { init, .. } && init
            == p))
    ||| exists|o: int|
        0 <= o < k.outputs.len() && #[trigger] k.outputs[o].source == Operand::Input(p as nat)
    ||| k.inputs[p].mirror is Some
}

/// Every mirror port copies an earlier ordinary port: the same names and the same member counts, so
/// the binding asks that both copies store the same values (`cover_ports` checks a mirror's lengths
/// and points as any port's). Every body node rests on the copied port (`body_reads`), so a body
/// value that is not a `Fault` rests on `Ok` copies: a `Fault` value constrains no byte, and its
/// copies may differ. The value of a leaf, a weight or what a client sent, is never a `Fault`
/// (`node_ok`), so of a port that names one this is not asked. `ns` and `kinds` are the graph's
/// nodes and operator kinds.
pub open spec fn mirrors_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
) -> bool {
    forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] mirror_ok(ns, kinds, k, b, p)
}

/// `t` names a value of a leaf: a weight, or an input that comes from the client. No unit computes
/// it.
pub open spec fn names_leaf(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    t: TargetName,
) -> bool {
    ns.contains_key(t.node) && kinds.contains_key(ns[t.node].op) && (kinds[ns[t.node].op] is Weight
        || kinds[ns[t.node].op] is ClientInput)
}

/// A mirror `p` copies an earlier ordinary port `q`: same members and same target, no zero points
/// on either, and every body node rests on `q` (`body_reads`) or the two name a leaf's value.
pub open spec fn mirror_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
    p: int,
) -> bool {
    match k.inputs[p].mirror {
        Some(q) => {
            &&& q < p
            &&& k.inputs[q as int].mirror is None
            &&& k.inputs[q as int].members == k.inputs[p].members
            &&& k.inputs[q as int].zero.len() == 0 && k.inputs[p].zero.len() == 0
            &&& b.inputs[q as int] == b.inputs[p]
            &&& names_leaf(ns, kinds, b.inputs[p]) || forall|bi: int|
                0 <= bi < k.body.len() ==> #[trigger] body_reads(k, bi, q)
        },
        None => true,
    }
}

/// Body node `bi` rests on port `q`: one of its operands is the port, or an earlier body node that
/// rests on it. A `Fault` in the port is then a `Fault` in the node (`body_faulted_at` passes it
/// along the operands). A carry operand does not count: an item that goes on does not take its
/// port. An extended operand takes every member of its port, so it counts.
pub open spec fn body_reads(k: KernelContract, bi: int, q: nat) -> bool
    decreases bi,
{
    0 <= bi < k.body.len() && exists|a: int|
        0 <= a < k.body[bi].args.len() && match #[trigger] k.body[bi].args[a] {
            Operand::Input(p) => p == q,
            Operand::Body(c) => c < bi && body_reads(k, c as int, q),
            Operand::Carry { .. } => false,
            Operand::Extended { init, .. } => init == q,
        }
}

/// Port `p` stores its named values: at every point of an ordinary port, and at the points a port
/// with zero guards reads.
pub open spec fn port_stored(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    p: Port,
    t: TargetName,
    env: Env,
) -> bool {
    if p.zero.len() == 0 {
        holds(cx, m, args, names, MemAssert::Stores { view: p.view, target: t }, env)
    } else {
        forall|pt: Point| #[trigger]
            in_box(args, pt, p.view.rank, p.view.bounds) ==> guards_defined(
                m,
                args,
                pt,
                p.view.guards,
            ) && (guards_hold(m, args, pt, p.view.guards) && !zero_at(m, args, p, pt) ==> stores_at(
                cx,
                m,
                args,
                names,
                p.view,
                t,
                env,
                pt,
            ))
    }
}

/// Every output's view stores the values its target names, at memory `m`.
pub open spec fn outputs_hold(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    k: KernelContract,
    b: Binding,
    env: Env,
) -> bool {
    forall|o: int|
        0 <= o < k.outputs.len() ==> holds(
            cx,
            m,
            args,
            names,
            MemAssert::Stores { view: #[trigger] k.outputs[o].view, target: b.outputs[o] },
            env,
        )
}

/// `id` is a value this unit defines.
pub open spec fn defines(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
) -> bool {
    exists|ib: (int, int)|
        0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
            && #[trigger] body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) == Some(id)
}

/// The values the unit's observations mark faulted: every body value of a faulted item.
pub open spec fn unit_faults(
    cx: CodecEnv,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
                    && item_faulted(cx, k, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    names,
                    b,
                    ib.0,
                    ib.1,
                ) == Some(id),
    )
}

/// The values of the items that missed. Not observable: the theorems name this set, and no code
/// computes it.
#[verifier::opaque]
pub open spec fn unit_misses(
    sem: Sem,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
                    && item_missed(sem, k, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    names,
                    b,
                    ib.0,
                    ib.1,
                ) == Some(id),
    )
}

/// The values of the items that faulted or missed: what a valuation may call `Fault` on this unit's
/// account.
///
/// The item is the unit of loss: each value that it computed is among them, also one that was
/// computed and stored before the wrong one. Where one unit takes a whole step, a wrong result
/// behind the last stored key and value of a position so reaches every later token of the request;
/// with a unit for each operator it reaches that position's token alone. A wrong result before them
/// reaches the later tokens in both, and items of other requests in neither.
#[verifier::opaque]
pub open spec fn unit_taint(
    sem: Sem,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|ib: (int, int)|
                {
                    let bad = item_tainted(sem, k, ev, ib.0);
                    0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len() && bad
                        && #[trigger] body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1)
                        == Some(id)
                },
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
    use crate::execution::kernel_contract::*;
    #[cfg(verus_keep_ghost)]
    use vstd::prelude::*;

    verus! {

/// What a body node reads, or an output stores.
pub enum Operand {
    /// The value of an input port, by index.
    Input(nat),
    /// The value of a body node, by index.
    Body(nat),
    /// The value that the item before this one computed, or a port's where the item has none before
    /// it in this launch. Item `i` reads the value of body node `body` at item `i - 1` where `cont`
    /// is `>= 0` at `[i]`, and port `init` where it is negative. A kernel that takes several steps
    /// of a request in one launch reads its state so. For body nodes only: an output does not store
    /// one (`output_follows`).
    ///
    /// The item before, `i - 1`, and no other: a kernel that lays the words of two requests
    /// alternately, or whose recurrence steps over more than one item, cannot be stated.
    Carry {
        /// The port that holds the value from before the launch, by index. `cont` is evaluated with
        /// this port's pin.
        init: nat,
        /// The body node, by index: any one of the contract, since it is read at the item before.
        body: nat,
        /// `>= 0` at `[i]` where item `i` goes on from item `i - 1`.
        cont: Affine,
    },
    /// The members of a port and, after them, values that this launch itself computed. Item `i`
    /// reads the members of port `init`, then, up to `count` members in all, the values of body
    /// node `body` at the items that `own` names (`extended_item`). A launch that takes several
    /// steps of a request, and stores their keys and values itself, attends to them so: the port
    /// shows what was stored before the launch.
    ///
    /// The items stand at one distance from each other, and none is behind the reader. With
    /// distance 1 and the reader as the last they are the reader's request up to it. With distance
    /// `k` they are the items that each end a block of `k` steps, as a value that is kept once a
    /// block has them: the last one is the reader only where it ends its block. A launch whose
    /// items of two requests stand alternately, or where an item reads a later one, cannot be
    /// stated. So an edge that reads the reader's whole group, as the positions of one image do, is
    /// met only where the reader ends its group, as a word of text does, which is a group of its
    /// own (`extended_members_exact`). For body nodes only: an output does not store one
    /// (`output_follows`).
    Extended {
        /// The port that holds the first members, by index. `count` and `own.last` are evaluated
        /// with this port's pin.
        init: nat,
        /// The body node of the further members, by index: one before the reader, since the last
        /// member may be the item's own.
        body: nat,
        /// The number of members at `[i]`, those of the port among them.
        count: Affine,
        /// Which items computed the further members.
        own: OwnItems,
    },
}

/// One argument slot of a launch. A struct passed by value is its fields, a slot each, and a tensor
/// map is the pointer that it is made from; the backend packs them.
pub enum ArgSlot {
    /// A pointer into a buffer.
    Ptr {
        /// The buffer.
        buffer: BufferId,
        /// The pointer's distance from the buffer's first byte, in bytes: affine over the launch's
        /// parameters and index words, as a cell's offset.
        offset: Affine,
    },
    /// A number.
    Scalar {
        /// Its value: affine over the launch's parameters and index words.
        value: Affine,
        /// The bytes it is passed in; `execution::run::slot_word_valid` takes 4 or 8. The kernel's
        /// own parameter or field may be narrower.
        width: nat,
    },
    /// A slot that must be zero.
    Null,
}

} // verus!
}
