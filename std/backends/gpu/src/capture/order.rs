//! **The check of a captured graph**: what the vendor reads back is the calls that were captured,
//! in their order.
//!
//! A launch of ours is one kernel node with every parameter byte as we gave it. A library call is
//! one node or more, and how they hang together is the library's own. Where the order puts one call
//! before another an edge or a path leads there, and no edge joins two calls that it leaves
//! unordered. The vendor's numbering of the nodes says nothing: a node belongs to the call that
//! added it.
//!
//! **Who says which call added a node** ([`AddedNode::call`]): plain code of ours, not this check
//! and not the vendor. `coral_driver_ffi` finds the nodes that each call of a capture added to
//! the graph and gives them that call's number (`DriverRuntime::record_capture_nodes`). What a
//! wrong number could do:
//! - A node of a launch of ours still has to be the kernel, the launch and the bytes of the call
//!   that it names. So it passes only where it does just what that call does.
//! - A library's node could stand for another library call, and this check would not see it: it
//!   does not judge what such a node does.
//!
//! The order of the calls is that of [`coral_runtime_plugin::device_order`]. [`check`] is exact,
//! and [`CapturedGraph::accept`] also refuses a graph that was changed after it was made. What a
//! proof may conclude from an accepted graph: `lemma_read_back_orders`, `lemma_edge_between`,
//! `lemma_has_node` and `lemma_own_launch`.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::device_order::{before, directly_before};
use coral_collections::same::same;
use coral_runtime_plugin::device_order::{LaneCall, LaneOrder};
use vstd::prelude::*;

pub use enums::{GraphCall, GraphRefused, NodeWork};

/// The enums with fields, apart so the lint exception below covers only Verus's generated
/// accessors.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod enums {
    use super::*;

    verus! {

/// A captured call.
#[derive(Clone, Debug)]
pub enum GraphCall {
    /// A launch of ours.
    Kernel {
        /// What it starts.
        launch: LaunchShape,
        /// All its parameter bytes, padding too.
        params: Vec<u8>,
    },
    /// A library call: a product or a collective.
    Lib {
        /// The workspace that we gave it. `None`: a collective, or a product without one.
        workspace: Option<LibWorkspace>,
    },
}

/// What a node does.
#[derive(Clone, Debug)]
pub enum NodeWork {
    /// It launches a kernel.
    Kernel {
        /// What it starts.
        launch: LaunchShape,
        /// Its parameter bytes; `None` where the vendor gives no list of them (a NULL
        /// `kernelParams`) or they were not read.
        params: Option<Vec<u8>>,
    },
    /// It sets memory.
    Memset {
        /// The first address.
        at: u64,
        /// The number of bytes, over all rows.
        bytes: u64,
        /// The number of rows. Only a memset of one row sets all of the memory from `at` on.
        rows: u64,
    },
    /// Nothing.
    Empty,
    /// The vendor was not asked: all that is known is that a library call added the node.
    Unread,
    /// Anything else.
    Other,
}

/// The first rule that a graph breaks. Nodes, edges and calls go by their numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphRefused {
    /// The order does not hold as many calls as were captured.
    Calls,
    /// There are not as many heights as nodes.
    Heights,
    /// This node belongs to no call, or is not right for it.
    Node(usize),
    /// This node is a second one of a launch of ours.
    SecondNode(usize),
    /// This call has no node.
    NoNode(usize),
    /// This edge is listed a second time.
    EdgeTwice(usize),
    /// This edge names a node that is not there.
    NoEnds(usize),
    /// This typed edge stands where none may (`typed_right`).
    TypedEdge(usize),
    /// This edge joins two calls that the order does not put one before the other.
    NotImplied(usize),
    /// This edge does not go up in height: there is a cycle, or the heights are wrong.
    NotUp(usize),
    /// The order puts the one call before the other, and no edge and no path leads there.
    NotJoined {
        /// A last node of the earlier call.
        from: usize,
        /// A first node of the later call.
        to: usize,
    },
    /// The graph was changed after it was made.
    Changed,
}

} // verus!
}

verus! {

/// What a launch starts.
#[derive(Clone, Copy, Debug)]
pub struct LaunchShape {
    /// The kernel's function handle.
    pub func: u64,
    /// The grid.
    pub grid: [u32; 3],
    /// The block.
    pub block: [u32; 3],
    /// Dynamic shared bytes.
    pub shared: u32,
}

/// The memory that we gave a product for its own use.
#[derive(Clone, Copy, Debug)]
pub struct LibWorkspace {
    /// The first address.
    pub at: u64,
    /// The bytes.
    pub bytes: u64,
}

/// A node of the graph.
#[derive(Clone, Debug)]
pub struct AddedNode {
    /// The call that added it, by its number in the list. Trusted: see the head of this file.
    pub call: Option<usize>,
    /// What it does.
    pub work: NodeWork,
}

/// An edge between two nodes, by their numbers in the read-back.
#[derive(Clone, Copy, Debug)]
pub struct GraphEdge {
    /// The node that it leaves.
    pub from: usize,
    /// The node that it enters.
    pub to: usize,
    /// It has a port: the second kernel may start before the first has ended.
    pub typed: bool,
}

/// What the vendor reads back of a graph.
#[derive(Clone, Debug)]
pub struct GraphRead {
    /// The nodes, in whatever order the vendor lists them.
    pub nodes: Vec<AddedNode>,
    /// The edges.
    pub edges: Vec<GraphEdge>,
}

/// **What a node of a library call may be**, the one place that says it. `workspace` is what we
/// gave the call.
///
/// | Node | Product (cuBLASLt, hipBLASLt) | Collective (NCCL, RCCL) |
/// | --- | --- | --- |
/// | a kernel, in whatever form its arguments read back | yes | yes (1) |
/// | a memset of one row inside the workspace | yes (2) | no: it has no workspace, and none was seen |
/// | one that the vendor was not asked about: every node on an AMD GPU | yes | yes |
/// | empty, an event, a copy, a call of the host, any other | no | no (3) |
///
/// 1. On two H100s each call was counted as one node. The kind of that node under the settings that
///    we serve with has not been read on a GPU.
/// 2. All 136 memsets in eleven steps of an H100 are such.
/// 3. By default NCCL adds two event nodes a call, and we turn that off.
///
/// What a kernel computes and which memory it touches is the vendor's word.
pub closed spec fn library_node(w: NodeWork, workspace: Option<LibWorkspace>) -> bool {
    match w {
        NodeWork::Kernel { .. } => true,
        NodeWork::Unread => true,
        NodeWork::Memset { at, bytes, rows } => rows == 1 && (workspace matches Some(s) && s.at
            <= at && at + bytes <= s.at + s.bytes),
        _ => false,
    }
}

/// **A node is right for its call.** For a launch of ours it is a kernel with our launch and our
/// parameter bytes; a NULL list is refused. For a library call: [`library_node`].
pub closed spec fn node_right(calls: Seq<GraphCall>, x: AddedNode) -> bool {
    x.call matches Some(c) && c < calls.len() && match calls[c as int] {
        GraphCall::Kernel { launch, params } => x.work matches NodeWork::Kernel {
            launch: read,
            params: Some(p),
        } && read == launch && p@ == params@,
        GraphCall::Lib { workspace } => library_node(x.work, workspace),
    }
}

/// The call of node `x`.
pub closed spec fn call_of(ns: Seq<AddedNode>, x: int) -> int {
    ns[x].call->0 as int
}

/// One of the first `n` nodes is of call `c`.
pub closed spec fn has_node(ns: Seq<AddedNode>, n: int, c: int) -> bool {
    exists|x: int| 0 <= x < n && #[trigger] call_of(ns, x) == c
}

/// Node `x` belongs to a library call, or is the first node in the list of its call.
pub closed spec fn alone(calls: Seq<GraphCall>, ns: Seq<AddedNode>, x: int) -> bool {
    calls[call_of(ns, x)] is Lib || !has_node(ns, x, call_of(ns, x))
}

/// **Every call has a node, and a launch of ours has one alone.** The numbers of the nodes play no
/// part.
pub closed spec fn one_each(calls: Seq<GraphCall>, ns: Seq<AddedNode>) -> bool {
    &&& forall|c: int| 0 <= c < calls.len() ==> #[trigger] has_node(ns, ns.len() as int, c)
    &&& forall|x: int| 0 <= x < ns.len() ==> #[trigger] alone(calls, ns, x)
}

/// One of the first `n` edges goes from node `x` to node `y`.
pub closed spec fn has_edge(es: Seq<GraphEdge>, n: int, x: int, y: int) -> bool {
    exists|k: int| 0 <= k < n && (#[trigger] es[k]).from == x && es[k].to == y
}

/// No edge before edge `k` has the same two ends.
pub closed spec fn is_new(es: Seq<GraphEdge>, k: int) -> bool {
    !has_edge(es, k, es[k].from as int, es[k].to as int)
}

/// Both ends of the edge are nodes of the graph.
pub closed spec fn ends_there(ns: Seq<AddedNode>, e: GraphEdge) -> bool {
    e.from < ns.len() && e.to < ns.len()
}

/// The edge stays inside one call.
pub closed spec fn inside(ns: Seq<AddedNode>, e: GraphEdge) -> bool {
    call_of(ns, e.from as int) == call_of(ns, e.to as int)
}

/// **Where a typed edge may stand: only inside one library call.** (A launch of ours has one node,
/// so no edge is inside it.)
///
/// A typed edge between two calls is refused, as `GraphRefused::TypedEdge`, even into a kernel
/// whose manifest says `pdl wait-first`. One more clause here would not be enough to allow it: such
/// a kernel waits before its first memory access, but it may end without a wait, and then what
/// comes after it runs while the call before it still writes. **So a typed edge orders nothing by
/// itself**, and a later call would have to be behind each earlier one by plain edges. Nothing else
/// in the check looks at an edge's type. That a library's call has ended when its last nodes have
/// is the vendor's word (trust assumption `graph-edges`).
pub closed spec fn typed_right(ns: Seq<AddedNode>, e: GraphEdge) -> bool {
    e.typed ==> inside(ns, e)
}

/// The edge stays inside one call, or the order puts the call that it leaves before the call that
/// it enters.
pub closed spec fn implied(l: Seq<LaneCall>, ns: Seq<AddedNode>, e: GraphEdge) -> bool {
    inside(ns, e) || before(l, call_of(ns, e.from as int), call_of(ns, e.to as int))
}

/// **Edge `k` is right**: no earlier edge has the same two ends, it joins nodes of the graph, it is
/// typed only where it may be, and the order implies it.
pub closed spec fn edge_right(l: Seq<LaneCall>, rb: GraphRead, k: int) -> bool {
    let (ns, e) = (rb.nodes@, rb.edges@[k]);
    is_new(rb.edges@, k) && ends_there(ns, e) && typed_right(ns, e) && implied(l, ns, e)
}

/// Edge `k` goes up in `height`. When every edge does, there is no cycle, not even inside a library
/// call.
pub closed spec fn goes_up(es: Seq<GraphEdge>, height: Seq<usize>, k: int) -> bool {
    height[es[k].from as int] < height[es[k].to as int]
}

/// One of the first `n` edges leaves node `x` and stays inside its call.
pub closed spec fn goes_on(ns: Seq<AddedNode>, es: Seq<GraphEdge>, n: int, x: int) -> bool {
    exists|k: int| 0 <= k < n && (#[trigger] es[k]).from == x && inside(ns, es[k])
}

/// One of the first `n` edges enters node `y` from inside its call.
pub closed spec fn comes_from(ns: Seq<AddedNode>, es: Seq<GraphEdge>, n: int, y: int) -> bool {
    exists|k: int| 0 <= k < n && (#[trigger] es[k]).to == y && inside(ns, es[k])
}

/// Node `x` is a last node of call `a`: no edge inside the call leaves it.
pub closed spec fn last_of(ns: Seq<AddedNode>, es: Seq<GraphEdge>, a: int, x: int) -> bool {
    0 <= x < ns.len() && call_of(ns, x) == a && !goes_on(ns, es, es.len() as int, x)
}

/// Node `y` is a first node of call `b`: no edge inside the call enters it.
pub closed spec fn first_of(ns: Seq<AddedNode>, es: Seq<GraphEdge>, b: int, y: int) -> bool {
    0 <= y < ns.len() && call_of(ns, y) == b && !comes_from(ns, es, es.len() as int, y)
}

/// **Every last node of call `a` runs before every first node of call `b`**: by an edge between the
/// two, or by a path over other calls. On one lane both vendors' captures make each such edge. With
/// more lanes a vendor may leave out one that a path already gives.
pub closed spec fn joined(ns: Seq<AddedNode>, es: Seq<GraphEdge>, a: int, b: int) -> bool {
    forall|x: int, y: int| #[trigger]
        last_of(ns, es, a, x) && #[trigger] first_of(ns, es, b, y) ==> runs_before(es, x, y)
}

/// Call `a` is the last one before call `b` on its lane.
pub closed spec fn lane_before(l: Seq<LaneCall>, a: int, b: int) -> bool {
    0 <= a < b && l[a].lane == l[b].lane && forall|m: int|
        a < m < b ==> (#[trigger] l[m]).lane != l[b].lane
}

/// **The order asks for a way from call `a` to call `b`**: `a` is the call before on the lane, or
/// `b` says that it waits for `a`.
pub closed spec fn wanted(l: Seq<LaneCall>, a: int, b: int) -> bool {
    0 <= a < b < l.len() && (lane_before(l, a, b) || l[b].waits_for(a))
}

/// Every way into call `b` that the order asks for is there.
pub closed spec fn joins_there(l: Seq<LaneCall>, rb: GraphRead, b: int) -> bool {
    forall|a: int| #[trigger] wanted(l, a, b) ==> joined(rb.nodes@, rb.edges@, a, b)
}

/// **The read-back is these calls in this order.** `height` is a number for each node that goes up
/// along every edge. The caller finds it (`super::needless::heights`): a wrong one can only make
/// the check refuse.
pub closed spec fn read_back_ok(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
) -> bool {
    &&& calls.len() == l.len() && height.len() == rb.nodes@.len()
    &&& forall|x: int| 0 <= x < rb.nodes@.len() ==> node_right(calls, #[trigger] rb.nodes@[x])
    &&& one_each(calls, rb.nodes@)
    &&& forall|k: int| 0 <= k < rb.edges@.len() ==> #[trigger] edge_right(l, rb, k)
    &&& forall|k: int| 0 <= k < rb.edges@.len() ==> #[trigger] goes_up(rb.edges@, height, k)
    &&& forall|b: int| 0 <= b < l.len() ==> #[trigger] joins_there(l, rb, b)
}

impl GraphRefused {
    /// The graph breaks the rule that the refusal names.
    pub closed spec fn is_so(
        self,
        calls: Seq<GraphCall>,
        l: Seq<LaneCall>,
        rb: GraphRead,
        height: Seq<usize>,
    ) -> bool {
        let (ns, es) = (rb.nodes@, rb.edges@);
        match self {
            GraphRefused::Calls => calls.len() != l.len(),
            GraphRefused::Heights => height.len() != ns.len(),
            GraphRefused::Node(x) => x < ns.len() && !node_right(calls, ns[x as int]),
            GraphRefused::SecondNode(x) => x < ns.len() && !alone(calls, ns, x as int),
            GraphRefused::NoNode(c) => c < calls.len() && !has_node(ns, ns.len() as int, c as int),
            GraphRefused::EdgeTwice(k) => k < es.len() && !is_new(es, k as int),
            GraphRefused::NoEnds(k) => k < es.len() && !ends_there(ns, es[k as int]),
            GraphRefused::TypedEdge(k) => k < es.len() && !typed_right(ns, es[k as int]),
            GraphRefused::NotImplied(k) => k < es.len() && !implied(l, ns, es[k as int]),
            GraphRefused::NotUp(k) => k < es.len() && !goes_up(es, height, k as int),
            GraphRefused::NotJoined { from, to } => {
                let (a, b) = (call_of(ns, from as int), call_of(ns, to as int));
                wanted(l, a, b) && last_of(ns, es, a, from as int) && first_of(ns, es, b, to as int)
                    && !runs_before(es, from as int, to as int)
            },
            GraphRefused::Changed => false,
        }
    }
}

/// `n` edges lead from node `x` to node `y`, one after the other.
#[verifier::opaque]
pub open spec fn path(es: Seq<GraphEdge>, x: int, y: int, n: nat) -> bool
    decreases n,
{
    if n == 0 {
        x == y
    } else {
        exists|k: int|
            0 <= k < es.len() && (#[trigger] es[k]).from == x && path(
                es,
                es[k].to as int,
                y,
                (n - 1) as nat,
            )
    }
}

/// Node `x` runs before node `y`: a path of one edge or more leads from one to the other.
#[verifier::opaque]
pub open spec fn runs_before(es: Seq<GraphEdge>, x: int, y: int) -> bool {
    exists|n: nat| n > 0 && path(es, x, y, n)
}

/// **What the check proves about the order**: where the order says that one call ends before
/// another starts, every node `x` of the first runs before every node `y` of the second.
///
/// A path may use a typed edge inside a library call. That such a call has ended when its last
/// nodes have is the vendor's word, as it is on one stream. Between two calls no edge is typed
/// ([`lemma_edge_between`]).
pub proof fn lemma_read_back_orders(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
    x: int,
    y: int,
)
    requires
        read_back_ok(calls, l, rb, height) && 0 <= x < rb.nodes@.len() && 0 <= y < rb.nodes@.len(),
        rb.nodes@[x].call matches Some(a) && rb.nodes@[y].call matches Some(b) && before(
            l,
            a as int,
            b as int,
        ),
    ensures
        runs_before(rb.edges@, x, y),
{
    let (a, b) = (call_of(rb.nodes@, x), call_of(rb.nodes@, y));
    lemma_order_shown(calls, l, rb, height, a, b);
    assert(shown(rb, a, b));
}

/// Every edge joins two nodes of the graph, and the call of each is one of `calls`. **Between two
/// calls the edge is a plain one, and the order puts the first call before the second.**
pub proof fn lemma_edge_between(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
    k: int,
)
    requires
        read_back_ok(calls, l, rb, height) && 0 <= k < rb.edges@.len(),
    ensures
        rb.edges@[k].from < rb.nodes@.len() && rb.edges@[k].to < rb.nodes@.len(),
        rb.nodes@[rb.edges@[k].from as int].call matches Some(a)
            && rb.nodes@[rb.edges@[k].to as int].call matches Some(b) && a < calls.len() && b
            < calls.len() && (a != b ==> !rb.edges@[k].typed && before(l, a as int, b as int)),
{
    let (ns, e) = (rb.nodes@, rb.edges@[k]);
    assert(edge_right(l, rb, k));
    assert(node_right(calls, ns[e.from as int]) && node_right(calls, ns[e.to as int]));
}

/// Every call has a node, a library call too.
pub proof fn lemma_has_node(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
    c: usize,
) -> (x: int)
    requires
        read_back_ok(calls, l, rb, height) && c < calls.len(),
    ensures
        0 <= x < rb.nodes@.len() && rb.nodes@[x].call == Some(c),
{
    let ns = rb.nodes@;
    assert(has_node(ns, ns.len() as int, c as int));
    let x = choose|x: int| 0 <= x < ns.len() && #[trigger] call_of(ns, x) == c;
    assert(node_right(calls, ns[x]));
    x
}

/// **What the check proves about a launch of ours**: the graph has exactly one node for it, which
/// starts what we launched with the bytes that we gave.
pub proof fn lemma_own_launch(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
    c: usize,
) -> (x: int)
    requires
        read_back_ok(calls, l, rb, height) && c < calls.len() && calls[c as int] is Kernel,
    ensures
        0 <= x < rb.nodes@.len() && rb.nodes@[x].call == Some(c),
        rb.nodes@[x].work matches NodeWork::Kernel { launch, params: Some(p) } && launch
            == calls[c as int]->launch && p@ == calls[c as int]->params@,
        forall|y: int|
            0 <= y < rb.nodes@.len() && (#[trigger] rb.nodes@[y]).call == Some(c) ==> y == x,
{
    let ns = rb.nodes@;
    let x = lemma_has_node(calls, l, rb, height, c);
    assert(node_right(calls, ns[x]));
    assert forall|y: int| 0 <= y < ns.len() && (#[trigger] ns[y]).call == Some(c) implies y
        == x by {
        assert(call_of(ns, y) == c && call_of(ns, x) == c);
        assert(alone(calls, ns, x) && alone(calls, ns, y));
    }
    x
}

/// Whether the three numbers are the same.
fn same_three(a: &[u32; 3], b: &[u32; 3]) -> (r: bool)
    ensures
        r <==> *a == *b,
{
    let r = a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    assert(r ==> *a =~= *b);
    r
}

/// Whether the two launches are the same.
fn same_launch(a: &LaunchShape, b: &LaunchShape) -> (r: bool)
    ensures
        r <==> *a == *b,
{
    a.func == b.func && a.shared == b.shared && same_three(&a.grid, &b.grid) && same_three(
        &a.block,
        &b.block,
    )
}

/// Whether [`library_node`] holds.
fn is_library_node(w: &NodeWork, workspace: &Option<LibWorkspace>) -> (r: bool)
    ensures
        r <==> library_node(*w, *workspace),
{
    match (w, workspace) {
        (NodeWork::Kernel { .. } | NodeWork::Unread, _) => true,
        (NodeWork::Memset { at, bytes, rows }, Some(s)) => *rows == 1 && *at >= s.at && *at - s.at
            <= s.bytes && *bytes <= s.bytes - (*at - s.at),
        _ => false,
    }
}

/// Whether [`node_right`] holds.
fn is_right(calls: &[GraphCall], x: &AddedNode) -> (r: bool)
    ensures
        r <==> node_right(calls@, *x),
{
    let Some(c) = x.call else {
        return false;
    };
    if c >= calls.len() {
        return false;
    }
    match (&calls[c], &x.work) {
        (
            GraphCall::Kernel { launch, params },
            NodeWork::Kernel { launch: read, params: Some(p) },
        ) => same_launch(read, launch) && same(p.as_slice(), params.as_slice()),
        (GraphCall::Lib { workspace }, w) => is_library_node(w, workspace),
        _ => false,
    }
}

/// Every node is right for its call.
spec fn all_right(calls: Seq<GraphCall>, ns: Seq<AddedNode>) -> bool {
    forall|x: int| 0 <= x < ns.len() ==> node_right(calls, #[trigger] ns[x])
}

/// Checks that every node is right for its call; else names the first that is not.
fn nodes_right(
    calls: &[GraphCall],
    Ghost(l): Ghost<Seq<LaneCall>>,
    rb: &GraphRead,
    Ghost(height): Ghost<Seq<usize>>,
) -> (r: Result<(), GraphRefused>)
    ensures
        r is Ok <==> all_right(calls@, rb.nodes@),
        r matches Err(why) ==> why.is_so(calls@, l, *rb, height),
{
    let mut x: usize = 0;
    while x < rb.nodes.len()
        invariant
            x <= rb.nodes@.len() && forall|z: int|
                0 <= z < x ==> node_right(calls@, #[trigger] rb.nodes@[z]),
        decreases rb.nodes@.len() - x,
    {
        if !is_right(calls, &rb.nodes[x]) {
            return Err(GraphRefused::Node(x));
        }
        x += 1;
    }
    Ok(())
}

/// The call of node `x`.
fn node_call(Ghost(calls): Ghost<Seq<GraphCall>>, ns: &[AddedNode], x: usize) -> (c: usize)
    requires
        x < ns@.len() && all_right(calls, ns@),
    ensures
        c == call_of(ns@, x as int) && c < calls.len(),
{
    assert(node_right(calls, ns@[x as int]));
    ns[x].call.unwrap_or(0)
}

/// `seen` says of each call whether one of the first `n` nodes is of it.
spec fn seen_right(ns: Seq<AddedNode>, n: int, seen: Seq<bool>) -> bool {
    forall|c: int| 0 <= c < seen.len() ==> (#[trigger] seen[c] <==> has_node(ns, n, c))
}

/// `seen` for one node more.
proof fn lemma_seen(ns: Seq<AddedNode>, n: int, seen: Seq<bool>)
    requires
        0 <= n < ns.len() && 0 <= call_of(ns, n) < seen.len() && seen_right(ns, n, seen),
    ensures
        seen_right(ns, n + 1, seen.update(call_of(ns, n), true)),
{
    let after = seen.update(call_of(ns, n), true);
    assert forall|c: int| 0 <= c < after.len() implies (#[trigger] after[c] <==> has_node(
        ns,
        n + 1,
        c,
    )) by {
        assert(has_node(ns, n, c) ==> has_node(ns, n + 1, c));
        assert(c == call_of(ns, n) ==> has_node(ns, n + 1, c));
        assert(seen[c] <==> has_node(ns, n, c));
    }
}

/// Checks [`one_each`]; else names the first node that is one too many, or the first call without a
/// node.
fn is_one_each(
    calls: &[GraphCall],
    Ghost(l): Ghost<Seq<LaneCall>>,
    rb: &GraphRead,
    Ghost(height): Ghost<Seq<usize>>,
) -> (r: Result<(), GraphRefused>)
    requires
        all_right(calls@, rb.nodes@),
    ensures
        r is Ok <==> one_each(calls@, rb.nodes@),
        r matches Err(why) ==> why.is_so(calls@, l, *rb, height),
{
    let ns = rb.nodes.as_slice();
    let mut seen: Vec<bool> = vec![false; calls.len()];
    let mut x: usize = 0;
    while x < ns.len()
        invariant
            x <= ns@.len() && ns@ == rb.nodes@ && all_right(calls@, ns@) && seen@.len()
                == calls@.len(),
            seen_right(ns@, x as int, seen@),
            forall|z: int| 0 <= z < x ==> #[trigger] alone(calls@, ns@, z),
        decreases ns@.len() - x,
    {
        let c = node_call(Ghost(calls@), ns, x);
        if seen[c] && !matches!(calls[c], GraphCall::Lib { .. }) {
            assert(!alone(calls@, ns@, x as int));
            return Err(GraphRefused::SecondNode(x));
        }
        proof {
            lemma_seen(ns@, x as int, seen@);
        }
        seen.set(c, true);
        x += 1;
    }
    let mut c: usize = 0;
    while c < calls.len()
        invariant
            c <= calls@.len() && ns@ == rb.nodes@ && seen@.len() == calls@.len() && seen_right(
                ns@,
                ns@.len() as int,
                seen@,
            ),
            forall|d: int| 0 <= d < c ==> #[trigger] has_node(ns@, ns@.len() as int, d),
        decreases calls@.len() - c,
    {
        if !seen[c] {
            return Err(GraphRefused::NoNode(c));
        }
        c += 1;
    }
    Ok(())
}

/// Whether [`has_edge`] holds.
fn finds_edge(es: &[GraphEdge], n: usize, x: usize, y: usize) -> (r: bool)
    requires
        n <= es@.len(),
    ensures
        r <==> has_edge(es@, n as int, x as int, y as int),
{
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n <= es@.len() && forall|j: int|
                0 <= j < k ==> !((#[trigger] es@[j]).from == x && es@[j].to == y),
        decreases n - k,
    {
        if es[k].from == x && es[k].to == y {
            return true;
        }
        k += 1;
    }
    false
}

/// Whether [`typed_right`] holds: the one place that looks at an edge's type.
fn typed_may_stand(Ghost(calls): Ghost<Seq<GraphCall>>, ns: &[AddedNode], e: GraphEdge) -> (r: bool)
    requires
        all_right(calls, ns@) && ends_there(ns@, e),
    ensures
        r <==> typed_right(ns@, e),
{
    !e.typed || node_call(Ghost(calls), ns, e.from) == node_call(Ghost(calls), ns, e.to)
}

/// Checks that every edge is right; else names the first that is not. The heights are checked after
/// all of them, because an edge against the order can close a cycle and is refused here for what it
/// is.
fn edges_right(
    Ghost(calls): Ghost<Seq<GraphCall>>,
    o: &LaneOrder,
    rb: &GraphRead,
    Ghost(height): Ghost<Seq<usize>>,
) -> (r: Result<(), GraphRefused>)
    requires
        o.wf() && calls.len() == o.view().len() && all_right(calls, rb.nodes@),
    ensures
        r is Ok <==> forall|k: int|
            0 <= k < rb.edges@.len() ==> #[trigger] edge_right(o.view(), *rb, k),
        r matches Err(why) ==> why.is_so(calls, o.view(), *rb, height),
{
    let (ns, es) = (rb.nodes.as_slice(), rb.edges.as_slice());
    let mut k: usize = 0;
    while k < es.len()
        invariant
            o.wf() && calls.len() == o.view().len() && all_right(calls, ns@),
            k <= es@.len() && ns@ == rb.nodes@ && es@ == rb.edges@,
            forall|j: int| 0 <= j < k ==> #[trigger] edge_right(o.view(), *rb, j),
        decreases es@.len() - k,
    {
        let e = es[k];
        if finds_edge(es, k, e.from, e.to) {
            assert(!edge_right(o.view(), *rb, k as int));
            return Err(GraphRefused::EdgeTwice(k));
        }
        if e.from >= ns.len() || e.to >= ns.len() {
            assert(!edge_right(o.view(), *rb, k as int));
            return Err(GraphRefused::NoEnds(k));
        }
        if !typed_may_stand(Ghost(calls), ns, e) {
            assert(!edge_right(o.view(), *rb, k as int));
            return Err(GraphRefused::TypedEdge(k));
        }
        let (a, b) = (node_call(Ghost(calls), ns, e.from), node_call(Ghost(calls), ns, e.to));
        if a != b && !o.is_before(a, b) {
            assert(!edge_right(o.view(), *rb, k as int));
            return Err(GraphRefused::NotImplied(k));
        }
        assert(edge_right(o.view(), *rb, k as int));
        k += 1;
    }
    Ok(())
}

/// Checks that every edge goes up in height; else names the first that does not.
fn edges_up(
    Ghost(calls): Ghost<Seq<GraphCall>>,
    Ghost(l): Ghost<Seq<LaneCall>>,
    rb: &GraphRead,
    height: &[usize],
) -> (r: Result<(), GraphRefused>)
    requires
        height@.len() == rb.nodes@.len() && all_there(rb.nodes@, rb.edges@),
    ensures
        r is Ok <==> forall|k: int|
            0 <= k < rb.edges@.len() ==> #[trigger] goes_up(rb.edges@, height@, k),
        r matches Err(why) ==> why.is_so(calls, l, *rb, height@),
{
    let mut k: usize = 0;
    while k < rb.edges.len()
        invariant
            k <= rb.edges@.len() && height@.len() == rb.nodes@.len() && all_there(
                rb.nodes@,
                rb.edges@,
            ),
            forall|j: int| 0 <= j < k ==> #[trigger] goes_up(rb.edges@, height@, j),
        decreases rb.edges@.len() - k,
    {
        let e = rb.edges[k];
        assert(ends_there(rb.nodes@, rb.edges@[k as int]));
        if height[e.from] >= height[e.to] {
            assert(!goes_up(rb.edges@, height@, k as int));
            return Err(GraphRefused::NotUp(k));
        }
        k += 1;
    }
    Ok(())
}

/// Every edge joins two nodes that are there.
spec fn all_there(ns: Seq<AddedNode>, es: Seq<GraphEdge>) -> bool {
    forall|k: int| 0 <= k < es.len() ==> ends_there(ns, #[trigger] es[k])
}

/// For each node, whether it is a last node of its call and whether it is a first one.
struct CallEnds {
    last: Vec<bool>,
    first: Vec<bool>,
}

/// `last` and `first` say of each node whether it is a last and whether it is a first node of its
/// call, judged by the first `n` edges.
spec fn ends_known(
    ns: Seq<AddedNode>,
    es: Seq<GraphEdge>,
    n: int,
    last: Seq<bool>,
    first: Seq<bool>,
) -> bool {
    &&& last.len() == ns.len() && first.len() == ns.len()
    &&& forall|x: int| 0 <= x < ns.len() ==> (#[trigger] last[x] <==> !goes_on(ns, es, n, x))
    &&& forall|x: int| 0 <= x < ns.len() ==> (#[trigger] first[x] <==> !comes_from(ns, es, n, x))
}

/// `last` and `first` for one edge more.
proof fn lemma_ends_known(
    ns: Seq<AddedNode>,
    es: Seq<GraphEdge>,
    n: int,
    last: Seq<bool>,
    first: Seq<bool>,
)
    requires
        0 <= n < es.len() && ends_there(ns, es[n]) && ends_known(ns, es, n, last, first),
    ensures
        inside(ns, es[n]) ==> ends_known(
            ns,
            es,
            n + 1,
            last.update(es[n].from as int, false),
            first.update(es[n].to as int, false),
        ),
        !inside(ns, es[n]) ==> ends_known(ns, es, n + 1, last, first),
{
    let (last2, first2) = if inside(ns, es[n]) {
        (last.update(es[n].from as int, false), first.update(es[n].to as int, false))
    } else {
        (last, first)
    };
    assert forall|x: int| 0 <= x < ns.len() implies (#[trigger] last2[x] <==> !goes_on(
        ns,
        es,
        n + 1,
        x,
    )) by {
        assert(last[x] <==> !goes_on(ns, es, n, x));
        assert(goes_on(ns, es, n, x) ==> goes_on(ns, es, n + 1, x));
        assert(es[n].from == x && inside(ns, es[n]) ==> goes_on(ns, es, n + 1, x));
    }
    assert forall|x: int| 0 <= x < ns.len() implies (#[trigger] first2[x] <==> !comes_from(
        ns,
        es,
        n + 1,
        x,
    )) by {
        assert(first[x] <==> !comes_from(ns, es, n, x));
        assert(comes_from(ns, es, n, x) ==> comes_from(ns, es, n + 1, x));
        assert(es[n].to == x && inside(ns, es[n]) ==> comes_from(ns, es, n + 1, x));
    }
}

/// Finds for each node whether it is a last node of its call and whether it is a first one.
fn ends(Ghost(calls): Ghost<Seq<GraphCall>>, ns: &[AddedNode], es: &[GraphEdge]) -> (r: CallEnds)
    requires
        all_right(calls, ns@) && all_there(ns@, es@),
    ensures
        ends_known(ns@, es@, es@.len() as int, r.last@, r.first@),
{
    let (mut last, mut first): (Vec<bool>, Vec<bool>) = (
        vec![true; ns.len()],
        vec![true; ns.len()],
    );
    let mut k: usize = 0;
    while k < es.len()
        invariant
            all_right(calls, ns@) && all_there(ns@, es@),
            k <= es@.len() && ends_known(ns@, es@, k as int, last@, first@),
        decreases es@.len() - k,
    {
        let e = es[k];
        assert(ends_there(ns@, es@[k as int]));
        proof {
            lemma_ends_known(ns@, es@, k as int, last@, first@);
        }
        if node_call(Ghost(calls), ns, e.from) == node_call(Ghost(calls), ns, e.to) {
            last.set(e.from, false);
            first.set(e.to, false);
        }
        k += 1;
    }
    CallEnds { last, first }
}

/// What the search for missing edges relies on: every node is right for its call, and `ends` says
/// which nodes are the ends of their calls.
spec fn ends_ready(calls: Seq<GraphCall>, rb: GraphRead, ends: CallEnds) -> bool {
    all_right(calls, rb.nodes@) && all_there(rb.nodes@, rb.edges@) && ends_known(
        rb.nodes@,
        rb.edges@,
        rb.edges@.len() as int,
        ends.last@,
        ends.first@,
    )
}

/// So many of `s` are false.
spec fn unseen(s: Seq<bool>) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        unseen(s.drop_last()) + if s.last() {
            0nat
        } else {
            1nat
        }
    }
}

/// One less.
proof fn lemma_unseen(s: Seq<bool>, i: int)
    requires
        0 <= i < s.len() && !s[i],
    ensures
        unseen(s.update(i, true)) + 1 == unseen(s),
    decreases s.len(),
{
    let t = s.update(i, true);
    if i == s.len() - 1 {
        assert(t.drop_last() =~= s.drop_last());
    } else {
        assert(t.drop_last() =~= s.drop_last().update(i, true));
        lemma_unseen(s.drop_last(), i);
    }
}

/// Edge `e` leaves node `x`, or a node that was reached from it.
spec fn goes_from(x: int, seen: Seq<bool>, e: GraphEdge) -> bool {
    e.from == x || seen[e.from as int]
}

/// Each node that `seen` has is reached from node `x`.
spec fn reached(es: Seq<GraphEdge>, x: int, seen: Seq<bool>) -> bool {
    forall|z: int| 0 <= z < seen.len() && #[trigger] seen[z] ==> runs_before(es, x, z)
}

/// One node more.
proof fn lemma_reached(es: Seq<GraphEdge>, x: int, seen: Seq<bool>, k: int)
    requires
        0 <= k < es.len() && es[k].from < seen.len() && es[k].to < seen.len() && reached(
            es,
            x,
            seen,
        ) && goes_from(x, seen, es[k]),
    ensures
        reached(es, x, seen.update(es[k].to as int, true)),
{
    lemma_edge_runs(es, k);
    if es[k].from != x {
        lemma_runs_on(es, x, es[k].from as int, es[k].to as int);
    }
}

/// When no edge leads out of what was reached, a path from there ends in it.
proof fn lemma_all_reached(es: Seq<GraphEdge>, x: int, seen: Seq<bool>, u: int, y: int, n: nat)
    requires
        forall|k: int|
            0 <= k < es.len() && goes_from(x, seen, #[trigger] es[k]) ==> seen[es[k].to as int],
        n > 0 && path(es, u, y, n) && (u == x || seen[u]),
    ensures
        seen[y],
    decreases n,
{
    reveal_with_fuel(path, 2);
    let k = choose|k: int|
        0 <= k < es.len() && (#[trigger] es[k]).from == u && path(
            es,
            es[k].to as int,
            y,
            (n - 1) as nat,
        );
    assert(goes_from(x, seen, es[k]));
    if n > 1 {
        lemma_all_reached(es, x, seen, es[k].to as int, y, (n - 1) as nat);
    }
}

/// So a node that `x` runs before was reached.
proof fn lemma_reaches(es: Seq<GraphEdge>, x: int, seen: Seq<bool>, y: int)
    requires
        forall|k: int|
            0 <= k < es.len() && goes_from(x, seen, #[trigger] es[k]) ==> seen[es[k].to as int],
        runs_before(es, x, y),
    ensures
        seen[y],
{
    reveal(runs_before);
    let n = choose|n: nat| n > 0 && path(es, x, y, n);
    lemma_all_reached(es, x, seen, x, y, n);
}

/// **Whether a path leads from node `x` to node `y`.** It takes every edge on from what was
/// reached, again and again until a round adds nothing. A vendor lists the edges about in the order
/// of the capture, so that is one round or two.
fn leads(Ghost(ns): Ghost<Seq<AddedNode>>, n: usize, es: &[GraphEdge], x: usize, y: usize) -> (r:
    bool)
    requires
        n == ns.len() && all_there(ns, es@) && x < n && y < n,
    ensures
        r <==> runs_before(es@, x as int, y as int),
{
    let mut seen: Vec<bool> = vec![false; n];
    loop
        invariant
            n == ns.len() && all_there(ns, es@) && x < n && y < n && seen@.len() == n && reached(
                es@,
                x as int,
                seen@,
            ),
        decreases unseen(seen@),
    {
        let ghost at = seen@;
        let mut more = false;
        let mut k: usize = 0;
        while k < es.len()
            invariant
                n == ns.len() && all_there(ns, es@) && x < n && seen@.len() == n && k <= es@.len()
                    && reached(es@, x as int, seen@),
                more ==> unseen(seen@) < unseen(at),
                !more ==> seen@ == at && forall|j: int|
                    0 <= j < k && goes_from(x as int, seen@, #[trigger] es@[j])
                        ==> seen@[es@[j].to as int],
            decreases es@.len() - k,
        {
            let e = es[k];
            assert(ends_there(ns, es@[k as int]));
            if (e.from == x || seen[e.from]) && !seen[e.to] {
                proof {
                    lemma_reached(es@, x as int, seen@, k as int);
                    lemma_unseen(seen@, e.to as int);
                }
                seen.set(e.to, true);
                more = true;
            }
            k += 1;
        }
        if seen[y] {
            return true;
        }
        if !more {
            proof {
                if runs_before(es@, x as int, y as int) {
                    lemma_reaches(es@, x as int, seen@, y as int);
                }
            }
            return false;
        }
    }
}

/// [`joined`]; else two nodes that no path joins.
fn is_joined(
    Ghost(calls): Ghost<Seq<GraphCall>>,
    Ghost(l): Ghost<Seq<LaneCall>>,
    rb: &GraphRead,
    Ghost(height): Ghost<Seq<usize>>,
    ends: &CallEnds,
    a: usize,
    b: usize,
) -> (r: Result<(), GraphRefused>)
    requires
        ends_ready(calls, *rb, *ends) && wanted(l, a as int, b as int),
    ensures
        r is Ok <==> joined(rb.nodes@, rb.edges@, a as int, b as int),
        r matches Err(why) ==> why.is_so(calls, l, *rb, height),
{
    let (ns, es) = (rb.nodes.as_slice(), rb.edges.as_slice());
    let mut x: usize = 0;
    while x < ns.len()
        invariant
            x <= ns@.len() && ns@ == rb.nodes@ && es@ == rb.edges@,
            ends_ready(calls, *rb, *ends) && wanted(l, a as int, b as int),
            forall|p: int, q: int|
                p < x && #[trigger] last_of(ns@, es@, a as int, p) && #[trigger] first_of(
                    ns@,
                    es@,
                    b as int,
                    q,
                ) ==> runs_before(es@, p, q),
        decreases ns@.len() - x,
    {
        if ends.last[x] && node_call(Ghost(calls), ns, x) == a {
            assert(last_of(ns@, es@, a as int, x as int));
            let mut y: usize = 0;
            while y < ns.len()
                invariant
                    x < ns@.len() && y <= ns@.len() && ns@ == rb.nodes@ && es@ == rb.edges@,
                    ends_ready(calls, *rb, *ends) && wanted(l, a as int, b as int) && last_of(
                        ns@,
                        es@,
                        a as int,
                        x as int,
                    ),
                    forall|q: int|
                        q < y && #[trigger] first_of(ns@, es@, b as int, q) ==> runs_before(
                            es@,
                            x as int,
                            q,
                        ),
                decreases ns@.len() - y,
            {
                if ends.first[y] && node_call(Ghost(calls), ns, y) == b {
                    assert(first_of(ns@, es@, b as int, y as int));
                    let edge = finds_edge(es, es.len(), x, y);
                    proof {
                        if edge {
                            lemma_edge_there(es@, x as int, y as int);
                        }
                    }
                    if !edge && !leads(Ghost(ns@), ns.len(), es, x, y) {
                        return Err(GraphRefused::NotJoined { from: x, to: y });
                    }
                }
                y += 1;
            }
        }
        x += 1;
    }
    Ok(())
}

/// The last call before `b` on its lane.
fn call_before(l: &[LaneCall], b: usize) -> (r: Option<usize>)
    requires
        b < l@.len(),
    ensures
        r matches Some(a) ==> lane_before(l@, a as int, b as int),
        forall|a: int| #[trigger]
            lane_before(l@, a, b as int) ==> r == Some(a as usize) && a <= usize::MAX,
{
    let mut a = b;
    while a > 0
        invariant
            a <= b < l@.len() && forall|m: int|
                a <= m < b ==> (#[trigger] l@[m]).lane != l@[b as int].lane,
        decreases a,
    {
        a -= 1;
        if l[a].lane == l[b].lane {
            return Some(a);
        }
    }
    None
}

/// [`joins_there`]; else two nodes that no path joins.
fn joins_into(
    Ghost(calls): Ghost<Seq<GraphCall>>,
    l: &[LaneCall],
    rb: &GraphRead,
    Ghost(height): Ghost<Seq<usize>>,
    ends: &CallEnds,
    b: usize,
) -> (r: Result<(), GraphRefused>)
    requires
        ends_ready(calls, *rb, *ends) && b < l@.len(),
    ensures
        r is Ok <==> joins_there(l@, *rb, b as int),
        r matches Err(why) ==> why.is_so(calls, l@, *rb, height),
{
    if let Some(a) = call_before(l, b) {
        is_joined(Ghost(calls), Ghost(l@), rb, Ghost(height), ends, a, b)?;
    }
    let after = l[b].after.as_slice();
    let mut k: usize = 0;
    while k < after.len()
        invariant
            ends_ready(calls, *rb, *ends) && b < l@.len() && k <= after@.len() && after@
                == l@[b as int].after@,
            forall|a: int| #[trigger]
                lane_before(l@, a, b as int) ==> joined(rb.nodes@, rb.edges@, a, b as int),
            forall|j: int|
                0 <= j < k && #[trigger] after@[j] < b ==> joined(
                    rb.nodes@,
                    rb.edges@,
                    after@[j] as int,
                    b as int,
                ),
        decreases after@.len() - k,
    {
        let a = after[k];
        if a < b {
            proof {
                lemma_wait_wanted(l@, k as int, b as int);
            }
            is_joined(Ghost(calls), Ghost(l@), rb, Ghost(height), ends, a, b)?;
        }
        k += 1;
    }
    proof {
        lemma_joins_there(l@, *rb, b as int);
    }
    Ok(())
}

/// The order asks for the edges of each wait for an earlier call.
proof fn lemma_wait_wanted(l: Seq<LaneCall>, k: int, b: int)
    requires
        0 <= b < l.len() && 0 <= k < l[b].after@.len() && l[b].after@[k] < b,
    ensures
        wanted(l, l[b].after@[k] as int, b),
{
    reveal(LaneCall::waits_for);
}

/// The lane's edge and those of the waits are all that the order asks for.
proof fn lemma_joins_there(l: Seq<LaneCall>, rb: GraphRead, b: int)
    requires
        0 <= b < l.len(),
        forall|a: int| #[trigger] lane_before(l, a, b) ==> joined(rb.nodes@, rb.edges@, a, b),
        forall|j: int|
            0 <= j < l[b].after@.len() && #[trigger] l[b].after@[j] < b ==> joined(
                rb.nodes@,
                rb.edges@,
                l[b].after@[j] as int,
                b,
            ),
    ensures
        joins_there(l, rb, b),
{
    reveal(LaneCall::waits_for);
}

/// Every way that the order asks for is there; else two nodes that no path joins.
fn all_joined(
    Ghost(calls): Ghost<Seq<GraphCall>>,
    l: &[LaneCall],
    rb: &GraphRead,
    Ghost(height): Ghost<Seq<usize>>,
) -> (r: Result<(), GraphRefused>)
    requires
        all_right(calls, rb.nodes@) && all_there(rb.nodes@, rb.edges@),
    ensures
        r is Ok <==> forall|b: int| 0 <= b < l@.len() ==> #[trigger] joins_there(l@, *rb, b),
        r matches Err(why) ==> why.is_so(calls, l@, *rb, height),
{
    let ends = ends(Ghost(calls), rb.nodes.as_slice(), rb.edges.as_slice());
    let mut b: usize = 0;
    while b < l.len()
        invariant
            b <= l@.len() && ends_ready(calls, *rb, ends) && forall|d: int|
                0 <= d < b ==> #[trigger] joins_there(l@, *rb, d),
        decreases l@.len() - b,
    {
        joins_into(Ghost(calls), l, rb, Ghost(height), &ends, b)?;
        b += 1;
    }
    Ok(())
}

/// **Whether the read-back is these calls in this order**, exactly; else the first rule that it
/// breaks.
///
/// Its time grows with the square of the graph's size: it searches all edges for each edge, and all
/// nodes for each call. A graph of 617 nodes takes about 1 ms. From about 3,300 nodes on, a device
/// initialization with 24 graphs spends over a second here: a plan that large needs its edges
/// sorted and its nodes grouped by call first.
pub fn check(calls: &[GraphCall], o: &LaneOrder, rb: &GraphRead, height: &[usize]) -> (r: Result<
    (),
    GraphRefused,
>)
    requires
        o.wf(),
    ensures
        r is Ok <==> read_back_ok(calls@, o.view(), *rb, height@),
        r matches Err(why) ==> why.is_so(calls@, o.view(), *rb, height@),
{
    if calls.len() != o.calls().len() {
        return Err(GraphRefused::Calls);
    }
    if height.len() != rb.nodes.len() {
        return Err(GraphRefused::Heights);
    }
    nodes_right(calls, Ghost(o.view()), rb, Ghost(height@))?;
    is_one_each(calls, Ghost(o.view()), rb, Ghost(height@))?;
    edges_right(Ghost(calls@), o, rb, Ghost(height@))?;
    proof {
        lemma_all_there(o.view(), *rb);
    }
    edges_up(Ghost(calls@), Ghost(o.view()), rb, height)?;
    all_joined(Ghost(calls@), o.calls(), rb, Ghost(height@))
}

/// Right edges have both ends in the graph.
proof fn lemma_all_there(l: Seq<LaneCall>, rb: GraphRead)
    requires
        forall|k: int| 0 <= k < rb.edges@.len() ==> #[trigger] edge_right(l, rb, k),
    ensures
        all_there(rb.nodes@, rb.edges@),
{
    assert forall|k: int| 0 <= k < rb.edges@.len() implies ends_there(
        rb.nodes@,
        #[trigger] rb.edges@[k],
    ) by {
        assert(edge_right(l, rb, k));
    }
}

/// A finished graph. **A change made after the graph was made does not show in a later read-back**,
/// so this type records whether there was one.
pub struct CapturedGraph {
    read: GraphRead,
    /// The nodes that it runs.
    runs: Ghost<Seq<AddedNode>>,
    changed: bool,
}

/// A graph that passed the check. No call changes one.
pub struct CheckedGraph {
    graph: CapturedGraph,
}

impl CapturedGraph {
    /// It runs what was read back, unless it was changed.
    #[verifier::type_invariant]
    spec fn as_read(&self) -> bool {
        !self.changed ==> self.runs@ == self.read.nodes@
    }

    /// What the vendor read back.
    pub closed spec fn read(&self) -> GraphRead {
        self.read
    }

    /// The nodes that it runs.
    pub closed spec fn runs(&self) -> Seq<AddedNode> {
        self.runs@
    }

    /// It was changed after it was made.
    pub closed spec fn changed(&self) -> bool {
        self.changed
    }

    /// A graph just made, with its read-back.
    pub fn made(read: GraphRead) -> (g: CapturedGraph)
        ensures
            g.read() == read && g.runs() == read.nodes@ && !g.changed(),
    {
        let ghost runs = read.nodes@;
        CapturedGraph { read, runs: Ghost(runs), changed: false }
    }

    /// Records that node `x` does something else from this call on.
    pub fn change(&mut self, Ghost(x): Ghost<int>, Ghost(to): Ghost<NodeWork>)
        ensures
            final(self).read() == old(self).read() && final(self).changed(),
            final(self).runs() == old(self).runs().update(
                x,
                AddedNode { work: to, ..old(self).runs()[x] },
            ),
    {
        self.changed = true;
        self.runs = Ghost(self.runs@.update(x, AddedNode { work: to, ..self.runs@[x] }));
    }

    /// **The graph as a checked one, exactly when nobody changed it and its read-back is right.**
    /// What it runs is then what was read back.
    pub fn accept(self, calls: &[GraphCall], o: &LaneOrder, height: &[usize]) -> (r: Result<
        CheckedGraph,
        GraphRefused,
    >)
        requires
            o.wf(),
        ensures
            r is Ok <==> !self.changed() && read_back_ok(calls@, o.view(), self.read(), height@),
            r matches Err(why) ==> if self.changed() {
                why is Changed
            } else {
                why.is_so(calls@, o.view(), self.read(), height@)
            },
            r matches Ok(g) ==> g.read() == self.read() && g.runs() == self.read().nodes@,
    {
        proof {
            use_type_invariant(&self);
        }
        if self.changed {
            return Err(GraphRefused::Changed);
        }
        check(calls, o, &self.read, height)?;
        Ok(CheckedGraph { graph: self })
    }
}

impl CheckedGraph {
    /// What the vendor read back.
    pub closed spec fn read(&self) -> GraphRead {
        self.graph.read()
    }

    /// The nodes that it runs.
    pub closed spec fn runs(&self) -> Seq<AddedNode> {
        self.graph.runs()
    }

    /// What the vendor read back.
    pub fn read_back(&self) -> (r: &GraphRead)
        ensures
            *r == self.read(),
    {
        &self.graph.read
    }
}

/// Every node of call `a` runs before every node of call `b`.
spec fn shown(rb: GraphRead, a: int, b: int) -> bool {
    forall|x: int, y: int|
        0 <= x < rb.nodes@.len() && 0 <= y < rb.nodes@.len() && #[trigger] call_of(rb.nodes@, x)
            == a && #[trigger] call_of(rb.nodes@, y) == b ==> runs_before(rb.edges@, x, y)
}

/// A path from `x` to `y` and one from `y` to `z` make a path from `x` to `z`.
proof fn lemma_path_on(es: Seq<GraphEdge>, x: int, y: int, z: int, n: nat, k: nat)
    requires
        path(es, x, y, n) && path(es, y, z, k),
    ensures
        path(es, x, z, n + k),
    decreases n,
{
    reveal_with_fuel(path, 2);
    if n > 0 {
        let j = choose|j: int|
            0 <= j < es.len() && (#[trigger] es[j]).from == x && path(
                es,
                es[j].to as int,
                y,
                (n - 1) as nat,
            );
        lemma_path_on(es, es[j].to as int, y, z, (n - 1) as nat, k);
        assert(path(es, es[j].to as int, z, (n + k - 1) as nat));
    }
}

/// The start of an edge runs before its end: one edge is a path.
pub proof fn lemma_edge_runs(es: Seq<GraphEdge>, k: int)
    requires
        0 <= k < es.len(),
    ensures
        runs_before(es, es[k].from as int, es[k].to as int),
{
    reveal_with_fuel(path, 2);
    reveal(runs_before);
    assert(path(es, es[k].to as int, es[k].to as int, 0));
    assert(path(es, es[k].from as int, es[k].to as int, 1));
}

/// An edge that [`finds_edge`] found is one.
proof fn lemma_edge_there(es: Seq<GraphEdge>, x: int, y: int)
    requires
        has_edge(es, es.len() as int, x, y),
    ensures
        runs_before(es, x, y),
{
    let k = choose|k: int| 0 <= k < es.len() && (#[trigger] es[k]).from == x && es[k].to == y;
    lemma_edge_runs(es, k);
}

/// `runs_before` goes on.
pub proof fn lemma_runs_on(es: Seq<GraphEdge>, x: int, y: int, z: int)
    requires
        runs_before(es, x, y) && runs_before(es, y, z),
    ensures
        runs_before(es, x, z),
{
    reveal(runs_before);
    let n = choose|n: nat| n > 0 && path(es, x, y, n);
    let k = choose|k: nat| k > 0 && path(es, y, z, k);
    lemma_path_on(es, x, y, z, n, k);
}

/// A last node of its call is reached from every node `x`: `x` itself, or one that `x` runs before.
proof fn lemma_to_last(l: Seq<LaneCall>, rb: GraphRead, height: Seq<usize>, x: int) -> (s: int)
    requires
        forall|k: int|
            0 <= k < rb.edges@.len() ==> #[trigger] edge_right(l, rb, k) && goes_up(
                rb.edges@,
                height,
                k,
            ),
        0 <= x < rb.nodes@.len(),
    ensures
        last_of(rb.nodes@, rb.edges@, call_of(rb.nodes@, x), s) && (s == x || runs_before(
            rb.edges@,
            x,
            s,
        )),
    decreases usize::MAX - height[x],
{
    let (ns, es) = (rb.nodes@, rb.edges@);
    if !goes_on(ns, es, es.len() as int, x) {
        x
    } else {
        let k = choose|k: int|
            0 <= k < es.len() && (#[trigger] es[k]).from == x && inside(ns, es[k]);
        assert(edge_right(l, rb, k));
        let m = es[k].to as int;
        lemma_edge_runs(es, k);
        let s = lemma_to_last(l, rb, height, m);
        if s != m {
            lemma_runs_on(es, x, m, s);
        }
        s
    }
}

/// Every node `y` is reached from a first node of its call: `y` itself, or one that runs before
/// `y`.
proof fn lemma_from_first(l: Seq<LaneCall>, rb: GraphRead, height: Seq<usize>, y: int) -> (s: int)
    requires
        forall|k: int|
            0 <= k < rb.edges@.len() ==> #[trigger] edge_right(l, rb, k) && goes_up(
                rb.edges@,
                height,
                k,
            ),
        0 <= y < rb.nodes@.len(),
    ensures
        first_of(rb.nodes@, rb.edges@, call_of(rb.nodes@, y), s) && (s == y || runs_before(
            rb.edges@,
            s,
            y,
        )),
    decreases height[y],
{
    let (ns, es) = (rb.nodes@, rb.edges@);
    if !comes_from(ns, es, es.len() as int, y) {
        y
    } else {
        let k = choose|k: int| 0 <= k < es.len() && (#[trigger] es[k]).to == y && inside(ns, es[k]);
        assert(edge_right(l, rb, k));
        let m = es[k].from as int;
        lemma_edge_runs(es, k);
        let s = lemma_from_first(l, rb, height, m);
        if s != m {
            lemma_runs_on(es, s, m, y);
        }
        s
    }
}

/// Where the order asks for a way, every node of the one call runs before every node of the other.
proof fn lemma_wanted_shown(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
    a: int,
    b: int,
)
    requires
        read_back_ok(calls, l, rb, height) && wanted(l, a, b),
    ensures
        shown(rb, a, b),
{
    let (ns, es) = (rb.nodes@, rb.edges@);
    assert(joins_there(l, rb, b));
    assert(joined(ns, es, a, b));
    assert forall|k: int| 0 <= k < es.len() implies #[trigger] edge_right(l, rb, k) && goes_up(
        es,
        height,
        k,
    ) by {
        assert(goes_up(es, height, k));
    }
    assert forall|x: int, y: int|
        0 <= x < ns.len() && 0 <= y < ns.len() && #[trigger] call_of(ns, x) == a
            && #[trigger] call_of(ns, y) == b implies runs_before(es, x, y) by {
        let s = lemma_to_last(l, rb, height, x);
        let f = lemma_from_first(l, rb, height, y);
        assert(runs_before(es, s, f));
        if s != x {
            lemma_runs_on(es, x, s, f);
        }
        if f != y {
            lemma_runs_on(es, x, f, y);
        }
    }
}

/// If call `a` runs before call `m` and `m` before `b`, then `a` runs before `b`, since `m` has a
/// node.
proof fn lemma_shown_on(rb: GraphRead, a: int, m: int, b: int)
    requires
        shown(rb, a, m) && shown(rb, m, b) && has_node(rb.nodes@, rb.nodes@.len() as int, m),
    ensures
        shown(rb, a, b),
{
    let ns = rb.nodes@;
    let z = choose|z: int| 0 <= z < ns.len() && #[trigger] call_of(ns, z) == m;
    assert forall|x: int, y: int|
        0 <= x < ns.len() && 0 <= y < ns.len() && #[trigger] call_of(ns, x) == a
            && #[trigger] call_of(ns, y) == b implies runs_before(rb.edges@, x, y) by {
        lemma_runs_on(rb.edges@, x, z, y);
    }
}

/// Of two calls on one lane, every node of the earlier one runs before every node of the later one,
/// through the calls between them.
proof fn lemma_lane_shown(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
    a: int,
    b: int,
)
    requires
        read_back_ok(calls, l, rb, height) && 0 <= a < b < l.len() && l[a].lane == l[b].lane,
    ensures
        shown(rb, a, b),
    decreases b - a,
{
    if lane_before(l, a, b) {
        lemma_wanted_shown(calls, l, rb, height, a, b);
    } else {
        let m = choose|m: int| a < m < b && (#[trigger] l[m]).lane == l[b].lane;
        lemma_lane_shown(calls, l, rb, height, a, m);
        lemma_lane_shown(calls, l, rb, height, m, b);
        assert(has_node(rb.nodes@, rb.nodes@.len() as int, m));
        lemma_shown_on(rb, a, m, b);
    }
}

/// Where call `a` ends before call `b` starts, over any number of steps, every node of `a` runs
/// before every node of `b`.
proof fn lemma_order_shown(
    calls: Seq<GraphCall>,
    l: Seq<LaneCall>,
    rb: GraphRead,
    height: Seq<usize>,
    a: int,
    b: int,
)
    requires
        read_back_ok(calls, l, rb, height) && before(l, a, b),
    ensures
        shown(rb, a, b),
    decreases b - a,
{
    reveal_with_fuel(before, 2);
    let m = if directly_before(l, a, b) {
        a
    } else {
        choose|m: int| a < m < b && before(l, a, m) && #[trigger] directly_before(l, m, b)
    };
    if l[m].lane == l[b].lane {
        lemma_lane_shown(calls, l, rb, height, m, b);
    } else {
        lemma_wanted_shown(calls, l, rb, height, m, b);
    }
    if m != a {
        lemma_order_shown(calls, l, rb, height, a, m);
        assert(has_node(rb.nodes@, rb.nodes@.len() as int, m));
        lemma_shown_on(rb, a, m, b);
    }
}

} // verus!
#[cfg(test)]
#[path = "order_tests.rs"]
mod tests;
