//! **What stands between the driver and the check of a captured graph** ([`super::order`]), on both
//! sides: the driver's nodes and edges put into the words of the check ([`read_back`]), and the
//! calls that they are held against ([`expected`]).
//!
//! A wrong word here would let the check judge a graph that the driver did not say. So Verus proves
//! that every node and edge of the driver's is there, in its order, each with what the driver said
//! of it. Plain code makes the calls and hands their answers over; that it hands over what the
//! driver gave is trusted.
use super::order::{AddedNode, GraphCall, GraphEdge, GraphRead, LaunchShape, LibWorkspace, NodeWork};
use crate::backend::{
    REFUSED_COLD_COMM, REFUSED_COMM, REFUSED_KERNEL, REFUSED_KERNEL_SIZES, UNKNOWN_KERNEL,
};
use coral_collections::same::same;
use coral_driver_ffi::{EdgeInfo, EdgeType, LibNode, NodeInfo, NodeKind, NODE_TYPE_EMPTY};
use vstd::prelude::*;

pub use enums::CallGiven;

/// The enum with fields, apart so the lint exception below covers only Verus's generated accessors.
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

/// What a capture is given for one call, and what the plain code found of it.
#[derive(Debug)]
pub enum CallGiven<'a> {
    /// A launch of ours.
    Launch {
        /// This GPU's handle loaded the kernel.
        own: bool,
        /// The sizes of the kernel's parameters, as it was registered; none if it is not known.
        takes: Option<Vec<usize>>,
        /// The sizes that the arguments were packed for.
        sizes: &'a [usize],
        /// What it starts, if the kernel is known.
        starts: Option<LaunchShape>,
        /// All its parameter bytes, padding too.
        params: Vec<u8>,
    },
    /// A product, with the workspace that we gave it; one of no bytes is none.
    Product {
        /// The workspace.
        workspace: LibWorkspace,
    },
    /// A collective.
    Collective {
        /// Its communicator is this GPU's.
        own: bool,
        /// A plain call opened what it needs.
        opened: bool,
    },
}

} // verus!
}

verus! {

/// What the driver says of one node.
#[derive(Clone, Debug)]
pub struct NodeSaid {
    /// Its kind, its call and what it starts.
    pub info: NodeInfo,
    /// The parameter bytes, where they were asked for ([`asks_params`]) and could be read.
    pub params: Option<Vec<u8>>,
}

// ---------------------------------------------------------------- the driver's side
/// A number of the driver's as a place in a list; one that is too large is behind every list.
pub closed spec fn placed(x: u64) -> usize {
    if x <= usize::MAX {
        x as usize
    } else {
        usize::MAX
    }
}

fn place(x: u64) -> (r: usize)
    ensures
        r == placed(x),
{
    if x <= usize::MAX as u64 {
        x as usize
    } else {
        usize::MAX
    }
}

/// Whether the node is of a launch of ours, by the call that added it.
pub closed spec fn is_ours(calls: Seq<GraphCall>, n: NodeInfo) -> bool {
    n.call matches Some(c) && placed(c) < calls.len() && calls[placed(c) as int] is Kernel
}

fn ours(calls: &[GraphCall], n: &NodeInfo) -> (r: bool)
    ensures
        r == is_ours(calls@, *n),
{
    match n.call {
        Some(c) => {
            let c = place(c);
            c < calls.len() && matches!(calls[c], GraphCall::Kernel { .. })
        },
        None => false,
    }
}

/// Whether the driver is asked for the node's parameter bytes: for a kernel of a launch of ours
/// alone.
pub fn asks_params(calls: &[GraphCall], n: &NodeInfo) -> (r: bool)
    ensures
        r == (n.kind is Kernel && is_ours(calls@, *n)),
{
    matches!(n.kind, NodeKind::Kernel) && ours(calls, n)
}

/// A launch of all zeros, which no launch of ours is: that of a library's kernel, whose own shape
/// is the library's affair.
pub closed spec fn is_blank(l: LaunchShape) -> bool {
    &&& l.func == 0 && l.shared == 0
    &&& forall|i: int| 0 <= i < 3 ==> #[trigger] l.grid@[i] == 0
    &&& forall|i: int| 0 <= i < 3 ==> #[trigger] l.block@[i] == 0
}

/// **What a node of a library call becomes.** A fill keeps its place, bytes and rows. On a driver
/// that reads `every` node, one that it left unread is none that may be there.
pub closed spec fn library_shown(what: LibNode, every: bool, w: NodeWork) -> bool {
    match what {
        LibNode::Kernel => w matches NodeWork::Kernel { launch, params } && is_blank(launch)
            && params is None,
        LibNode::Memset { at, bytes, rows } => w == (NodeWork::Memset { at, bytes, rows }),
        LibNode::Other(code) => if code == NODE_TYPE_EMPTY {
            w is Empty
        } else {
            w is Other
        },
        LibNode::Unread => if every {
            w is Other
        } else {
            w is Unread
        },
    }
}

fn library_work(what: LibNode, every: bool) -> (w: NodeWork)
    ensures
        library_shown(what, every, w),
{
    match what {
        LibNode::Kernel => {
            let launch = LaunchShape { func: 0, grid: [0;3], block: [0;3], shared: 0 };
            NodeWork::Kernel { launch, params: None }
        },
        LibNode::Memset { at, bytes, rows } => NodeWork::Memset { at, bytes, rows },
        LibNode::Other(code) => if code == NODE_TYPE_EMPTY {
            NodeWork::Empty
        } else {
            NodeWork::Other
        },
        LibNode::Unread => if every {
            NodeWork::Other
        } else {
            NodeWork::Unread
        },
    }
}

/// **What the check is shown of the node `n`**: its call; of a launch of ours the driver's
/// function, grid, block, shared bytes and parameter bytes, none where they could not be read; of a
/// library's node [`library_shown`]; of every other one that it is something else.
pub closed spec fn node_shown(
    calls: Seq<GraphCall>,
    every: bool,
    n: NodeSaid,
    x: AddedNode,
) -> bool {
    &&& match n.info.call {
        Some(c) => x.call == Some(placed(c)),
        None => x.call is None,
    }
    &&& match n.info.kind {
        NodeKind::Kernel => if is_ours(calls, n.info) {
            x.work matches NodeWork::Kernel { launch, params } && launch.func == n.info.func
                && launch.grid == n.info.grid && launch.block == n.info.block && launch.shared
                == n.info.shared_mem && params == n.params
        } else {
            x.work is Other
        },
        NodeKind::Lib(what) => library_shown(what, every, x.work),
        NodeKind::Memcpy | NodeKind::Memset | NodeKind::Event => x.work is Other,
    }
}

#[allow(clippy::manual_map, reason = "Verus says nothing here of what a function given to `map` gives back")]
fn shown_node(calls: &[GraphCall], every: bool, n: NodeSaid) -> (x: AddedNode)
    ensures
        node_shown(calls@, every, n, x),
{
    let info = n.info;
    let call = match info.call {
        Some(c) => Some(place(c)),
        None => None,
    };
    let work = match info.kind {
        NodeKind::Kernel => if ours(calls, &info) {
            let launch = LaunchShape {
                func: info.func,
                grid: info.grid,
                block: info.block,
                shared: info.shared_mem,
            };
            NodeWork::Kernel { launch, params: n.params }
        } else {
            NodeWork::Other
        },
        NodeKind::Lib(what) => library_work(what, every),
        NodeKind::Memcpy | NodeKind::Memset | NodeKind::Event => NodeWork::Other,
    };
    AddedNode { call, work }
}

/// What the check is shown of an edge: its ends, and whether it has a port.
pub closed spec fn edge_shown(e: EdgeInfo, x: GraphEdge) -> bool {
    x.from == placed(e.from) && x.to == placed(e.to) && x.typed == (e.kind is Programmatic)
}

/// **`read` is what the driver said**: as many nodes and edges, in its order, each as
/// [`node_shown`] and [`edge_shown`] have it.
pub closed spec fn is_said(
    calls: Seq<GraphCall>,
    every: bool,
    nodes: Seq<NodeSaid>,
    edges: Seq<EdgeInfo>,
    read: GraphRead,
) -> bool {
    &&& read.nodes@.len() == nodes.len() && read.edges@.len() == edges.len()
    &&& forall|i: int|
        0 <= i < nodes.len() ==> node_shown(calls, every, nodes[i], #[trigger] read.nodes@[i])
    &&& forall|k: int| 0 <= k < edges.len() ==> edge_shown(edges[k], #[trigger] read.edges@[k])
}

/// **The driver's `nodes` and `edges` in the words of the check**, which holds them against
/// `calls`. `every`: this driver says of each node of a library call what it does.
pub fn read_back(
    calls: &[GraphCall],
    every: bool,
    nodes: Vec<NodeSaid>,
    edges: Vec<EdgeInfo>,
) -> (read: GraphRead)
    ensures
        is_said(calls@, every, nodes@, edges@, read),
{
    let ghost said = nodes@;
    let ghost joins = edges@;
    let mut out: Vec<AddedNode> = Vec::new();
    for n in it: nodes
        invariant
            said == nodes@ && out@.len() == it.index@,
            forall|i: int|
                0 <= i < out@.len() ==> node_shown(calls@, every, said[i], #[trigger] out@[i]),
    {
        out.push(shown_node(calls, every, n));
    }
    let mut ends: Vec<GraphEdge> = Vec::new();
    for e in it: edges
        invariant
            joins == edges@ && ends@.len() == it.index@,
            forall|k: int| 0 <= k < ends@.len() ==> edge_shown(joins[k], #[trigger] ends@[k]),
    {
        let typed = match e.kind {
            EdgeType::Plain => false,
            EdgeType::Programmatic => true,
        };
        ends.push(GraphEdge { from: place(e.from), to: place(e.to), typed });
    }
    GraphRead { nodes: out, edges: ends }
}

/// **A launch that the check finds in the graph is one that the driver said**: where a node is
/// shown with a launch and its bytes, the driver gave a kernel with that function, grid, block and
/// shared memory, and those very bytes.
pub proof fn lemma_a_launch_is_the_drivers(
    calls: Seq<GraphCall>,
    every: bool,
    nodes: Seq<NodeSaid>,
    edges: Seq<EdgeInfo>,
    read: GraphRead,
    x: int,
)
    requires
        is_said(calls, every, nodes, edges, read),
        0 <= x < read.nodes@.len(),
        read.nodes@[x].work matches NodeWork::Kernel { params, .. } && params is Some,
    ensures
        x < nodes.len(),
        nodes[x].info.kind is Kernel,
        read.nodes@[x].work matches NodeWork::Kernel { launch, params } && launch.func
            == nodes[x].info.func && launch.grid == nodes[x].info.grid && launch.block
            == nodes[x].info.block && launch.shared == nodes[x].info.shared_mem && params
            == nodes[x].params,
{
    assert(node_shown(calls, every, nodes[x], read.nodes@[x]));
}

// ---------------------------------------------------------------- the calls' side
/// Why the call is refused before the capture opens, by the first that is wrong.
pub closed spec fn call_refused(c: CallGiven) -> Option<i32> {
    match c {
        CallGiven::Launch { own, takes, sizes, starts, params: _ } => if !own {
            Some(REFUSED_KERNEL)
        } else if !(takes matches Some(t) && t@ == sizes@) {
            Some(REFUSED_KERNEL_SIZES)
        } else if starts is None {
            Some(UNKNOWN_KERNEL)
        } else {
            None
        },
        CallGiven::Product { .. } => None,
        CallGiven::Collective { own, opened } => if !own {
            Some(REFUSED_COMM)
        } else if !opened {
            Some(REFUSED_COLD_COMM)
        } else {
            None
        },
    }
}

/// What the graph has to hold for the call.
pub closed spec fn call_expected(c: CallGiven, g: GraphCall) -> bool {
    match c {
        CallGiven::Launch { starts, params, .. } => g matches GraphCall::Kernel {
            launch,
            params: bytes,
        } && starts == Some(launch) && bytes == params,
        CallGiven::Product { workspace } => g matches GraphCall::Lib { workspace: w } && w == (
        if workspace.bytes > 0 {
            Some(workspace)
        } else {
            None
        }),
        CallGiven::Collective { .. } => g matches GraphCall::Lib { workspace: w } && w is None,
    }
}

/// **`calls` are what the first of `given` ask for**, one for each, in their order, and none of
/// these is refused.
pub closed spec fn are_expected(given: Seq<CallGiven>, calls: Seq<GraphCall>) -> bool {
    &&& calls.len() <= given.len()
    &&& forall|i: int|
        0 <= i < calls.len() ==> call_refused(#[trigger] given[i]) is None && call_expected(
            given[i],
            calls[i],
        )
}

proof fn lemma_one_more_expected(given: Seq<CallGiven>, calls: Seq<GraphCall>, g: GraphCall)
    requires
        are_expected(given, calls),
        calls.len() < given.len(),
        call_refused(given[calls.len() as int]) is None,
        call_expected(given[calls.len() as int], g),
    ensures
        are_expected(given, calls.push(g)),
{
    let next = calls.push(g);
    assert forall|i: int| 0 <= i < next.len() implies call_refused(#[trigger] given[i]) is None
        && call_expected(given[i], next[i]) by {
        if i < calls.len() {
            assert(next[i] == calls[i]);
        }
    }
}

/// The code of a refusal of call `i`: the kind times 1,000, less the call's number, of which 999
/// stands for each larger one.
pub closed spec fn code_at(kind: i32, i: int) -> int {
    kind * 1000 - (if i < 999 {
        i
    } else {
        999
    })
}

/// Call `i` is the first that is refused.
pub closed spec fn first_refused(given: Seq<CallGiven>, i: int) -> bool {
    &&& 0 <= i < given.len() && call_refused(given[i]) is Some
    &&& forall|j: int| 0 <= j < i ==> call_refused(#[trigger] given[j]) is None
}

/// One call, or the kind of its refusal.
fn expected_call(c: CallGiven) -> (r: Result<GraphCall, i32>)
    ensures
        r matches Ok(g) ==> call_refused(c) is None && call_expected(c, g),
        r matches Err(kind) ==> call_refused(c) == Some(kind) && -1000 < kind < 0,
{
    match c {
        CallGiven::Launch { own, takes, sizes, starts, params } => {
            if !own {
                return Err(REFUSED_KERNEL);
            }
            match &takes {
                Some(t) => if !same(t.as_slice(), sizes) {
                    return Err(REFUSED_KERNEL_SIZES);
                },
                None => return Err(REFUSED_KERNEL_SIZES),
            }
            match starts {
                Some(launch) => Ok(GraphCall::Kernel { launch, params }),
                None => Err(UNKNOWN_KERNEL),
            }
        },
        CallGiven::Product { workspace } => {
            let workspace = if workspace.bytes > 0 {
                Some(workspace)
            } else {
                None
            };
            Ok(GraphCall::Lib { workspace })
        },
        CallGiven::Collective { own, opened } => if !own {
            Err(REFUSED_COMM)
        } else if !opened {
            Err(REFUSED_COLD_COMM)
        } else {
            Ok(GraphCall::Lib { workspace: None })
        },
    }
}

/// **The calls that a graph is held against**, one for each that is given, in their order; or the
/// code of the first that is refused (`code_at`), for which nothing is captured.
pub fn expected(given: Vec<CallGiven>) -> (r: Result<Vec<GraphCall>, i32>)
    ensures
        match r {
            Ok(calls) => calls@.len() == given@.len() && are_expected(given@, calls@),
            Err(code) => exists|i: int| #[trigger]
                first_refused(given@, i) && code == code_at(call_refused(given@[i])->0, i),
        },
{
    let ghost all = given@;
    let mut out: Vec<GraphCall> = Vec::new();
    for c in it: given
        invariant
            all == given@ && out@.len() == it.index@,
            are_expected(all, out@),
    {
        let ghost at = out@.len() as int;
        assert(c == all[at]);
        match expected_call(c) {
            Ok(g) => {
                proof {
                    lemma_one_more_expected(all, out@, g);
                }
                out.push(g);
            },
            Err(kind) => {
                let i = if out.len() < 999 {
                    out.len() as i32
                } else {
                    999
                };
                assert(first_refused(all, at));
                return Err(kind * 1000 - i);
            },
        }
    }
    Ok(out)
}

} // verus!
