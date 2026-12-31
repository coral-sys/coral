//! **Stream capture and graph replay in the recording fake**: a stream between `begin` and `end` of
//! a capture adds a node for each kernel launch (its function, grid, block and shared bytes) and
//! two library nodes for each hipBLASLt product (for a cuBLASLt one the nodes that [`crate::cuda`]
//! says), instead of running or recording it; the capture's graph lists its nodes, their kinds,
//! their order as plain edges (each node behind what its stream stands behind, and RCCL's own
//! order, `edges`) and each kernel node's parameters, so the runtime's read-back and the backend's
//! capture check run on it.
//!
//! **A capture of several lines** forks and joins by events, as cuda.h and hip_runtime_api.h say.
//! An event that is recorded on a stream of a capture holds the nodes that the stream stands
//! behind, and is no event of the GPU. A stream that waits for it stands behind these nodes too,
//! and comes into the capture if it was in none. Refused, each by the vendors' own code: such a
//! wait by a stream of another capture (902), an end asked of a stream that did not begin the
//! capture (903), and an end with a line that is not joined to it (904). Nothing of this was asked
//! of a card yet but the fork and join of a whole step on H100s. A replay runs the nodes in the
//! order in which they were captured, or, once [`second_line_first`] was called, as late a one as
//! the edges allow, so that a wait that is left out gives other bytes.
//!
//! Copies are the runtime's to refuse. A launch of the instantiated graph replays its nodes:
//! each kernel node is recorded as a launch on the launching stream and each library product
//! counted, as a call-by- call record would have done. Copies are refused inside a capture by the
//! runtime, so a graph holds none.
use std::collections::BTreeMap;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use coral_driver_ffi::Handle;

use crate::cuda::LibNode;
use crate::faults::{fails, Call as Fault, FAILED};
use crate::recorder::{launched, push, Call, Matmul};

/// `hipGraphNodeTypeKernel` and `CU_GRAPH_NODE_TYPE_KERNEL`.
const NODE_KERNEL: c_int = 0;
/// The argument array of a kernel node with no argument kept: no slot is readable (every pointer
/// null), but the array is there.
static NO_ARGS: [usize; 64] = [0; 64];

/// One node of a captured graph.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    /// The kernel's function handle. For a library node it is 0, or a made-up one of no loaded
    /// function (`LibNode::launch`).
    pub(crate) func: u64,
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) shared: u32,
    /// The cluster of blocks that the launch asked for.
    pub(crate) cluster: Option<[u32; 3]>,
    /// A kernel node's arguments as the launch passed them, one slot each at its registered size
    /// ([`register_params`]); empty when the kernel's sizes were not registered.
    args: Vec<Box<[u8]>>,
    /// The argument array the node's parameters point at: each slot's address in `args`.
    table: Box<[usize]>,
    /// The collective a captured RCCL call made (on the first of its library nodes): a replay
    /// issues it again.
    coll: Option<crate::rccl::Coll>,
    /// The product a captured hipBLASLt or cuBLASLt call made (on the first of its library nodes):
    /// a replay runs it again.
    pub(crate) matmul: Option<Matmul>,
    /// What a cuBLASLt node is ([`crate::cuda`]); none for every other node.
    pub(crate) cublaslt: Option<LibNode>,
    /// The nodes that it waits for, by their places in the graph: what its stream stood behind.
    /// Shared, for each replay takes a copy of the node.
    after: std::sync::Arc<[usize]>,
}

/// Where a stream stands in a capture, or stood when an event was recorded on it: the graph, and
/// the nodes that the next one waits for.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Line {
    graph: u64,
    behind: Vec<usize>,
}

/// **The cluster of blocks that a kernel was built for.** Its blocks wait for each other and share
/// their memory, so in no cluster, or in another one, it computes wrong numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cluster {
    /// Its blocks along x, y and z.
    pub shape: [u32; 3],
    /// The binary itself has the shape (`__cluster_dims__`), and the driver says so of it. `false`:
    /// the kernel's maker gives it at each launch, as DeepGEMM does, and the driver knows of none.
    pub compiled: bool,
}

/// What a test says of a kernel before it is loaded.
#[derive(Clone)]
struct Kernel {
    /// The size of each parameter.
    sizes: Vec<usize>,
    cluster: Option<Cluster>,
}

/// The kernels registered for each symbol and not yet bound to a loaded function, in order, and the
/// last one bound ([`register_params`]).
static PARAMS: Mutex<BTreeMap<(Option<c_int>, String), Pending>> = Mutex::new(BTreeMap::new());
/// A symbol's kernels waiting for loads, in order, and the last one bound.
type Pending = (std::collections::VecDeque<Kernel>, Option<Kernel>);
/// Each function handle's kernel, bound when the fake's `module_get_function` made it.
static FUNCS: Mutex<BTreeMap<u64, Kernel>> = Mutex::new(BTreeMap::new());

/// **The next kernel loaded under `symbol` takes parameters of these sizes** (its manifest's `abi`
/// lines): a captured launch of it keeps a copy of each argument, which the node's parameters then
/// point at, as the vendor's do. Without it a captured node has no readable arguments and the
/// runtime's parameter read-back refuses it. One symbol can name several kernels of different
/// parameters (specializations in separate code objects), so registrations bind to loads in order:
/// register each kernel just before it is loaded, or all of them in their load order. A load with
/// nothing registered since takes the symbol's last sizes.
pub fn register_params(symbol: &str, sizes: &[usize]) {
    register(
        None,
        symbol,
        Kernel {
            sizes: sizes.to_vec(),
            cluster: None,
        },
    );
}

/// [`register_params`] of a kernel that was built for a cluster, for the loads on GPU `device`
/// alone or on every one. The fake NVIDIA driver ([`crate::cuda`]) takes no launch of it but in
/// that cluster.
pub fn register_clustered(device: Option<c_int>, symbol: &str, sizes: &[usize], cluster: Cluster) {
    register(
        device,
        symbol,
        Kernel {
            sizes: sizes.to_vec(),
            cluster: Some(cluster),
        },
    );
}

/// [`register_params`] for the loads on GPU `device` alone: two GPUs that load at the same time,
/// each from a thread of its own, keep their orders apart.
pub fn register_params_on(device: c_int, symbol: &str, sizes: &[usize]) {
    register(
        Some(device),
        symbol,
        Kernel {
            sizes: sizes.to_vec(),
            cluster: None,
        },
    );
}

/// **No kernel is registered for GPU `device` alone any more.** A device initialization that is
/// refused loads nothing, so what it registered would wait for the next device initialization's
/// loads: other kernels of the same symbols, whose arguments would be kept at the wrong sizes.
pub fn forget_params_on(device: c_int) {
    if let Ok(mut m) = PARAMS.lock() {
        m.retain(|(on, _), _| *on != Some(device));
    }
}

fn register(device: Option<c_int>, symbol: &str, kernel: Kernel) {
    if let Ok(mut m) = PARAMS.lock() {
        m.entry((device, symbol.to_string()))
            .or_default()
            .0
            .push_back(kernel);
    }
}

/// The fake's function handle `func` is a load of `symbol`: it takes the symbol's next sizes
/// registered for the thread's current GPU, or for every GPU.
pub(crate) fn name_function(func: u64, symbol: String) {
    crate::bodies::name(func, &symbol);
    let here = Some(crate::test_support::current_device());
    let kernel = PARAMS.lock().ok().and_then(|mut m| {
        let device = if m.contains_key(&(here, symbol.clone())) {
            here
        } else {
            None
        };
        let e = m.get_mut(&(device, symbol))?;
        if let Some(next) = e.0.pop_front() {
            e.1 = Some(next);
        }
        e.1.clone()
    });
    if let (Some(kernel), Ok(mut f)) = (kernel, FUNCS.lock()) {
        f.insert(func, kernel);
    }
}

/// The parameter sizes of function `func`, once it was loaded with registered ones.
pub(crate) fn sizes_of(func: u64) -> Option<Vec<usize>> {
    Some(FUNCS.lock().ok()?.get(&func)?.sizes.clone())
}

/// The cluster that function `func` was built for, if it was loaded as such a kernel
/// ([`register_clustered`]).
pub(crate) fn cluster_of(func: u64) -> Option<Cluster> {
    FUNCS.lock().ok()?.get(&func)?.cluster
}

/// The arguments of a launch of `func` from the vendor's argument array `params`, at the registered
/// sizes.
pub(crate) fn arguments(func: u64, params: *mut Handle) -> Vec<Box<[u8]>> {
    let Some(sizes) = sizes_of(func).filter(|_| !params.is_null()) else {
        return vec![];
    };
    sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            // SAFETY: the runtime passes one pointer per parameter of the kernel, each to that parameter's bytes, at
            // the sizes registered from the kernel's own manifest (the runtime refuses a launch of other sizes).
            let p = unsafe { *params.add(i) };
            if p.is_null() {
                vec![0u8; n].into_boxed_slice()
            } else {
                // SAFETY: as above, `n` readable bytes.
                unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) }
                    .to_vec()
                    .into_boxed_slice()
            }
        })
        .collect()
}

#[derive(Default)]
struct Graphs {
    /// Where each capturing stream stands.
    capturing: BTreeMap<u64, Line>,
    /// The stream that began each capture that goes on, by its graph.
    began: BTreeMap<u64, u64>,
    /// What each event holds that was last recorded inside a capture.
    events: BTreeMap<u64, Line>,
    /// Every graph's nodes, by graph handle; node handles are `graph * 4096 + index + 1`.
    nodes: BTreeMap<u64, Vec<Node>>,
    /// Each executable's graph.
    execs: BTreeMap<u64, u64>,
    /// The capturing streams whose capture a library's call has voided ([`void`]).
    voided: std::collections::BTreeSet<u64>,
    /// The edges taken out of each graph ([`remove_edges`]), as node handles.
    gone: BTreeMap<u64, std::collections::BTreeSet<(u64, u64)>>,
    /// The edges that go once an executable is made of the graph ([`BadRemoval::Later`]).
    later: BTreeMap<u64, (u64, u64)>,
    /// The captured graphs that were not destroyed yet: what an executable is made of.
    templates: std::collections::BTreeSet<u64>,
}

static GRAPHS: Mutex<Graphs> = Mutex::new(Graphs {
    capturing: BTreeMap::new(),
    began: BTreeMap::new(),
    events: BTreeMap::new(),
    nodes: BTreeMap::new(),
    execs: BTreeMap::new(),
    voided: std::collections::BTreeSet::new(),
    gone: BTreeMap::new(),
    later: BTreeMap::new(),
    templates: std::collections::BTreeSet::new(),
});
static NEXT: AtomicU64 = AtomicU64::new(1);
/// Whether the next capture to end reads back with a planted edge ([`plant_backward_edge`]).
static PLANT_NEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The graphs whose read-back carries a planted edge from their last node back to their first.
static PLANTED: Mutex<std::collections::BTreeSet<u64>> =
    Mutex::new(std::collections::BTreeSet::new());

/// **Plant a bad edge in the next capture's read-back** (a negative control): the graph of the next
/// capture to end lists one more edge, from its last node back to its first, so the backend's
/// read-back check must refuse it.
pub fn plant_backward_edge() {
    PLANT_NEXT.store(true, Ordering::SeqCst);
}
/// **What the next taking out of edges does wrong** ([`plant_removal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadRemoval {
    /// It takes the first edge out, then fails: ROCm takes one edge after the other and stops at
    /// the first that it refuses.
    Stops,
    /// It says that all went well and takes nothing out.
    Nothing,
    /// It says that all went well and takes only the first edge out.
    TooLittle,
    /// It says that all went well and takes the edge from the first node named to the node after
    /// it, in place of the first one named: as many are left as should be.
    Another,
    /// It takes out one edge more, from the first node named to the node after it.
    OneMore,
    /// It does as asked, but once the executable is made the graph also lacks the edge that
    /// [`BadRemoval::OneMore`] takes. (The executable's own edges nobody can read.)
    Later,
}
static BAD_REMOVAL: Mutex<Option<BadRemoval>> = Mutex::new(None);
/// How many edges each call named, by the GPU that made it.
static REMOVALS: Mutex<Vec<(c_int, usize)>> = Mutex::new(Vec::new());

/// **The next call that takes edges out of a graph goes wrong** (a negative control).
pub fn plant_removal(bad: BadRemoval) {
    if let Ok(mut b) = BAD_REMOVAL.lock() {
        *b = Some(bad);
    }
}

/// The calls on GPU `device` that took edges out of a graph, each with the number of edges that it
/// named.
pub fn removals(device: c_int) -> Vec<usize> {
    REMOVALS
        .lock()
        .map(|r| {
            r.iter()
                .filter(|(d, _)| *d == device)
                .map(|(_, n)| *n)
                .collect()
        })
        .unwrap_or_default()
}
/// Whether the next captured launch in a cluster loses it ([`plant_lost_cluster`]).
static LOSE_CLUSTER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **The node of the next captured launch in a cluster has none** (a negative control): a read-back
/// that asks each node for its kernel's cluster has to refuse the graph.
pub fn plant_lost_cluster() {
    LOSE_CLUSTER.store(true, Ordering::SeqCst);
}
/// Graph handles start here (well apart from the recorder's other handles).
const GRAPH_BASE: u64 = 0x6a00_0000;
const PER_GRAPH: u64 = 4096;

fn node_handle(g: u64, i: usize) -> u64 {
    g * PER_GRAPH + i as u64 + 1
}

pub(crate) fn node_of(h: Handle) -> Option<Node> {
    let h = h as u64;
    let (g, i) = (h / PER_GRAPH, (h % PER_GRAPH).checked_sub(1)?);
    GRAPHS
        .lock()
        .ok()?
        .nodes
        .get(&g)?
        .get(usize::try_from(i).ok()?)
        .cloned()
}

/// Where the argument array of kernel node `h` is: in the graph table as long as the graph is there
/// (its boxes never move), or an array whose slots are all null for a node with no argument kept.
pub(crate) fn arguments_at(h: Handle) -> usize {
    let (g, i) = (
        h as u64 / PER_GRAPH,
        (h as u64 % PER_GRAPH).saturating_sub(1),
    );
    let table = |gs: &Graphs| {
        let n = gs.nodes.get(&g)?.get(usize::try_from(i).ok()?)?;
        (!n.table.is_empty()).then_some(n.table.as_ptr() as usize)
    };
    GRAPHS
        .lock()
        .ok()
        .and_then(|gs| table(&gs))
        .unwrap_or(NO_ARGS.as_ptr() as usize)
}

/// **One call of a captured graph, as the vendor got it** ([`calls_of`]).
#[derive(Clone, Debug)]
pub enum Captured {
    /// A kernel of ours: its function, grid, block, dynamic shared bytes, cluster and the bytes of
    /// each argument.
    Kernel {
        func: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        cluster: Option<[u32; 3]>,
        args: Vec<Box<[u8]>>,
    },
    /// A product of a matrix library.
    Product(Matmul),
    /// A call of a collective library.
    Coll(crate::rccl::Coll),
}

/// **The calls that the graph of the executable `exec` was captured from**, in their order; a
/// library's call counts once, however many nodes it has.
pub fn calls_of(exec: u64) -> Option<Vec<Captured>> {
    let gs = GRAPHS.lock().ok()?;
    let nodes = gs.nodes.get(gs.execs.get(&exec)?)?;
    let call = |n: &Node| match (n.coll, n.matmul) {
        (Some(c), _) => Some(Captured::Coll(c)),
        (None, Some(m)) => Some(Captured::Product(m)),
        (None, None) if n.func != 0 && n.cublaslt.is_none() => Some(Captured::Kernel {
            func: n.func,
            grid: n.grid,
            block: n.block,
            shared: n.shared,
            cluster: n.cluster,
            args: n.args.clone(),
        }),
        (None, None) => None,
    };
    Some(nodes.iter().filter_map(call).collect())
}

/// Adds `n` to the graph stream `s` is capturing into; `false` when `s` captures nothing.
fn add(s: Handle, mut n: Node) -> bool {
    let Ok(mut gs) = GRAPHS.lock() else {
        return false;
    };
    let gs = &mut *gs;
    let Some(line) = gs.capturing.get_mut(&(s as u64)) else {
        return false;
    };
    let v = gs.nodes.entry(line.graph).or_default();
    if v.len() as u64 + 1 >= PER_GRAPH {
        return false;
    }
    n.after = std::mem::replace(&mut line.behind, vec![v.len()]).into();
    v.push(n);
    true
}

/// `hipErrorStreamCaptureMerge` and `CUDA_ERROR_STREAM_CAPTURE_MERGE`: a wait would join two
/// captures.
const MERGE: c_int = 902;
/// `hipErrorStreamCaptureUnmatched` and `CUDA_ERROR_STREAM_CAPTURE_UNMATCHED`: the capture was
/// begun on another stream.
const UNMATCHED: c_int = 903;
/// `hipErrorStreamCaptureUnjoined` and `CUDA_ERROR_STREAM_CAPTURE_UNJOINED`: a line of the capture
/// is not joined to the stream that began it.
const UNJOINED: c_int = 904;

/// Event `e` is recorded on stream `s`: inside a capture it holds where `s` stands (then `true`),
/// and else it is an event of the GPU again.
pub(crate) fn capture_record(e: u64, s: Handle) -> bool {
    let Ok(mut gs) = GRAPHS.lock() else {
        return false;
    };
    let line = gs.capturing.get(&(s as u64)).cloned();
    let inside = line.is_some();
    match line {
        Some(l) => drop(gs.events.insert(e, l)),
        None => drop(gs.events.remove(&e)),
    }
    inside
}

/// Stream `s` waits for event `e`: the driver's answer if `e` was recorded inside a capture, `None`
/// for an event of the GPU.
pub(crate) fn capture_wait(s: Handle, e: u64) -> Option<c_int> {
    let mut gs = GRAPHS.lock().ok()?;
    let gs = &mut *gs;
    let held = gs.events.get(&e)?;
    if !gs.began.contains_key(&held.graph) {
        // The capture that it was recorded in is over: cuda.h gives such an event no meaning, and
        // here nobody may lean on one.
        return Some(1);
    }
    let line = gs.capturing.entry(s as u64).or_insert_with(|| Line {
        graph: held.graph,
        behind: vec![],
    });
    if line.graph != held.graph {
        return Some(MERGE);
    }
    line.behind.extend(&held.behind);
    line.behind.sort_unstable();
    line.behind.dedup();
    Some(0)
}

/// The nodes of `nodes` that a path leads from to one of `last`, these among them.
fn reach(nodes: &[Node], last: &[usize]) -> std::collections::BTreeSet<usize> {
    let mut all: std::collections::BTreeSet<usize> = last.iter().copied().collect();
    // Every edge goes from a node to a later one.
    for i in (0..nodes.len()).rev() {
        if all.contains(&i) {
            all.extend(nodes[i].after.iter());
        }
    }
    all
}

/// Whether replays start a node of another line as late as its edges allow ([`second_line_first`]).
static LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **From now on a replay runs, of the nodes that wait for nothing any more, the one that was
/// captured last**: as far from the capture's order as the graph's edges let a GPU go. A graph of
/// one line has one order and is replayed as before. For the whole process.
pub fn second_line_first() {
    LATE.store(true, Ordering::SeqCst);
}

/// The places of `nodes` in the order in which a replay runs them, if that is not the capture's.
fn replayed_in(nodes: &[Node]) -> Option<Vec<usize>> {
    if !LATE.load(Ordering::SeqCst) {
        return None;
    }
    let (mut order, mut done) = (vec![], vec![false; nodes.len()]);
    while let Some(i) = (0..nodes.len())
        .rev()
        .find(|i| !done[*i] && nodes[*i].after.iter().all(|a| done[*a]))
    {
        done[i] = true;
        order.push(i);
    }
    Some(order)
}

/// A kernel launch on stream `s`: a node when `s` captures (then `true`), else nothing here.
pub(crate) fn capture_launch(
    s: Handle,
    func: u64,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    params: *mut Handle,
    cluster: Option<[u32; 3]>,
) -> bool {
    if GRAPHS
        .lock()
        .ok()
        .is_none_or(|g| !g.capturing.contains_key(&(s as u64)))
    {
        return false;
    }
    let cluster = cluster.filter(|_| !LOSE_CLUSTER.swap(false, Ordering::SeqCst));
    let args = arguments(func, params);
    let table: Box<[usize]> = args.iter().map(|a| a.as_ptr() as usize).collect();
    add(
        s,
        Node {
            func,
            grid,
            block,
            shared,
            cluster,
            args,
            table,
            coll: None,
            matmul: None,
            cublaslt: None,
            after: [].into(),
        },
    )
}

/// Product `m` on stream `s`: two library nodes when `s` captures (then `true`).
pub(crate) fn capture_matmul(s: Handle, m: Matmul) -> bool {
    capture_lib(s, None, Some(m))
}

/// Whether stream `s` captures.
pub(crate) fn captures(s: Handle) -> bool {
    GRAPHS
        .lock()
        .is_ok_and(|g| g.capturing.contains_key(&(s as u64)))
}

/// **The capture on stream `s` is void**: its end fails, and there is no graph.
pub(crate) fn void(s: Handle) {
    if let Ok(mut g) = GRAPHS.lock() {
        g.voided.insert(s as u64);
    }
}

/// Collective `coll` on stream `s` when `s` captures (then `true`): two library nodes of RCCL's, or
/// NCCL's one kernel ([`crate::nccl`]).
pub(crate) fn capture_coll(s: Handle, coll: crate::rccl::Coll) -> bool {
    if crate::nccl::has(coll.comm.group) {
        return capture_library(s, &[LibNode::Nccl], Some(coll), None);
    }
    capture_lib(s, Some(coll), None)
}

/// A library call on stream `s`: two library nodes when `s` captures (then `true`); the first
/// carries the call, which a replay of the graph makes again.
fn capture_lib(s: Handle, coll: Option<crate::rccl::Coll>, matmul: Option<Matmul>) -> bool {
    let lib = |first: bool| Node {
        func: 0,
        grid: [0; 3],
        block: [0; 3],
        shared: 0,
        cluster: None,
        args: vec![],
        table: Box::new([]),
        coll: coll.filter(|_| first),
        matmul: matmul.filter(|_| first),
        cublaslt: None,
        after: [].into(),
    };
    add(s, lib(true)) && add(s, lib(false))
}

/// Product `m` of cuBLASLt on stream `s`: the nodes `nodes` when `s` captures (then `true`); the
/// first carries the product.
pub(crate) fn capture_cublaslt(s: Handle, m: Matmul, nodes: &[LibNode]) -> bool {
    capture_library(s, nodes, None, Some(m))
}

/// A call of an NVIDIA library on stream `s`: the nodes `nodes` when `s` captures (then `true`);
/// the first carries the call.
fn capture_library(
    s: Handle,
    nodes: &[LibNode],
    coll: Option<crate::rccl::Coll>,
    matmul: Option<Matmul>,
) -> bool {
    !nodes.is_empty()
        && nodes.iter().enumerate().all(|(i, &n)| {
            let (func, grid, block, shared) = n.launch();
            add(
                s,
                Node {
                    func,
                    grid,
                    block,
                    shared,
                    cluster: None,
                    args: vec![],
                    table: Box::new([]),
                    coll: coll.filter(|_| i == 0),
                    matmul: matmul.filter(|_| i == 0),
                    cublaslt: Some(n),
                    after: [].into(),
                },
            )
        })
}

pub(crate) unsafe extern "C" fn begin(s: Handle, _: c_int) -> c_int {
    if fails(Fault::Capture) {
        return FAILED;
    }
    let Ok(mut gs) = GRAPHS.lock() else { return 3 };
    if gs.capturing.contains_key(&(s as u64)) {
        return 1;
    }
    let g = GRAPH_BASE / PER_GRAPH + NEXT.fetch_add(1, Ordering::Relaxed);
    gs.capturing.insert(
        s as u64,
        Line {
            graph: g,
            behind: vec![],
        },
    );
    gs.began.insert(g, s as u64);
    gs.nodes.insert(g, Vec::new());
    0
}

pub(crate) unsafe extern "C" fn end(s: Handle, out: *mut Handle) -> c_int {
    let Ok(mut gs) = GRAPHS.lock() else { return 3 };
    let Some(Line { graph: g, behind }) = gs.capturing.get(&(s as u64)).cloned() else {
        return 1;
    };
    if gs.began.get(&g) != Some(&(s as u64)) {
        return UNMATCHED;
    }
    // Every line of the capture is out of it from here on, whatever the answer is.
    gs.began.remove(&g);
    let lines: Vec<(u64, Line)> = gs.capturing.extract_if(.., |_, l| l.graph == g).collect();
    let void = lines.iter().filter(|(on, _)| gs.voided.remove(on)).count() > 0;
    let joined = gs
        .nodes
        .get(&g)
        .map(|nodes| reach(nodes, &behind))
        .unwrap_or_default();
    if void
        || !lines
            .iter()
            .all(|(_, l)| l.behind.iter().all(|n| joined.contains(n)))
    {
        gs.nodes.remove(&g);
        return if void {
            crate::nccl::CAPTURE_INVALIDATED
        } else {
            UNJOINED
        };
    }
    if PLANT_NEXT.swap(false, Ordering::SeqCst) {
        if let Ok(mut p) = PLANTED.lock() {
            p.insert(g);
        }
    }
    gs.templates.insert(g);
    // SAFETY: the runtime passes one writable handle.
    unsafe { *out = (g * PER_GRAPH) as Handle };
    0
}

thread_local! {
    /// The nodes that a stream's next call waits for, as [`info`] gave them last: the vendor's
    /// list, too, is its own and stays until the next call.
    static ENDS: std::cell::RefCell<Vec<Handle>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) unsafe extern "C" fn info(
    s: Handle,
    st: *mut c_int,
    id: *mut u64,
    graph: *mut Handle,
    ends: *mut *const Handle,
    n: *mut usize,
) -> c_int {
    let line = GRAPHS
        .lock()
        .ok()
        .and_then(|gs| gs.capturing.get(&(s as u64)).cloned());
    let g = line.as_ref().map(|l| l.graph);
    // SAFETY: the runtime passes a writable status, id and graph (each may be null but is not in its calls).
    unsafe {
        if !st.is_null() {
            *st = c_int::from(g.is_some());
        }
        if !id.is_null() {
            *id = g.unwrap_or(0);
        }
        if !graph.is_null() {
            *graph = g.map_or(std::ptr::null_mut(), |g| (g * PER_GRAPH) as Handle);
        }
        if !ends.is_null() && !n.is_null() {
            ENDS.with_borrow_mut(|list| {
                let of = |l: &Line| -> Vec<Handle> {
                    let handle = |&i| node_handle(l.graph, i) as Handle;
                    l.behind.iter().map(handle).collect()
                };
                *list = line.as_ref().map(of).unwrap_or_default();
                (*ends, *n) = (list.as_ptr(), list.len());
            });
        }
    }
    0
}

fn graph_of(h: Handle) -> u64 {
    h as u64 / PER_GRAPH
}

pub(crate) unsafe extern "C" fn get_nodes(graph: Handle, out: *mut Handle, n: *mut usize) -> c_int {
    let g = graph_of(graph);
    let Some(len) = GRAPHS
        .lock()
        .ok()
        .and_then(|gs| gs.nodes.get(&g).map(Vec::len))
    else {
        return 1;
    };
    // SAFETY: the runtime passes a writable count and, when `out` is non-null, `*n` writable slots.
    unsafe {
        if !out.is_null() {
            for i in 0..len.min(*n) {
                *out.add(i) = node_handle(g, i) as Handle;
            }
        }
        *n = len;
    }
    0
}

pub(crate) unsafe extern "C" fn node_type(node: Handle, ty: *mut c_int) -> c_int {
    let Some(n) = node_of(node) else { return 1 };
    // SAFETY: one writable word.
    unsafe { *ty = n.cublaslt.map_or(NODE_KERNEL, |l| l.kind()) };
    0
}

/// One edge of a captured graph: from node, to node, and whether its target may start before its
/// source has ended, which only a cuBLASLt product's own nodes do.
pub(crate) type Edge = (Handle, Handle, bool);

/// The edges of `graph`, as either vendor's query lists them, or the status it fails with. Between
/// RCCL's collectives there is a second order beside the stream's: each waits for the last node of
/// the one before it, whatever stands between them.
pub(crate) fn edges(graph: Handle) -> Result<Vec<Edge>, c_int> {
    if fails(Fault::GraphEdges) {
        return Err(FAILED);
    }
    edges_of(graph)
}

fn edges_of(graph: Handle) -> Result<Vec<Edge>, c_int> {
    let g = graph_of(graph);
    let at = |i| node_handle(g, i) as Handle;
    let gs = GRAPHS.lock().map_err(|_| 3)?;
    let nodes = gs.nodes.get(&g).ok_or(1)?;
    let early = |n: &Node| n.cublaslt.is_some_and(|l| l.starts_early());
    let mut all: Vec<Edge> = nodes
        .iter()
        .enumerate()
        .flat_map(|(i, n)| n.after.iter().map(move |a| (at(*a), at(i), early(n))))
        .collect();
    let mut last = None;
    for (i, _) in nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.coll.is_some() && n.cublaslt.is_none())
    {
        // A collective of RCCL's is two nodes ([`capture_lib`]). Right behind another one the
        // stream's edge is RCCL's too.
        all.extend(
            last.filter(|l| !nodes[i].after.contains(l))
                .map(|l| (at(l), at(i), false)),
        );
        last = Some(i + 1);
    }
    if nodes.len() >= 2 && PLANTED.lock().is_ok_and(|p| p.contains(&g)) {
        all.push((at(nodes.len() - 1), at(0), false));
    }
    if let Some(gone) = gs.gone.get(&g) {
        all.retain(|&(a, b, _)| !gone.contains(&(a as u64, b as u64)));
    }
    Ok(all)
}

/// `hipGraphRemoveDependencies`: refused, with nothing taken out, for an edge that the graph does
/// not have.
///
/// # Safety
/// `from` and `to` are arrays of `n` node handles each.
pub(crate) unsafe extern "C" fn remove_edges(
    graph: Handle,
    from: *const Handle,
    to: *const Handle,
    n: usize,
) -> c_int {
    let has: Vec<(u64, u64)> = match edges_of(graph) {
        Ok(all) => all.iter().map(|&(a, b, _)| (a as u64, b as u64)).collect(),
        Err(status) => return status,
    };
    // SAFETY: the caller's two arrays.
    let mut asked: Vec<(u64, u64)> = (0..n)
        .map(|i| unsafe { (*from.add(i) as u64, *to.add(i) as u64) })
        .collect();
    if asked.is_empty() || asked.iter().any(|e| !has.contains(e)) {
        return 1;
    }
    if let Ok(mut r) = REMOVALS.lock() {
        r.push((crate::test_support::current_device(), n));
    }
    let bad = BAD_REMOVAL.lock().ok().and_then(|mut b| b.take());
    let (g, more) = (graph_of(graph), (asked[0].0, asked[0].0 + 1));
    let Ok(mut gs) = GRAPHS.lock() else { return 3 };
    match bad {
        Some(BadRemoval::Stops | BadRemoval::TooLittle) => asked.truncate(1),
        Some(BadRemoval::Another) => asked[0] = more,
        Some(BadRemoval::Nothing) => asked.clear(),
        Some(BadRemoval::OneMore) => asked.push(more),
        Some(BadRemoval::Later) => drop(gs.later.insert(g, more)),
        None => {}
    }
    gs.gone.entry(g).or_default().extend(asked);
    if bad == Some(BadRemoval::Stops) {
        FAILED
    } else {
        0
    }
}

pub(crate) unsafe extern "C" fn get_edges(
    graph: Handle,
    from: *mut Handle,
    to: *mut Handle,
    n: *mut usize,
) -> c_int {
    let all = match edges(graph) {
        Ok(all) => all,
        Err(status) => return status,
    };
    // SAFETY: a writable count and, when the arrays are non-null, `*n` writable slots in each.
    unsafe {
        if !from.is_null() && !to.is_null() {
            for (i, &(a, b, _)) in all.iter().enumerate().take(*n) {
                *from.add(i) = a;
                *to.add(i) = b;
            }
        }
        *n = all.len();
    }
    0
}

/// `hipKernelNodeParams` (ROCm 6.x order): block, extra, func, grid, kernel params, shared bytes.
#[repr(C)]
struct Params {
    block: [c_uint; 3],
    extra: *mut *mut c_void,
    func: *mut c_void,
    grid: [c_uint; 3],
    args: *mut *mut c_void,
    shared: c_uint,
}

pub(crate) unsafe extern "C" fn kernel_params(node: Handle, p: *mut c_void) -> c_int {
    let Some(n) = node_of(node) else { return 1 };
    let v = Params {
        block: n.block,
        extra: std::ptr::null_mut(),
        func: n.func as *mut c_void,
        grid: n.grid,
        args: arguments_at(node) as *mut *mut c_void,
        shared: n.shared,
    };
    // SAFETY: the runtime passes its tail-padded params struct, at least as long as `Params`.
    unsafe { std::ptr::write_unaligned(p.cast::<Params>(), v) };
    0
}

pub(crate) unsafe extern "C" fn instantiate(
    e: *mut Handle,
    graph: Handle,
    _: *mut Handle,
    _: *mut std::ffi::c_char,
    _: usize,
) -> c_int {
    if fails(Fault::GraphMake) {
        return FAILED;
    }
    let x = NEXT.fetch_add(1, Ordering::Relaxed) + 0x7100_0000;
    let Ok(mut gs) = GRAPHS.lock() else { return 3 };
    let g = graph_of(graph);
    gs.execs.insert(x, g);
    if let Some(e) = gs.later.remove(&g) {
        gs.gone.entry(g).or_default().insert(e);
    }
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *e = x as Handle };
    0
}

/// The executable's nodes, replayed on stream `s`: each kernel node a launch, each product recorded
/// and counted.
pub(crate) unsafe extern "C" fn launch(e: Handle, s: Handle) -> c_int {
    let _call = crate::host_time::inside(true);
    if fails(Fault::GraphLaunch) {
        return FAILED;
    }
    push(Call::GraphLaunch(e as u64, s as u64));
    let nodes = GRAPHS.lock().ok().and_then(|gs| {
        gs.execs
            .get(&(e as u64))
            .and_then(|g| gs.nodes.get(g))
            .cloned()
    });
    let Some(mut nodes) = nodes else {
        return crate::recorder::queued_status();
    };
    crate::host_time::launches(s as u64);
    crate::gpu_time::replays(s as u64, nodes.iter().any(|n| n.coll.is_some()));
    crate::hang::queued(s as u64);
    let late = replayed_in(&nodes);
    for k in 0..nodes.len() {
        let n = &mut nodes[late.as_ref().map_or(k, |order| order[k])];
        if n.func != 0 && n.cublaslt.is_none() {
            let r = launched(
                n.func,
                (n.grid, n.block),
                n.shared,
                s as u64,
                std::mem::take(&mut n.args),
                n.cluster,
            );
            if r != 0 {
                return r;
            }
        } else if let Some(c) = n.coll {
            // A captured collective runs at each replay, on the replay's stream: recorded and
            // counted as issued.
            crate::rccl::replayed(c, s as u64);
        } else if let Some(m) = n.matmul {
            crate::recorder::lt::ran(Matmul {
                stream: s as u64,
                ..m
            });
        }
    }
    crate::recorder::queued_status()
}

/// `hipGraphDestroy`: the template's nodes stay for the executable (the fake never frees them).
pub(crate) unsafe extern "C" fn destroy(graph: Handle) -> c_int {
    if let Ok(mut gs) = GRAPHS.lock() {
        gs.templates.remove(&graph_of(graph));
    }
    0
}

/// The captured graphs, on every GPU, that were not destroyed yet.
pub fn live_templates() -> std::collections::BTreeSet<u64> {
    GRAPHS
        .lock()
        .map(|gs| gs.templates.clone())
        .unwrap_or_default()
}

/// The executables made and not destroyed yet, on every GPU.
pub fn live_graphs() -> std::collections::BTreeSet<u64> {
    GRAPHS
        .lock()
        .map(|gs| gs.execs.keys().copied().collect())
        .unwrap_or_default()
}

/// **How each graph that was ever captured is laid**, on every GPU, also those destroyed since: its
/// calls, and how many of them may run beside an earlier one, for no path leads there from it. 0 in
/// a graph of one line.
#[must_use]
pub fn calls_beside() -> Vec<(usize, usize)> {
    let beside = |ns: &Vec<Node>| {
        let free = |i: &usize| reach(ns, &ns[*i].after).len() < *i;
        (ns.len(), (0..ns.len()).filter(free).count())
    };
    GRAPHS
        .lock()
        .map(|gs| gs.nodes.values().map(beside).collect())
        .unwrap_or_default()
}

/// Whether a live executable, on any GPU, has a collective of group `group` in it.
pub(crate) fn has_group(group: u64) -> bool {
    let of_it = |n: &Node| n.coll.is_some_and(|c| c.comm.group == group);
    let holds = |gs: &Graphs| {
        gs.execs
            .values()
            .any(|g| gs.nodes.get(g).is_some_and(|ns| ns.iter().any(of_it)))
    };
    GRAPHS.lock().is_ok_and(|gs| holds(&gs))
}

/// `hipGraphExecDestroy`.
pub(crate) unsafe extern "C" fn exec_destroy(e: Handle) -> c_int {
    push(Call::GraphDestroy {
        device: crate::test_support::current_device(),
        exec: e as u64,
    });
    if fails(Fault::GraphDestroy) {
        return FAILED;
    }
    crate::rccl::hang::on_gone(e as u64, crate::test_support::current_device());
    if let Ok(mut gs) = GRAPHS.lock() {
        gs.execs.remove(&(e as u64));
    }
    0
}

#[cfg(test)]
mod tests {
    use super::Handle;
    use crate::recorder::recording_syms;

    /// Two streams capture at once and each graph holds its own stream's launches alone. With one
    /// handle for every stream, the second capture would be refused or take the first one's
    /// launches.
    #[test]
    fn two_streams_capturing_at_once_keep_their_launches_apart() {
        let s = recording_syms();
        let null = std::ptr::null_mut();
        let (mut a, mut b, mut ga, mut gb): (Handle, Handle, Handle, Handle) =
            (null, null, null, null);
        let launch = |f: usize, on: Handle| {
            // SAFETY: the fake reads no argument when the kernel's sizes are not registered.
            unsafe {
                (s.launch_kernel)(
                    f as Handle,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    on,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            }
        };
        // SAFETY: every out-pointer is a live local.
        unsafe {
            assert_eq!(
                (
                    (s.stream_create_with_flags)(&mut a, 1),
                    (s.stream_create_with_flags)(&mut b, 1)
                ),
                (0, 0)
            );
            assert_eq!(
                (
                    (s.stream_begin_capture)(a, 0),
                    (s.stream_begin_capture)(b, 0)
                ),
                (0, 0)
            );
            assert_eq!((launch(7, a), launch(8, b), launch(9, b)), (0, 0, 0));
            assert_eq!(
                (s.stream_begin_capture)(a, 0),
                1,
                "a stream that captures already is refused"
            );
            assert_eq!(
                (
                    (s.stream_end_capture)(a, &mut ga),
                    (s.stream_end_capture)(b, &mut gb)
                ),
                (0, 0)
            );
        }
        let funcs = |g: Handle| {
            let gs = super::GRAPHS
                .lock()
                .map(|gs| gs.nodes.get(&super::graph_of(g)).cloned());
            gs.ok()
                .flatten()
                .unwrap_or_default()
                .iter()
                .map(|n| n.func)
                .collect::<Vec<_>>()
        };
        assert_eq!((funcs(ga), funcs(gb)), (vec![7], vec![8, 9]));
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;

    /// **One symbol, two kernels of different parameters**: registrations bind to loads in order,
    /// and a load with nothing new registered takes the symbol's last sizes.
    #[test]
    fn registrations_bind_to_loads_in_order() {
        let sym = "graph_tests_two_specializations";
        register_params(sym, &[8]);
        register_params(sym, &[4, 4]);
        let (a, b, c) = (0x7100_0001, 0x7100_0002, 0x7100_0003);
        for f in [a, b, c] {
            name_function(f, sym.to_string());
        }
        let got = sizes_of;
        assert_eq!(got(a), Some(vec![8]));
        assert_eq!(got(b), Some(vec![4, 4]));
        assert_eq!(
            got(c),
            Some(vec![4, 4]),
            "nothing new registered: the last sizes"
        );
    }
}
