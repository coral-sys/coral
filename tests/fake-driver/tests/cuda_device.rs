//! **One fake H100, from top to bottom** (`coral_fake_driver::fake_cuda_device`; compiled only with
//! `--cfg coral_fake_driver`): the GPU is opened, two kernels are loaded and launched, a small step
//! is captured, read back and replayed, and all of it is closed.
//!
//! A captured cuBLASLt product reads back as an H100 gave it: one kernel or two, a typed edge
//! between them, a memset before them. The verified check of a capture takes that inside one
//! product and nowhere else, so all eleven Llama steps that were captured there pass.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void, CStr};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use coral_driver_cuda::LiveCudaFfi;
use coral_backend_gpu::backend::REFUSED_DRAIN_UNFINISHED;
use coral_backend_gpu::capture::order::NodeWork;
use coral_backend_cuda::CudaGpu;
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal, HostSlot, KernelHandle};
use coral_backend_gpu::pack::{kernel_args, PackedArgs, Slot};
use coral_fake_driver::{
    fake_cuda_device, fake_cuda_device_edited, fake_device, without_loader_variables,
};
use coral_driver_ffi::{
    CoreSyms, CuGraphEdgeData, GetEdges, Handle, LibBatch, LibRun, LtRowAxis, LtTemplate,
    LtTemplateMat, MemsetNodeParams, RawAddr, NODE_TYPE_EMPTY, NODE_TYPE_MEMSET,
};
use coral_ffi_fakes::cuda::{
    self, accept, Main, Product, CUBLAS_INVALID_VALUE, CUBLAS_NOT_SUPPORTED, NOT_FOUND, STEPS,
};
use coral_ffi_fakes::graph::{plant_lost_cluster, register_clustered, register_params, Cluster};
use coral_ffi_fakes::hang::{self, Until};
use coral_ffi_fakes::recorder::{take_calls, Call};

/// The fakes' records are the process's: one test at a time, and no hang left from one that failed.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    hang::release(0);
    take_calls();
    one
}

/// cuBLASLt's one file: any bytes, checked against their pin.
const LIBRARY: &[u8] = b"a stand-in for libcublasLt.so.13";

fn gpu() -> CudaGpu {
    fake_cuda_device(0, Some((LIBRARY, coral_tcb::digest::sha256(LIBRARY)))).expect("the fake H100")
}

/// The kernel `name` with one parameter of 8 bytes and one of 4.
fn load(dev: &mut CudaGpu, name: &CStr) -> KernelHandle {
    register_params(name.to_str().expect("a symbol"), &[8, 4]);
    let code = name.to_bytes_with_nul();
    dev.load(code, &coral_tcb::digest::sha256(code), name, [32, 1, 1], 0)
        .expect("the kernel")
}

fn args(at: u64, n: u64) -> PackedArgs {
    kernel_args(
        &[Slot::Ptr(at), Slot::Scalar { value: n, width: 4 }],
        &[8, 4],
    )
    .expect("two arguments")
}

/// A product of 16 x 16 matrices of bf16, with the row count as the columns of B, C and D.
fn product() -> LtTemplate {
    let fixed = LtTemplateMat {
        dtype: 14,
        rows: 16,
        cols: 16,
        ld: 16,
        m_axis: LtRowAxis::Fixed,
    };
    let cols = LtTemplateMat {
        m_axis: LtRowAxis::Cols,
        ..fixed
    };
    LtTemplate {
        compute: 68,
        scale: 0,
        trans: [0, 0],
        beta: 0,
        mats: [fixed, cols, cols, cols],
        batch: LibBatch::ONE,
    }
}

/// The bytes of workspace that each product here asks for.
const WORKSPACE: usize = 1024;

/// Admits algorithm `n`, a captured product of which is `is`: its pick.
fn pick(dev: &mut CudaGpu, n: u64, is: Product) -> u32 {
    let algo = [n; 8];
    accept(algo, is, WORKSPACE);
    dev.admit_blaslt(&product(), (0, 1), &algo, WORKSPACE as u64)
        .expect("the pick")
}

fn run(pick: u32, at: u64) -> LibRun {
    let addrs = [at, at + 0x400, at + 0x800, at + 0x800];
    LibRun {
        pick,
        m: 1,
        addrs,
        workspace: at + 0x1000,
        workspace_len: WORKSPACE as u64,
    }
}

const KERNEL: Main = Main {
    grid: [2, 64, 1],
    shared: 164_292,
};
const SPLIT: Product = Product::Split(KERNEL, [128, 1, 1]);

/// A launch: its grid and the bytes of its arguments.
type Launched = ([u32; 3], Vec<Box<[u8]>>);

/// The launches among `calls`.
fn launches(calls: &[Call]) -> Vec<Launched> {
    let of = |c: &Call| match c {
        Call::Launch { grid, args, .. } => Some((*grid, args.clone())),
        _ => None,
    };
    calls.iter().filter_map(of).collect()
}

/// The nodes that each of `n` calls has in the last read-back.
fn nodes_of(dev: &CudaGpu, n: usize) -> Vec<usize> {
    let nodes = &dev.last_read_back().expect("a read-back").nodes;
    (0..n)
        .map(|c| nodes.iter().filter(|x| x.call == Some(c)).count())
        .collect()
}

/// The edges of the last read-back.
fn edges_of(dev: &CudaGpu) -> Vec<(usize, usize, bool)> {
    let read = dev.last_read_back().expect("a read-back");
    read.edges.iter().map(|e| (e.from, e.to, e.typed)).collect()
}

fn count(calls: &[Call], which: fn(&Call) -> bool) -> usize {
    calls.iter().filter(|c| which(c)).count()
}

/// Why a capture was refused after its read-back.
fn refused(dev: &mut CudaGpu, calls: &[CaptureCall<'_, LiveCudaFfi>]) -> Vec<String> {
    match dev.capture(calls) {
        Err(CaptureRefusal::ReadBack(why)) => why,
        other => panic!("not a refused read-back: {other:?}"),
    }
}

/// The kernel `name` as [`load`] has it, built for `cluster` and loaded as one of `said`.
fn load_in(
    dev: &mut CudaGpu,
    name: &CStr,
    cluster: Cluster,
    said: [u32; 3],
) -> Option<KernelHandle> {
    register_clustered(None, name.to_str().expect("a symbol"), &[8, 4], cluster);
    let code = name.to_bytes_with_nul();
    dev.load_in(
        code,
        &coral_tcb::digest::sha256(code),
        name,
        [32, 1, 1],
        0,
        said,
    )
    .ok()
}

/// The clusters of the launches among `calls`.
fn clusters(calls: &[Call]) -> Vec<Option<[u32; 3]>> {
    calls
        .iter()
        .filter_map(|c| {
            if let Call::Launch { cluster, .. } = c {
                Some(*cluster)
            } else {
                None
            }
        })
        .collect()
}

/// What DeepGEMM's kernels are: built for two blocks that wait for each other, with no word of it
/// in the binary.
const PAIRS: Cluster = Cluster {
    shape: [2, 1, 1],
    compiled: false,
};

/// **A kernel built for a cluster runs in it, called and replayed**, and a plain one beside it in
/// none. The read-back of the capture asks the node for the shape.
#[test]
fn a_kernel_built_for_a_cluster_runs_in_it_called_and_replayed() {
    let _alone = alone();
    let mut dev = gpu();
    let at = dev.alloc(4096).expect("memory");
    let pairs =
        load_in(&mut dev, c"cuda_pairs", PAIRS, PAIRS.shape).expect("the kernel in its cluster");
    let plain = load(&mut dev, c"cuda_beside_pairs");
    let a = args(at, 7);
    let ticket = dev.launch(0, pairs, &a, [132, 1, 1]).expect("a launch");
    dev.wait(&ticket).expect("its end");
    assert_eq!(clusters(&take_calls()), [Some([2, 1, 1])]);
    let calls = [
        CaptureCall::Kernel {
            id: pairs,
            args: &a,
            grid: [132, 1, 1],
        },
        CaptureCall::Kernel {
            id: plain,
            args: &a,
            grid: [1, 1, 1],
        },
    ];
    let (graph, _) = dev.capture(&calls).expect("the capture");
    assert_eq!(clusters(&take_calls()), [], "a capture runs nothing");
    for _ in 0..2 {
        let ticket = dev
            .replay(graph, true)
            .expect("a replay")
            .expect("its ticket");
        dev.wait(&ticket).expect("its end");
        assert_eq!(clusters(&take_calls()), [Some([2, 1, 1]), None]);
    }
}

/// **Planted: a launch of such a kernel that forgets its cluster**, called and captured. A card
/// would run it and give wrong numbers; the fake refuses it, so a server that loses the cluster on
/// its way is seen here. A grid that is no multiple is refused too, and so is a load that says
/// another cluster than the binary has, or none.
#[test]
fn a_launch_that_forgets_its_cluster_is_refused() {
    let _alone = alone();
    // Whether a GPU of its own takes the kernel `name`, loaded as one of `said`, over `grid`:
    // called, or captured.
    let taken = |name: &CStr, said, grid, captured: bool| {
        let mut dev = gpu();
        let id = load_in(&mut dev, name, PAIRS, said).expect("a load that nobody can refuse");
        let a = args(dev.alloc(4096).expect("memory"), 7);
        if captured {
            dev.capture(&[CaptureCall::Kernel { id, args: &a, grid }])
                .is_ok()
        } else {
            dev.launch(0, id, &a, grid).is_ok()
        }
    };
    // The binary says nothing of a cluster, so it loads as a plain kernel does.
    for captured in [false, true] {
        assert!(
            taken(c"cuda_kept", PAIRS.shape, [132, 1, 1], captured),
            "in its cluster, captured: {captured}"
        );
        take_calls();
        assert!(
            !taken(c"cuda_forgot", [1; 3], [132, 1, 1], captured),
            "in none, captured: {captured}"
        );
        assert!(
            !taken(c"cuda_odd", PAIRS.shape, [133, 1, 1], captured),
            "133 blocks in pairs, captured: {captured}"
        );
        assert!(
            !taken(c"cuda_axis", PAIRS.shape, [1, 132, 1], captured),
            "pairs along the other axis, captured: {captured}"
        );
        assert_eq!(clusters(&take_calls()), [], "nothing ran");
    }

    // A driver that loses the cluster of a captured launch: the launch was right, and the read-back
    // sees it.
    plant_lost_cluster();
    assert!(
        !taken(c"cuda_kept", PAIRS.shape, [132, 1, 1], true),
        "a node without its cluster"
    );
    assert!(
        taken(c"cuda_kept", PAIRS.shape, [132, 1, 1], true),
        "and with it"
    );

    let mut dev = gpu();
    let own = Cluster {
        shape: [2, 1, 1],
        compiled: true,
    };
    assert!(
        load_in(&mut dev, c"cuda_own_none", own, [1; 3]).is_none(),
        "the binary has a cluster"
    );
    assert!(
        load_in(&mut dev, c"cuda_own_other", own, [4, 1, 1]).is_none(),
        "the binary has another"
    );
    assert!(load_in(&mut dev, c"cuda_own", own, own.shape).is_some());
}

#[test]
fn a_step_without_a_product_runs_from_device_initialization_to_the_close() {
    let _alone = alone();
    let mut dev = gpu();
    assert_eq!(dev.target(), "cuda:sm_90");
    let at = dev.alloc(4096).expect("memory");
    let (one, two) = (load(&mut dev, c"cuda_one"), load(&mut dev, c"cuda_two"));
    assert_eq!(
        dev.kernel_sizes(two),
        Some(vec![8, 4]),
        "the sizes are the driver's"
    );
    let (a, b) = (args(at, 7), args(at + 64, 9));

    // One by one, then as one graph.
    let ticket = dev.launch(0, one, &a, [1, 1, 1]).expect("a launch");
    dev.wait(&ticket).expect("its end");
    assert_eq!(launches(&take_calls()).len(), 1);
    let calls = [
        CaptureCall::Kernel {
            id: one,
            args: &a,
            grid: [1, 1, 1],
        },
        CaptureCall::Kernel {
            id: two,
            args: &b,
            grid: [3, 2, 1],
        },
    ];
    let (graph, edges) = dev.capture(&calls).expect("the capture");
    assert_eq!(
        (nodes_of(&dev, 2), edges_of(&dev), edges),
        (vec![1, 1], vec![(0, 1, false)], vec![(0, 1)])
    );
    assert_eq!(launches(&take_calls()), [], "a capture runs nothing");
    let ticket = dev
        .replay(graph, true)
        .expect("the replay")
        .expect("its ticket");
    dev.wait(&ticket).expect("its end");
    let ran = launches(&take_calls());
    let bytes = |at: u64, n: u32| vec![Box::from(at.to_le_bytes()), Box::from(n.to_le_bytes())];
    assert_eq!(
        ran,
        [([1, 1, 1], bytes(at, 7)), ([3, 2, 1], bytes(at + 64, 9))]
    );

    dev.drain().expect("the drain");
    dev.destroy_graph(graph).expect("the graph's end");
    drop(dev);
    let end = take_calls();
    assert_eq!(count(&end, |c| matches!(c, Call::GraphDestroy { .. })), 1);
    assert_eq!(count(&end, |c| matches!(c, Call::Free(_))), 1);
    assert!(
        fake_cuda_device(0, None).is_ok(),
        "the closed GPU opens again"
    );
}

/// **Each kind of product is right between two launches of ours**, its typed edge too, and a replay
/// runs it once.
#[test]
fn a_step_with_a_product_is_captured() {
    let _alone = alone();
    let mut dev = gpu();
    let at = dev.alloc(8192).expect("memory");
    let k = load(&mut dev, c"cuda_beside_a_product");
    let a = args(at, 1);
    for (n, is, nodes, typed) in [
        (0x101, Product::One(KERNEL), 1, vec![]),
        (0x102, Product::Cleared(KERNEL), 2, vec![]),
        (0x103, SPLIT, 2, vec![(1, 2, true)]),
    ] {
        let p = pick(&mut dev, n, is);
        let own = || CaptureCall::Kernel {
            id: k,
            args: &a,
            grid: [1, 1, 1],
        };
        let (graph, edges) = dev
            .capture(&[own(), CaptureCall::Pick(run(p, at)), own()])
            .expect("the capture");
        assert_eq!(
            (nodes_of(&dev, 3), edges),
            (vec![1, nodes, 1], vec![(0, 1), (1, 2)]),
            "{is:?}"
        );
        assert_eq!(
            edges_of(&dev)
                .into_iter()
                .filter(|e| e.2)
                .collect::<Vec<_>>(),
            typed,
            "{is:?}"
        );
        assert_eq!(
            count(&take_calls(), |c| matches!(c, Call::Matmul(_))),
            0,
            "a capture runs nothing"
        );
        dev.replay(graph, false).expect("the replay");
        let ran = take_calls();
        assert_eq!(
            (
                launches(&ran).len(),
                count(&ran, |c| matches!(c, Call::Matmul(_)))
            ),
            (2, 1),
            "{is:?}"
        );
    }
}

/// **Two products in a row are told apart**, each with its own nodes: common-ffi lists the graph's
/// nodes before and after each call.
#[test]
fn two_products_in_a_row_have_their_own_nodes() {
    let _alone = alone();
    let mut dev = gpu();
    let at = dev.alloc(8192).expect("memory");
    let (split, cleared) = (
        pick(&mut dev, 0x201, SPLIT),
        pick(&mut dev, 0x202, Product::Cleared(KERNEL)),
    );
    let one = pick(&mut dev, 0x203, Product::One(KERNEL));
    let calls = [split, cleared, one, split].map(|p| CaptureCall::Pick(run(p, at)));
    let (_, edges) = dev.capture(&calls).expect("the capture");
    assert_eq!(
        (nodes_of(&dev, 4), edges),
        (vec![2, 2, 1, 2], vec![(0, 1), (1, 2), (2, 3)])
    );
    let typed: Vec<_> = edges_of(&dev).into_iter().filter(|e| e.2).collect();
    assert_eq!(typed, [(0, 1, true), (5, 6, true)]);
}

/// A product is recorded as cuBLASLt was told it: its types, transposes, scalars, layouts and all
/// eight words of its algorithm.
#[test]
fn a_product_is_recorded_as_the_library_was_told() {
    let _alone = alone();
    let mut dev = gpu();
    let at = dev.alloc(8192).expect("memory");
    let algo = [0x501, 2, 3, 4, 5, 6, 7, 8];
    accept(algo, SPLIT, WORKSPACE);
    let other = LtTemplate {
        trans: [1, 0],
        ..product()
    };
    let p = dev
        .admit_blaslt(&other, (0, 1), &algo, WORKSPACE as u64)
        .expect("the pick");
    take_calls();
    let ticket = dev
        .launch_blaslt(0, &run(p, at), true)
        .expect("the product by itself")
        .expect("its ticket");
    dev.wait(&ticket).expect("its end");
    let calls = take_calls();
    let how = calls
        .iter()
        .find_map(|c| {
            if let Call::Matmul(m) = c {
                Some(m.how)
            } else {
                None
            }
        })
        .expect("the product");
    assert_eq!(
        (how.types, how.trans, how.elements, how.leads),
        ([68, 0], [1, 0], [14; 4], [16; 4])
    );
    assert_eq!((how.scalars, how.algorithm), ([1f32.to_bits(), 0], algo));
}

/// **What no product of the H100 had is refused, each by its own rule**: a node that nobody asked
/// the driver about, a memset outside the product's workspace or of two rows, a node of another
/// kind, and a typed edge between two calls. Control: a memset of all of the workspace passes.
#[test]
fn what_a_product_may_not_be_is_refused() {
    let _alone = alone();
    let empty = |s: &mut CoreSyms| s.graph_node_get_type = memsets_are_empty;
    let typed = |s: &mut CoreSyms| s.graph_get_edges = GetEdges::WithData(all_typed);
    let unasked = |s: &mut CoreSyms| s.graph_memset_node_get_params = None;
    let edits: [(fn(&mut CoreSyms), Product, &str); 7] = [
        (
            unasked,
            Product::One(KERNEL),
            "Node(1): Some(AddedNode { call: Some(1), work: Other })",
        ),
        (
            |s| s.graph_memset_node_get_params = Some(a_byte_before),
            Product::Cleared(KERNEL),
            "Node(1)",
        ),
        (
            |s| s.graph_memset_node_get_params = Some(a_byte_past),
            Product::Cleared(KERNEL),
            "Node(1)",
        ),
        (
            |s| s.graph_memset_node_get_params = Some(another_workspace),
            Product::Cleared(KERNEL),
            "Node(1)",
        ),
        (
            |s| s.graph_memset_node_get_params = Some(two_rows),
            Product::Cleared(KERNEL),
            "bytes: 8, rows: 2",
        ),
        (
            empty,
            Product::Cleared(KERNEL),
            "Node(1): Some(AddedNode { call: Some(1), work: Empty })",
        ),
        (typed, Product::One(KERNEL), "TypedEdge(0)"),
    ];
    for (edit, is, why) in edits {
        let pin = coral_tcb::digest::sha256(LIBRARY);
        let mut dev =
            fake_cuda_device_edited(0, Some((LIBRARY, pin)), edit).expect("the fake H100");
        let at = dev.alloc(8192).expect("memory");
        let k = load(&mut dev, c"cuda_beside_a_wrong_product");
        let (p, a) = (pick(&mut dev, 0x301, is), args(at, 1));
        let own = || CaptureCall::Kernel {
            id: k,
            args: &a,
            grid: [1, 1, 1],
        };
        let got = refused(&mut dev, &[own(), CaptureCall::Pick(run(p, at)), own()]);
        assert!(got.len() == 1 && got[0].contains(why), "{got:?}, not {why}");
    }
    let whole: fn(&mut CoreSyms) = |s| s.graph_memset_node_get_params = Some(the_whole_workspace);
    let mut dev = fake_cuda_device_edited(
        0,
        Some((LIBRARY, coral_tcb::digest::sha256(LIBRARY))),
        whole,
    )
    .expect("the fake H100");
    let at = dev.alloc(8192).expect("memory");
    let p = pick(&mut dev, 0x301, Product::Cleared(KERNEL));
    dev.capture(&[CaptureCall::Pick(run(p, at))])
        .expect("control: a memset of all of the workspace");
}

/// `cuGraphMemsetNodeGetParams` of the product's memset, as `edit` leaves it.
unsafe fn memset_as(
    node: Handle,
    p: *mut MemsetNodeParams,
    edit: fn(&mut MemsetNodeParams),
) -> c_int {
    let Some(get) = cuda::recording_syms().graph_memset_node_get_params else {
        return 1;
    };
    // SAFETY: the runtime's own arguments: one writable params struct, which the fake fills.
    unsafe {
        let status = get(node, p);
        edit(&mut *p);
        status
    }
}
unsafe extern "C" fn a_byte_before(node: Handle, p: *mut MemsetNodeParams) -> c_int {
    // SAFETY: as the caller's.
    unsafe { memset_as(node, p, |m| m.dst -= 1) }
}
unsafe extern "C" fn a_byte_past(node: Handle, p: *mut MemsetNodeParams) -> c_int {
    // SAFETY: as the caller's.
    unsafe { memset_as(node, p, |m| m.dst += WORKSPACE as u64 - 3) }
}
/// Another product's could lie there: after this one's.
unsafe extern "C" fn another_workspace(node: Handle, p: *mut MemsetNodeParams) -> c_int {
    // SAFETY: as the caller's.
    unsafe { memset_as(node, p, |m| m.dst += WORKSPACE as u64) }
}
unsafe extern "C" fn two_rows(node: Handle, p: *mut MemsetNodeParams) -> c_int {
    // SAFETY: as the caller's.
    unsafe { memset_as(node, p, |m| (m.pitch, m.height) = (256, 2)) }
}
unsafe extern "C" fn the_whole_workspace(node: Handle, p: *mut MemsetNodeParams) -> c_int {
    // SAFETY: as the caller's.
    unsafe { memset_as(node, p, |m| m.width = WORKSPACE) }
}

/// `cuGraphNodeGetType` that calls each memset an empty node.
unsafe extern "C" fn memsets_are_empty(node: Handle, ty: *mut c_int) -> c_int {
    // SAFETY: the runtime's own arguments.
    unsafe {
        let status = (cuda::recording_syms().graph_node_get_type)(node, ty);
        if *ty == NODE_TYPE_MEMSET {
            *ty = NODE_TYPE_EMPTY;
        }
        status
    }
}

/// `cuGraphGetEdges_v2` that types every edge.
unsafe extern "C" fn all_typed(
    g: Handle,
    from: *mut Handle,
    to: *mut Handle,
    data: *mut c_void,
    n: *mut usize,
) -> c_int {
    let GetEdges::WithData(get) = cuda::recording_syms().graph_get_edges else {
        return 1;
    };
    // SAFETY: the runtime's own arguments; `data` has `*n` places when it is there.
    unsafe {
        let status = get(g, from, to, data, n);
        if !data.is_null() {
            for i in 0..*n {
                data.cast::<CuGraphEdgeData>()
                    .add(i)
                    .write(CuGraphEdgeData {
                        from_port: 1,
                        to_port: 0,
                        ty: 1,
                        reserved: [0; 5],
                    });
            }
        }
        status
    }
}

/// **The eleven Llama steps pass as the H100 listed them**: as many nodes, one chain, and as many
/// typed edges.
#[test]
fn the_eleven_steps_of_the_h100_pass() {
    let _alone = alone();
    let mut dev = gpu();
    let at = dev.alloc(8192).expect("memory");
    let k = load(&mut dev, c"cuda_of_a_llama_step");
    let a = args(at, 1);
    for (s, step) in STEPS.iter().enumerate() {
        let picks: Vec<(Product, u32)> = step
            .products
            .iter()
            .zip(1..)
            .map(|(&is, n)| (is, pick(&mut dev, 0x1000 + 16 * s as u64 + n, is)))
            .collect();
        let call = |c: Option<Product>| match c {
            None => CaptureCall::Kernel {
                id: k,
                args: &a,
                grid: [1, 1, 1],
            },
            Some(is) => {
                let p = picks
                    .iter()
                    .find(|p| p.0 == is)
                    .expect("a product of the step")
                    .1;
                CaptureCall::Pick(run(p, at))
            }
        };
        let calls: Vec<CaptureCall<'_, LiveCudaFfi>> = step.calls().into_iter().map(call).collect();
        assert_eq!(calls.len(), if step.prompt { 326 } else { 358 }, "{step:?}");
        let (_, between) = dev
            .capture(&calls)
            .unwrap_or_else(|e| panic!("{:?} rows: {e:?}", step.rows));
        assert_eq!(
            between,
            (1..calls.len() as u64)
                .map(|c| (c - 1, c))
                .collect::<Vec<_>>()
        );
        let edges = edges_of(&dev);
        let nodes = nodes_of(&dev, calls.len()).into_iter().sum::<usize>();
        let read = &dev.last_read_back().expect("a read-back").nodes;
        assert!(
            !read.iter().any(|x| matches!(x.work, NodeWork::Unread)),
            "CUDA's driver is asked about every node"
        );
        assert_eq!(
            [nodes, edges.iter().filter(|e| e.2).count()],
            step.listed,
            "{:?} rows",
            step.rows
        );
        assert!(
            edges.iter().zip(0..).all(|(e, i)| (e.0, e.1) == (i, i + 1))
                && edges.len() + 1 == nodes,
            "{edges:?}"
        );
    }
}

/// Of an AMD GPU's library nodes nobody has recorded what the driver says, so it is not asked, and
/// the read-back says so.
#[test]
fn an_amd_gpus_library_nodes_are_not_asked_about() {
    // hipBLASLt's pinned tree is refused under the variables that `cargo test` sets.
    if !without_loader_variables("an_amd_gpus_library_nodes_are_not_asked_about")
        .expect("the child passes")
    {
        return;
    }
    let _alone = alone();
    let tree = [(
        "libhipblaslt.so.1".to_string(),
        LIBRARY.to_vec(),
        coral_tcb::digest::sha256(LIBRARY),
    )];
    let mut dev = fake_device(2, &tree).expect("the fake MI210");
    let at = dev.alloc(8192).expect("memory");
    let template = LtTemplate {
        compute: 2,
        trans: [111, 111],
        ..product()
    };
    let p = dev
        .admit_blaslt(&template, (0, 1), &[7, 0, 0, 0, 0, 0, 0, 0], 0)
        .expect("the pick");
    let calls = [CaptureCall::Pick(LibRun {
        workspace: 0,
        workspace_len: 0,
        ..run(p, at)
    })];
    dev.capture(&calls).expect("the capture");
    let read = &dev.last_read_back().expect("a read-back").nodes;
    assert!(
        read.len() == 2 && read.iter().all(|x| matches!(x.work, NodeWork::Unread)),
        "{read:?}"
    );
}

/// What the library and the driver refuse, each by its own status, and nothing of it is recorded.
#[test]
fn what_the_h100_refused_is_refused() {
    let _alone = alone();
    let mut dev = gpu();
    let at = dev.alloc(8192).expect("memory");
    let p = pick(&mut dev, 0x301, Product::One(KERNEL));
    let good = run(p, at);
    let mut code = |r: LibRun| {
        dev.launch_blaslt(0, &r, false)
            .map(drop)
            .map_err(|f| f.err.code().cast_signed())
    };
    take_calls();
    assert_eq!(
        code(LibRun {
            workspace: good.workspace + 64,
            ..good
        }),
        Err(CUBLAS_INVALID_VALUE),
        "a workspace off 256"
    );
    for i in [0, 1, 3] {
        let mut off = good;
        off.addrs[i] += 8;
        // C and D are one operand of a product with beta 0.
        off.addrs[2] = off.addrs[3];
        assert_eq!(code(off), Err(CUBLAS_NOT_SUPPORTED), "operand {i} off 16");
    }
    assert_eq!(take_calls(), []);
    assert_eq!(code(good), Ok(()), "control");
    assert_eq!(count(&take_calls(), |c| matches!(c, Call::Matmul(_))), 1);

    let unknown = dev.admit_blaslt(&product(), (0, 1), &[0x302; 8], WORKSPACE as u64);
    assert_eq!(
        unknown.map_err(|e| e.code().cast_signed()),
        Err(CUBLAS_NOT_SUPPORTED),
        "an algorithm nobody accepted"
    );
    accept([0x303; 8], Product::One(KERNEL), WORKSPACE);
    assert!(
        dev.admit_blaslt(&product(), (0, 1), &[0x303; 8], WORKSPACE as u64 - 1)
            .is_err(),
        "less workspace than it asks for"
    );
    let code = b"no such function\0";
    let missing = dev.load(
        code,
        &coral_tcb::digest::sha256(code),
        c"cuda_not_registered",
        [1; 3],
        0,
    );
    assert_eq!(missing.map_err(|e| e.code().cast_signed()), Err(NOT_FOUND));
    let other = fake_cuda_device_edited(1, Some((LIBRARY, [0; 32])), |_| {})
        .map(drop)
        .expect_err("a file off its pin");
    assert!(other.contains("PinMismatch"), "{other}");
}

/// **A step that never ends**: its event does not come and a wait for it does not return; a drain
/// gives up at its limit. What was recorded before it is done. Once the test lets it go, the GPU
/// closes.
#[test]
fn a_hung_step_never_ends_by_itself() {
    let _alone = alone();
    let mut dev = gpu();
    let short = Duration::from_millis(200);
    dev.set_drain_limit(short);
    let at = dev.alloc(4096).expect("memory");
    let k = load(&mut dev, c"cuda_that_hangs");
    let a = args(at, 1);
    let (graph, _) = dev
        .capture(&[CaptureCall::Kernel {
            id: k,
            args: &a,
            grid: [1, 1, 1],
        }])
        .expect("the capture");
    let before = dev.launch(0, k, &a, [1, 1, 1]).expect("a launch");
    hang::hang_next(0, Until::Released);
    let hung = dev
        .replay(graph, true)
        .expect("it is queued")
        .expect("its ticket");
    assert_eq!(hang::left(), [0; 0], "the replay is what hangs");
    assert_eq!(
        (dev.query(&before), dev.query(&hung)),
        (Ok(true), Ok(false))
    );
    let from = Instant::now();
    let drained = dev.drain().map(drop).map_err(|e| e.code().cast_signed());
    assert_eq!(drained, Err(REFUSED_DRAIN_UNFINISHED));
    assert!(from.elapsed() >= short);

    let waiting = std::thread::spawn(move || {
        let ended = dev.wait(&hung);
        (ended, dev)
    });
    let limit = Instant::now() + Duration::from_secs(20);
    while hang::waits() == 0 {
        assert!(Instant::now() < limit, "no wait came");
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(short);
    assert!(
        !waiting.is_finished(),
        "the wait stays in the vendor's call"
    );
    hang::release(0);
    let (ended, mut dev) = waiting.join().expect("the waiting thread");
    assert_eq!(ended, Ok(()));
    assert!(dev.drain().is_ok());
}

/// **Pieces in a buffer that was not laid for pages go to an H100 by a call for each**, 640 each
/// way, whatever order they lie in. One event stands behind all pieces of a way, they go before
/// what is handed to the driver next, and each piece has its own bytes at its place. The driver's
/// one call for many copies is never made: it gives wrong bytes (trust assumption
/// `std/drivers/cuda`).
#[test]
fn pieces_in_no_laid_store_go_by_a_call_for_each() {
    const PIECES: usize = 640;
    const PIECE: usize = 32 << 10;
    let _one = alone();
    let mut dev = gpu();
    let (base, host) = (
        dev.alloc(PIECES * PIECE).expect("memory"),
        dev.alloc_host(2 * PIECES * PIECE).expect("a slot"),
    );
    let mark = |i: usize| u32::try_from(i).expect("a small number").to_le_bytes();
    for i in 0..PIECES {
        dev.write_host(&host, i * PIECE, &mark(i)).expect("a write");
    }
    let near = |i: usize| RawAddr::Device(base + (i * PIECE) as u64);
    let far = |i: usize| RawAddr::MappedHost(host.addr() + (i * PIECE) as u64);
    // How many pieces stand before each event, and by how many calls they went.
    let lists = |calls: Vec<Call>| {
        let mut before = vec![(0, 0)];
        for c in &calls {
            let now = before.last_mut().expect("one");
            match c {
                Call::Copy { len, .. } if *len == PIECE => *now = (now.0 + 1, now.1 + 1),
                Call::CopyRows(n, _) => now.1 -= n - 1,
                Call::CopyBatch(n, _) => panic!("one call for {n} copies"),
                Call::EventRecord(..) => before.push((0, 0)),
                _ => {}
            }
        }
        before
    };
    take_calls();
    // Back, each to another place than its number, and out to the second half of the host's.
    for i in 0..PIECES {
        dev.copy(0, &[(near(PIECES - 1 - i), far(i), PIECE)], true)
            .expect("a copy")
            .expect("its ticket");
    }
    assert_eq!(lists(take_calls()), [(0, 0)], "they wait for each other");
    let mut last = None;
    for i in 0..PIECES {
        last = dev
            .copy(0, &[(far(PIECES + i), near(i), PIECE)], true)
            .expect("a copy");
    }
    dev.wait(&last.expect("its ticket")).expect("a wait");
    assert_eq!(
        lists(take_calls()),
        [(PIECES, PIECES), (PIECES, PIECES), (0, 0)],
        "their pieces and their calls, and an event for each way"
    );
    for i in 0..PIECES {
        let mut four = [0; 4];
        dev.read_host(&host, (PIECES + i) * PIECE, &mut four)
            .expect("a read");
        assert_eq!(four, mark(PIECES - 1 - i), "the bytes of piece {i}");
    }
}

/// A piece of a page of Qwen3.6's, the layers of a page, and the pages that a store has room for
/// here.
const PIECE: usize = 128 << 10;
const LAYERS: usize = 10;
const PAGES: usize = 6;

/// What the driver was handed: the slices of each call that moves pieces.
type Handed = Vec<Vec<(u64, u64)>>;

/// The calls that moved pieces, each with its slices as target and source, by rising target.
fn handed(calls: &[Call]) -> Handed {
    let (mut all, mut open): (Handed, Handed) = (vec![], vec![]);
    for c in calls {
        match c {
            Call::Copy { dst, src, len, .. } if *len == PIECE => open.push(vec![(*dst, *src)]),
            Call::CopyRows(n, _) => {
                let mut slices = open.split_off(open.len() - n).concat();
                slices.sort_unstable();
                all.append(&mut open);
                all.push(slices);
            }
            _ => {}
        }
    }
    all.append(&mut open);
    all
}

/// The stores of a page as the start asks for them, one a layer and in turn, and `places` places on
/// the host.
fn stores_and_places(dev: &mut CudaGpu, alike: bool, places: usize) -> (Vec<u64>, Vec<HostSlot>) {
    let stores = (0..LAYERS)
        .map(|i| {
            let left = if alike { (LAYERS - i) as u64 } else { 0 };
            dev.alloc_alike(PAGES * PIECE, left).expect("a store")
        })
        .collect();
    let host = (0..places * LAYERS)
        .map(|_| dev.alloc_host(PIECE).expect("a piece of a place"))
        .collect();
    (stores, host)
}

/// **The pieces of a page go by one call where the start laid its stores together**: each slice is
/// its piece, and the bytes are at their places, up and down. A page whose place crosses the border
/// of two blocks of host memory is two calls. Control: the same pages with stores that are
/// allocations of their own take a call a piece, and give the same bytes.
#[test]
fn a_page_of_ten_layers_goes_by_one_call() {
    let _one = alone();
    // The places are cut from blocks of 64 MiB: place 51 begins in the first and ends in the
    // second.
    const BORDER: usize = 51;
    for (alike, calls) in [(true, [1, 1, 1, 2]), (false, [LAYERS; 4])] {
        let mut dev = gpu();
        let (stores, host) = stores_and_places(&mut dev, alike, 60);
        let byte = |place: usize, layer: usize, i: usize| (i * 7 + place * 31 + layer * 3) as u8;
        for (i, slot) in host.iter().enumerate() {
            let with: Vec<u8> = (0..PIECE)
                .map(|b| byte(i / LAYERS, i % LAYERS, b))
                .collect();
            dev.write_host(slot, 0, &with).expect("a write");
        }
        let far =
            |place: usize, layer: usize| RawAddr::MappedHost(host[place * LAYERS + layer].addr());
        let near =
            |page: usize, layer: usize| RawAddr::Device(stores[layer] + (page * PIECE) as u64);
        // Each page comes from its place and goes out to another.
        let pages = [(4, 0, 20), (1, 1, 21), (5, 2, 22), (0, BORDER, 23)];
        for up in [true, false] {
            for (at, (page, from, to)) in pages.into_iter().enumerate() {
                take_calls();
                for layer in 0..LAYERS {
                    let gpu = near(page, layer);
                    let pair = if up {
                        (gpu, far(from, layer))
                    } else {
                        (far(to, layer), gpu)
                    };
                    dev.copy(1, &[(pair.0, pair.1, PIECE)], true)
                        .expect("a copy");
                }
                dev.drain().expect("the end");
                let went = handed(&take_calls());
                let wanted = if up { calls[at] } else { calls[0] };
                assert_eq!(went.len(), wanted, "alike: {alike}, up: {up}, page {page}");
                let mut slices = went.concat();
                slices.sort_unstable();
                let at = |a: RawAddr| match a {
                    RawAddr::Device(a) | RawAddr::MappedHost(a) => a,
                };
                let mut want: Vec<(u64, u64)> = (0..LAYERS)
                    .map(|l| {
                        let gpu = at(near(page, l));
                        if up {
                            (gpu, at(far(from, l)))
                        } else {
                            (at(far(to, l)), gpu)
                        }
                    })
                    .collect();
                want.sort_unstable();
                assert_eq!(slices, want, "each slice is its piece");
            }
        }
        for (_, from, to) in pages {
            for layer in 0..LAYERS {
                let mut got = vec![0; PIECE];
                dev.read_host(&host[to * LAYERS + layer], 0, &mut got)
                    .expect("a read");
                assert!(
                    got.iter()
                        .enumerate()
                        .all(|(i, b)| *b == byte(from, layer, i)),
                    "place {to}, layer {layer}"
                );
            }
        }
    }
}

/// **Buffers alike stand side by side and each is one of its own**: a copy that runs from one store
/// into the next is refused, though the driver gave them as one, and a buffer by itself takes none
/// of them.
#[test]
fn a_store_ends_where_the_next_begins() {
    let _one = alone();
    let mut dev = gpu();
    let len = PAGES * PIECE;
    let first = dev.alloc_alike(len, 3).expect("the first");
    let single = dev.alloc(len).expect("one by itself");
    let (second, third) = (dev.alloc_alike(len, 2), dev.alloc_alike(len, 1));
    let step = len as u64;
    assert_eq!((second, third), (Ok(first + step), Ok(first + 2 * step)));
    assert!(
        single < first || single >= first + 3 * step,
        "a store was given twice"
    );
    let host = dev.alloc_host(PIECE).expect("a slot");
    let mut to = |at: u64| {
        dev.copy(
            1,
            &[(RawAddr::Device(at), RawAddr::MappedHost(host.addr()), PIECE)],
            true,
        )
        .is_ok()
    };
    assert!(
        to(first + step - PIECE as u64),
        "the last piece of the first store"
    );
    assert!(!to(first + step - 256), "into the second store");
}
