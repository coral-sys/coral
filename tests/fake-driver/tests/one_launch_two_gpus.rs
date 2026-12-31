//! **One record on two fake GPUs, a kernel before and after an all-reduce, through the runner's own
//! launch path** (compiled only with `--cfg coral_fake_driver`, on two recording fake devices and
//! the fake RCCL). Each device joins communicator 0 at its rank and loads the all-reduce, as the
//! GPU path does, and loads one kernel. Then the engine runner's `Sides::launch` (pack, then the
//! backend's one `launch`) submits, on both devices: the kernel, the all-reduce (one half a device)
//! and the kernel again. Every one of the six launches must be accepted, and the fake must have
//! seen exactly one RCCL call on each device, the two halves agreeing. This is the path the runner
//! takes for every launch event, so a collective must reach its communicator through it: when the
//! backend's `launch` gives a collective's packed call no communicator, the all-reduce is refused
//! (`REFUSED_MIXED`, code -14000), and this test fails with that code in its message.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::c_int;
use std::sync::Arc;

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::HipBackend;
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::table::{coll_digest, kernel_digest};
use coral_runtime_runner::runner::sides::Sides;
use coral_fake_driver::{fake_collectives, fake_device_with};
use coral_driver_ffi::Handle;
use coral_ffi_fakes::rccl as fake;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{PackIn, InvocationFrame, Waits};
use vstd::prelude::{Ghost, Tracked};
use support::device_table::{all, given};
use support::opened_pair;

mod support;

/// RCCL's code for a bf16.
const BF16: i32 = 9;

/// A kernel of one 8-byte parameter (HIP gives no parameter info; the fake runtime takes it from
/// here).
unsafe extern "C" fn one_word(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 0 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (0, 8) };
    0
}

fn constant(n: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The kernel: a fake code object of one pointer parameter.
fn kernel() -> KernelFile {
    let code = b"a fake code object: one pointer\0".to_vec();
    KernelFile {
        code_sha256: coral_tcb::digest::sha256(&code),
        code,
        symbol: b"k_one_ptr".to_vec(),
        smem: 0,
        block: [1, 1, 1],
        abi_sizes: vec![8],
        by_value: vec![],
        cluster: [1; 3],
        pdl: None,
        slots: vec![],
        unread: None,
        need: None,
        manifest: "the kernel".into(),
    }
}

/// The kernel's launch on device `d`, on its buffer.
fn compute(digest: &[u8; 32], d: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: d,
        device: d,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: vec![constant(1); 3],
        peer: None,
        args: vec![ArgData::Ptr {
            buffer: BufferIx(d),
            offset: constant(0),
        }],
        comm: None,
    }
}

/// The all-reduce of 256 bf16 on each device's buffer: one half a device, rank `d` on device `d`.
fn all_reduce(digest: &[u8; 32]) -> Vec<LaunchData> {
    (0..2)
        .map(|d| LaunchData {
            kernel: 1,
            rank: d,
            device: d,
            digest: digest.to_vec(),
            grid: vec![constant(1); 3],
            block: vec![constant(1); 3],
            peer: None,
            args: vec![
                ArgData::Ptr {
                    buffer: BufferIx(d),
                    offset: constant(0),
                },
                ArgData::Scalar {
                    value: constant(256),
                    width: 8,
                },
            ],
            comm: Some(JOINED_COMM),
        })
        .collect()
}

#[test]
fn a_kernel_an_all_reduce_and_a_kernel_on_two_fake_gpus_through_sides_launch() {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let coll = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("the all-reduce's digest");
    let k = kernel_digest(&kernel()).expect("the kernel's digest");
    let id = c.unique_id().expect("an id");
    // Each device joined to the group at its row as its rank, with the all-reduce and the kernel
    // loaded, and its buffer.
    let devs = [0, 1].map(|d| {
        fake_device_with(d, |s| s.func_get_param_info = Some(one_word)).expect("a fake device")
    });
    let mut p = opened_pair(devs, (&c, &id), &[(0, BF16)], 2).expect("opened");
    for b in &mut p.devs {
        b.load_kernel(&kernel()).expect("the kernel");
    }
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &[],
    )
    .expect("given");
    let [x0, x1] = all(g.buffers).map(|x| x.base_addr());
    // Buffer d on device d.
    let frame = InvocationFrame {
        bases: vec![(0, 0, x0), (1, 1, x1)],
        params: vec![],
    };
    let mut sides = Sides::new(g.devs, g.sides, g.sealed);
    let none = || Waits::<HipBackend> {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let sum = all_reduce(&coll);
    let events: [(&str, Vec<Vec<LaunchData>>); 3] = [
        (
            "the kernel before",
            vec![vec![compute(&k, 0)], vec![compute(&k, 1)]],
        ),
        ("the all-reduce", vec![sum.clone(), sum]),
        (
            "the kernel after",
            vec![vec![compute(&k, 0)], vec![compute(&k, 1)]],
        ),
    ];
    take_calls();
    for (what, per_device) in &events {
        for (d, launches) in per_device.iter().enumerate() {
            let x = PackIn {
                launches,
                frame: &frame,
            };
            let r = sides.launch(d, Ghost::assume_new(), &x, false, none());
            if let Err(f) = r {
                panic!("{what} on device {d}: refused, {f:?}");
            }
        }
    }
    let made = take_calls();
    let colls: Vec<&fake::Coll> = made
        .iter()
        .filter_map(|c| if let Call::Coll(x) = c { Some(x) } else { None })
        .collect();
    let ranks: Vec<u32> = colls.iter().map(|x| x.comm.rank).collect();
    assert_eq!(ranks, vec![0, 1], "one RCCL call on each device: {colls:?}");
    assert!(
        colls
            .iter()
            .all(|x| matches!(x.op, fake::Op::AllReduce) && x.count == 256),
        "{colls:?}"
    );
    assert_eq!(
        made.iter()
            .filter(|c| matches!(c, Call::Launch { .. }))
            .count(),
        4,
        "the four kernel launches"
    );
    assert_eq!(
        fake::mismatches(&made),
        Vec::<String>::new(),
        "the two halves agree"
    );
}
