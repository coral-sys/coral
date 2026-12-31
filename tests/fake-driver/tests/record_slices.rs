//! **A record sent with slices** (compiled only with `--cfg coral_fake_driver`, on the recording
//! fake vendor and the fake RCCL): the engine runner's `submit_record` over two fake GPUs, each
//! with its captured graphs.
//!
//! The record: two all-reduces on both GPUs, a readback on GPU 0, one more all-reduce on both. So
//! each GPU has two slices, and only its second ends its row.
//!
//! - Each slice makes one vendor replay, and each GPU gives one launch ticket for the record,
//!   though it has two slices.
//! - The control: the same record launch by launch makes no replay, the same all-reduces, and the
//!   same tickets.
//! - A replay that fails on GPU 1 after GPU 0's went out is the record's fault, and nothing after
//!   it is sent.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::c_int;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::HipBackend;
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::table::{coll_digest, kernel_digest};
use coral_collections::nested_lists::NestedLists;
use coral_runtime_runner::runner::record::runs_at::{RunAt, ReplaySlices};
use coral_runtime_runner::runner::record::work_list::WorkList;
use coral_runtime_runner::runner::record::{
    Doing, EventWork, LogOwner, Outbox, InvocationToSubmit, InvocationRefused, InvocationTickets,
    TransferSlots,
};
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::Sides;
use coral_fake_driver::{fake_collectives, fake_device_beside, fake_device_with, says, told};
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::graph::register_params;
use coral_ffi_fakes::rccl::set_grace;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, DeviceStream, DevRange, PackIn, InvocationFrame,
};
use support::device_table::given;
use support::{opened, opened_pair, ready};
use vstd::prelude::{Ghost, Tracked};

mod support;

/// RCCL's code for a bf16, the host's row and the bytes read back.
const BF16: i32 = 9;
const HOST: u64 = 9;
const LEN: u64 = 256;
/// What the planted vendor call returns.
const FAILED: c_int = 719;
/// The fake's records are the process's, so the tests take turns.
static ALONE: Mutex<()> = Mutex::new(());

extern "C" fn no_graph_launch(_: Handle, _: Handle) -> c_int {
    FAILED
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

/// Rank `r`'s half of the all-reduce of 256 bf16, in place on buffer `r`.
fn half(r: u64, digest: &[u8; 32]) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: r,
        device: r,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: vec![constant(1); 3],
        peer: None,
        args: vec![
            ArgData::Ptr {
                buffer: BufferIx(r),
                offset: constant(0),
            },
            ArgData::Scalar {
                value: constant(256),
                width: 8,
            },
        ],
        comm: Some(JOINED_COMM),
    }
}

/// Two GPUs, each with a graph of two all-reduces (graph 0) and one of a single one (graph 1), and
/// an outbox on GPU 0.
struct Rig {
    sides: Sides<HipBackend>,
    slot: Option<<HipBackend as Device>::Slot>,
    bases: [u64; 2],
    halves: Vec<LaunchData>,
    graphs: NestedLists<RunGraph<HipBackend>>,
    _comms: SealedCommunicators<HipBackend>,
}

/// [`Rig`], GPU 1's vendor calls changed by `edit`.
fn rig(edit: fn(&mut CoreSyms)) -> Rig {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
    let gpus = [fake_device_beside(0, |_| {}), fake_device_beside(1, edit)]
        .map(|d| d.expect("a fake device"));
    let p = opened_pair(gpus, (&c, &id), &[(0, BF16)], HOST).expect("opened");
    let mut g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &[(0, HOST, LEN)],
    )
    .expect("given");
    let bases = [g.buffers[0].base_addr(), g.buffers[1].base_addr()];
    let halves: Vec<LaunchData> = (0..2).map(|r| half(r, &digest)).collect();
    let at = PackIn {
        launches: &halves,
        frame: &frame(bases),
    };
    let packed: Vec<_> = g
        .devs
        .iter_mut()
        .map(|b| b.pack(&at).expect("packed"))
        .collect();
    let mut sides = Sides::new(g.devs, g.sides, g.sealed);
    let mut graphs = NestedLists::with_lists(2);
    for (d, half) in packed.iter().enumerate() {
        for ops in [&[half, half][..], &[half][..]] {
            let (graph, _) = sides
                .capture(
                    d,
                    ops,
                    coral_fake_driver::one_after_the_other(ops.len()).as_ref(),
                    Ghost::assume_new(),
                )
                .expect("captured");
            assert!(graphs.push(d, graph).is_ok(), "GPU {d} has a row");
        }
    }
    Rig {
        sides,
        slot: g.slots.pop(),
        bases,
        halves,
        graphs,
        _comms: g.comms,
    }
}

fn frame(bases: [u64; 2]) -> InvocationFrame {
    InvocationFrame {
        bases: vec![(0, 0, bases[0]), (1, 1, bases[1])],
        params: vec![],
    }
}

/// The record's slices: each GPU's first two all-reduces, then its last one, which ends its row.
fn slices() -> [RunAt; 4] {
    let at = |lo, hi, dev, graph, last| RunAt {
        lo,
        hi,
        dev,
        graph,
        last,
    };
    [
        at(0, 2, 0, 0, false),
        at(2, 4, 1, 0, false),
        at(5, 6, 0, 1, true),
        at(6, 7, 1, 1, true),
    ]
}

/// The list of `events` without the entries of the slices `at`.
fn without<'a>(events: impl IntoIterator<Item = EventWork<'a>>, at: &[RunAt]) -> WorkList<'a> {
    let mut list = WorkList::new(0);
    for (i, w) in events.into_iter().enumerate() {
        match at.iter().find(|a| (a.lo..a.hi).contains(&i)) {
            Some(a) if a.lo == i => list.skip(a, Ghost::assume_new(), Ghost::assume_new()),
            Some(_) => {}
            None => list.push(w, Ghost::assume_new()),
        }
    }
    list
}

/// Submits the record with the slices `at`; each GPU's launches between two readbacks stand
/// together.
fn submit(r: &mut Rig, at: &[RunAt]) -> Result<InvocationTickets<HipBackend>, InvocationRefused> {
    let slot = r.slot.take().expect("one record a rig");
    let read = Doing::Read {
        src: DevRange::new(0, r.bases[0], LEN),
        dst: <HipBackend as DeviceMemory>::slot_range(&slot),
    };
    let sum = |unit, d| EventWork {
        after: Ghost::assume_new(),
        unit,
        local: 0,
        owner: LogOwner::Device(d),
        work: Doing::Launch(&r.halves),
    };
    let read = EventWork {
        after: Ghost::assume_new(),
        unit: 2,
        local: 0,
        owner: LogOwner::Device(0),
        work: read,
    };
    let events = [
        sum(0, 0),
        sum(1, 0),
        sum(0, 1),
        sum(1, 1),
        read,
        sum(3, 0),
        sum(3, 1),
    ];
    let mut slots: Vec<TransferSlots<HipBackend>> = (0..2)
        .map(|_| TransferSlots {
            stage: vec![],
            reads: vec![],
            kept: vec![],
        })
        .collect();
    slots[0].reads.push(Outbox {
        slot,
        last: Tracked::assume_new(),
    });
    let list = without(events, at);
    let rec = InvocationToSubmit {
        k: 0,
        events: &list,
        frame: frame(r.bases),
    };
    let runs = ReplaySlices {
        at,
        graphs: &r.graphs,
    };
    r.sides.submit_record(
        &rec,
        (&FillKernel, &[]),
        &runs,
        &mut slots,
        Tracked::assume_new(),
    )
}

/// The vendor calls since the last look: graphs launched, all-reduces run and events recorded.
fn counts() -> (usize, usize, usize) {
    let calls = take_calls();
    let n = |f: fn(&Call) -> bool| calls.iter().filter(|c| f(c)).count();
    (
        n(|c| matches!(c, Call::GraphLaunch(..))),
        n(|c| matches!(c, Call::Coll(_))),
        n(|c| matches!(c, Call::EventRecord(..))),
    )
}

#[test]
fn a_slice_is_one_replay_and_a_gpu_gives_one_ticket() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    // Slices, then the control: the same record launch by launch.
    for (at, graphs) in [(&slices()[..], 4), (&[][..], 0)] {
        let mut r = rig(|_| {});
        counts();
        let t = submit(&mut r, at).unwrap_or_else(|_| panic!("refused with {} slices", at.len()));
        // Three events: the readback's, and one for all the launches of each GPU.
        assert_eq!(counts(), (graphs, 6, 3), "{} slices", at.len());
        assert_eq!(
            t.lasts.iter().map(|x| x.0).collect::<Vec<_>>(),
            [0, 1],
            "a launch ticket a GPU"
        );
        assert_eq!((t.uploads.len(), t.reads.len()), (0, 1));
        for (d, t) in t
            .lasts
            .iter()
            .map(|x| (x.0, &x.1))
            .chain(t.reads.iter().map(|t| (0, t)))
        {
            assert!(
                matches!(r.sides.observe(d, t, true), Ok(Some(_))),
                "GPU {d}"
            );
        }
    }
}

/// GPU 1's first two launches go by themselves and its last one as a slice, with no other event of
/// its own between: the slice ends its row, and the launch before it gives no ticket.
#[test]
fn a_launch_before_a_slice_of_its_gpu_gives_no_ticket() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut r = rig(|_| {});
    counts();
    let t = submit(&mut r, &slices()[3..]).unwrap_or_else(|_| panic!("refused with one slice"));
    // The readback's event, that of GPU 0's last launch, and that of GPU 1's slice.
    assert_eq!(counts(), (1, 6, 3));
    assert_eq!(
        t.lasts.iter().map(|x| x.0).collect::<Vec<_>>(),
        [0, 1],
        "one launch ticket a GPU"
    );
}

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

/// One GPU with a graph of one kernel's launch: the sides, the graph's row, the launch and the
/// frame.
fn one_gpu() -> (
    Sides<HipBackend>,
    NestedLists<RunGraph<HipBackend>>,
    [LaunchData; 1],
    InvocationFrame,
) {
    let code = b"a fake code object: one pointer\0".to_vec();
    let sha = coral_tcb::digest::sha256(&code);
    let k = KernelFile {
        code_sha256: sha,
        code,
        symbol: b"k_one_ptr".to_vec(),
        smem: 0,
        block: [1; 3],
        abi_sizes: vec![8],
        by_value: vec![],
        cluster: [1; 3],
        pdl: None,
        slots: vec![],
        unread: None,
        need: None,
        manifest: "the kernel".into(),
    };
    register_params("k_one_ptr", &[8]);
    let dev =
        fake_device_with(0, |s| s.func_get_param_info = Some(one_word)).expect("a fake device");
    let mut p = opened(vec![(0, ready(dev, None))], HOST, HOST + 1).expect("opened");
    p.devs[0].load_kernel(&k).expect("the kernel");
    let mut g = given(p.session, (p.devs, p.comms, p.hosts), &[(0, 512)], &[]).expect("given");
    let one = [LaunchData {
        args: vec![ArgData::Ptr {
            buffer: BufferIx(0),
            offset: constant(0),
        }],
        comm: None,
        ..half(0, &kernel_digest(&k).expect("a digest"))
    }];
    let frame = InvocationFrame {
        bases: vec![(0, 0, g.buffers[0].base_addr())],
        params: vec![],
    };
    let packed = g.devs[0]
        .pack(&PackIn {
            launches: &one,
            frame: &frame,
        })
        .expect("packed");
    let mut sides = Sides::new(g.devs, g.sides, g.sealed);
    let mut graphs = NestedLists::with_lists(1);
    let (graph, _) = sides
        .capture(
            0,
            &[&packed],
            coral_fake_driver::one_after_the_other(1).as_ref(),
            Ghost::assume_new(),
        )
        .expect("captured");
    assert!(graphs.push(0, graph).is_ok(), "the GPU has a row");
    (sides, graphs, one, frame)
}

/// On [`one_gpu`], a record of two launches whose list leaves out the slices `left_out`, sent with
/// the slices `at`.
fn two_launches(left_out: &[RunAt], at: &[RunAt]) -> Result<usize, InvocationRefused> {
    let (mut sides, graphs, one, frame) = one_gpu();
    let launch = |unit| EventWork {
        after: Ghost::assume_new(),
        unit,
        local: 0,
        owner: LogOwner::Device(0),
        work: Doing::Launch(&one),
    };
    let list = without([launch(0), launch(1)], left_out);
    counts();
    let rec = InvocationToSubmit {
        k: 0,
        events: &list,
        frame,
    };
    let mut slots = vec![TransferSlots {
        stage: vec![],
        reads: vec![],
        kept: vec![],
    }];
    let runs = ReplaySlices {
        at,
        graphs: &graphs,
    };
    let t = sides.submit_record(
        &rec,
        (&FillKernel, &[]),
        &runs,
        &mut slots,
        Tracked::assume_new(),
    );
    t.map(|t| t.lasts.len())
}

/// The slice of launch `i` of [`two_launches`].
fn alone(i: usize) -> [RunAt; 1] {
    [RunAt {
        lo: i,
        hi: i + 1,
        dev: 0,
        graph: 0,
        last: i == 1,
    }]
}

/// The same on one GPU: a kernel launched twice, the second time as a slice.
#[test]
fn on_one_gpu_a_launch_before_a_slice_gives_no_ticket() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let tickets = two_launches(&alone(1), &alone(1)).unwrap_or_else(|_| panic!("refused"));
    assert_eq!(counts(), (1, 0, 1), "one replay, and its event alone");
    assert_eq!(tickets, 1, "one launch ticket");
}

/// How many launches and graphs the GPU got since the last look.
fn sent() -> usize {
    let work = |c: &Call| matches!(c, Call::Launch { .. } | Call::GraphLaunch(..));
    take_calls().iter().filter(|c| work(c)).count()
}

/// **A list without an event's entry, sent without the slice that has the event, is refused
/// there**, and nothing after it goes out. A checked caller cannot send one
/// (`holds_unsliced_events`).
#[test]
fn an_event_in_no_slice_and_without_an_entry_is_refused() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let first = two_launches(&alone(0), &[]);
    assert!(
        matches!(first, Err(InvocationRefused::NothingQueued(None))),
        "the first event"
    );
    assert_eq!(sent(), 0, "nothing was sent");
    let second = two_launches(&alone(1), &[]);
    assert!(
        matches!(second, Err(InvocationRefused::OutOfSlots)),
        "the second event"
    );
    assert_eq!(sent(), 1, "the first launch alone");
}

#[test]
fn a_replay_that_fails_on_gpu_1_ends_the_record() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(Duration::from_millis(100));
    let mut r = rig(|s| s.graph_launch = no_graph_launch);
    counts();
    let refused = submit(&mut r, &slices());
    assert!(
        matches!(&refused, Err(InvocationRefused::Faulted(x)) if (x.device, told(&x.fault)) == (1, says(FAILED))),
        "the vendor's code comes back, and that it was GPU 1"
    );
    assert_eq!(
        counts(),
        (1, 2, 0),
        "GPU 0's first slice went out, and nothing after GPU 1's failure"
    );
}
