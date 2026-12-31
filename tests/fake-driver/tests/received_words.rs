//! **What the vendor call receives is what the packed op says**, word for word and in order
//! (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL).
//! The log's entries are ghost, so no test reads one; the entry holds the words of the packed op
//! (`launch_op`, `copy_op`, verified), and this checks the other side, which no proof sees: the
//! backend's raw calls pass those words to the vendor. Each call below goes through the backend's
//! own `pack` and `launch`, `upload`, `read_into`, `capture` or `replay`; the words it must receive
//! are worked out here from the plan's data, never read back from the backend.
//!
//! Covered: a kernel's arguments (pointer with an offset, 4-byte and 8-byte scalar, null), grid,
//! block and dynamic shared memory, called and replayed; that of two kernels of one symbol, whose
//! code alone differs, the one of the launch runs; a hipBLASLt product's four operands, layouts,
//! workspace, types, transposes, scalars, element types and algorithm, as its manifest's lines say
//! them, called and replayed (the binding refuses a batch of more than one); the source,
//! destination and length of an upload and a readback, and an upload's bytes; an all-gather's
//! buffers, count, kind, element type, group and rank, called and replayed.
//!
//! And for each launch and replay: the vendor records one event, after the call, when a ticket is
//! asked for, and none when none is.
//!
//! Control, for each of them: the fake records the same call with its first two operands swapped
//! (`recorder::swap_next_words`), as if the wrapper had passed them the wrong way round, and the
//! comparison refuses it.
//!
//! And for each launch, replay, upload and readback after three tickets, two of them of the other
//! stream: its own stream waits for the events of those two before the call, for each once, and the
//! call is on that stream. Its own stream's ticket needs no wait. Two kernels of one op reach the
//! vendor in the op's order.
//!
//! Left out: an all-reduce (in place, so its two operands are one buffer;
//! `one_launch_two_gpus.rs` checks its count); and CUDA's bindings, which have no fake.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::collections::BTreeSet;
use std::ffi::c_int;
use std::sync::Arc;

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::{HipBackend, HipGpu};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::SimtTicket;
use coral_backend_gpu::files::{KernelFile, PickFile};
use coral_backend_gpu::table::{coll_digest, kernel_digest, pick_parts};
use coral_fake_driver::{fake_collectives, fake_device, fake_device_with, without_loader_variables};
use coral_driver_ffi::Handle;
use coral_ffi_fakes::graph::register_params;
use coral_ffi_fakes::rccl::Op;
use coral_ffi_fakes::recorder::{code_of, modules, swap_next_words, take_calls, Call};
use coral_kernel_host::contract::HostSliceUnit;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_kernel_host::slice::HostSlice;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, DeviceStream, DeviceGraph, DevRange, PackIn, InvocationFrame, Waits,
};
use coral_runtime_plugin::plugin::host::{HostCall, HostRead, HostSide};
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use vstd::prelude::{Ghost, Tracked};
use support::device_table::{all, given};
use support::{given_alone, opened, opened_pair, ready};

mod support;

/// RCCL's code for a bf16.
const BF16: i32 = 9;
/// The host row.
const HOST: u64 = 2;
/// The test kernel's parameter sizes.
const SIZES: [usize; 5] = [8, 8, 4, 8, 8];
/// Its dynamic shared memory, in bytes.
const SHARED: u32 = 2048;

/// The words one vendor call received, each as its bytes.
type Words = Vec<Vec<u8>>;

fn word(x: u64) -> Vec<u8> {
    x.to_le_bytes().to_vec()
}

/// The words of a recorded call that carries operands.
fn words(c: &Call) -> Option<Words> {
    match c {
        Call::Launch {
            grid,
            block,
            shared,
            args,
            ..
        } => {
            let dims = grid
                .iter()
                .chain(block)
                .chain([shared])
                .map(|&x| word(u64::from(x)));
            Some(args.iter().map(|a| a.to_vec()).chain(dims).collect())
        }
        Call::Matmul(m) => {
            let shapes = m.shapes.iter().flat_map(|&(rows, cols)| [rows, cols]);
            let workspace = [m.workspace.0, m.workspace.1 as u64];
            let how = m
                .how
                .types
                .into_iter()
                .chain(m.how.elements)
                .map(|x| u64::from(x.cast_unsigned()));
            let how = how.chain(m.how.trans.into_iter().chain(m.how.scalars).map(u64::from));
            let how = how
                .chain(m.how.leads.map(i64::cast_unsigned))
                .chain(m.how.algorithm);
            Some(
                m.ops
                    .into_iter()
                    .chain(shapes)
                    .chain(workspace)
                    .chain(how)
                    .map(word)
                    .collect(),
            )
        }
        Call::Copy { dst, src, len, .. } => Some([*src, *dst, *len as u64].map(word).to_vec()),
        Call::Coll(x) => {
            let (kind, element) = (x.op as u64, u64::from(x.dtype.cast_unsigned()));
            let on = [x.comm.group, x.comm.rank.into(), x.comm.nranks.into()];
            Some(
                [x.send, x.recv, x.count as u64, kind, element]
                    .into_iter()
                    .chain(on)
                    .map(word)
                    .collect(),
            )
        }
        _ => None,
    }
}

/// **`run` makes the vendor receive `want`**, one entry a call, and the comparison sees two swapped
/// words: with the planted swap the first call differs from `want`, by exactly that.
fn check(what: &str, want: &[Words], mut run: impl FnMut()) {
    let mut received = || {
        take_calls();
        run();
        take_calls().iter().filter_map(words).collect::<Vec<_>>()
    };
    assert_eq!(
        received(),
        want,
        "{what}: the vendor received other words than the packed op's"
    );
    let mut planted = want.to_vec();
    planted[0].swap(0, 1);
    assert_ne!(
        planted, want,
        "{what}: a swap that shows nothing is no control"
    );
    swap_next_words();
    assert_eq!(received(), planted, "{what}: planted swap");
}

/// **`calls` are one packed op's work and its event**: an event exactly when `record`, and then as
/// the last call.
fn event_exactly(calls: &[Call], record: bool) -> bool {
    let event = |c: &Call| matches!(c, Call::EventRecord(..));
    let ran = calls.iter().any(|c| words(c).is_some());
    let events = calls.iter().filter(|c| event(c)).count();
    ran && events == usize::from(record) && calls.last().is_some_and(event) == record
}

/// **`run`, told whether to ask for a ticket, makes the vendor record an event exactly then**, as
/// its last call. Controls: the same calls without their event, with it first, or with one that
/// nobody asked for are not accepted.
fn event_when_asked(what: &str, mut run: impl FnMut(bool) -> Option<SimtTicket>) {
    for record in [false, true] {
        take_calls();
        assert_eq!(
            run(record).is_some(),
            record,
            "{what}: a ticket exactly when asked for"
        );
        let mut calls = take_calls();
        assert!(
            event_exactly(&calls, record),
            "{what}: record {record}: {calls:?}"
        );
        assert!(
            !event_exactly(&calls, !record),
            "{what}: planted: an event missing, or one nobody asked for"
        );
        calls.rotate_right(1);
        assert_eq!(
            event_exactly(&calls, record),
            !record,
            "{what}: planted: the event before the call"
        );
    }
}

/// The tickets that a call waits for: one readback on stream 0 and two on stream 1, each into a
/// slot of its own.
struct Before {
    tickets: Vec<SimtTicket>,
    /// The vendor's event of each, and its stream.
    events: Vec<(u64, u64)>,
}

impl Before {
    /// Three readbacks of the 64 bytes at `base` on `b`, which is at row `row`.
    fn new(
        b: &mut HipBackend,
        (row, base): (u64, u64),
        slots: [<HipBackend as Device>::Slot; 3],
    ) -> Before {
        let (mut tickets, mut events) = (vec![], vec![]);
        for (stream, slot) in [0, 1, 1].into_iter().zip(slots) {
            take_calls();
            let t = b.read_into(
                stream,
                Ghost::assume_new(),
                &DevRange::new(row, base, 64),
                slot,
                &none(),
            );
            tickets.push(t.unwrap_or_else(|(f, _)| panic!("a readback: {f:?}")));
            events.extend(take_calls().iter().filter_map(|c| match c {
                Call::EventRecord(event, stream) => Some((*event, *stream)),
                _ => None,
            }));
        }
        assert_eq!(events.len(), 3, "an event for each ticket");
        // Were two of one event, a wait that takes one of them twice, or its own stream's, would
        // look right.
        let own: BTreeSet<u64> = events.iter().map(|e| e.0).collect();
        assert_eq!(
            own.len(),
            3,
            "two tickets that are both live share an event: {events:?}"
        );
        assert!(
            events[0].1 != events[1].1 && events[1].1 == events[2].1,
            "two streams: {events:?}"
        );
        Before { tickets, events }
    }

    /// **`run`, on stream `stream` and given the waits, makes that stream wait for the other
    /// stream's tickets, then does its work there.** Control: given no ticket it waits for none, so
    /// a wait that was dropped would show.
    fn waited_for(&self, what: &str, stream: usize, mut run: impl FnMut(&Waits<'_, HipBackend>)) {
        let here = self.events[stream].1;
        let mut waited = |w: &Waits<'_, HipBackend>| {
            take_calls();
            run(w);
            let calls = take_calls();
            let at = calls
                .iter()
                .position(|c| stream_of(c).is_some())
                .expect("its work");
            assert!(
                calls.iter().filter_map(stream_of).all(|s| s == here),
                "{what}: work on another stream: {calls:?}"
            );
            assert!(
                !calls[at..]
                    .iter()
                    .any(|c| matches!(c, Call::StreamWait(..))),
                "{what}: a wait after the work"
            );
            calls[..at]
                .iter()
                .filter(|c| matches!(c, Call::StreamWait(..)))
                .cloned()
                .collect::<Vec<_>>()
        };
        let other = self.events.iter().filter(|e| e.1 != here);
        let want: Vec<Call> = other
            .map(|(event, _)| Call::StreamWait(here, *event))
            .collect();
        assert!(!want.is_empty(), "{what}: no wait to look for");
        let tickets: Vec<&SimtTicket> = self.tickets.iter().collect();
        let after = Waits {
            device: &tickets,
            host: Tracked::assume_new(),
            sid: Ghost::assume_new(),
        };
        assert_eq!(
            waited(&after),
            want,
            "{what}: the waits of its stream are not its tickets'"
        );
        assert_eq!(waited(&none()), [], "{what}: control: no ticket, no wait");
    }
}

/// The stream of a recorded call that does work.
fn stream_of(c: &Call) -> Option<u64> {
    match c {
        Call::Launch { stream, .. } | Call::Copy { stream, .. } => Some(*stream),
        Call::Matmul(m) => Some(m.stream),
        Call::Coll(x) => Some(x.stream),
        Call::GraphLaunch(_, stream) => Some(*stream),
        _ => None,
    }
}

/// The test kernel's parameters (HIP gives no parameter info; the fake runtime takes it from here).
unsafe extern "C" fn five_words(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    let Some(&n) = SIZES.get(i) else { return 1 };
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (8 * i, n) };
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

fn ptr(buffer: u64, offset: i64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(buffer),
        offset: constant(offset),
    }
}

fn scalar(value: i64, width: u64) -> ArgData {
    ArgData::Scalar {
        value: constant(value),
        width,
    }
}

/// One launch of the code `digest` on device `device`.
fn launch(
    digest: &[u8; 32],
    device: u64,
    dims: [[i64; 3]; 2],
    args: Vec<ArgData>,
    comm: Option<u64>,
) -> LaunchData {
    let [grid, block] = dims.map(|d| d.map(constant).to_vec());
    LaunchData {
        kernel: 0,
        rank: device,
        device,
        digest: digest.to_vec(),
        grid,
        block,
        peer: None,
        args,
        comm,
    }
}

fn none() -> Waits<'static, HipBackend> {
    Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// The backend on `dev`, at row 0, with `N` buffers of `len` bytes and their bases, and the tickets
/// to wait for.
fn open<const N: usize>(dev: HipGpu, len: u64) -> (HipBackend, [u64; N], Before) {
    let g = given_alone(dev, (0, HOST), &[len; N], &[64; 3]).expect("given");
    let [mut b] = all(g.devs);
    let bases = all::<_, N>(g.buffers).map(|x| x.base_addr());
    let before = Before::new(&mut b, (0, bases[0]), all(g.slots));
    (b, bases, before)
}

/// Packs `l` on `b` at the buffer bases `bases`, then checks the words it runs with and the tickets
/// it waits for, called on each of `streams` and replayed.
fn called_and_replayed(
    what: &str,
    (b, before, streams): (&mut HipBackend, &Before, &[usize]),
    l: LaunchData,
    bases: Vec<(u64, u64, u64)>,
    want: Words,
) {
    let frame = InvocationFrame {
        bases,
        params: vec![],
    };
    let p = b
        .pack(&PackIn {
            launches: &[l],
            frame: &frame,
        })
        .expect("packed");
    let want = [want];
    check(what, &want, || {
        b.launch(0, Ghost::assume_new(), &p, &none(), false)
            .expect("launched");
    });
    event_when_asked(what, |record| {
        b.launch(0, Ghost::assume_new(), &p, &none(), record)
            .expect("launched")
    });
    for &stream in streams {
        before.waited_for(what, stream, |w| {
            b.launch(u32::from(stream == 1), Ghost::assume_new(), &p, w, false)
                .expect("launched");
        });
    }
    let (g, _) = b
        .capture(&[&p], coral_fake_driver::one_after_the_other(1).as_ref())
        .expect("captured");
    check(&format!("{what}, replayed"), &want, || {
        b.replay(0, &g, Ghost::assume_new(), &none(), false)
            .expect("replayed");
    });
    event_when_asked(&format!("{what}, replayed"), |record| {
        b.replay(0, &g, Ghost::assume_new(), &none(), record)
            .expect("replayed")
    });
    before.waited_for(&format!("{what}, replayed"), 0, |w| {
        b.replay(0, &g, Ghost::assume_new(), w, false)
            .expect("replayed");
    });
}

fn a_kernel() {
    let code = b"a fake code object: five words\0".to_vec();
    let k = KernelFile {
        code_sha256: coral_tcb::digest::sha256(&code),
        code,
        symbol: b"k_five_words".to_vec(),
        smem: SHARED,
        block: [4, 5, 6],
        abi_sizes: SIZES.to_vec(),
        by_value: vec![],
        cluster: [1; 3],
        pdl: None,
        slots: vec![],
        unread: None,
        need: None,
        manifest: "the kernel".into(),
    };
    register_params("k_five_words", &SIZES);
    let dev =
        fake_device_with(0, |s| s.func_get_param_info = Some(five_words)).expect("a fake device");
    let (mut b, [x, y], before) = open(dev, 512);
    let of_k = modules();
    b.load_kernel(&k).expect("the kernel");
    let args = vec![
        ptr(0, 16),
        ptr(1, 0),
        scalar(-3, 4),
        scalar(1 << 40, 8),
        ArgData::Null,
    ];
    let l = launch(
        &kernel_digest(&k).expect("a digest"),
        0,
        [[1, 2, 3], [4, 5, 6]],
        args,
        None,
    );
    let mut want = vec![
        word(x + 16),
        word(y),
        (-3i32).to_le_bytes().to_vec(),
        word(1 << 40),
        word(0),
    ];
    want.extend((1..=6).chain([u64::from(SHARED)]).map(word));
    let bases = vec![(0, 0, x), (1, 0, y)];
    let first = l.clone();
    let mut second = l.clone();
    second.args[2] = scalar(9, 4);
    called_and_replayed(
        "a kernel",
        (&mut b, &before, &[0, 1]),
        l.clone(),
        bases.clone(),
        want.clone(),
    );

    // Two kernels of one op, told apart by one number: in the op's order, and the other way round
    // when the op is.
    let mut other = want.clone();
    other[2] = 9i32.to_le_bytes().to_vec();
    assert_ne!(want, other);
    let frame = InvocationFrame {
        bases,
        params: vec![],
    };
    for (launches, want) in [
        ([l.clone(), second.clone()], [&want, &other]),
        ([second, l], [&other, &want]),
    ] {
        let p = b
            .pack(&PackIn {
                launches: &launches,
                frame: &frame,
            })
            .expect("packed");
        take_calls();
        b.launch(0, Ghost::assume_new(), &p, &none(), false)
            .expect("launched");
        let got: Vec<Words> = take_calls().iter().filter_map(words).collect();
        assert_eq!(
            got.iter().collect::<Vec<_>>(),
            want,
            "two kernels of one op"
        );
    }

    // Two kernels of one symbol, block and signature: each launch, called and replayed, runs the
    // function of its own code object.
    let code = b"another fake code object: five words\0".to_vec();
    let twin = KernelFile {
        code_sha256: coral_tcb::digest::sha256(&code),
        code,
        manifest: "its twin".into(),
        ..k.clone()
    };
    let next = modules();
    register_params("k_five_words", &SIZES);
    b.load_kernel(&twin).expect("the twin");
    assert_eq!(
        (of_k + 1, modules()),
        (next, next + 1),
        "a code object for each"
    );
    for (k, module) in [(&k, of_k), (&twin, next), (&k, of_k)] {
        let l = LaunchData {
            digest: kernel_digest(k).expect("a digest").to_vec(),
            ..first.clone()
        };
        let p = b
            .pack(&PackIn {
                launches: &[l],
                frame: &frame,
            })
            .expect("packed");
        let (g, _) = b
            .capture(&[&p], coral_fake_driver::one_after_the_other(1).as_ref())
            .expect("captured");
        take_calls();
        b.launch(0, Ghost::assume_new(), &p, &none(), false)
            .expect("launched");
        b.replay(0, &g, Ghost::assume_new(), &none(), false)
            .expect("replayed");
        let calls = take_calls();
        let ran = calls.iter().filter_map(|c| {
            if let Call::Launch { func, .. } = c {
                Some(code_of(*func))
            } else {
                None
            }
        });
        assert_eq!(
            ran.collect::<Vec<_>>(),
            [Some(module); 2],
            "{}: another code object's function ran",
            k.manifest
        );
    }
}

/// A served pick (rows 129 to 256; A is 14336 by 4096), its library's digest replaced by the fake
/// tree's.
fn a_product() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../std/kernels/mi210/kernels/hipblaslt/manifests/lt_l31_tp1_down_m256_8c4e3458.manifest");
    let text = std::fs::read_to_string(path).expect("the pick's manifest");
    let so = b"a fake hipBLASLt".to_vec();
    let pin = coral_tcb::digest::sha256(&so);
    let dev = fake_device(0, &[("rocm/libhipblaslt.so.1".into(), so, pin)]).expect("a fake device");
    let library: String = dev
        .blaslt_digest()
        .expect("the fake library")
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect();
    let lines = text.lines().map(|l| {
        if l.starts_with("code-sha256 ") {
            format!("code-sha256 {library}\n")
        } else {
            format!("{l}\n")
        }
    });
    let manifest: Vec<u8> = lines.collect::<String>().into_bytes();
    let digest = pick_parts(&manifest).expect("the pick").digest;
    let (inner, outer, rows) = (14336u64, 4096u64, 200u64);
    // Each as long as A, the longest: any two could be swapped and still pass the bindings' bounds
    // checks.
    let (mut b, [w, x, d], before) = open(dev, 2 * inner * outer);
    b.load_pick(&PickFile {
        name: "the pick".into(),
        manifest,
        takes: [1; 6],
    })
    .expect("admitted");
    let args = vec![
        ptr(0, 0),
        ptr(1, 0),
        ptr(2, 0),
        scalar(200, 4),
        ArgData::Null,
        scalar(0, 8),
    ];
    let l = launch(&digest, 0, [[1; 3]; 2], args, None);
    // A is the weight, B is x, C and D are d; then the four layouts and no workspace.
    let mut want = vec![
        w, x, d, d, inner, outer, inner, rows, outer, rows, outer, rows, 0, 0,
    ];
    // Then how, read here from the manifest's own lines: `lt-op` has the two types, the two
    // transposes and beta, a `lt-matrix` line its element type first and its leading dimension
    // fourth, and `lt-algo` the algorithm's bytes. Alpha is 1.
    let fields = |key: &str| -> Vec<&str> {
        let line = text
            .lines()
            .find_map(|l| l.strip_prefix(&format!("family {key} ")))
            .expect("a line of the manifest");
        line.split(' ').collect()
    };
    let number = |x: &str| x.parse::<u64>().expect("a number");
    let op: Vec<u64> = fields("lt-op").into_iter().map(number).collect();
    let mats = ["a", "b", "c", "d"].map(|m| fields(&format!("lt-matrix {m}")));
    let bits = |x: f32| u64::from(x.to_bits());
    want.extend([op[0], op[1]]);
    want.extend(mats.iter().map(|m| number(m[0])));
    want.extend([
        op[2],
        op[3],
        bits(1.0),
        if op[4] == 0 { bits(0.0) } else { bits(1.0) },
    ]);
    want.extend(mats.iter().map(|m| number(m[3])));
    let algo = fields("lt-algo")[0];
    let byte = |i: usize| u8::from_str_radix(&algo[2 * i..2 * i + 2], 16).expect("hex");
    want.extend(
        (0..8).map(|w| u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(|i| byte(8 * w + i)))),
    );
    assert!(
        op[2] != op[3] && op[0] != op[1],
        "control: two that could be exchanged unseen"
    );
    let want = want.into_iter().map(word).collect();
    called_and_replayed(
        "a product",
        (&mut b, &before, &[0]),
        l,
        vec![(0, 0, w), (1, 0, x), (2, 0, d)],
        want,
    );
}

/// `slot` once the host slice kernel, run on `host` of the slot's own session, copied `bytes` into
/// it: a host unit alone fills a slot.
fn filled(
    b: &HipBackend,
    host: (&mut HostSide, &mut HostAddresses),
    slot: <HipBackend as Device>::Slot,
    bytes: &[u8],
) -> <HipBackend as Device>::Slot {
    let (side, names) = host;
    let from = names.name(HOST, bytes, bytes.len() as u64).expect("a name");
    let call = HostCall {
        at: Ghost::assume_new(),
        from,
        args: Ghost::assume_new(),
        dones: Tracked::assume_new(),
    };
    let unit = HostSliceUnit {
        slice: HostSlice::copy(bytes.len(), 1),
        op: None,
        kernel: 0,
        rank: 0,
        host: HOST,
        codec: 0,
        out_codec: 0,
        digest: [0; 32],
        src: (BufferIx(0), 0),
        dst: (BufferIx(0), 0),
        more: vec![],
    };
    side.run_host_unit(b, &HostSliceKernel, &unit, call, slot).1
}

fn copies() {
    let gpu = ready(fake_device_with(0, |_| {}).expect("a fake device"), None);
    let p = opened(vec![(0, gpu)], HOST, HOST + 1).expect("opened");
    let mut g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 64)],
        &[(0, HOST, 64); 5],
    )
    .expect("given");
    // The last side is of the last row, the home.
    let (mut side, mut names) = (g.sides.pop().expect("a side"), g.names);
    let ([mut b], [on_device], [s, back, x, y, z]) = (all(g.devs), all(g.buffers), all(g.slots));
    let base = on_device.base_addr();
    let before = Before::new(&mut b, (0, base), [x, y, z]);
    let at = |r: DevRange| r.base_addr();
    let bytes: Vec<u8> = (0..64).collect();

    let mut slot = Some(filled(&b, (&mut side, &mut names), s, &bytes));
    let host = at(<HipBackend as DeviceMemory>::slot_range(
        slot.as_ref().expect("the slot"),
    ));
    let mut upload = |stream: u32, w: &Waits<'_, HipBackend>| {
        let s = slot.take().expect("the slot");
        let r = b.upload(stream, Ghost::assume_new(), s, &on_device, w);
        let t = r.unwrap_or_else(|(f, _)| panic!("an upload: {f:?}"));
        assert!(b.host_wait(&t).is_ok());
        slot = b.recycle_event(t, Tracked::assume_new());
    };
    check("an upload", &[[host, base, 64].map(word).to_vec()], || {
        upload(0, &none())
    });
    before.waited_for("an upload", 0, |w| upload(0, w));
    before.waited_for("an upload", 1, |w| upload(1, w));
    take_calls();
    upload(0, &none());
    assert!(
        take_calls().contains(&Call::Upload {
            dst: base,
            bytes: bytes.clone()
        }),
        "an upload's bytes"
    );

    let mut slot = Some(back);
    let host = at(<HipBackend as DeviceMemory>::slot_range(
        slot.as_ref().expect("the slot"),
    ));
    let mut read = |stream: u32, w: &Waits<'_, HipBackend>| {
        let s = slot.take().expect("the slot");
        let r = b.read_into(stream, Ghost::assume_new(), &on_device, s, w);
        let t = r.unwrap_or_else(|(f, _)| panic!("a readback: {f:?}"));
        assert!(b.host_wait(&t).is_ok());
        slot = b.recycle_event(t, Tracked::assume_new());
    };
    check("a readback", &[[base, host, 64].map(word).to_vec()], || {
        read(0, &none())
    });
    before.waited_for("a readback", 0, |w| read(0, w));
    before.waited_for("a readback", 1, |w| read(1, w));
    let s = slot.expect("the slot");
    let read = HostRead {
        at: Ghost::assume_new(),
        code: Ghost::assume_new(),
        dones: Tracked::assume_new(),
    };
    let Ok((_done, (got, _slot))) = side.run_host_read(&b, read, s) else {
        panic!("a read")
    };
    assert_eq!(got.as_slice(), bytes, "the uploaded bytes came back");
}

/// Each rank's half of an all-gather of 32 bf16 a rank.
fn a_collective() {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllGather,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
    let devs = [0, 1].map(|d| fake_device_with(d, |_| {}).expect("a fake device"));
    let p = opened_pair(devs, (&c, &id), &[(1, BF16)], HOST).expect("opened");
    let slots = [0, 0, 0, 1, 1, 1].map(|d| (d, HOST, 64));
    // Of one length, so the two could be swapped and still pass the bounds checks.
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 256), (0, 256), (1, 256), (1, 256)],
        &slots,
    )
    .expect("given");
    let ([mut b0, mut b1], [s0, r0, s1, r1]) = (all(g.devs), all(g.buffers).map(|x| x.base_addr()));
    let [a, b, c0, d, e, f] = all(g.slots);
    let before = [
        Before::new(&mut b0, (0, s0), [a, b, c0]),
        Before::new(&mut b1, (1, s1), [d, e, f]),
    ];
    let mut ranks = [(b0, s0, r0), (b1, s1, r1)];
    // Buffers 0 and 1 are rank 0's send and receive buffers, 2 and 3 rank 1's.
    let bases = [0u64, 1].map(|d| {
        let (_, send, recv) = &ranks[usize::from(d == 1)];
        [(2 * d, d, *send), (2 * d + 1, d, *recv)]
    });
    let frame = InvocationFrame {
        bases: bases.concat(),
        params: vec![],
    };
    let halves = [0u64, 1].map(|d| {
        launch(
            &digest,
            d,
            [[1; 3]; 2],
            vec![ptr(2 * d, 0), ptr(2 * d + 1, 0), scalar(32, 8)],
            Some(JOINED_COMM),
        )
    });
    // The buffers and the count, then the kind, the element type, and the communicator: its group
    // (its id's first bytes), rank and size.
    let group = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(|i| id[i]));
    let kind = Op::AllGather as u64;
    let want = [0, 1].map(|d: usize| {
        [
            ranks[d].1,
            ranks[d].2,
            32,
            kind,
            u64::from(BF16.cast_unsigned()),
            group,
            d as u64,
            2,
        ]
        .map(word)
        .to_vec()
    });
    let packed: Vec<_> = ranks
        .iter_mut()
        .map(|(b, _, _)| {
            b.pack(&PackIn {
                launches: &halves,
                frame: &frame,
            })
            .expect("packed")
        })
        .collect();
    check("an all-gather", &want, || {
        for ((b, _, _), p) in ranks.iter_mut().zip(&packed) {
            b.launch(0, Ghost::assume_new(), p, &none(), false)
                .expect("launched");
        }
    });
    for ((b, _, _), p) in ranks.iter_mut().zip(&packed) {
        event_when_asked("an all-gather", |record| {
            b.launch(0, Ghost::assume_new(), p, &none(), record)
                .expect("launched")
        });
    }
    for (((b, _, _), p), before) in ranks.iter_mut().zip(&packed).zip(&before) {
        before.waited_for("an all-gather", 0, |w| {
            b.launch(0, Ghost::assume_new(), p, w, false)
                .expect("launched");
        });
    }
    let graphs: Vec<_> = ranks
        .iter_mut()
        .zip(&packed)
        .map(|((b, _, _), p)| {
            b.capture(&[p], coral_fake_driver::one_after_the_other(1).as_ref())
                .expect("captured")
                .0
        })
        .collect();
    check("an all-gather, replayed", &want, || {
        for ((b, _, _), g) in ranks.iter_mut().zip(&graphs) {
            b.replay(0, g, Ghost::assume_new(), &none(), false)
                .expect("replayed");
        }
    });
    for ((b, _, _), g) in ranks.iter_mut().zip(&graphs) {
        event_when_asked("an all-gather, replayed", |record| {
            b.replay(0, g, Ghost::assume_new(), &none(), record)
                .expect("replayed")
        });
    }
    for (((b, _, _), g), before) in ranks.iter_mut().zip(&graphs).zip(&before) {
        before.waited_for("an all-gather, replayed", 0, |w| {
            b.replay(0, g, Ghost::assume_new(), w, false)
                .expect("replayed");
        });
    }
}

/// The cases share the recorder's call list, so they run as one test. A product needs the fake's
/// pinned hipBLASLt, so under a loader variable the test runs itself again without them, as a child
/// process: it never skips a case.
#[test]
fn the_vendor_receives_the_words_of_the_packed_op() {
    if !without_loader_variables("the_vendor_receives_the_words_of_the_packed_op")
        .expect("the child passes")
    {
        return;
    }
    a_kernel();
    a_product();
    copies();
    a_collective();
}
