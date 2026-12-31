//! **What a launch and a capture refuse before any device call, `pack` refuses already**, by the
//! same names (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor and the
//! fake RCCL): argument slots that do not fit the kernel's registered sizes, a library product or a
//! collective beside another call in one op, and words that a product or a collective does not
//! take. Each refusal names the call by its place in the op, makes no vendor call and leaves the
//! handle as it was: the right launch then packs, runs and is captured. And every launch event of
//! the served Llama 3.1 8B's step plans, on one GPU and on two, packs the first time, with no
//! parameter given, on GPUs that hold the stand-ins of the MI210's kernels, products and
//! collectives. No kernel runs.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::{HipBackend, HipGroupJoinRequest, HipOpener};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::{
    collectives_of, refused_at, REFUSED_BLOCK, REFUSED_EMPTY_COLL, REFUSED_MIXED,
    REFUSED_PTR_DEVICE, REFUSED_SIZES, REFUSED_WORDS,
};
use coral_backend_gpu::device::comm::RankOf;
use coral_backend_gpu::files::{kernel_files, pick_files, KernelFile, PickFile, ObjectKind};
use coral_backend_gpu::table::{coll_digest, kernel_digest, pick_parts};
use coral_fake_driver::stand_in::{make_with, StandIn, KERNELS};
use coral_fake_driver::{
    all_without_loader_variables, fake_collectives, fake_collectives_as, fake_device,
    register_kernels_on,
};
use coral_ffi_fakes::recorder::take_calls;
use coral_planner_lm::plan::PlanRole;
use coral_device_mi210::pins::RCCL;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData, PlanData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::open::NamedFile;
use coral_runtime_plugin::plugin::backend::{
    DeviceStream, DeviceGraph, FaultKind, PackIn, InvocationFrame, Waits,
};
use coral_tcb::digest::sha256;
use coral_test_plans::llama;
use coral_test_plans::read::{checked, ReadPlans};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use support::opened;
use vstd::prelude::{Ghost, Tracked};

mod support;

/// The host row; the GPUs are at rows 1 and up.
const HOST: u64 = 0;
/// RCCL's code for a bf16.
const BF16: i32 = 9;

/// The fakes' records are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs the body of the test `name` alone and without the loader's variables, which the fake
/// hipBLASLt does not take.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        body();
    }
}

/// What the GPUs of a test hold: kernels, products and the files of the products' library.
struct Held {
    kernels: Vec<KernelFile>,
    picks: Vec<PickFile>,
    library: Vec<(String, Vec<u8>, [u8; 32])>,
}

impl Held {
    /// The stand-ins `made`, those whose launch digest `named` takes.
    fn new(made: StandIn, named: impl Fn(&[u8]) -> bool) -> Held {
        let StandIn {
            kernel_manifests,
            objects,
            pick_manifests,
            matrix_files,
            ..
        } = made;
        let bytes = |fs: Vec<NamedFile>| {
            fs.into_iter()
                .map(|f| (f.name, f.bytes))
                .collect::<Vec<_>>()
        };
        let mut kernels = kernel_files(
            ObjectKind::Hsaco,
            &bytes(kernel_manifests),
            &[],
            bytes(objects),
        )
        .expect("the kernels")
        .kernels;
        kernels.retain(|k| named(&kernel_digest(k).expect("a digest")));
        let mut picks = pick_files(bytes(pick_manifests), [1; 6]).expect("the products");
        picks.retain(|p| named(&pick_parts(&p.manifest).expect("a product").digest));
        let library = matrix_files
            .into_iter()
            .map(|f| (f.name, sha256(&f.bytes), f.bytes));
        Held {
            kernels,
            picks,
            library: library
                .map(|(name, pin, bytes)| (name, bytes, pin))
                .collect(),
        }
    }

    /// GPU `rank` with all of it, at row `rank + 1`, in the group `ask` when there is one.
    fn gpu(&self, rank: u32, group: Option<HipGroupJoinRequest>) -> (u64, HipOpener) {
        let ordinal = i32::try_from(rank).expect("an ordinal");
        register_kernels_on(ordinal, &self.kernels);
        let dev = fake_device(ordinal, &self.library).expect("a fake device");
        (
            u64::from(rank) + 1,
            HipOpener::new(
                dev,
                self.kernels.clone(),
                self.picks.clone(),
                group,
                Ghost::assume_new(),
            ),
        )
    }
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

fn ptr(buffer: u64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(buffer),
        offset: constant(0),
    }
}

fn scalar(value: i64, width: u64) -> ArgData {
    ArgData::Scalar {
        value: constant(value),
        width,
    }
}

/// One launch of the code `digest` on row `device`.
fn launch(
    digest: &[u8],
    device: u64,
    block: [u32; 3],
    args: Vec<ArgData>,
    comm: Option<u64>,
) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: device - 1,
        device,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: block.map(|n| constant(n.into())).to_vec(),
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

/// Each case's launches, refused by `b` with its code for the call at its place, with no vendor
/// call.
fn refused(
    b: &mut HipBackend,
    frame: &InvocationFrame,
    cases: &[(&str, Vec<LaunchData>, i32, usize)],
) {
    for (what, launches, kind, at) in cases {
        take_calls();
        let f = b
            .pack(&PackIn { launches, frame })
            .err()
            .unwrap_or_else(|| panic!("{what}: packed"));
        assert!(matches!(f.kind, FaultKind::NotEnqueued), "{what}: {f:?}");
        assert_eq!(f, refused_at(*kind, *at), "{what}");
        assert!(take_calls().is_empty(), "{what}: a vendor call");
    }
}

/// Leaves `held` one kernel, whose slots are of 4 and of 8 bytes, some of each.
fn keep_one_kernel(held: &mut Held) -> KernelFile {
    held.kernels.retain(|k| {
        k.abi_sizes.contains(&4)
            && k.abi_sizes.contains(&8)
            && k.abi_sizes.iter().all(|n| n % 4 == 0 && *n <= 8)
    });
    held.kernels.truncate(1);
    held.kernels.first().expect("a kernel").clone()
}

/// What `k` takes: the number 7 in each 4-byte slot, buffer `buffer` in each other.
fn words_of(k: &KernelFile, buffer: u64) -> Vec<ArgData> {
    k.abi_sizes
        .iter()
        .map(|n| if *n == 4 { scalar(7, 4) } else { ptr(buffer) })
        .collect()
}

/// Runs `body` on a thread of its own, which has fake GPUs of its own: a communicator that is
/// dropped, not ended, keeps its GPU claimed.
fn on_own_gpus<T: Send>(body: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        s.spawn(body)
            .join()
            .unwrap_or_else(|why| std::panic::resume_unwind(why))
    })
}

/// A kernel with an 8-byte and a 4-byte slot, and a product, on one GPU.
fn kernel_and_product() {
    let made = make_with(Path::new(KERNELS), 1, str::to_string).expect("the stand-ins");
    let one = made
        .pick_manifests
        .first()
        .map(|f| pick_parts(&f.bytes).expect("a product"))
        .expect("a product");
    let mut held = Held::new(made, |_| true);
    held.picks
        .retain(|p| pick_parts(&p.manifest).is_ok_and(|x| x.digest == one.digest));
    let k = keep_one_kernel(&mut held);
    let of_size = |n: usize| k.abi_sizes.iter().position(|x| *x == n).expect("a slot");
    let (number, pointer) = (of_size(4), of_size(8));
    let mut p = opened(vec![held.gpu(0, None)], HOST, 2).expect("opened");
    let b = &mut p.devs[0];
    // Buffer 3 is another GPU's.
    let bases = (0..4u64)
        .map(|i| (i, if i == 3 { 2 } else { 1 }, (1 << 33) + (i << 24)))
        .collect();
    let frame = InvocationFrame {
        bases,
        params: vec![],
    };

    let digest = kernel_digest(&k).expect("a digest");
    let right = || launch(&digest, 1, k.block, words_of(&k, 0), None);
    let with = |slot: usize, x: ArgData| {
        let mut l = right();
        l.args[slot] = x;
        l
    };
    let few = LaunchData {
        args: words_of(&k, 0)[1..].to_vec(),
        ..right()
    };
    let many = LaunchData {
        args: [words_of(&k, 0), vec![ArgData::Null]].concat(),
        ..right()
    };
    let rows = i64::try_from(one.rows.1).expect("a row count");
    let words =
        |x: ArgData, rows: ArgData| vec![ptr(0), x, ptr(2), rows, ArgData::Null, scalar(0, 8)];
    let product = |args| launch(&one.digest, 1, [1; 3], args, None);
    let alone = || product(words(ptr(1), scalar(rows, 4)));
    let cases = [
        (
            "a number of another size",
            vec![with(number, scalar(7, 8))],
            REFUSED_SIZES,
            0,
        ),
        (
            "a pointer in a number's slot",
            vec![right(), with(number, ptr(2))],
            REFUSED_SIZES,
            1,
        ),
        (
            "a slot too few",
            vec![right(), right(), few],
            REFUSED_SIZES,
            2,
        ),
        ("a slot too many", vec![many], REFUSED_SIZES, 0),
        (
            "another GPU's buffer",
            vec![right(), with(pointer, ptr(3))],
            REFUSED_PTR_DEVICE,
            1,
        ),
        (
            "a product after a kernel",
            vec![right(), alone()],
            REFUSED_MIXED,
            1,
        ),
        (
            "a product before a kernel",
            vec![alone(), right()],
            REFUSED_MIXED,
            0,
        ),
        ("two products", vec![alone(), alone()], REFUSED_MIXED, 0),
        (
            "a product without its last word",
            vec![product(words(ptr(1), scalar(rows, 4))[..5].to_vec())],
            REFUSED_WORDS,
            0,
        ),
        (
            "a product with a pointer for its rows",
            vec![product(words(ptr(1), ptr(1)))],
            REFUSED_WORDS,
            0,
        ),
        (
            "a product without an operand",
            vec![product(words(ArgData::Null, scalar(rows, 4)))],
            REFUSED_WORDS,
            0,
        ),
        (
            "a product of another GPU's buffer",
            vec![product(words(ptr(3), scalar(rows, 4)))],
            REFUSED_PTR_DEVICE,
            0,
        ),
    ];
    refused(b, &frame, &cases);
    // Control: the right launches pack, and the kernels run and are captured. (A product on made-up
    // addresses does not run.)
    assert!(
        b.pack(&PackIn {
            launches: &[alone()],
            frame: &frame
        })
        .is_ok(),
        "a product alone"
    );
    let op = b
        .pack(&PackIn {
            launches: &[right(), right()],
            frame: &frame,
        })
        .expect("two kernels");
    assert!(
        b.launch(0, Ghost::assume_new(), &op, &none(), false)
            .is_ok()
            && b.capture(&[&op], coral_fake_driver::one_after_the_other(1).as_ref())
                .is_ok()
    );
}

/// One kernel loaded with two blocks, which share its launch digest: a launch goes to the one with
/// its block, whichever was loaded first, and with a third block it is refused.
fn one_digest_with_two_blocks() {
    for small_first in [true, false] {
        let mut held = Held::new(
            make_with(Path::new(KERNELS), 1, str::to_string).expect("the stand-ins"),
            |_| true,
        );
        held.picks.clear();
        let k = keep_one_kernel(&mut held);
        let [small, large, none_has] = [64, 128, 192].map(|n| [n, 1, 1]);
        let two = if small_first {
            [small, large]
        } else {
            [large, small]
        };
        held.kernels = two.map(|block| KernelFile { block, ..k.clone() }).into();
        let digest = kernel_digest(&k).expect("a digest");
        assert!(
            held.kernels
                .iter()
                .all(|x| kernel_digest(x) == Some(digest)),
            "a digest names no block"
        );
        let mut p = opened(vec![held.gpu(0, None)], HOST, 2).expect("opened");
        let b = &mut p.devs[0];
        let frame = InvocationFrame {
            bases: vec![(0, 1, 1 << 33)],
            params: vec![],
        };
        let with = |block| launch(&digest, 1, block, words_of(&k, 0), None);
        refused(
            b,
            &frame,
            &[(
                "a block of neither",
                vec![with(small), with(none_has)],
                REFUSED_BLOCK,
                1,
            )],
        );
        let op = b.pack(&PackIn {
            launches: &[with(small), with(large)],
            frame: &frame,
        });
        let op = op.unwrap_or_else(|f| panic!("the small block first: {small_first}: {f:?}"));
        assert!(
            b.launch(0, Ghost::assume_new(), &op, &none(), false)
                .is_ok()
                && b.capture(&[&op], coral_fake_driver::one_after_the_other(1).as_ref())
                    .is_ok()
        );
    }
}

/// An all-reduce on two GPUs beside another call, and with words that it does not take.
fn collectives() {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id").to_vec();
    let mut held = Held::new(
        make_with(Path::new(KERNELS), 1, str::to_string).expect("the stand-ins"),
        |_| true,
    );
    held.picks.clear();
    let k = keep_one_kernel(&mut held);
    let code = kernel_digest(&k).expect("a digest");
    let gpu = |rank| {
        let (library, at) = (Arc::clone(&c), RankOf { rank, nranks: 2 });
        held.gpu(
            rank,
            Some(HipGroupJoinRequest {
                library,
                id: id.clone(),
                at,
                loads: vec![(0, BF16)],
            }),
        )
    };
    let mut p = opened(vec![gpu(0), gpu(1)], HOST, 3).expect("opened");
    let frame = InvocationFrame {
        bases: vec![(0, 1, 1 << 33), (1, 2, 1 << 34)],
        params: vec![],
    };
    let half = |device: u64, args: &[ArgData]| {
        launch(
            &digest,
            device,
            [1; 3],
            [&[ptr(device - 1)], args].concat(),
            Some(JOINED_COMM),
        )
    };
    let both = |args: &[ArgData]| vec![half(1, args), half(2, args)];
    let right = both(&[scalar(256, 8)]);
    // One on each GPU, over its own buffer.
    let kernels: Vec<_> = [1, 2]
        .map(|d| launch(&code, d, k.block, words_of(&k, d - 1), None))
        .into();
    let cases = [
        (
            "an all-reduce before a kernel",
            [right.clone(), kernels.clone()].concat(),
            REFUSED_MIXED,
            0,
        ),
        (
            "an all-reduce after a kernel",
            [kernels, right.clone()].concat(),
            REFUSED_MIXED,
            1,
        ),
        (
            "a word too many",
            both(&[scalar(256, 8), scalar(1, 8)]),
            REFUSED_WORDS,
            0,
        ),
        (
            "a pointer for the count",
            vec![half(1, &[ptr(0)]), half(2, &[ptr(1)])],
            REFUSED_WORDS,
            0,
        ),
        ("no element", both(&[scalar(0, 8)]), REFUSED_EMPTY_COLL, 0),
    ];
    for b in &mut p.devs {
        refused(b, &frame, &cases);
        assert!(
            b.pack(&PackIn {
                launches: &right,
                frame: &frame
            })
            .is_ok(),
            "control: one all-reduce"
        );
    }
}

#[test]
fn pack_refuses_what_the_launch_and_the_capture_would() {
    alone("pack_refuses_what_the_launch_and_the_capture_would", || {
        on_own_gpus(kernel_and_product);
        on_own_gpus(one_digest_with_two_blocks);
        on_own_gpus(collectives);
    });
}

/// Made-up places for the buffers of `p`, each on its own device, and no parameter.
fn first_frame(p: &PlanData) -> InvocationFrame {
    let f = &p.frame;
    let on = |alloc: u64| f.allocs[usize::try_from(alloc).expect("an index")].device;
    let bases = (0..)
        .zip(&f.buffers)
        .map(|(b, x)| (b, on(x.alloc), (1 << 33) + (b << 24)))
        .collect();
    InvocationFrame {
        bases,
        params: vec![],
    }
}

/// What the served step plans on some GPUs come to.
#[derive(Debug, Default)]
struct Served {
    /// The step plans.
    steps: usize,
    /// Their ops that were packed, one a GPU for each event that launches on it.
    ops: usize,
    /// Those that are one product.
    products: usize,
    /// Those that are one GPU's part of a collective.
    collectives: usize,
}

/// **Packs every launch event of the step plans of `plans`, for `gpus` GPUs.** An op with a product
/// or a collective in it has no other launch: a launch and a capture would refuse it.
fn served(gpus: u32, plans: &ReadPlans) -> Served {
    let made = make_with(Path::new(KERNELS), 1, str::to_string).expect("the stand-ins");
    let mut wire = plans.built.deployment.clone();
    made.rename(&mut wire);
    let d = checked(&wire);
    let launches = d
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches);
    let named: BTreeSet<&[u8]> = launches.map(|l| l.digest.as_slice()).collect();
    let held = Held::new(made, |digest| named.contains(digest));
    let products: BTreeSet<Vec<u8>> = held
        .picks
        .iter()
        .map(|p| pick_parts(&p.manifest).expect("a product").digest.to_vec())
        .collect();
    let library = Arc::new(fake_collectives_as(RCCL).expect("the fake RCCL"));
    let id = library.unique_id().expect("an id").to_vec();
    let loads = collectives_of(&library, gpus, &d);
    let gpu = |rank| {
        let ask = HipGroupJoinRequest {
            library: Arc::clone(&library),
            id: id.clone(),
            at: RankOf { rank, nranks: gpus },
            loads: loads.clone(),
        };
        held.gpu(rank, (gpus > 1).then_some(ask))
    };
    let mut p = opened((0..gpus).map(gpu).collect(), HOST, u64::from(gpus) + 2).expect("opened");
    let mut n = Served::default();
    for (q, plan) in d
        .plans
        .iter()
        .enumerate()
        .filter(|(q, _)| matches!(plans.plans[*q].role, PlanRole::Serving(_)))
    {
        n.steps += 1;
        let frame = first_frame(plan);
        let events = plan
            .units
            .iter()
            .flat_map(|u| &d.contracts[usize::try_from(u.contract.0).expect("an index")].events);
        let on_gpus =
            |l: &LaunchData| l.peer.is_none() && (1..=u64::from(gpus)).contains(&l.device);
        for (e, event) in events
            .enumerate()
            .filter(|(_, e)| e.launches.iter().all(on_gpus))
        {
            for (b, row) in p
                .devs
                .iter_mut()
                .zip(1u64..)
                .filter(|(_, r)| event.launches.iter().any(|l| l.device == *r))
            {
                if let Err(f) = b.pack(&PackIn {
                    launches: &event.launches,
                    frame: &frame,
                }) {
                    panic!("{gpus} GPUs, plan {q}, event {e}, row {row}: {f:?}");
                }
                let here: Vec<_> = event.launches.iter().filter(|l| l.device == row).collect();
                let product = here.iter().any(|l| products.contains(&l.digest));
                let collective = here.iter().any(|l| l.comm.is_some());
                assert!(
                    here.len() == 1 || !(product || collective),
                    "{gpus} GPUs, plan {q}, event {e}, row {row}"
                );
                n.ops += 1;
                n.products += usize::from(product);
                n.collectives += usize::from(collective);
            }
        }
    }
    n
}

/// The step sizes that Llama is served at on `gpus` GPUs, by its list of kernels: those of the
/// write to the cache, which every step runs.
fn step_sizes(gpus: u32) -> usize {
    let id = format!("coral.mi210/kv_write_bf16_kvh{}_d128_p16", 8 / gpus);
    llama::catalog()
        .entries
        .iter()
        .filter(|e| e.id == id)
        .map(|e| e.covers.buckets.len())
        .sum()
}

/// **Every served step plan packs whole, the first time**, on GPUs that hold its kernels, products
/// and collectives.
#[test]
fn every_launch_of_the_served_plans_packs_without_a_parameter() {
    alone(
        "every_launch_of_the_served_plans_packs_without_a_parameter",
        || {
            for gpus in [1, 2] {
                let classes = step_sizes(gpus);
                assert!(classes > 0, "{gpus} GPUs: no step size");
                let plans = llama::plans(gpus.into()).expect("the plans");
                let n = on_own_gpus(|| served(gpus, plans));
                println!("{gpus} GPUs: {n:?}");
                assert_eq!(n.steps, classes, "{gpus} GPUs");
                assert!(
                    n.ops > 300 * classes && n.products > classes,
                    "{gpus} GPUs: {n:?}"
                );
                assert_eq!(n.collectives > classes, gpus > 1, "{gpus} GPUs: {n:?}");
            }
        },
    );
}
