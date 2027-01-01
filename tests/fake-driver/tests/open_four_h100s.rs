//! **The H100's startup on four fake GPUs, by the way of the server** (compiled only with
//! `--cfg coral_fake_driver`): the shared boot reads the options, counts the memory, reads the
//! files and builds the plans of the small model of `support/four_h100s.rs`, and what it hands over
//! is opened by startup of the root, whole, on the fake NVIDIA driver and the fake NCCL. The four
//! GPUs open as one group and close. A wrong number of GPUs, wrong settings, a wrong part and a
//! wrong GPU are each refused. That a group of three is refused before a GPU opens is
//! `std/devices/h100/tests/group.rs`.
//!
//! It shows our own checks and calls. No kernel runs, and it says nothing of NCCL: that it takes
//! four ranks with these settings is for a run on cards. Of the vendor's own open it lacks what the
//! fake driver stands for: the files of the driver and of CUDA, and the tuner's bytes.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_cuda::nccl::nccl_env;
use coral_device_h100::pins::BANDS;
use coral_backend_cuda::{CudaCollectives, CudaGpu};
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::h100::llama;
use coral_fake_driver::h100_boot::{ready_with, H100Start};
use coral_fake_driver::startup::{open_as_root, NoCollectives};
use coral_fake_driver::stand_in::{declare, copy_of};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::{fake_cuda_device, fake_nccl_for, register_kernels_on};
use coral_ffi_fakes::rccl::{release_joins, set_joins, waiting_joins, Comm, Join};
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_device_h100::pins::NCCL;
use coral_device_h100::{H100Target, H100Vendor};
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_plan_schema::data::{ContractWire, DeviceKindWire, DeviceWire};
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, OpenedWith, SessionConfig};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_server_startup::{Application, LoadedSession, NoSession};
use four_h100s::{small, GPUS};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

#[path = "support/four_h100s.rs"]
mod four_h100s;
#[path = "support/two_gpus/widths.rs"]
#[allow(dead_code, reason = "the widths of other small models")]
mod widths;

/// The fake's records, its GPUs and the variables of NCCL are the process's: the tests take turns,
/// and each begins without a variable.
fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    unset();
    turn
}

fn unset() {
    for (name, _) in nccl_env(2, BANDS, "").expect("the list of two") {
        std::env::remove_var(name);
    }
}

/// What the server's boot gives startup.
static GIVEN: Mutex<Option<OpenConfig>> = Mutex::new(None);

#[allow(clippy::result_large_err, reason = "the boot's own type of a startup")]
fn keep(
    c: OpenConfig,
    _: SessionConfig,
    _: Option<u64>,
    _: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    *GIVEN.lock().unwrap_or_else(PoisonError::into_inner) = Some(c);
    Err(NoSession::Stopped)
}

/// A start of `target` with the options `more`: what it says, and what it hands to startup.
fn start(
    target: &Application,
    args: &[String],
    more: &[&str],
) -> Result<(String, Option<OpenConfig>), String> {
    let args: Vec<String> = args
        .iter()
        .cloned()
        .chain(more.iter().map(|x| (*x).to_string()))
        .collect();
    let mut out = vec![];
    let ended = coral_server_command::run(&args, &[target], &mut out);
    let said = String::from_utf8_lossy(&out).into_owned();
    let given = GIVEN.lock().unwrap_or_else(PoisonError::into_inner).take();
    match ended {
        Ok(_) => Ok((said, given)),
        Err(e) => Err(format!("{said}{e}")),
    }
}

/// What `coral serve` opens for the small model on GPUs 0 to 3, and the pins and the list that it
/// is held to.
static RIGHT: LazyLock<Result<(OpenConfig, Pins), String>> = LazyLock::new(|| {
    let dir = std::env::temp_dir().join(format!("coral-four-h100s-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let booted = right_in(&dir);
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    booted
});

fn right_in(dir: &Path) -> Result<(OpenConfig, Pins), String> {
    let H100Start { made, target, args } = ready_with(dir, "127.0.0.1:0", keep, small()?)?;
    let (said, given) = start(&target, &args, &["--gpus", "0,1,2,3"])?;
    let mut c = given.ok_or(said)?;
    made.accept();
    made.rename(&mut c.plan);
    declare(&mut c)?;
    Ok((c, made.pins()))
}

/// Opens the right config as `change` leaves it, with the collective library that `library` makes,
/// and closes it: why it was refused, and the GPUs that opened. A refused startup has closed the
/// GPUs that were open by then.
fn open(
    change: impl FnOnce(&mut OpenConfig),
    library: NoCollectives,
) -> (Option<OpenRefusedWire>, Vec<i32>) {
    let (c, by) = RIGHT
        .as_ref()
        .unwrap_or_else(|e| panic!("the small model for four: {e}"));
    let mut c = c.clone();
    change(&mut c);
    open_held(c, copy_of(by), library)
}

/// Opens `c`, held to `by`, and closes it, as [`open`] says.
fn open_held(
    c: OpenConfig,
    by: Pins,
    library: NoCollectives,
) -> (Option<OpenRefusedWire>, Vec<i32>) {
    unset();
    let gpus = RefCell::new(vec![]);
    let device =
        |ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]| -> Result<CudaGpu, String> {
            gpus.borrow_mut().push(ordinal);
            register_kernels_on(ordinal, kernels);
            fake_cuda_device(ordinal, matrix.first().map(|f| (f.1.as_slice(), f.2)))
        };
    let target: FakeTarget<H100Vendor, _, _> = FakeTarget {
        target: H100Target::pinned(by),
        device,
        collectives: library,
    };
    let why = match open_as_root(c, target).map(|s| s.close()) {
        Ok(Ok(_closed)) => None,
        Ok(Err(why)) => panic!("the close: {why:?}"),
        Err(n) => {
            let (why, closed) = n.into_parts();
            assert_eq!(closed, Ok(()), "the close behind the refusal {why:?}");
            Some(why)
        }
    };
    (why, gpus.into_inner())
}

/// The fake NCCL under the pinned one's digest, for as many ranks as it is told.
fn pinned(ranks: u32, _: Option<&'static str>) -> Result<CudaCollectives, String> {
    fake_nccl_for(ranks, NCCL, None)
}

/// What startup and the close did since the last look: the communicators joined and those ended,
/// each by its rank, and the GPU memory taken that was not given back.
struct Did {
    joined: Vec<Comm>,
    ended: Vec<Comm>,
    kept: BTreeSet<u64>,
}

fn did() -> Did {
    let mut did = Did {
        joined: vec![],
        ended: vec![],
        kept: BTreeSet::new(),
    };
    for c in take_calls() {
        match c {
            Call::CommInit(x) => did.joined.push(x),
            Call::CommEnd(x) => did.ended.push(x),
            Call::Malloc(at, _) => {
                did.kept.insert(at);
            }
            Call::Free(at) => {
                did.kept.remove(&at);
            }
            _ => {}
        }
    }
    did.joined.sort_by_key(|c| c.rank);
    did.ended.sort_by_key(|c| c.rank);
    did
}

/// What the boot hands over opens on four GPUs, which are the ranks of one group, rank `i` on the
/// `i`-th. The close ends each rank once and gives all memory back.
#[test]
fn four_h100s_open_as_one_group() {
    let _turn = turn();
    let _before = take_calls();
    let (why, gpus) = open(|_| (), pinned);
    assert_eq!((why, gpus), (None, vec![0, 1, 2, 3]));
    let Did {
        joined: ranks,
        ended,
        kept,
    } = did();
    let of: Vec<_> = ranks.iter().map(|c| (c.rank, c.nranks, c.device)).collect();
    assert_eq!(of, [(0, 4, 0), (1, 4, 1), (2, 4, 2), (3, 4, 3)]);
    assert!(ranks.iter().all(|c| c.group == ranks[0].group), "one group");
    assert_eq!(ended, ranks, "each rank ended once");
    assert_eq!(kept, BTreeSet::new(), "memory that no close gave back");
}

/// **One card that answers late**: the fourth's join returns only after the other three have
/// theirs, and startup waits for it. Then the four are one group as ever.
#[test]
fn a_fourth_card_that_joins_late_is_waited_for() {
    let _turn = turn();
    let _before = take_calls();
    set_joins(&[Join::AtOnce, Join::AtOnce, Join::AtOnce, Join::Late]);
    let over = AtomicBool::new(false);
    let ((why, gpus), waited) = std::thread::scope(|s| {
        let let_go = s.spawn(|| {
            // Until the fourth stands in its join, or startup is over without one. The time is for
            // a startup that fell.
            let until = Instant::now() + Duration::from_secs(60);
            while waiting_joins() == 0 && !over.load(Ordering::SeqCst) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(5));
            }
            let waited = waiting_joins() == 1;
            std::thread::sleep(Duration::from_millis(300));
            release_joins();
            waited
        });
        let opened = open(|_| (), pinned);
        over.store(true, Ordering::SeqCst);
        (opened, let_go.join().expect("the thread that lets it go"))
    });
    set_joins(&[]);
    assert!(waited, "no join waited: {why:?}");
    let Did {
        joined,
        ended,
        kept,
    } = did();
    assert_eq!((why, gpus.len(), joined.len()), (None, GPUS, GPUS));
    assert_eq!((ended, kept), (joined, BTreeSet::new()), "all four closed");
}

/// **A plan that joins nothing opens no group.** The small Llama's plan for one GPU opens on one.
/// With three more GPUs in its table, which it gives nothing to do, and NCCL's files it is refused
/// by name: no GPU is opened and no rank joins. Every contract in it is declared, so nothing else
/// refuses it.
#[test]
fn a_plan_for_one_gpu_opens_no_four() {
    let _turn = turn();
    let (four, of_four) = RIGHT
        .as_ref()
        .unwrap_or_else(|e| panic!("the small model for four: {e}"));
    let dir = std::env::temp_dir().join(format!("coral-one-for-four-{}", std::process::id()));
    std::fs::create_dir(&dir).expect("a folder");
    let ready = ready_with(&dir, "127.0.0.1:0", keep, llama().expect("the small Llama"));
    let started = ready.and_then(|r| start(&r.target, &r.args, &[]).map(|s| (r.made, s)));
    std::fs::remove_dir_all(&dir).expect("the folder");
    let (made, (said, given)) = started.expect("a start on one GPU");
    let mut c = given.expect(&said);
    made.accept();
    made.rename(&mut c.plan);
    declare(&mut c).expect("made-up kernels");
    let mut by = made.pins();
    let _before = did();
    let (why, gpus) = open_held(c.clone(), copy_of(&by), pinned);
    assert_eq!(
        (why, gpus, did().joined),
        (None, vec![0], vec![]),
        "control: on one GPU"
    );

    let gpu = c
        .plan
        .devices
        .iter()
        .find(|d| matches!(d.kind, DeviceKindWire::Device { .. }))
        .expect("a GPU")
        .clone();
    (1..4).for_each(|ordinal| {
        c.plan.devices.push(DeviceWire {
            ordinal,
            ..gpu.clone()
        })
    });
    c.devices = vec![0, 1, 2, 3];
    c.files.extend(
        four.files
            .iter()
            .filter(|f| f.name == "collective library")
            .cloned(),
    );
    by.collective_library = of_four.collective_library;
    let (why, gpus) = open_held(c, by, pinned);
    assert!(
        format!("{why:?}").contains("no plan launches a collective over all 4 GPUs named"),
        "{why:?}"
    );
    assert_eq!(
        (gpus, did().joined),
        (vec![], vec![]),
        "a GPU opened, or a rank joined"
    );
}

/// The first contract with a launch on every GPU that `of` takes.
fn join(c: &mut OpenConfig, of: impl Fn(&ContractWire) -> bool) -> &mut ContractWire {
    let over_all =
        |k: &&mut ContractWire| k.events.first().is_some_and(|e| e.launches.len() == GPUS) && of(k);
    c.plan
        .contracts
        .iter_mut()
        .find(over_all)
        .expect("a join of four")
}

/// NCCL as a group of two has it, whatever the plans say.
fn of_two(_: u32, _: Option<&'static str>) -> Result<CudaCollectives, String> {
    fake_nccl_for(2, NCCL, None)
}

/// A planted fault: what it is, what it changes, the library, the words that refuse it, and how
/// many GPUs were open by then.
type Fault = (
    &'static str,
    fn(&mut OpenConfig),
    NoCollectives,
    &'static str,
    usize,
);

const FAULTS: [Fault; 7] = [
    (
        "a card twice",
        |c| c.devices[3] = 2,
        pinned,
        "GPU 2 is named twice",
        0,
    ),
    (
        "three cards",
        |c| c.devices.truncate(3),
        pinned,
        "Some(Table)",
        0,
    ),
    (
        "a sum that takes the third part twice and the fourth never",
        |c| {
            let k = join(c, |k| k.events.len() == 1);
            k.inputs[3] = k.inputs[2].clone();
        },
        pinned,
        "no entry fact or earlier output stores the read verbatim",
        0,
    ),
    (
        "a sum that the fourth card does not launch",
        |c| {
            join(c, |k| k.events.len() == 1).events[0]
                .launches
                .truncate(3)
        },
        pinned,
        "an event's view touches a buffer on no device of its launches",
        0,
    ),
    (
        "a gather whose third and fourth shard are exchanged",
        |c| join(c, |k| k.events.len() > 1).body[0].args.swap(2, 3),
        pinned,
        "a body node is not a computed node of the derived graph with the contract's op and inputs",
        0,
    ),
    (
        "the fourth card's launch of a join on the third",
        |c| {
            let l = &mut join(c, |_| true).events[0].launches;
            l[3].device = l[2].device;
        },
        pinned,
        "an event's view touches a buffer on no device of its launches",
        0,
    ),
    // GPU 0 is the first that asks to join, and 1 is our own code for a value that is not valid: a
    // rank of four, of a library that was opened for two. No call of NCCL's is made.
    (
        "NCCL with the settings of two",
        |_| (),
        of_two,
        "Startup { why: \"the vendor's call failed: place, code\", numbers: [0, 1] }",
        4,
    ),
];

/// Each planted fault is refused for its own reason, and no GPU memory is kept after it.
#[test]
fn a_wrong_card_a_missing_part_and_the_settings_of_two_are_refused() {
    let _turn = turn();
    // The right config first: where that is refused, no fault here is asked, and its reason is the
    // one red.
    assert_eq!(
        open(|_| (), pinned).0,
        None,
        "the right config, before any fault"
    );
    let _of_the_right = did();
    // Every fault is asked before any is judged, so a red run shows all of them.
    let said = FAULTS.map(|(what, plant, library, reason, open_by_then)| {
        let (why, gpus) = open(plant, library);
        let kept = did().kept.len();
        println!("{what}: {why:?}, {gpus:?} opened, {kept} allocations kept");
        let told = format!("{why:?}");
        (
            what,
            told.contains(reason) && why.is_some() && gpus.len() == open_by_then && kept == 0,
        )
    });
    assert_eq!(
        said.iter().filter(|x| !x.1).collect::<Vec<_>>(),
        Vec::<&(&str, bool)>::new()
    );
}
