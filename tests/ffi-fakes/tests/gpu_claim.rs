//! **One claim for each physical GPU** (assumption `std/drivers/ffi`): while a runtime is open on a
//! GPU, another open of it is refused by the GPU's index, in this process and in another one. The
//! GPU is free again once the runtime and every buffer and communicator made on it are gone, or its
//! process ended, however it ended; a runtime that was given up, and any teardown in which a vendor
//! call failed, keep it.
#![allow(clippy::unwrap_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_char, c_int, c_uint};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard, PoisonError};

use coral_driver_ffi::{
    share_gpus, AbortFlag, GpuClaimRefusal, CommCell, CoreSyms, FfiErr, Handle, DriverRuntime,
    LATER_LOADS, PIECE, TESTERS,
};
use coral_ffi_fakes::recorder::recording_syms;
use coral_ffi_fakes::test_support::{
    address as address_of, fail_set_device, random, set_current_device, write_address,
};

/// The PCI address the child process opens, given by its parent.
const CHILD_GPU: &str = "CORAL_TEST_CHILD_GPU";
/// The memory in GiB that the child asks for as a kernel tester; not set: it is alone on its GPU.
const CHILD_SHARES: &str = "CORAL_TEST_CHILD_SHARES";
/// What the child gives up before it says that it holds the GPU: `runtime`, `communicator` or
/// nothing.
const CHILD_GIVES_UP: &str = "CORAL_TEST_CHILD_GIVES_UP";

/// The tests take turns: a child just started by one test holds copies of this process's sockets
/// for a moment.
static TURN: Mutex<()> = Mutex::new(());
fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// GPU `device` of this test process: an address no other process of the host has, or the one the
/// parent gave.
fn address(device: c_int) -> String {
    static MACHINE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::env::var(CHILD_GPU).unwrap_or_else(|_| address_of(*MACHINE.get_or_init(random), device))
}

fn syms() -> CoreSyms {
    unsafe extern "C" fn pci(text: *mut c_char, len: c_int, device: c_int) -> c_int {
        // SAFETY: the runtime passes `len` writable bytes.
        unsafe { write_address(text, len, &address(device)) }
    }
    CoreSyms {
        pci_bus_id: pci,
        ..recording_syms()
    }
}

fn open_with(sym: CoreSyms, device: i32) -> Result<DriverRuntime, FfiErr> {
    // SAFETY: the fakes have the vendor's signatures and write only their out-pointers.
    unsafe { DriverRuntime::new(sym, vec![], device) }
}

/// Opening `device` is refused because another session holds it.
fn is_held(device: i32) -> bool {
    match open_with(syms(), device) {
        Ok(_) => false,
        Err(FfiErr::GpuNotClaimed {
            device: d,
            why: GpuClaimRefusal::Held,
        }) if d == device => true,
        Err(e) => panic!("refused for another reason: {e}"),
    }
}

/// **A second session in this process is refused**, and its message names the index and the limit,
/// never the address. Controls: another GPU opens, and the first one opens again once its runtime
/// and the last buffer of it are gone.
#[test]
fn a_second_session_on_one_gpu_is_refused_by_its_index() {
    let _turn = turn();
    let first = open_with(syms(), 3).unwrap();
    let Err(e) = open_with(syms(), 3) else {
        panic!("two sessions on one GPU")
    };
    assert!(
        matches!(
            e,
            FfiErr::GpuNotClaimed {
                device: 3,
                why: GpuClaimRefusal::Held
            }
        ),
        "{e}"
    );
    let said = e.to_string();
    assert!(
        said.contains("GPU 3")
            && said.contains("holds the claim on it: stop that one first, or use another GPU. ")
            && said.contains("this network namespace"),
        "{said}"
    );
    assert!(
        !said.contains(&address(3)[..14]) && !format!("{e:?}").contains(&address(3)[..14]),
        "the address is told: {said}"
    );
    assert!(open_with(syms(), 4).is_ok(), "control: another GPU");
    let buffer = first.malloc(16).unwrap();
    drop(first);
    assert!(
        is_held(3),
        "a buffer of the closed runtime is still to be freed on the GPU"
    );
    drop(buffer);
    assert!(
        !is_held(3),
        "control: free once nothing of the session is left"
    );
}

/// **Two device indices that name one physical GPU open once**: the claim is on the PCI address, so
/// two runtimes open at one time are on two GPUs. Control: the second index opens once the first
/// one's runtime is gone.
#[test]
fn two_indices_with_one_address_are_one_gpu() {
    unsafe extern "C" fn one(text: *mut c_char, len: c_int, _: c_int) -> c_int {
        // SAFETY: the runtime passes `len` writable bytes.
        unsafe { write_address(text, len, &address(9)) }
    }
    let _turn = turn();
    let sym = CoreSyms {
        pci_bus_id: one,
        ..syms()
    };
    let first = open_with(sym, 0).unwrap();
    let second = open_with(sym, 1).err();
    assert!(
        matches!(
            second,
            Some(FfiErr::GpuNotClaimed {
                device: 1,
                why: GpuClaimRefusal::Held
            })
        ),
        "two runtimes on one GPU: {second:?}"
    );
    drop(first);
    assert!(open_with(sym, 1).is_ok(), "control: the GPU is free");
}

/// **A runtime that was given up keeps its GPU** until the process ends: its teardown could not
/// wait for the work, which may still run. Control: the test above, where teardown waits and the
/// GPU is free again.
#[test]
fn an_abandoned_runtime_keeps_its_gpu() {
    static HANGS: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn done_until_it_hangs(_: Handle) -> c_int {
        c_int::from(HANGS.load(SeqCst))
    }
    let _turn = turn();
    let rt = open_with(
        CoreSyms {
            stream_synchronize: done_until_it_hangs,
            ..syms()
        },
        5,
    )
    .unwrap();
    // New memory is waited for, so the GPU hangs only behind it.
    let buffer = rt.malloc(16).unwrap();
    HANGS.store(true, SeqCst);
    drop(rt);
    drop(buffer);
    assert!(
        is_held(5),
        "a GPU whose work may still run was given to another session"
    );
}

/// **A runtime that plain code forgot keeps its GPU** until the process ends, and its buffers free
/// nothing: `mem::forget` is safe Rust, so nobody waited for the work. Control: the same runtime
/// when it is dropped. No other test uses its index, 50, as the GPU stays held.
#[test]
fn a_forgotten_runtime_keeps_its_gpu() {
    static FREES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn counted(_: Handle) -> c_int {
        FREES.fetch_add(1, SeqCst);
        0
    }
    let _turn = turn();
    let open = || {
        let rt = open_with(
            CoreSyms {
                free: counted,
                ..syms()
            },
            50,
        )
        .unwrap();
        let buffer = rt.malloc(16).unwrap();
        (rt, buffer)
    };
    drop(open());
    assert!(
        !is_held(50),
        "control: a dropped runtime gives its GPU back"
    );
    assert_eq!(FREES.swap(0, SeqCst), 1, "control: and frees its buffer");
    let (rt, buffer) = open();
    std::mem::forget(rt);
    drop(buffer);
    assert!(
        is_held(50),
        "a GPU whose runtime was forgotten was given to another session"
    );
    assert_eq!(
        FREES.load(SeqCst),
        0,
        "nothing is freed: no one waited for the work"
    );
}

/// A communicator of `rt` on a fake library whose abort is `abort`.
fn communicator(
    rt: &DriverRuntime,
    abort: unsafe extern "C" fn(Handle) -> c_int,
) -> std::sync::Arc<CommCell> {
    let handle = std::ptr::without_provenance_mut(0x10);
    let (bind, keep) = (rt.device_bind(), std::sync::Arc::new(()));
    // SAFETY: a fake handle that no vendor call reads.
    unsafe {
        CommCell::new(
            handle,
            abort,
            bind,
            "fake",
            &LATER_LOADS,
            AbortFlag::default(),
            keep,
        )
    }
}

/// A vendor call that succeeds, and one that fails.
unsafe extern "C" fn works(_: Handle) -> c_int {
    0
}
unsafe extern "C" fn fails(_: Handle) -> c_int {
    101
}

/// **A communicator that may still exist keeps its GPU**, though its runtime closed cleanly before:
/// its device cannot be made current at its last drop, so it is leaked, or its abort fails.
/// Control: one that is aborted lets the GPU go.
#[test]
fn a_leaked_communicator_keeps_its_gpu() {
    let _turn = turn();
    for (device, no_bind, abort, kept) in [
        (
            10,
            false,
            works as unsafe extern "C" fn(Handle) -> c_int,
            false,
        ),
        (11, true, works, true),
        (12, false, fails, true),
    ] {
        let rt = open_with(syms(), device).unwrap();
        let cell = communicator(&rt, abort);
        drop(rt);
        assert!(
            is_held(device),
            "the communicator is still to be aborted on the GPU"
        );
        set_current_device(0);
        fail_set_device(no_bind);
        drop(cell);
        fail_set_device(false);
        assert_eq!(is_held(device), kept, "device {device}");
    }
}

/// **A teardown in which one vendor call fails keeps its GPU**: what the call should have ended may
/// still be there. Each case fails one call of a runtime with an event, a device buffer and a
/// mapped host allocation, the last two dropped before the runtime or after it. Control: with none
/// failing the GPU is free.
#[test]
fn a_failed_teardown_call_keeps_the_gpu() {
    let _turn = turn();
    let s = syms();
    let cases = [
        ("none", s),
        (
            "stream_destroy",
            CoreSyms {
                stream_destroy: fails,
                ..s
            },
        ),
        (
            "event_destroy",
            CoreSyms {
                event_destroy: fails,
                ..s
            },
        ),
        ("free", CoreSyms { free: fails, ..s }),
        (
            "host_free",
            CoreSyms {
                host_free: fails,
                ..s
            },
        ),
    ];
    for (device, (what, sym)) in (13..).zip(cases.iter().flat_map(|c| [c, c])) {
        let mut rt = open_with(*sym, device).unwrap();
        rt.event_create(0).unwrap();
        let made = (rt.malloc(16).unwrap(), rt.host_alloc_mapped(16).unwrap());
        if device % 2 == 0 {
            drop(made);
            drop(rt);
        } else {
            drop(rt);
            drop(made);
        }
        assert_eq!(
            is_held(device),
            *what != "none",
            "{what} fails, device {device}"
        );
    }
    // A block that has no address on the GPU is freed at once: the free fails, or the bind before
    // it, since the call that asks for the address leaves another device current.
    unsafe extern "C" fn no_address(_: *mut Handle, _: Handle, _: c_uint) -> c_int {
        1
    }
    unsafe extern "C" fn no_address_nor_bind(_: *mut Handle, _: Handle, _: c_uint) -> c_int {
        set_current_device(0);
        fail_set_device(true);
        1
    }
    type Address = unsafe extern "C" fn(*mut Handle, Handle, c_uint) -> c_int;
    for (device, address, host_free, kept) in [
        (40, no_address as Address, s.host_free, false),
        (41, no_address, fails, true),
        (42, no_address_nor_bind, s.host_free, true),
    ] {
        let sym = CoreSyms {
            host_get_device_pointer: address,
            host_free,
            ..s
        };
        let rt = open_with(sym, device).unwrap();
        assert!(rt.host_alloc_mapped(16).is_err(), "device {device}");
        fail_set_device(false);
        drop(rt);
        assert_eq!(is_held(device), kept, "a refused block, device {device}");
    }
}

/// **One GPU has one name**, whatever form a vendor library writes its address in: with a domain of
/// 4 or 8 digits, in either case, and with any function (a partition of the GPU). Control: another
/// device number is another GPU. A text that is no address is refused, and so is an address with no
/// end.
#[test]
fn every_form_of_an_address_is_one_gpu_and_no_other_text_is_one() {
    static TEXT: Mutex<String> = Mutex::new(String::new());
    unsafe extern "C" fn told(text: *mut c_char, len: c_int, _: c_int) -> c_int {
        // SAFETY: the runtime passes `len` writable bytes.
        unsafe { write_address(text, len, &TEXT.lock().unwrap()) }
    }
    unsafe extern "C" fn told_with_no_end(text: *mut c_char, _: c_int, _: c_int) -> c_int {
        let t = TEXT.lock().unwrap();
        // SAFETY: the runtime passes 32 writable bytes, more than the text.
        unsafe { std::ptr::copy_nonoverlapping(t.as_ptr(), text.cast(), t.len()) };
        0
    }
    let _turn = turn();
    let open = |text: &str| {
        *TEXT.lock().unwrap() = text.to_string();
        open_with(
            CoreSyms {
                pci_bus_id: told,
                ..syms()
            },
            0,
        )
    };
    let (domain, bus) = (random() >> 48, random() >> 56);
    let first = open(&format!("{domain:04x}:{bus:02x}:0a.0")).unwrap();
    for same in [
        format!("{domain:08x}:{bus:02x}:0a.0"),
        format!("{domain:04X}:{bus:02X}:0A.0"),
        format!("{domain:04x}:{bus:02x}:0a.1"),
    ] {
        let r = open(&same).err();
        assert!(
            matches!(
                r,
                Some(FfiErr::GpuNotClaimed {
                    why: GpuClaimRefusal::Held,
                    ..
                })
            ),
            "{same}: {r:?}"
        );
    }
    assert!(
        open(&format!("{domain:04x}:{bus:02x}:0b.0")).is_ok(),
        "control: another device"
    );
    drop(first);
    assert!(
        open(&format!("{domain:08X}:{bus:02X}:0A.7")).is_ok(),
        "control: free again"
    );
    for text in [
        "",
        " ",
        "GPU-0",
        "0000:0a:00",
        "0000:0a:00.",
        "0000:0a:00.00",
        "000:0a:00.0",
        "000000000:0a:00.0",
        "0000:0a.0",
        "0000:0a:00:00.0",
        "0000:+a:00.0",
        "0000:0g:00.0",
        " 0000:0a:00.0",
        "0000:0a:00.0 ",
    ] {
        let r = open(text).err();
        assert!(
            matches!(
                r,
                Some(FfiErr::GpuNotClaimed {
                    why: GpuClaimRefusal::NoAddress,
                    ..
                })
            ),
            "{text:?}: {r:?}"
        );
    }
    *TEXT.lock().unwrap() = format!("{domain:04x}:{bus:02x}:0c.0");
    let r = open_with(
        CoreSyms {
            pci_bus_id: told_with_no_end,
            ..syms()
        },
        0,
    )
    .err();
    assert!(
        matches!(
            r,
            Some(FfiErr::GpuNotClaimed {
                why: GpuClaimRefusal::NoAddress,
                ..
            })
        ),
        "no end: {r:?}"
    );
}

/// **An address the driver does not give refuses the open**, before any other vendor call. Control:
/// the same table with the fake's own address opens.
#[test]
fn a_gpu_with_no_address_is_not_opened() {
    static BINDS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn set(_: c_int) -> c_int {
        BINDS.fetch_add(1, SeqCst);
        0
    }
    unsafe extern "C" fn no_device(d: *mut c_int) -> c_int {
        // SAFETY: the runtime passes one writable int.
        unsafe { *d = -1 };
        0
    }
    unsafe extern "C" fn fails(_: *mut c_char, _: c_int, _: c_int) -> c_int {
        101
    }
    unsafe extern "C" fn empty(text: *mut c_char, _: c_int, _: c_int) -> c_int {
        // SAFETY: the runtime passes writable text.
        unsafe { *text = 0 };
        0
    }
    unsafe extern "C" fn no_end(text: *mut c_char, len: c_int, _: c_int) -> c_int {
        // SAFETY: the runtime passes `len` writable bytes.
        unsafe { std::ptr::write_bytes(text, b'0', usize::try_from(len).unwrap()) };
        0
    }
    let _turn = turn();
    let sym = CoreSyms {
        set_device: set,
        get_device: no_device,
        ..syms()
    };
    let why = |pci_bus_id| match open_with(CoreSyms { pci_bus_id, ..sym }, 6) {
        Err(FfiErr::GpuNotClaimed { device: 6, why }) => why,
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("opened a GPU with no address"),
    };
    assert!(matches!(why(fails), GpuClaimRefusal::AddressRead(101)));
    assert!(matches!(why(empty), GpuClaimRefusal::NoAddress));
    assert!(matches!(why(no_end), GpuClaimRefusal::NoAddress));
    assert_eq!(
        BINDS.load(SeqCst),
        0,
        "refused before the device is made current"
    );
    assert!(open_with(sym, 6).is_ok(), "control: the fake's own address");
    assert!(
        BINDS.load(SeqCst) > 0,
        "control: an open that is not refused makes the device current"
    );
}

/// The other process: this test binary, running only [`the_other_process`] on GPU `device`.
/// Returned once it holds the GPU, with its output, which stays open so that its last lines have a
/// reader.
fn other_process(device: c_int) -> (Child, BufReader<ChildStdout>) {
    other_process_giving_up(device, "")
}

/// [`other_process`], which first gives up `what` ([`CHILD_GIVES_UP`]) with its stderr a pipe that
/// nothing reads.
fn other_process_giving_up(device: c_int, what: &str) -> (Child, BufReader<ChildStdout>) {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["the_other_process", "--exact", "--ignored", "--nocapture"])
        .env(CHILD_GPU, address(device))
        .env(CHILD_GIVES_UP, what)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(if what.is_empty() {
            Stdio::inherit()
        } else {
            Stdio::piped()
        })
        .spawn()
        .unwrap();
    // Closed before the child is told to start.
    drop(child.stderr.take());
    writeln!(child.stdin.as_mut().unwrap(), "start").unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let said = out
        .by_ref()
        .lines()
        .map_while(Result::ok)
        .any(|l| l == "holds");
    if !said {
        let end = child.wait().unwrap();
        panic!("the other process did not open its GPU: {end}");
    }
    (child, out)
}

/// Not a test of its own: what [`other_process`] runs. It opens its GPU and holds it until its
/// input ends.
#[test]
#[ignore = "run by the tests below, as the other process"]
fn the_other_process() {
    if std::env::var_os(CHILD_GPU).is_none() {
        return;
    }
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).unwrap();
    if let Ok(gib) = std::env::var(CHILD_SHARES) {
        a_tester(gib.parse().unwrap());
        return;
    }
    let held = match std::env::var(CHILD_GIVES_UP).unwrap().as_str() {
        "runtime" => {
            drop(
                open_with(
                    CoreSyms {
                        stream_synchronize: fails,
                        ..syms()
                    },
                    0,
                )
                .unwrap(),
            );
            None
        }
        "communicator" => {
            let cell = communicator(&open_with(syms(), 0).unwrap(), works);
            set_current_device(1);
            fail_set_device(true);
            drop(cell);
            None
        }
        _ => Some(open_with(syms(), 0).unwrap()),
    };
    println!("\nholds");
    std::io::stdin().lines().for_each(drop);
    drop(held);
}

/// **A second process is refused** a GPU the first one holds, whichever index each knows it by.
/// Control: it opens once the other process closed it and ended.
#[test]
fn a_second_process_on_one_gpu_is_refused() {
    let _turn = turn();
    let (mut other, _out) = other_process(7);
    let held = is_held(7);
    drop(other.stdin.take());
    assert!(other.wait().unwrap().success(), "the other process failed");
    assert!(held, "two processes on one GPU");
    assert!(!is_held(7), "control: the other process ended");
}

/// **A killed process frees its GPU**: SIGKILL leaves it no chance to close anything.
#[test]
fn a_killed_process_frees_its_gpu() {
    let _turn = turn();
    let (mut other, _out) = other_process(8);
    let held = is_held(8);
    other.kill().unwrap();
    other.wait().unwrap();
    assert!(held, "control: held while the other process lives");
    assert!(!is_held(8), "a dead process holds the GPU");
}

/// **What is given up keeps its GPU though nothing reads stderr**: the message that says so cannot
/// be written, and neither that nor anything else stops the drop before the claim is kept. Control:
/// the GPU is free once that process ended.
#[test]
fn a_closed_stderr_does_not_free_the_gpu() {
    let _turn = turn();
    for (device, what) in [(30, "runtime"), (31, "communicator")] {
        let (mut other, _out) = other_process_giving_up(device, what);
        let held = is_held(device);
        drop(other.stdin.take());
        assert!(other.wait().unwrap().success(), "{what}: the drop panicked");
        assert!(held, "{what}: given up, and the GPU was free");
        assert!(!is_held(device), "{what}: control: the other process ended");
    }
}

/// The memory of the fake GPU, in GiB.
const FAKE_GIB: u64 = 64;

/// What the other process does as a kernel tester that asks for `gib` GiB: it says how its open
/// ended, and holds what it got until its input ends.
fn a_tester(gib: u64) {
    #[expect(clippy::disallowed_methods, reason = "a tester's own word is tested")]
    share_gpus(std::num::NonZeroU64::new(gib * PIECE).unwrap());
    let open = open_with(syms(), 0);
    match &open {
        Ok(_) => {
            // One process has one place: two runtimes of a process are on two GPUs.
            assert!(is_held(0), "one process twice on a GPU");
            println!("\nholds");
        }
        Err(FfiErr::GpuNotClaimed { why, .. }) => println!("\nrefused: {why:?}"),
        Err(e) => println!("\nrefused by another: {e}"),
    }
    std::io::stdin().lines().for_each(drop);
}

/// Another process on GPU `device`: a tester that asks for `gib` GiB, or a session alone. It opens
/// the GPU when it is told to.
struct Other(Child, BufReader<ChildStdout>);

impl Other {
    fn new(device: c_int, gib: Option<u64>) -> Self {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["the_other_process", "--exact", "--ignored", "--nocapture"])
            .env(CHILD_GPU, address(device))
            .env(CHILD_GIVES_UP, "")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(gib) = gib {
            command.env(CHILD_SHARES, gib.to_string());
        }
        let mut child = command.spawn().unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        Other(child, out)
    }

    fn start(&mut self) {
        writeln!(self.0.stdin.as_mut().unwrap(), "start").unwrap();
    }

    /// `holds`, or why it was refused: a session alone that is refused ends without a word.
    fn said(&mut self) -> String {
        let mut lines = self.1.by_ref().lines().map_while(Result::ok);
        lines
            .find(|l| l == "holds" || l.starts_with("refused"))
            .unwrap_or("ended".into())
    }

    /// It lets go and ends.
    fn end(mut self) {
        drop(self.0.stdin.take());
        self.0.wait().unwrap();
    }

    fn kill(mut self) {
        self.0.kill().unwrap();
        self.0.wait().unwrap();
    }
}

/// A tester on `device` that was started, with what it said.
fn tester(device: c_int, gib: u64) -> (Other, String) {
    let mut t = Other::new(device, Some(gib));
    t.start();
    let said = t.said();
    (t, said)
}

/// **[`TESTERS`] testers share a GPU, and no more**: one more is refused, and takes a place once
/// one of them is gone, however it ended.
#[test]
fn so_many_testers_share_a_gpu_and_one_more_is_refused() {
    let _turn = turn();
    let mut on_it = vec![];
    for n in 0..TESTERS {
        let (t, said) = tester(60, 1);
        assert_eq!(said, "holds", "tester {n}");
        on_it.push(t);
    }
    let (late, said) = tester(60, 1);
    assert_eq!(said, "refused: Full");
    late.end();
    on_it.pop().unwrap().kill();
    let (t, said) = tester(60, 1);
    assert_eq!(said, "holds", "control: a killed tester's place is free");
    on_it.push(t);
    on_it.into_iter().for_each(Other::end);
    assert!(!is_held(60), "control: nobody is on it any more");
}

/// **Together the testers never ask for more memory than the GPU has.** Controls: what is left is
/// given, to the last piece, and a killed tester's memory is free.
#[test]
fn testers_that_ask_for_too_much_memory_are_refused() {
    let _turn = turn();
    let (big, said) = tester(61, 40);
    assert_eq!(said, "holds");
    let (second, said) = tester(61, 14);
    assert_eq!(said, "holds");
    let (third, said) = tester(61, FAKE_GIB - 54 + 1);
    let total = FAKE_GIB * PIECE;
    let asked = 11 * PIECE;
    assert_eq!(
        said,
        format!("refused: Memory {{ asked: {asked}, total: {total} }}")
    );
    third.end();
    let (fits, said) = tester(61, FAKE_GIB - 54);
    assert_eq!(said, "holds", "control: what is left");
    big.kill();
    let (again, said) = tester(61, 40);
    assert_eq!(said, "holds", "control: a killed tester's memory is free");
    [second, fits, again].into_iter().for_each(Other::end);
}

/// **A server never comes beside a tester, nor a tester beside a server.** Controls: each opens
/// once the other is gone.
#[test]
fn a_session_alone_and_a_tester_refuse_each_other() {
    let _turn = turn();
    let (t, said) = tester(62, 1);
    assert_eq!(said, "holds");
    let alone = open_with(syms(), 62).err();
    assert!(
        matches!(
            alone,
            Some(FfiErr::GpuNotClaimed {
                why: GpuClaimRefusal::HasTesters,
                ..
            })
        ),
        "a server beside a tester: {alone:?}"
    );
    t.end();
    let server = open_with(syms(), 62).unwrap();
    let (late, said) = tester(62, 1);
    assert_eq!(said, "refused: Held", "a tester beside a server");
    late.end();
    drop(server);
    let (t, said) = tester(62, 1);
    assert_eq!(said, "holds", "control: the server is gone");
    t.end();
}

/// **Neither gets beside the other when they open at one moment**, and testers that open at one
/// moment do not refuse each other.
#[test]
fn opens_at_one_moment_end_as_opens_one_after_the_other() {
    let _turn = turn();
    for round in 0..12 {
        let mut all: Vec<Other> = (0..TESTERS).map(|_| Other::new(63, Some(12))).collect();
        // A server among them in every other round, at another place in the row.
        if round % 2 == 1 {
            all.insert(round / 2, Other::new(63, None));
        }
        all.iter_mut().for_each(Other::start);
        let said: Vec<String> = all.iter_mut().map(Other::said).collect();
        let on_it = |server: bool| {
            let is = |n: usize| (round % 2 == 1 && n == round / 2) == server;
            (0..all.len())
                .filter(|n| is(*n) && said[*n] == "holds")
                .count()
        };
        if round % 2 == 0 {
            assert_eq!(on_it(false), TESTERS, "round {round}: {said:?}");
        } else {
            assert!(
                on_it(true) == 0 || on_it(false) == 0,
                "round {round}: a server beside testers: {said:?}"
            );
        }
        all.into_iter().for_each(Other::end);
    }
}
