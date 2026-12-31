//! The CPU device on a test kernel that adds one to each byte of a buffer (a test fixture, not a
//! served kernel), and one test per refusal.
use super::*;
use coral_runtime_submission::registration::SessionAuthority;
use coral_runtime_submission::tokens::Held;
use vstd::prelude::{Ghost, Tracked};

/// The test kernel's digest.
const INC: [u8; 32] = [7; 32];

/// Adds one to each of the `args[1]` bytes at address `args[0]`; refuses a first slot that is not a
/// pointer.
fn inc(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    if args[0].kind != ArgKind::Ptr {
        return Err(OutOfRange);
    }
    let (addr, n) = (args[0].word, args[1].word as usize);
    let v: Vec<u8> = mem
        .read(addr, n)?
        .iter()
        .map(|b| b.wrapping_add(1))
        .collect();
    mem.write(addr, &v)
}

fn table() -> KernelTable {
    KernelTable::new(vec![(INC, inc as CpuKernel)]).unwrap()
}

fn call(digest: [u8; 32], first: ArgKind, addr: u64, n: u64) -> Call {
    Call {
        digest,
        grid: [1, 1, 1],
        block: [1, 1, 1],
        args: vec![
            KernelArg {
                kind: first,
                word: addr,
                width: 8,
            },
            KernelArg {
                kind: ArgKind::Scalar,
                word: n,
                width: 8,
            },
        ],
    }
}

/// Launches `c` on `mem` with an empty log and no waits.
fn go(mem: &mut DeviceMem, c: &Call) -> Result<(), RunFault> {
    // Trust assumption `cpu-device`: the tests' ghost occurrence and held tokens are erased by plain cargo.
    let (mut log, _, _, _) = SessionAuthority::open().register(0).unwrap().into_records();
    let held = Held {
        tickets: Tracked::assume_new(),
        dones: Tracked::assume_new(),
    };
    let mut dev = CpuDevice {
        mem: std::mem::replace(mem, DeviceMem::new()),
        table: table(),
    };
    let r = cpu_launch(
        &mut log,
        Ghost::assume_new(),
        0,
        held,
        &mut dev,
        std::slice::from_ref(c),
        true,
    )
    .map(|_| ());
    *mem = dev.mem;
    r
}

#[test]
fn a_launch_runs_its_kernel_on_device_memory() {
    let mut mem = DeviceMem::new();
    let a = mem.alloc(4).unwrap();
    mem.write(a, &[1, 2, 3, 4]).unwrap();
    go(&mut mem, &call(INC, ArgKind::Ptr, a, 4)).unwrap();
    assert_eq!(mem.read(a, 4).unwrap(), vec![2, 3, 4, 5]);
}

#[test]
fn an_unknown_digest_is_refused() {
    let mut mem = DeviceMem::new();
    let a = mem.alloc(4).unwrap();
    assert_eq!(
        go(&mut mem, &call([9; 32], ArgKind::Ptr, a, 4)),
        Err(RunFault::UnknownKernel)
    );
}

#[test]
fn an_argument_out_of_range_is_refused() {
    let mut mem = DeviceMem::new();
    let a = mem.alloc(4).unwrap();
    assert_eq!(
        go(&mut mem, &call(INC, ArgKind::Ptr, a, 5)),
        Err(RunFault::OutOfRange)
    );
    assert_eq!(mem.read(a, 4).unwrap(), vec![0, 0, 0, 0]);
}

#[test]
fn an_argument_of_the_wrong_kind_is_refused() {
    let mut mem = DeviceMem::new();
    let a = mem.alloc(4).unwrap();
    assert_eq!(
        go(&mut mem, &call(INC, ArgKind::Scalar, a, 4)),
        Err(RunFault::OutOfRange)
    );
}

#[test]
fn allocations_do_not_overlap_and_reads_past_them_are_refused() {
    let mut mem = DeviceMem::new();
    let a = mem.alloc(3).unwrap();
    let b = mem.alloc(3).unwrap();
    assert!(b >= a + 3 && b.is_multiple_of(ALIGN) && a == BASE);
    assert_eq!(mem.read(a, 4), Err(OutOfRange));
    assert_eq!(mem.write(b + 1, &[1, 2, 3]), Err(OutOfRange));
}

#[test]
fn two_kernels_with_one_digest_are_refused() {
    assert!(KernelTable::new(vec![(INC, inc as CpuKernel), (INC, inc as CpuKernel)]).is_err());
}
