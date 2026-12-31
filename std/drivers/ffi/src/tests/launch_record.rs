//! **Only a launch the vendor took is recorded** (`DriverRuntime::launch_with_args`,
//! `note_launch`): a kernel's agreed slot masks bound graph read-back, so a launch the vendor
//! refused (it ran nothing and put no node in a graph) must leave them as they were. Negative
//! control: recording before the vendor call would leave the refused launch's masks on the kernel.
use coral_tcb::digest::sha256;
use super::*;

static REFUSE: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn two_words(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 1 {
        return 1;
    }
    unsafe { (*off, *size) = (8 * i, 8) };
    0
}

unsafe extern "C" fn maybe_refuse(
    _: Handle,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: Handle,
    _: *mut Handle,
    _: *mut Handle,
) -> c_int {
    if REFUSE.load(SeqCst) {
        1
    } else {
        0
    }
}

#[test]
fn a_refused_launch_records_no_masks() {
    let mut syms = fake();
    syms.func_get_param_info = Some(two_words);
    syms.launch_kernel = maybe_refuse;
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let k = rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    // The refused launch pushes no pointer slot: recorded, it would clear the taken launch's
    // pointer bit.
    let mut a = KernelArgs::new();
    a.push_u64(1).push_u64(2);
    REFUSE.store(true, SeqCst);
    assert_eq!(
        status_of(rt.launch_with_args(k, &a, None)),
        1,
        "the vendor refused the launch"
    );
    assert_eq!(
        rt.launch_masks(k),
        Some(None),
        "a refused launch records nothing"
    );
    REFUSE.store(false, SeqCst);
    let mut b = KernelArgs::new();
    b.push_device_addr(0x1000).push_u64(2);
    assert_eq!(status_of(rt.launch_with_args(k, &b, None)), 0);
    assert_eq!(
        rt.launch_masks(k),
        Some(Some(b.masks())),
        "the taken launch's masks, not narrowed by the refused one"
    );
}
