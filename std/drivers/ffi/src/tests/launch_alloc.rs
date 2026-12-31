//! **A launch makes no host allocation** after warm-up (`DriverRuntime::launch_with_args`): the
//! kernel's parameter sizes are read in place, and a reused `KernelArgs` (`KernelArgs::clear`)
//! keeps its storage. Negative control: a fresh `KernelArgs` per launch allocates on every launch,
//! so the counter sees this loop.
use coral_tcb::digest::sha256;
use super::*;

unsafe extern "C" fn four_words(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 3 {
        return 1;
    }
    unsafe { (*off, *size) = (8 * i, 8) };
    0
}

#[test]
fn launches_with_a_reused_kernel_args_allocate_nothing() {
    let mut syms = fake();
    syms.func_get_param_info = Some(four_words);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let k = rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut a = KernelArgs::new();
    a.push_u64(1).push_u64(2).push_u64(3).push_u64(4);
    assert_eq!(
        status_of(rt.launch_with_args(k, &a, None)),
        0,
        "warm-up launch"
    );
    let reused = allocation_counter::measure(|| {
        for v in 0..100u64 {
            a.clear();
            a.push_u64(v)
                .push_u64(2)
                .push_u64(3)
                .push_device_addr(0x1000);
            assert_eq!(status_of(rt.launch_with_args(k, &a, None)), 0);
        }
    });
    assert_eq!(
        reused.count_total, 0,
        "a launch with a reused KernelArgs allocates"
    );
    let fresh = allocation_counter::measure(|| {
        for v in 0..100u64 {
            let mut f = KernelArgs::new();
            f.push_u64(v).push_u64(2).push_u64(3).push_u64(4);
            assert_eq!(status_of(rt.launch_with_args(k, &f, None)), 0);
        }
    });
    assert!(
        fresh.count_total >= 100,
        "negative control: a fresh KernelArgs per launch allocates"
    );
}

/// `clear` gives back `new`'s state: no arguments, no pointer or wide slot, no word and no size.
#[test]
fn cleared_kernel_args_read_as_new() {
    let mut a = KernelArgs::new();
    a.push_u64(9).push_device_addr(0x1000).push_f32(1.0);
    a.clear();
    assert_eq!(
        (a.len(), a.masks(), a.words(), a.sizes()),
        (0, (0, 0), &[][..], &[][..])
    );
}
