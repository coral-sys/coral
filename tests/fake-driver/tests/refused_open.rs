//! **A startup that is refused leaves no argument sizes behind** (compiled only with
//! `--cfg coral_fake_driver`): the fake keeps a launch's arguments at the sizes registered for the
//! kernel's symbol, and a startup registers its kernels before its GPU can be refused. A refused
//! startup that kept them would give its sizes to the next one's kernel of the same symbol. It
//! shows nothing about a GPU.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_runtime_plugin::plugin::backend::DeviceStream;
use coral_backend_gpu::backend::refusal;
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::layout::{ByValue, ByteRun, Holds, StructBytes};
use coral_backend_gpu::table::kernel_digest;
use coral_fake_driver::{fake_device_with, register_kernels_on};
use coral_driver_ffi::Handle;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_runtime_plugin::plugin::backend::{PackIn, InvocationFrame, Waits};
use std::ffi::c_int;
use support::device_table::all;
use support::given_alone;
use vstd::prelude::{Ghost, Tracked};

mod support;

/// The host's row.
const HOST: u64 = 2;

/// A kernel of two words.
unsafe extern "C" fn two_words(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 1 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (8 * i, 8) };
    0
}

/// A kernel under the one symbol, whose arguments have the sizes `sizes`.
fn kernel(sizes: &[usize]) -> KernelFile {
    let code = format!("a fake code object: {sizes:?}\0").into_bytes();
    let code_sha256 = coral_tcb::digest::sha256(&code);
    KernelFile {
        code_sha256,
        code,
        symbol: b"k_refused".to_vec(),
        smem: 0,
        block: [1; 3],
        abi_sizes: sizes.to_vec(),
        by_value: vec![],
        cluster: [1; 3],
        pdl: None,
        slots: vec![],
        unread: None,
        need: None,
        manifest: "k_refused".into(),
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

#[test]
fn a_refused_device_initialization_leaves_no_argument_sizes_for_the_next_one() {
    let held = fake_device_with(0, |_| {}).expect("the first device");
    register_kernels_on(0, &[kernel(&[4])]);
    let why = fake_device_with(0, |_| {}).err().expect("the GPU is held");
    assert!(why.contains("GpuNotClaimed"), "{why}");
    drop(held);

    let k = kernel(&[8, 8]);
    register_kernels_on(0, std::slice::from_ref(&k));
    let dev =
        fake_device_with(0, |s| s.func_get_param_info = Some(two_words)).expect("the next device");
    let [mut b] = all(given_alone(dev, (0, HOST), &[], &[]).expect("given").devs);
    b.load_kernel(&k).expect("the kernel");
    let one = || vec![constant(1); 3];
    let digest = kernel_digest(&k).expect("a digest").to_vec();
    let args = [5, 6]
        .map(|n| ArgData::Scalar {
            value: constant(n),
            width: 8,
        })
        .to_vec();
    let l = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest,
        grid: one(),
        block: one(),
        peer: None,
        args,
        comm: None,
    };
    let frame = InvocationFrame {
        bases: vec![],
        params: vec![],
    };
    let p = b
        .pack(&PackIn {
            launches: &[l],
            frame: &frame,
        })
        .expect("packed");
    take_calls();
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    b.launch(0, Ghost::assume_new(), &p, &none, false)
        .expect("launched");
    let got: Vec<Vec<u8>> = take_calls()
        .into_iter()
        .filter_map(|c| {
            if let Call::Launch { args, .. } = c {
                Some(args)
            } else {
                None
            }
        })
        .flatten()
        .map(|a| a.to_vec())
        .collect();
    assert_eq!(
        got,
        [5u64, 6].map(|n| n.to_le_bytes().to_vec()),
        "the arguments that the vendor got"
    );
}

/// **A HIP device opens no kernel that takes a struct by value**: refused before its code is
/// loaded, under the refusal's own name. Control: the same kernel without the struct opens.
#[test]
fn a_struct_parameter_is_refused_on_a_hip_device() {
    let with = |by_value| KernelFile {
        by_value,
        ..kernel(&[8, 8])
    };
    let span = ByteRun {
        at: 0,
        bytes: 8,
        run: Holds::Number,
    };
    let one = ByValue {
        param: 0,
        fields: StructBytes {
            bytes: 8,
            spans: vec![span],
        },
        steps: vec![],
        maps: vec![],
    };
    register_kernels_on(0, &[with(vec![])]);
    let dev = fake_device_with(0, |s| s.func_get_param_info = Some(two_words)).expect("a device");
    let [mut b] = all(given_alone(dev, (0, HOST), &[], &[]).expect("given").devs);
    let code = b.load_kernel(&with(vec![one])).expect_err("a struct");
    assert_eq!(
        refusal(code).map(|r| r.1),
        Some("struct or tensor map parameter that this device does not pack")
    );
    b.load_kernel(&with(vec![])).expect("the kernel without it");
}
