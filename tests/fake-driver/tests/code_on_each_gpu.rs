//! **Every launch's code is on the launch's own GPU** (compiled only with
//! `--cfg coral_fake_driver`): `check_codes`, startup's last check, asked of two fake GPUs that one
//! group joins, which the tests' own startup made. The kernel is a fake code object; which GPU has
//! it loaded is all that differs.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_backend_hip::HipBackend;
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::table::kernel_digest;
use coral_fake_driver::{fake_collectives, fake_device_with, FAKE_TARGET};
use coral_driver_ffi::Handle;
use coral_device_mi210::Mi210Target;
use coral_plan_ir::data::{AffineData, ContractData, DeploymentData, EventData, LaunchData, LinearData};
use coral_plan_schema::open::OpenRefusedWire;
use coral_runtime_serving::opened::codes_on_each;
use std::ffi::c_int;
use std::sync::Arc;
use support::device_table::{devices_at, with_table};
use support::opened_pair;

mod support;

/// The host row of the table: the GPUs are rows 0 and 1.
const HOST: u64 = 2;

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

/// A launch of code `digest` on row `device`; a copy to it from row `peer`, if there is one.
fn launch(digest: &[u8], device: u64, peer: Option<u64>) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: vec![constant(1); 3],
        peer,
        args: vec![],
        comm: None,
    }
}

/// The deployment of two GPUs and a host with one contract, whose event `e` has the launches
/// `events[e]`.
fn deployment(events: Vec<Vec<LaunchData>>) -> DeploymentData {
    let event = |launches| EventData {
        launches,
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let mut d = with_table(&devices_at(FAKE_TARGET, &[0, 1], HOST + 1), |v| {
        v.data().clone()
    });
    d.contracts.push(ContractData {
        events: events.into_iter().map(event).collect(),
        items: constant(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    });
    d
}

/// Where a launch of `events` without its code is, if the check of `gpus` names one: its contract,
/// its event and its place there.
fn missing(gpus: &[HipBackend], events: Vec<Vec<LaunchData>>) -> Option<(u64, u64, u64)> {
    match codes_on_each::<Mi210Target>(gpus, &deployment(events)) {
        Ok(()) => None,
        Err(OpenRefusedWire::NoCode {
            contract,
            event,
            launch,
        }) => Some((contract, event, launch)),
        Err(why) => unreachable!("{why:?}"),
    }
}

/// Two joined GPUs, and the kernel loaded on neither, then on GPU 0, then on both. The launch on
/// GPU 1 is the second of the second event. While GPU 0 alone has the kernel it is refused by its
/// place, though every launch on GPU 0 has its code: a check that asked for the launches of one
/// fixed row would accept it. And a GPU is asked for its own launches only.
#[test]
fn a_launch_without_its_code_on_the_second_gpu_is_refused() {
    let k = kernel_digest(&kernel()).expect("the kernel's digest");
    let both = || {
        vec![
            vec![launch(&k, 0, None)],
            vec![launch(&k, 0, None), launch(&k, 1, None)],
        ]
    };
    let first_alone = || vec![vec![launch(&k, 0, None)]];
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let id = c.unique_id().expect("an id");
    let devs = [0, 1].map(|d| {
        fake_device_with(d, |s| s.func_get_param_info = Some(one_word)).expect("a fake device")
    });
    let mut p = opened_pair(devs, (&c, &id), &[], HOST).expect("opened");

    assert_eq!(
        missing(&p.devs, both()),
        Some((0, 0, 0)),
        "neither has it: the first launch is named"
    );
    let no_code = vec![vec![launch(&k, 1, Some(0)), launch(&k, HOST, None)]];
    assert_eq!(
        missing(&p.devs, no_code),
        None,
        "a copy and a launch on the host name no code of a GPU's table"
    );

    p.devs[0]
        .load_kernel(&kernel())
        .expect("the kernel on GPU 0");
    assert_eq!(missing(&p.devs, both()), Some((0, 1, 1)), "GPU 1 lacks it");
    assert_eq!(
        missing(&p.devs, first_alone()),
        None,
        "GPU 1 has no launch of it"
    );

    p.devs[1]
        .load_kernel(&kernel())
        .expect("the kernel on GPU 1");
    assert_eq!(missing(&p.devs, both()), None, "control: each GPU has it");
}
