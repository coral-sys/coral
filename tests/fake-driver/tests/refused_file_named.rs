//! **A file that the vendor does not take is refused by its name**, on the fake drivers (compiled
//! only with `--cfg coral_fake_driver`): a pick whose algorithm cuBLASLt refuses, and a code object
//! that the MI210's driver does not load. A startup loads many of each, and the code alone, the
//! same for all of them, does not say which it was. What it shows is our own words, nothing about
//! which files a real driver takes.
#![cfg(coral_fake_driver)]

use coral_backend_cuda::CudaOpener;
use coral_backend_gpu::files::PickFile;
use coral_backend_gpu::table::pick_parts;
use coral_fake_driver::startup::open_on_fake;
use coral_fake_driver::stand_in::{make, KERNELS, declare};
use coral_fake_driver::{
    fake_cuda_device, fake_device_edited, register_kernels, small, without_loader_variables,
};
use coral_ffi_fakes::cuda::{accept, Main, Product, CUBLAS_NOT_SUPPORTED};
use coral_ffi_fakes::recorder::recording_syms;
use coral_plan_schema::open::OpenRefusedWire;
use coral_runtime_serving::TargetNotOpened;
use coral_runtime_plugin::plugin::open::{AtDevice, DevicesRefused};
use device_table::{devices_at, open_table_with_refusal};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::ffi::{c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use vstd::prelude::Ghost;

#[path = "support/device_table.rs"]
#[allow(dead_code, reason = "this test uses part of it")]
mod device_table;

/// A pick of the H100, whose algorithm and library each pick here changes.
const PICK: &str = include_str!(
    "../../../std/kernels/h100/kernels/cublaslt/manifests/lt_g3_gate_up_m32_5cd9d979.manifest"
);
const LIBRARY: &[u8] = b"a stand-in for libcublasLt.so.13";

/// The manifest `PICK` with algorithm `n` of the library [`LIBRARY`].
fn pick(n: usize) -> PickFile {
    let library: String = coral_tcb::digest::sha256(LIBRARY)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let line = |l: &str| match l.split(' ').collect::<Vec<_>>()[..] {
        ["code-sha256", _] => format!("code-sha256 {library}\n"),
        ["family", "lt-algo", _] => {
            format!("family lt-algo {}\n", format!("{:02x}", n + 1).repeat(64))
        }
        _ => format!("{l}\n"),
    };
    PickFile {
        name: format!("pick-{n}.manifest"),
        manifest: PICK.lines().map(line).collect::<String>().into_bytes(),
        takes: [1; 6],
    }
}

/// GPU `ordinal`, with cuBLASLt, ready to open with `picks`.
fn opener(ordinal: i32, picks: Vec<PickFile>) -> Result<CudaOpener, String> {
    let gpu = fake_cuda_device(ordinal, Some((LIBRARY, coral_tcb::digest::sha256(LIBRARY))))?;
    Ok(CudaOpener::new(
        gpu,
        vec![],
        picks,
        None,
        Ghost::assume_new(),
    ))
}

/// From now on the library takes `pick`.
fn taken(pick: &PickFile) -> Result<(), String> {
    accept(
        pick_parts(&pick.manifest)?.algo,
        Product::One(Main {
            grid: [1; 3],
            shared: 0,
        }),
        0,
    );
    Ok(())
}

/// Each of three picks in turn is the one that the library does not take. Control: it takes all
/// three.
#[test]
fn a_pick_that_the_library_refuses_is_named() -> Result<(), String> {
    for bad in [Some(0), Some(1), Some(2), None] {
        let picks: Vec<PickFile> = (0..3).map(|n| pick(n + 3 * bad.unwrap_or(3))).collect();
        for (_, p) in picks.iter().enumerate().filter(|(n, _)| Some(*n) != bad) {
            taken(p)?;
        }
        let wrong = bad.map(|n| picks[n].name.clone());
        let opener = opener(0, picks)?;
        let got = open_table_with_refusal(
            &devices_at("cuda:sm_90", &[0], 2),
            vec![AtDevice {
                device_id: 0,
                home: 1,
                opener,
            }],
        );
        let got = got.err().map(|x| (x.why, x.file));
        let code = CUBLAS_NOT_SUPPORTED;
        assert_eq!(
            got,
            wrong.map(|name| (DevicesRefused::Vendor { at: 0, code }, Some(name))),
            "{bad:?}"
        );
    }
    Ok(())
}

/// Of two GPUs that open at once, the refusal that is named has the file of its own GPU, and not
/// the other's.
#[test]
fn of_two_gpus_the_named_refusal_has_its_own_file() -> Result<(), String> {
    let (good, one, two) = (20, 21, 22);
    taken(&pick(good))?;
    for (picks, at, bad) in [
        ([good, two], 1, two),
        ([one, good], 0, one),
        ([one, two], 0, one),
    ] {
        let gpus = (0..).zip(picks).map(|(gpu, n)| {
            Ok(AtDevice {
                device_id: gpu,
                home: 2,
                opener: opener(
                    i32::try_from(gpu).map_err(|e| e.to_string())?,
                    vec![pick(n)],
                )?,
            })
        });
        let gpus = gpus.collect::<Result<Vec<_>, String>>()?;
        let x = open_table_with_refusal(&devices_at("cuda:sm_90", &[0, 1], 3), gpus)
            .err()
            .ok_or("two GPUs opened")?;
        let code = CUBLAS_NOT_SUPPORTED;
        assert_eq!(
            (x.why, x.file),
            (DevicesRefused::Vendor { at, code }, Some(pick(bad).name)),
            "{picks:?}"
        );
        assert!(x.held.is_empty(), "both were closed");
    }
    Ok(())
}

/// hipErrorInvalidImage.
const NO_IMAGE: c_int = 200;
/// The code objects that are still loaded before one is refused.
static LEFT: AtomicUsize = AtomicUsize::new(0);

extern "C" fn load(module: *mut *mut c_void, code: *const c_void) -> c_int {
    match LEFT.try_update(SeqCst, SeqCst, |n| n.checked_sub(1)) {
        // SAFETY: the recorder's own function, with the arguments it was called with.
        Ok(_) => unsafe { (recording_syms().module_load_data)(module, code) },
        Err(_) => NO_IMAGE,
    }
}

/// The third code object that startup loads, with all that a server's startup checks before: the
/// words that the server prints.
#[test]
fn a_code_object_that_the_driver_refuses_is_named() -> Result<(), String> {
    if !without_loader_variables("a_code_object_that_the_driver_refuses_is_named")? {
        return Ok(());
    }
    let made = make(Path::new(KERNELS))?;
    let mut config = small::all_of_one_layer(&made)?.open;
    declare(&mut config)?;
    let third = RefCell::new(None);
    LEFT.store(2, SeqCst);
    let got = open_on_fake(config, made.pins(), |ordinal, kernels, matrix| {
        // Kernels of one object, entry, block and shared memory are loaded once.
        let mut seen = BTreeSet::new();
        let mut new = kernels
            .iter()
            .filter(|k| seen.insert((k.code_sha256, &k.symbol, k.block, k.smem)));
        *third.borrow_mut() = new.nth(2).map(|k| k.manifest.clone());
        register_kernels(kernels);
        fake_device_edited(ordinal, matrix, |s| s.module_load_data = load)
    });
    let Some((OpenRefusedWire::Startup { why, numbers }, Ok(()))) =
        got.err().map(TargetNotOpened::into_parts)
    else {
        return Err("it is not refused as a startup whose GPU was closed".into());
    };
    let third = third.into_inner().ok_or("fewer than three kernels")?;
    assert_eq!(
        why,
        format!("the vendor's call failed: place, code; it was loading {third}")
    );
    assert_eq!(numbers, [0, i64::from(NO_IMAGE)]);
    Ok(())
}
