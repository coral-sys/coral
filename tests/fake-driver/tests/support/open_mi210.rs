//! **What the startups of `tests/open_mi210.rs` and `tests/open_mi210_refused.rs` share**: the
//! right config of the small one-GPU Llama, and one startup of it that a test changed.
#![allow(dead_code, reason = "each test file uses part of it")]
use coral_fake_driver::stand_in::copy_of;
use coral_backend_gpu_init::Pins;
use coral_fake_driver::startup::open_on_fake;
use coral_fake_driver::small;
use coral_plan_schema::open::{NamedFile, OpenConfig, OpenRefusedWire};
use std::cell::Cell;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// The names of the MI210's groups of files.
pub const KERNELS_OF: &str = "kernel manifests";
pub const PICKS: &str = "pick manifests";
pub const ROCM: &str = "ROCm closure";
pub const MATRIX: &str = "hipBLASLt";
pub const OBJECTS: &str = "code objects";

/// One session claims the fake GPU at a time: a test that opens it holds this.
pub static GPU: Mutex<()> = Mutex::new(());

pub fn gpu() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

pub static RIGHT: LazyLock<Result<(OpenConfig, Pins), String>> = LazyLock::new(small::right);

/// Opens the right config changed by `edit`, and closes it: why it was refused, and how many
/// devices it opened.
pub fn open(
    edit: impl FnOnce(&mut OpenConfig, &mut Pins),
) -> Result<(Option<OpenRefusedWire>, usize), String> {
    let (c, p) = RIGHT.as_ref().map_err(Clone::clone)?;
    let mut c = c.clone();
    let mut by = copy_of(p);
    edit(&mut c, &mut by);
    let opened = Cell::new(0);
    let weights: Vec<_> = c.weights.iter().map(|w| w.digest).collect();
    let told = [
        by.kernel_manifests,
        by.pick_manifests,
        by.runtime,
        by.matrix_library,
    ];
    let got = open_on_fake(c, by, |ordinal, kernels, matrix| {
        opened.set(opened.get() + 1);
        coral_fake_driver::register_kernels(kernels);
        coral_fake_driver::fake_device(ordinal, matrix)
    });
    let why = match got {
        Ok(mut s) => {
            let with = s.opened_with().ok_or("the session is gone")?;
            // On one GPU each operator is the model's.
            assert!(with.other_operators.is_empty());
            assert_eq!((with.weights, with.devices), (weights, vec![0]));
            let sets: Vec<_> = with
                .files
                .iter()
                .map(|g| (g.name.as_str(), g.digest))
                .collect();
            assert_eq!(
                sets,
                [KERNELS_OF, PICKS, ROCM, MATRIX]
                    .into_iter()
                    .zip(told)
                    .collect::<Vec<_>>()
            );
            s.close().map_err(|why| format!("{why:?}"))?;
            None
        }
        Err(n) => Some(n.into_parts().0),
    };
    Ok((why, opened.get()))
}

/// The files of group `name`.
#[allow(clippy::expect_used, reason = "a test: a wrong name fails loudly")]
pub fn files<'a>(c: &'a mut OpenConfig, name: &str) -> &'a mut Vec<NamedFile> {
    &mut c
        .files
        .iter_mut()
        .find(|g| g.name == name)
        .expect("a group of the MI210's")
        .files
}
