//! **Coral's SIMT device backend**: the verified handle over one CUDA or HIP GPU
//! ([`backend::SimtCore`]), generic over the vendor's driver. Each vendor's binding is in
//! `std/drivers`. What opens its GPU is in `std/backends/hip` and `std/backends/cuda`.
//!
//! - [`backend`]: the handle, its device traits and the vendor calls, each with its record.
//! - [`capture`]: the check of a captured graph as the driver reads it back.
//! - [`pack`]: a launch's resolved argument slots (pointer, scalar, null, in the kernel's order)
//!   into the bindings' argument slots (`coral_driver_ffi::KernelArgs`), each checked against the
//!   manifest's parameter size.
//! - [`device`]: one GPU from one host thread: open (after the GPU lease check), alloc, load a
//!   pinned kernel, launch, copy, the event slots behind tickets, and BLASLt picks (the pinned
//!   library, its admitted picks, a pick's run).
//! - [`files`]: the files a device opens, checked from their bytes: kernels against their
//!   manifests, pinned sets.
//! - [`key`]: the backend's launch kinds (`coral.simt/*`): their words, built from a launch, read
//!   back and validated. An unknown kind is refused.
//! - [`launch_digest`]: the digest by which a plan finds the kernel that it launches.
//! - [`layout`]: how a kernel takes arguments that are structs or tensor maps: the check of a
//!   struct's table and the one function that packs it.
//! - [`lib_words`]: which argument word of a matrix product or a collective is which, read at its
//!   width.
//! - [`lt`]: a BLASLt pick's manifest facts (template, row bucket, algorithm, workspace bound) and
//!   their one verified reader, used by the BLASLt launch and by the generator of the launch
//!   digests (`tools/contract-scaffold`).
//! - [`table`]: the launch digest under which each kernel of the backend is found.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod backend;
pub mod capture;
pub mod device;
pub mod files;
pub mod key;
pub mod launch_digest;
pub mod layout;
pub mod lib_words;
pub mod lt;
pub mod pack;
pub mod table;
