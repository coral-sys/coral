//! **The SIMT backend's trusted items** (trust assumptions `simt-vendor-calls`, `simt-launch`,
//! `simt-memory`, `simt-picks`, `simt-collectives` and `simt-capture-replay`): every
//! `external_body` function that calls a device, what the proofs are told of the driver's types,
//! and the plain Rust that both need. Only `vendor.rs`, which Verus checks, calls the `raw_*`
//! functions, and it makes the record of each call beside it.
//!
//! This file holds the names that all of its parts share; each part holds the calls of one concern.
use crate::device::{Gpu, Ticket};
use super::VendorDriver;
use coral_driver_ffi::gpu::{VendorBlas, VendorGraph, VendorMaps, VendorRuntime};
use vstd::prelude::*;

pub(in crate::backend::vendor) mod comm;
pub(in crate::backend::vendor) mod launch;
pub(in crate::backend::vendor) mod lt;
pub(in crate::backend::vendor) mod mem;
pub(in crate::backend::vendor) mod run;

verus! {

// The proofs know the driver's traits by name alone, with no statement about any method or type.
/// A driver's `VendorRuntime`, opaque to the proofs.
// Trust assumption `simt-vendor-calls`.
#[verifier::external_trait_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a trait specification, read by Verus only"))]
pub trait ExVendorRuntime: Sized + Send + 'static {
    /// The trait.
    type ExternalTraitSpecificationFor: VendorRuntime;
}

/// A driver's `VendorGraph`, opaque to the proofs.
// Trust assumption `simt-vendor-calls`.
#[verifier::external_trait_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a trait specification, read by Verus only"))]
pub trait ExVendorGraph: VendorRuntime {
    /// The trait.
    type ExternalTraitSpecificationFor: VendorGraph;
}

/// A driver's `VendorBlas`, opaque to the proofs.
// Trust assumption `simt-vendor-calls`.
#[verifier::external_trait_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a trait specification, read by Verus only"))]
pub trait ExVendorBlas: VendorRuntime {
    /// The trait.
    type ExternalTraitSpecificationFor: VendorBlas;
}

/// A driver's `VendorMaps`, opaque to the proofs.
// Trust assumption `simt-vendor-calls`.
#[verifier::external_trait_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a trait specification, read by Verus only"))]
pub trait ExVendorMaps: VendorRuntime {
    /// The trait.
    type ExternalTraitSpecificationFor: VendorMaps;
}

/// A GPU over a vendor's driver, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-vendor-calls`.
#[verifier::external_body]
#[verifier::reject_recursive_types(V)]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExGpu<V: VendorDriver>(Gpu<V>);

/// A device event slot, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-vendor-calls`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExTicket(Ticket);

} // verus!
