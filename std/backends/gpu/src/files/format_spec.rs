//! **What Verus knows of a number format in a card's tables: that it is a type.** Its fields are
//! private, for only a listed format may be one, so the line is of the opaque form, and it stands
//! here among the trusted code. Whoever holds a table against a build's files
//! (`coral_backend_gpu_init::tables`) asks nothing of a format: no file states one.
use coral_plan_schema::binary::BinaryFormat;
use vstd::prelude::*;

verus! {

/// `BinaryFormat`, for Verus.
#[verifier::external_type_specification]
// Trust assumption `kernel-declarations`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExBinaryFormat(BinaryFormat);

} // verus!
