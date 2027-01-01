//! **What Verus knows of the plain types that a plan describes a compiled program with**: each
//! type's own public fields and cases. The lines state nothing and nothing is believed.
//!
//! They stand here once, since Verus refuses two descriptions of one type in one build. A crate
//! that names none of this crate's items brings them in by `use coral_plan_ir as _;`. Nothing else
//! may stand here.
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};
use vstd::prelude::*;

verus! {

/// The cases of `ElementWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExElementWire(ElementWire);

/// The cases of `ProgramPlaceWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExProgramPlaceWire(ProgramPlaceWire);

/// The fields of `ProgramArrayWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExProgramArrayWire(ProgramArrayWire);

/// The fields of `ProgramTakesWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExProgramTakesWire(ProgramTakesWire);

/// The cases of `ProgramResultWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExProgramResultWire(ProgramResultWire);

/// The fields of `ProgramGivesWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExProgramGivesWire(ProgramGivesWire);

/// The fields of `ProgramWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExProgramWire(ProgramWire);

} // verus!
