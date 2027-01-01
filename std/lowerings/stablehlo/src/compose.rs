//! One unit of a plan as one module: the body of its contract, operand by operand.
//!
//! First the contract is read against the arrays of its buffers, with nothing emitted (`unit`):
//! what each port reads of an array (`dense`, `pool`), what each output stores, and so what the
//! program is given and gives back; and in a unit that has the nodes of several chips, which are
//! whose (`ranks`). Then the program is written (`values`): the ports, the nodes of the body in
//! their order, the results.
use crate::calls::PinnedCalls;
use crate::builder::finished::NotedModule;
use crate::checked::unit::WhoHasWhat;
use crate::ir::Module;
use crate::layout::{BufferArrays, MeshShape};
use crate::why::EmitError;
use coral_plan_schema::data::DeploymentWire;

mod alone;
mod closing;
pub(crate) mod dense;
mod experts;
mod facts;
pub(crate) mod formats;
mod grouped;
mod groups;
mod kept;
mod kept_rows;
mod left;
mod places;
mod pool;
pub(crate) mod ranges;
mod ranks;
mod recurrent;
mod scaled;
pub(crate) mod sums;
#[cfg(test)]
mod tests;
mod unit;
mod values;
pub(crate) mod view;

/// The module that computes unit `unit` of plan `plan`: what the unit's contract says, one operator
/// of its body after the other. The unit's buffers hold `arrays`. It may take a kernel of `calls`
/// for an operator that has one.
///
/// The contract says which operators the unit computes and which bytes it reads and stores, and the
/// plan verifier holds it against G2: so what the module computes are nodes of G2. A value that the
/// unit does not store lies nowhere in memory. The text's digest is the kernel that the plan
/// launches, so the text names no buffer, no layer and no node: equal units of two layers have one
/// text.
///
/// An array of which the unit stores every number comes back as a new one. One of which it stores a
/// part goes in for good and comes back in its place, as integers: whatever the contract does not
/// name keeps its bits. What the unit only copies stands in arrays of integers too, the bits of its
/// numbers, on both sides: a chip turns a float that is a denormal into 0, and a copy changes no
/// number.
///
/// # Errors
/// What the emitter does not know, by name.
pub fn emit(
    deployment: &DeploymentWire,
    plan: u64,
    unit: u64,
    arrays: &BufferArrays,
    mesh: MeshShape,
    calls: &PinnedCalls,
) -> Result<Module, EmitError> {
    let (done, _) = emit_with_notes(deployment, plan, unit, arrays, mesh, calls)?;
    Ok(done.into_module())
}

/// [`emit`]'s module with the notes of its lowerings, and where the walk has put each node of the
/// contract's body: what [`crate::checked::unit::refusals`] asks for.
///
/// # Errors
/// Those of [`emit`].
pub fn emit_with_notes(
    deployment: &DeploymentWire,
    plan: u64,
    unit: u64,
    arrays: &BufferArrays,
    mesh: MeshShape,
    calls: &PinnedCalls,
) -> Result<(NotedModule, WhoHasWhat), EmitError> {
    let unit = unit::Unit::of(deployment, plan, unit, arrays)?;
    let said = unit.read()?;
    values::Program::of(&unit, &said, mesh, calls)
}
