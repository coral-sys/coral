//! What is one number and has a type of its own: a value of a module, and how many chips there are.
use vstd::prelude::*;

verus! {

/// A value of the module, by its number: the inputs first, then what each operation gives, in
/// order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Val(pub u32);

/// The chips that run one program together, numbered from 0.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MeshShape {
    /// How many, as 1, 4 or 8. No code depends on which.
    pub chips: u64,
}

} // verus!
