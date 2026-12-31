//! What the author of an operator writes with: the trait [`OpSpec`] with the name it needs
//! ([`Named`]), how its result is held to the exact one ([`OpClass`]), and what it asks of each
//! input ([`PortBound`]). An outside operator, whole: `tests/external/plugin/src/leaky_relu.rs`.
//!
//! In a Verus build also `attr_words` (the words of an attribute as numbers), `one_each` (each
//! input is one tensor of its length) and `unlimited` (`n` inputs that may be of any size), which
//! the specifications of an operator are written with. They have no executable form, so a crate
//! that plain cargo builds too imports them under `#[cfg(verus_keep_ghost)]`.
//!
//! These are the definitions of [`crate::plugin`] and not copies. How operators are joined in a
//! list is there: `crate::operators!`.
#[cfg(verus_keep_ghost)]
pub use crate::plugin::op::{attr_words, one_each, unlimited};
pub use crate::plugin::list::Named;
pub use crate::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
