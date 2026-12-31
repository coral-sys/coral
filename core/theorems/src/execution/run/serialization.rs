//! Proof of `crate::execution::run::theorem_serialization`. Private to this crate. `reorder`:
//! adjacent-swap reordering of relational atomic events over schedules. `serial`: serialization
//! from `conflicts_keyed` (every conflicting trace pair in submission order). `order`:
//! `conflicts_keyed` from the theorem's premises (happens-before paths go forward in (step, unit,
//! local) order).
pub mod reorder;
pub mod serial;
pub mod order;
