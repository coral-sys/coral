//! Coral's runtime premise checker. A run's calls to a `Backend` are recorded by
//! the recorder (test support); the run is rebuilt from them, and plain-Rust copies of the core's
//! structural premises are evaluated on it. Test code: it finds false premises on real runs; it
//! proves nothing, and its output never says "verified".

pub mod matching;
pub mod mirrors;
/// Where a record's copies land, also when it launches nothing.
pub mod places;
pub mod recording;
pub mod run;
/// The judge of a recorded run.
pub mod judge;
/// The print of a launch's plan data.
pub mod print;
/// The plan-side premises: what each plan's work list must be.
pub mod works;
/// The batches a run laid out, and the premises about their rows.
pub mod batches;
/// The requests of a run: what clients sent and got, the engine's step table, and the premises that
/// join them.
pub mod requests;
