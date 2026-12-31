//! What the release claim says in groups is what its parts say, written out (`regrouping`). The
//! proof of the claim is `theorem_release` (`crate::end_to_end::release_claim`), and what a client
//! of a running session has by it is `theorem_served` (coral-runtime-serving): that is the one
//! statement to read first.
mod regrouping;
pub mod release_claim;
mod controls;
