//! The blocks from which a serving session is made (module `session`). The session that runs, and
//! its end-to-end theorem, are in coral-runtime-session, one crate above. The premises that the
//! theorem still rests on have their rows in `core/spec/premises/`.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Only for planted negative controls: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod session;

/// What a program needs to bring a policy of its own: [`Session`], the accepted deployment with its
/// step rule and that policy, from which a running session is opened (it takes no request itself);
/// the policy's trait; the deployment's operators; and [`NoReuse`], a policy that caches nothing,
/// with [`NoMarks`] in place of a tree. `tests/external/engine` is an example from outside. The
/// session that runs is `CheckedExecution` of coral-runtime-session.
pub use session::control::marks::none::{NoMarks, NoReuse};
pub use session::control::{OpList, PageReusePolicy};
pub use session::Session;
