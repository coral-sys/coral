//! **The session of `external-session` with Coral's prefix cache**: [`start`] names `RadixCache` of
//! `coral-std` where the start above names `NoReuse`, and promises the same. Verus reads this
//! crate.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

use coral::author::device::ServedTarget;
use coral::author::kernel::KernelDeclarations;
use coral::author::library::{Safetensors, WeightKernels, weight_kernels};
use coral::author::session::{OpenConfig, RunningSession, ServingSession, SessionConfig};
use coral_std::policies::{RadixCache, RadixConfig};
use external_session::{Library, Refused, Rule};
use vstd::prelude::*;

/// The session that runs, on the device `T`. A request goes on from the pages that an earlier one
/// with the same beginning filled.
pub type Running<T, D> =
    RunningSession<Library<D>, Rule, Safetensors, T, WeightKernels, RadixCache>;

verus! {

/// **Opens a session on `target` for `c` and starts it with the prefix cache.** It promises what
/// `external_session::start` does: Coral's release claim stands behind all that the session gives
/// out (`all_claimed`), whatever pages a request went on from.
#[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
pub fn start<T: ServedTarget, D: KernelDeclarations>(
    target: T,
    c: OpenConfig,
    settings: SessionConfig,
    cache: RadixConfig,
) -> (r: Result<Running<T, D>, Refused>)
    ensures
        r matches Ok(s) ==> s.whole(),
        r matches Ok(s) ==> s.opened_for(c),
        r matches Ok(s) ==> s.runs_as(settings) && s.target() == target && s.all_claimed(),
{
    let opened = match ServingSession::<Library<D>, Rule, Safetensors, T, WeightKernels>::open::<
        _,
        _,
    >(c, target, weight_kernels()) {
        Ok(opened) => opened,
        Err(not) => {
            let (why, closed) = not.into_parts();
            return Err(Refused { why, at_rest: closed.is_ok() });
        },
    };
    match opened.running_on_one::<RadixCache>(settings, cache) {
        Ok(running) => Ok(running),
        Err(not) => {
            let at_rest = not.closed.is_ok();
            Err(Refused { why: not.why, at_rest })
        },
    }
}

} // verus!
